"""OpenAI-compatible local server for the Fable miniature (v0.6.0).

A dependency-free way to put the model behind HTTP: stdlib `http.server` plus
the normal fable_lm chat pipeline. Endpoints:

    GET  /health                -> {"status": "ok", "model": ..., "params": ...}
    GET  /v1/models             -> OpenAI-style model list
    GET  /v1/models/{id}        -> one model object
    GET  /metrics               -> tiny text metrics (requests, tokens, errors)
    POST /v1/chat/completions   -> OpenAI-style chat completion (stream optional)
    POST /v1/completions        -> OpenAI-style text completion (stream optional)

Requests and responses follow the OpenAI shapes closely enough for clients
written against that API (`openai` python with base_url, curl, ...). Sampling
controls map onto the chat pipeline: temperature, top_p, top_k, min_p,
typical_p, logit_bias, max_tokens, seed, stop and stream (server-sent events).
Streaming requests may ask for a final usage chunk with
`stream_options: {"include_usage": true}`.

v0.6.0 hardening, all opt-in and off by default:
- `--api-key` / `FABLE_API_KEY`: bearer-token auth on every endpoint except
  `/health` (so container health checks still work);
- `--cors`: browser-friendly `Access-Control-Allow-Origin: *` and OPTIONS;
- `--max-body-mb` (default 1 MB) and `--timeout`: bounded request memory/time;
- `--max-tokens`: cap a single generation so one client cannot monopolize the
  single-threaded model;
- unsupported OpenAI fields (`tools`, `n != 1`, `logprobs`, `response_format`,
  ...) are rejected with 400 instead of being silently ignored;
- request/error/token counters exposed at `/metrics`.

The model is single-threaded: one generation runs at a time behind a lock (the
KV cache is not safe to share), while HTTP handling stays multi-threaded so a
slow client does not block the server.

Usage:
    python -m fable_lm.serve                                   # 127.0.0.1:8000
    python -m fable_lm.serve --host 0.0.0.0 --port 8080
    python -m fable_lm.serve --checkpoint models/fable-mini-final.pt
    python -m fable_lm.serve --api-key secret --cors --max-tokens 256
    fable-serve                                                # installed entry point
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import torch

from fable_lm.chat import DEFAULT_SYSTEM, chat_prompt_ids, load_model
from fable_lm.generate import extract_assistant_text, generate_stream
from fable_lm.tokenizer import SPECIAL_IDS

# ---------------------------------------------------------------------------
# Generation core (model + tokenizer behind one lock)
# ---------------------------------------------------------------------------


class RequestTooLarge(Exception):
    """Raised when Content-Length exceeds the configured request cap."""


@dataclass
class StreamChunk:
    """One streamed delta plus the full cleaned text so far.

    The final chunk carries the finish_reason ("stop" or "length") and an empty
    delta, matching the OpenAI chunk convention. n_tokens counts the ids
    sampled so far (including an eos that ended the turn).
    """

    delta: str
    text: str
    n_tokens: int = 0
    finish_reason: str | None = None


def _as_stop_list(stop: Any) -> tuple[str, ...]:
    if stop is None or stop == "":
        return ()
    if isinstance(stop, str):
        return (stop,)
    if isinstance(stop, list) and all(isinstance(s, str) for s in stop):
        return tuple(s for s in stop if s)
    raise ValueError("stop must be a string or a list of strings")


def _number(body: dict, key: str, default: float, lo: float, hi: float) -> float:
    value = body.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    value = float(value)
    if not lo <= value <= hi:
        raise ValueError(f"{key} must be in [{lo}, {hi}]")
    return value


def _logit_bias(value: Any) -> dict[int, float] | None:
    if value in (None, {}):
        return None
    if not isinstance(value, dict):
        raise ValueError("logit_bias must be an object of {token_id: bias}")
    out: dict[int, float] = {}
    for token_id, bias in value.items():
        try:
            tid = int(str(token_id))
        except ValueError:
            raise ValueError("logit_bias keys must be token ids") from None
        if not isinstance(bias, (int, float)) or isinstance(bias, bool):
            raise ValueError("logit_bias values must be numbers")
        if not -100.0 <= float(bias) <= 100.0:
            raise ValueError("logit_bias values must be in [-100, 100]")
        out[tid] = float(bias)
    return out


class FableServer:
    """Model + tokenizer + generation lock, independent of HTTP plumbing."""

    def __init__(
        self,
        model,
        tok,
        model_name: str = "fable-mini",
        system: str = DEFAULT_SYSTEM,
        api_key: str | None = None,
        cors: bool = False,
        max_body_bytes: int | None = None,
        max_tokens_cap: int | None = None,
        timeout: float | None = 30.0,
    ):
        self.model = model
        self.tok = tok
        self.model_name = model_name
        self.system = system
        self.api_key = api_key
        self.cors = cors
        self.max_body_bytes = max_body_bytes
        self.max_tokens_cap = max_tokens_cap
        self.timeout = timeout
        self.lock = threading.Lock()
        self.created = int(time.time())
        self.metrics_lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        self.generation_tokens_total = 0

    # ---- metrics ----

    def record_request(self) -> None:
        with self.metrics_lock:
            self.requests_total += 1

    def record_error(self) -> None:
        with self.metrics_lock:
            self.errors_total += 1

    def record_tokens(self, n: int) -> None:
        if n > 0:
            with self.metrics_lock:
                self.generation_tokens_total += n

    def metrics_text(self) -> str:
        with self.metrics_lock:
            return (
                "# HELP fable_requests_total HTTP requests handled.\n"
                "# TYPE fable_requests_total counter\n"
                f"fable_requests_total {self.requests_total}\n"
                "# HELP fable_errors_total HTTP 4xx/5xx responses.\n"
                "# TYPE fable_errors_total counter\n"
                f"fable_errors_total {self.errors_total}\n"
                "# HELP fable_generation_tokens_total Tokens generated.\n"
                "# TYPE fable_generation_tokens_total counter\n"
                f"fable_generation_tokens_total {self.generation_tokens_total}\n"
            )

    # ---- message plumbing ----

    def _parse_messages(self, messages: Any) -> tuple[str, list[tuple[str, str]], str]:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        system = self.system
        turns: list[tuple[str, str]] = []
        for m in messages:
            if not isinstance(m, dict):
                raise ValueError("each message must be an object")
            role = m.get("role")
            content = m.get("content", "")
            if not isinstance(content, str):
                raise ValueError("message content must be a string")
            if role == "system":
                system = content or system
            elif role in ("user", "assistant"):
                turns.append((role, content))
            else:
                raise ValueError(f"unsupported role {role!r}")
        if not turns or turns[-1][0] != "user":
            raise ValueError("the last message must have role 'user'")
        return system, turns[:-1], turns[-1][1]

    def _clamp_max_tokens(self, max_tokens: int) -> int:
        if self.max_tokens_cap:
            return min(max_tokens, self.max_tokens_cap)
        return max_tokens

    @staticmethod
    def _seed(seed: int | None) -> None:
        if seed is not None:
            torch.manual_seed(int(seed))

    # ---- chat ----

    def stream_chat(
        self,
        messages: Any,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_tokens: int = 128,
        top_k: int = 50,
        min_p: float = 0.0,
        stop: tuple[str, ...] = (),
        typical_p: float = 0.0,
        logit_bias: dict[int, float] | None = None,
        seed: int | None = None,
    ) -> Iterator[StreamChunk]:
        """Yield content deltas; the last chunk carries the finish reason."""
        system, history, user = self._parse_messages(messages)
        max_tokens = self._clamp_max_tokens(max_tokens)
        idx = chat_prompt_ids(self.model, self.tok, history, user, system, max_tokens)
        eos = SPECIAL_IDS["<|eos|>"]
        ids: list[int] = []
        prev = ""
        finish: str | None = None
        self._seed(seed)
        for nxt in generate_stream(
            self.model,
            idx,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            typical_p=typical_p,
            logit_bias=logit_bias,
            eos_ids=(eos,),
        ):
            ids.append(int(nxt[0, 0]))
            text = extract_assistant_text(self.tok, ids, stop=stop)
            # the delta is measured against the longest stable prefix
            if not text.startswith(prev):
                prev = os.path.commonprefix([prev, text])
            delta = text[len(prev):]
            if delta:
                yield StreamChunk(delta, text, len(ids))
            prev = text
            if ids[-1] == eos:
                finish = "stop"
                break
            if stop and any(s and s in self.tok.decode(ids) for s in stop):
                finish = "stop"
                break
        self.record_tokens(len(ids))
        text = extract_assistant_text(self.tok, ids, stop=stop)
        yield StreamChunk("", text, len(ids), finish or "length")

    def chat(self, messages: Any, **kwargs) -> dict:
        """Non-streaming chat: full text, finish reason and token counts."""
        system, history, user = self._parse_messages(messages)
        chunks = list(self.stream_chat(messages, **kwargs))
        last = chunks[-1] if chunks else None
        idx = chat_prompt_ids(
            self.model, self.tok, history, user, system,
            self._clamp_max_tokens(int(kwargs.get("max_tokens", 128))),
        )
        return {
            "text": last.text if last else "",
            "finish_reason": (last.finish_reason if last else "length") or "length",
            "prompt_tokens": int(idx.shape[1]),
            "completion_tokens": last.n_tokens if last else 0,
        }

    # ---- raw completions ----

    def stream_complete(
        self,
        prompt: str,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_tokens: int = 64,
        top_k: int = 50,
        min_p: float = 0.0,
        stop: tuple[str, ...] = (),
        typical_p: float = 0.0,
        logit_bias: dict[int, float] | None = None,
        seed: int | None = None,
    ) -> Iterator[StreamChunk]:
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        max_tokens = self._clamp_max_tokens(max_tokens)
        ids_in = self.tok.encode(prompt)
        ctx = self.model.cfg.context_len
        idx = torch.tensor([ids_in[-ctx:]], dtype=torch.long)
        eos = SPECIAL_IDS["<|eos|>"]
        out: list[int] = []
        prev = ""
        finish: str | None = None
        self._seed(seed)
        for nxt in generate_stream(
            self.model,
            idx,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            typical_p=typical_p,
            logit_bias=logit_bias,
            eos_ids=(eos,),
        ):
            out.append(int(nxt[0, 0]))
            text = self._clean_completion(out, stop)
            if not text.startswith(prev):
                prev = os.path.commonprefix([prev, text])
            delta = text[len(prev):]
            if delta:
                yield StreamChunk(delta, text, len(out))
            prev = text
            if out[-1] == eos:
                finish = "stop"
                break
            if stop and any(s and s in self.tok.decode(out) for s in stop):
                finish = "stop"
                break
        self.record_tokens(len(out))
        yield StreamChunk("", self._clean_completion(out, stop), len(out), finish or "length")

    def _clean_completion(self, ids: list[int], stop: tuple[str, ...]) -> str:
        text = self.tok.decode(ids)
        for marker in ("<|eos|>", "<|doc|>", "<|pad|>"):
            text = text.replace(marker, "")
        for s in stop:
            if s and s in text:
                text = text.split(s)[0]
        return text

    def complete(self, prompt: str, **kwargs) -> dict:
        chunks = list(self.stream_complete(prompt, **kwargs))
        last = chunks[-1] if chunks else None
        return {
            "text": last.text if last else "",
            "finish_reason": (last.finish_reason if last else "length") or "length",
            "completion_tokens": last.n_tokens if last else 0,
        }


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------


class FableHandler(BaseHTTPRequestHandler):
    server_version = "FableServe/0.6.0"
    timeout = 30.0  # overridden per server in make_server

    @property
    def fable(self) -> FableServer:
        return self.server.fable  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[serve] {self.address_string()} {fmt % args}", flush=True)

    # ---- helpers ----

    def _cors_headers(self) -> None:
        if self.fable.cors:
            self.send_header("Access-Control-Allow-Origin", "*")

    def _authorized(self) -> bool:
        if not self.fable.api_key:
            return True
        header = self.headers.get("Authorization", "")
        return hmac.compare_digest(header, f"Bearer {self.fable.api_key}")

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors_headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self._cors_headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code: int, message: str, err_type: str = "invalid_request_error") -> None:
        self.fable.record_error()
        self._send_json(code, {"error": {"message": message, "type": err_type, "code": None}})

    def _json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except ValueError:
            raise ValueError("invalid Content-Length") from None
        if length <= 0:
            raise ValueError("request body is empty")
        limit = self.fable.max_body_bytes
        if limit is not None and length > limit:
            raise RequestTooLarge(
                f"request body of {length} bytes exceeds the {limit} byte limit"
            )
        raw = self.rfile.read(length)
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    @staticmethod
    def _sampling(body: dict) -> dict:
        max_tokens = body.get("max_tokens", 128)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        top_k = body.get("top_k", 50)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        n = body.get("n", 1)
        if not isinstance(n, int) or isinstance(n, bool) or n != 1:
            raise ValueError("n != 1 is unsupported by this single-model server")
        unsupported = [
            key for key in ("tools", "tool_choice", "functions", "function_call",
                            "logprobs", "top_logprobs", "response_format",
                            "audio", "modalities")
            if key in body
        ]
        if unsupported:
            raise ValueError(
                f"unsupported parameter(s): {', '.join(unsupported)}; this miniature "
                "implements plain text chat only"
            )
        seed = body.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer")
        return {
            "temperature": _number(body, "temperature", 0.8, 0.0, 2.0),
            "top_p": _number(body, "top_p", 0.9, 1e-6, 1.0),
            "top_k": top_k,
            "min_p": _number(body, "min_p", 0.0, 0.0, 1.0),
            "typical_p": _number(body, "typical_p", 0.0, 0.0, 1.0),
            "max_tokens": max_tokens,
            "stop": _as_stop_list(body.get("stop")),
            "logit_bias": _logit_bias(body.get("logit_bias")),
            "seed": seed,
        }

    @staticmethod
    def _include_usage(body: dict) -> bool:
        options = body.get("stream_options") or {}
        if not isinstance(options, dict):
            raise ValueError("stream_options must be an object")
        return bool(options.get("include_usage", False))

    def _chat_id(self) -> tuple[str, int]:
        return f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

    # ---- GET ----

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        self.fable.record_request()
        path = self.path.split("?", 1)[0]
        if path != "/health" and not self._authorized():
            self._error(401, "missing or invalid bearer token", "authentication_error")
            return
        if path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model": self.fable.model_name,
                "params": self.fable.model.num_params(),
                "vocab_size": self.fable.tok.vocab_size,
                "version": "0.6.0",
            })
        elif path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [self._model_object()],
            })
        elif path.startswith("/v1/models/"):
            model_id = path[len("/v1/models/"):]
            if model_id == self.fable.model_name:
                self._send_json(200, self._model_object())
            else:
                self._error(404, f"model {model_id!r} not found", "not_found_error")
        elif path == "/metrics":
            self._send_text(200, self.fable.metrics_text())
        else:
            self._error(404, f"unknown path {path!r}", "not_found_error")

    def _model_object(self) -> dict:
        return {
            "id": self.fable.model_name,
            "object": "model",
            "created": self.fable.created,
            "owned_by": "fable",
        }

    # ---- OPTIONS (CORS preflight) ----

    def do_OPTIONS(self) -> None:  # noqa: N802 (http.server API)
        self.fable.record_request()
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        if self.fable.cors:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers", "Authorization, Content-Type"
            )
        self.end_headers()

    # ---- POST ----

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        self.fable.record_request()
        path = self.path.split("?", 1)[0]
        if not self._authorized():
            self._error(401, "missing or invalid bearer token", "authentication_error")
            return
        if path not in ("/v1/chat/completions", "/v1/completions"):
            self._error(404, f"unknown path {path!r}", "not_found_error")
            return
        try:
            body = self._json_body()
            sampling = self._sampling(body)
        except RequestTooLarge as e:
            self._error(413, str(e), "request_too_large")
            return
        except (ValueError, json.JSONDecodeError) as e:
            self._error(400, str(e))
            return

        if path == "/v1/chat/completions":
            self._handle_chat(body, sampling)
        else:
            self._handle_completion(body, sampling)

    def _handle_chat(self, body: dict, sampling: dict) -> None:
        try:
            # parse before generating so a bad request never holds the lock
            system, history, user = self.fable._parse_messages(body.get("messages"))
        except ValueError as e:
            self._error(400, str(e))
            return
        comp_id, created = self._chat_id()
        try:
            include_usage = self._include_usage(body)
        except ValueError as e:
            self._error(400, str(e))
            return
        max_tokens = self.fable._clamp_max_tokens(sampling.get("max_tokens", 128))
        prompt_tokens = int(chat_prompt_ids(
            self.fable.model, self.fable.tok, history, user, system, max_tokens
        ).shape[1])

        if body.get("stream"):
            self._start_sse()
            last = None
            first = True
            try:
                with self.fable.lock:
                    for chunk in self.fable.stream_chat(body.get("messages"), **sampling):
                        last = chunk
                        delta: dict[str, Any] = {"content": chunk.delta}
                        if first:
                            delta = {"role": "assistant", "content": chunk.delta}
                            first = False
                        payload = {
                            "id": comp_id, "object": "chat.completion.chunk",
                            "created": created, "model": self.fable.model_name,
                            "choices": [{"index": 0, "delta": delta,
                                         "finish_reason": chunk.finish_reason}],
                        }
                        self._write_sse(payload)
            except (BrokenPipeError, ConnectionResetError):
                return
            if include_usage:
                completion = last.n_tokens if last else 0
                self._write_sse({
                    "id": comp_id, "object": "chat.completion.chunk",
                    "created": created, "model": self.fable.model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion,
                        "total_tokens": prompt_tokens + completion,
                    },
                })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        with self.fable.lock:
            result = self.fable.chat(body.get("messages"), **sampling)
        self._send_json(200, {
            "id": comp_id,
            "object": "chat.completion",
            "created": created,
            "model": self.fable.model_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": result["text"]},
                "finish_reason": result["finish_reason"],
            }],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
        })

    def _handle_completion(self, body: dict, sampling: dict) -> None:
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            self._error(400, "prompt must be a string")
            return
        comp_id, created = f"cmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        prompt_tokens = len(self.fable.tok.encode(prompt))
        if body.get("stream"):
            self._start_sse()
            try:
                with self.fable.lock:
                    for chunk in self.fable.stream_complete(prompt, **sampling):
                        self._write_sse({
                            "id": comp_id, "object": "text_completion",
                            "created": created, "model": self.fable.model_name,
                            "choices": [{"index": 0, "text": chunk.delta,
                                         "finish_reason": chunk.finish_reason}],
                        })
            except (BrokenPipeError, ConnectionResetError):
                return
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        with self.fable.lock:
            result = self.fable.complete(prompt, **sampling)
        self._send_json(200, {
            "id": comp_id,
            "object": "text_completion",
            "created": created,
            "model": self.fable.model_name,
            "choices": [{"index": 0, "text": result["text"],
                         "finish_reason": result["finish_reason"]}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": result["completion_tokens"],
                      "total_tokens": prompt_tokens + result["completion_tokens"]},
        })

    # ---- SSE ----

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self._cors_headers()
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse(self, payload: dict) -> None:
        self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
        self.wfile.flush()


def make_server(fable: FableServer, host: str = "127.0.0.1", port: int = 8000):
    """Build a ThreadingHTTPServer bound to host:port (port 0 = pick a free one)."""
    server = ThreadingHTTPServer((host, port), FableHandler)
    server.daemon_threads = True
    server.fable = fable  # type: ignore[attr-defined]
    FableHandler.timeout = fable.timeout
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the Fable miniature over HTTP")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--model-name", type=str, default="fable-mini")
    ap.add_argument("--system", type=str, default=DEFAULT_SYSTEM)
    ap.add_argument("--api-key", type=str,
                    default=os.environ.get("FABLE_API_KEY") or None,
                    help="bearer token for every endpoint except /health "
                         "(default: $FABLE_API_KEY)")
    ap.add_argument("--cors", action="store_true",
                    help="send Access-Control-Allow-Origin: * and answer OPTIONS")
    ap.add_argument("--max-body-mb", type=float, default=1.0,
                    help="reject request bodies larger than this many MB (0 = no cap)")
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="socket timeout per request in seconds (0 = no timeout)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="cap max_tokens per request (0 = no cap)")
    args = ap.parse_args()

    torch.manual_seed(42)
    model, tok = load_model(args.checkpoint or None)
    fable = FableServer(
        model, tok, model_name=args.model_name, system=args.system,
        api_key=args.api_key, cors=args.cors,
        max_body_bytes=int(args.max_body_mb * 1e6) if args.max_body_mb > 0 else None,
        max_tokens_cap=args.max_tokens if args.max_tokens > 0 else None,
        timeout=args.timeout if args.timeout > 0 else None,
    )
    httpd = make_server(fable, args.host, args.port)
    host, port = httpd.server_address[:2]
    auth = "bearer auth on" if args.api_key else "no auth"
    print(f"serving {args.model_name} on http://{host}:{port}  ({auth}; "
          f"body cap {args.max_body_mb:g} MB)  "
          f"(GET /health, /v1/models, /metrics; POST /v1/chat/completions, /v1/completions)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
