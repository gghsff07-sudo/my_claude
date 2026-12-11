"""Tests for the OpenAI-compatible local server (fable_lm.serve)."""

import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

import pytest
import torch

from fable_lm.model import FableLM, ModelConfig
from fable_lm.serve import FableServer, make_server
from fable_lm.tokenizer import ByteBPETokenizer


@pytest.fixture()
def server():
    tok = ByteBPETokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, context_len=48,
                      n_layers=1, d_model=16, n_heads=2, d_ff=16)
    torch.manual_seed(0)
    model = FableLM(cfg).eval()
    fable = FableServer(model, tok, model_name="test-fable")
    httpd = make_server(fable, "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", fable
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _tiny_server(**kw):
    tok = ByteBPETokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, context_len=48,
                      n_layers=1, d_model=16, n_heads=2, d_ff=16)
    torch.manual_seed(0)
    model = FableLM(cfg).eval()
    return FableServer(model, tok, model_name="test-fable", **kw)


@contextmanager
def _run_server(**kw):
    fable = _tiny_server(**kw)
    httpd = make_server(fable, "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", fable
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def _post(url, payload, raw=False, headers=None):
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read()
            return r.status, (body.decode("utf-8") if raw else json.loads(body))
    except urllib.error.HTTPError as e:
        body = e.read()
        return e.code, (body.decode("utf-8") if raw else json.loads(body))


def _get_text(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def _options(url):
    req = urllib.request.Request(url, method="OPTIONS")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers)


def test_health_and_models(server):
    base, _ = server
    status, health, _ = _get(f"{base}/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["model"] == "test-fable"
    assert health["params"] > 0

    status, models, _ = _get(f"{base}/v1/models")
    assert status == 200
    assert models["object"] == "list"
    assert models["data"][0]["id"] == "test-fable"
    assert models["data"][0]["object"] == "model"


def test_chat_completion_shape(server):
    base, _ = server
    status, body = _post(f"{base}/v1/chat/completions", {
        "model": "test-fable",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    })
    assert status == 200
    assert body["object"] == "chat.completion"
    assert body["model"] == "test-fable"
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert isinstance(choice["message"]["content"], str)
    assert choice["finish_reason"] in ("stop", "length")
    usage = body["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] >= 1
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_chat_completion_stream_emits_sse(server):
    base, _ = server
    status, text = _post(f"{base}/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 6,
        "temperature": 0.0,
        "stream": True,
    }, raw=True)
    assert status == 200
    lines = [ln for ln in text.splitlines() if ln.startswith("data: ")]
    assert lines and lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[len("data: "):]) for ln in lines[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert isinstance(content, str)


def test_completions_endpoint(server):
    base, _ = server
    status, body = _post(f"{base}/v1/completions", {
        "prompt": "hello",
        "max_tokens": 5,
        "temperature": 0.0,
    })
    assert status == 200
    assert body["object"] == "text_completion"
    assert isinstance(body["choices"][0]["text"], str)
    assert body["choices"][0]["finish_reason"] in ("stop", "length")


def test_bad_requests_are_400_not_tracebacks(server):
    base, _ = server
    status, body = _post(f"{base}/v1/chat/completions", {"messages": []})
    assert status == 400 and "error" in body

    status, body = _post(f"{base}/v1/chat/completions", {
        "messages": [{"role": "assistant", "content": "hi"}],
    })
    assert status == 400 and "last message" in body["error"]["message"]

    status, body = _post(f"{base}/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 0,
    })
    assert status == 400

    status, body = _post(f"{base}/v1/completions", {"prompt": 123})
    assert status == 400


def test_unknown_path_is_404(server):
    base, _ = server
    status, body, _ = _get(f"{base}/nope")
    assert status == 404 and "error" in body
    status, body = _post(f"{base}/v1/nope", {})
    assert status == 404


def test_generation_is_serialized_by_a_lock(server):
    _, fable = server
    assert isinstance(fable.lock, type(threading.Lock()))
    assert fable.lock.acquire(blocking=False)
    fable.lock.release()


def test_invalid_json_body_is_400(server):
    base, _ = server
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=b"{not json",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            status, body = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, body = e.code, json.loads(e.read())
    assert status == 400 and "error" in body


# ---------------------------------------------------------------------------
# v0.6.0 hardening and compatibility
# ---------------------------------------------------------------------------


def test_api_key_protects_models_but_not_health():
    with _run_server(api_key="secret") as (base, _):
        status, _, _ = _get(f"{base}/health")
        assert status == 200  # health stays open for container probes
        status, body, _ = _get(f"{base}/v1/models")
        assert status == 401 and body["error"]["type"] == "authentication_error"
        status, models, _ = _get(f"{base}/v1/models",
                                 headers={"Authorization": "Bearer secret"})
        assert status == 200 and models["data"][0]["id"] == "test-fable"
        status, _, _ = _get(f"{base}/v1/models",
                            headers={"Authorization": "Bearer wrong"})
        assert status == 401


def test_request_body_cap_is_413():
    with _run_server(max_body_bytes=64) as (base, _):
        status, body = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "x" * 200}],
            "max_tokens": 2,
        })
        assert status == 413
        assert "exceeds" in body["error"]["message"]


def test_model_retrieve_endpoint():
    with _run_server() as (base, _):
        status, model, _ = _get(f"{base}/v1/models/test-fable")
        assert status == 200 and model["id"] == "test-fable"
        assert model["object"] == "model"
        status, body, _ = _get(f"{base}/v1/models/other")
        assert status == 404 and "not found" in body["error"]["message"]


def test_unsupported_openai_params_are_400():
    with _run_server() as (base, _):
        base_payload = {"messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 3}
        for key, value in (("tools", []), ("n", 2), ("logprobs", True),
                            ("response_format", {"type": "json_object"})):
            payload = {**base_payload, key: value}
            status, body = _post(f"{base}/v1/chat/completions", payload)
            assert status == 400, (key, body)
            assert "unsupported" in body["error"]["message"], key


def test_stream_options_include_usage():
    with _run_server() as (base, _):
        status, text = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }, raw=True)
        assert status == 200
        lines = [ln for ln in text.splitlines() if ln.startswith("data: ")]
        chunks = [json.loads(ln[len("data: "):]) for ln in lines[:-1]]
        assert lines[-1] == "data: [DONE]"
        assert chunks[-1]["choices"] == []
        usage = chunks[-1]["usage"]
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        assert all("usage" not in c for c in chunks[:-1])


def test_cors_headers_and_preflight():
    with _run_server(cors=True) as (base, _):
        status, _, headers = _get(f"{base}/health")
        assert status == 200
        assert headers.get("Access-Control-Allow-Origin") == "*"
        status, headers = _options(f"{base}/v1/models")
        assert status == 204
        assert headers.get("Access-Control-Allow-Origin") == "*"
        assert "POST" in headers.get("Access-Control-Allow-Methods", "")


def test_metrics_counters():
    with _run_server() as (base, _):
        _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
        })
        status, text = _get_text(f"{base}/metrics")
        assert status == 200
        assert "fable_requests_total" in text
        assert "fable_generation_tokens_total" in text
        assert "fable_errors_total 0" in text
        # a 400 increments the error counter
        _post(f"{base}/v1/chat/completions", {"messages": []})
        _, text = _get_text(f"{base}/metrics")
        assert "fable_errors_total 1" in text


def test_max_tokens_cap_bounds_generation():
    with _run_server(max_tokens_cap=3) as (base, _):
        status, body = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hello there"}],
            "max_tokens": 20,
            "temperature": 0.0,
        })
        assert status == 200
        assert body["usage"]["completion_tokens"] <= 3


def test_seed_makes_sampling_reproducible():
    with _run_server() as (base, _):
        payload = {
            "messages": [{"role": "user", "content": "tell me something"}],
            "temperature": 1.0, "top_p": 1.0, "max_tokens": 6, "seed": 123,
        }
        _, a = _post(f"{base}/v1/chat/completions", payload)
        _, b = _post(f"{base}/v1/chat/completions", payload)
        assert a["choices"][0]["message"]["content"] == b["choices"][0]["message"]["content"]


def test_typical_p_and_logit_bias_accepted():
    with _run_server() as (base, _):
        status, body = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "typical_p": 0.9,
            "logit_bias": {"0": 2.0},
        })
        assert status == 200
        assert body["choices"][0]["finish_reason"] in ("stop", "length")


def test_bad_logit_bias_is_400():
    with _run_server() as (base, _):
        status, body = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "logit_bias": {"0": 500},
        })
        assert status == 400 and "logit_bias" in body["error"]["message"]
