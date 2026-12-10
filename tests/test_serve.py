"""Tests for the OpenAI-compatible local server (fable_lm.serve)."""

import json
import threading
import urllib.error
import urllib.request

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


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _post(url, payload, raw=False):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read()
            return r.status, (body.decode("utf-8") if raw else json.loads(body))
    except urllib.error.HTTPError as e:
        body = e.read()
        return e.code, (body.decode("utf-8") if raw else json.loads(body))


def test_health_and_models(server):
    base, _ = server
    status, health = _get(f"{base}/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["model"] == "test-fable"
    assert health["params"] > 0

    status, models = _get(f"{base}/v1/models")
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
    status, body = _get(f"{base}/nope")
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
