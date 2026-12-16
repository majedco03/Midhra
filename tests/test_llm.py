import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from midhra.llm import LLMError, LLMSettings, OpenAICompatibleLLM, parse_json_object


def test_parse_json_object_tolerates_fences_and_chatter():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    with pytest.raises(LLMError):
        parse_json_object("no json here")
    with pytest.raises(LLMError):
        parse_json_object("[1, 2]")


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MIDHRA_MODEL", "m1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k1")
    monkeypatch.delenv("MIDHRA_API_KEY", raising=False)
    monkeypatch.delenv("MIDHRA_BASE_URL", raising=False)
    s = LLMSettings.from_env(model=None, base_url="http://localhost:11434/v1")
    assert (s.model, s.api_key, s.base_url) == ("m1", "k1", "http://localhost:11434/v1")


def test_missing_model_is_explained():
    with pytest.raises(LLMError, match="MIDHRA_MODEL"):
        OpenAICompatibleLLM(LLMSettings(model=None))


def test_talks_to_any_openai_compatible_server():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.update(path=self.path, body=body, auth=self.headers.get("Authorization"))
            reply = {
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "  adds numbers  "}}],
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = OpenAICompatibleLLM(LLMSettings(
            model="local-model", base_url=f"http://127.0.0.1:{server.server_port}/v1",
            api_key="secret", max_retries=0,
        ))
        assert llm.complete("sys", "user") == "adds numbers"
    finally:
        server.shutdown()
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "local-model"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]


def test_check_key_against_a_server(monkeypatch):
    from midhra.keys import check_key

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.headers.get("Authorization") == "Bearer good"
            self.send_response(200 if ok else 401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        assert check_key("good", base, skip_local=False)[0] is True
        assert check_key("bad", base, skip_local=False)[0] is False
    finally:
        server.shutdown()
    assert check_key("x", "http://localhost:11434/v1")[0] is None


def test_reasoning_setting_maps_to_the_provider():
    import pytest
    from midhra.llm import LLMError, LLMSettings, request_extras

    router = LLMSettings(model="m", base_url="https://openrouter.ai/api/v1")
    assert request_extras(router) == {"usage": {"include": True}}
    router.reasoning = "off"
    assert request_extras(router)["reasoning"] == {"enabled": False}
    router.reasoning = "low"
    assert request_extras(router)["reasoning"] == {"effort": "low"}
    other = LLMSettings(model="m", base_url="http://localhost:11434/v1", reasoning="high")
    assert request_extras(other) == {"reasoning_effort": "high"}
    other.reasoning = "off"
    assert request_extras(other) == {}
    other.reasoning = "max"
    with pytest.raises(LLMError):
        request_extras(other)


def test_adaptive_gate_halves_on_rate_limits_and_grows_back():
    from midhra.llm import AdaptiveGate

    gate = AdaptiveGate(16)
    gate.shrink()
    gate.shrink()
    assert gate.limit == 4
    for _ in range(4):
        gate.grow()
    assert gate.limit == 5
    for _ in range(1000):
        gate.grow()
    assert gate.limit == 16
    for _ in range(10):
        gate.shrink()
    assert gate.limit == 1


def test_test_env_never_carries_the_api_key():
    from midhra.config import test_env

    env = test_env({"OPENROUTER_API_KEY": "sk-or-secret", "api": "sk-or-secret",
                    "MIDHRA_MODEL": "m", "PATH": "/bin", "HOME": "/h"})
    assert env == {"PATH": "/bin", "HOME": "/h"}


def test_reasoning_off_falls_back_to_low_when_the_model_requires_it(monkeypatch):
    import httpx
    from openai import BadRequestError

    from midhra.llm import LLMSettings, OpenAICompatibleLLM

    llm = OpenAICompatibleLLM(LLMSettings(model="m", base_url="https://openrouter.ai/api/v1",
                                          api_key="k", reasoning="off", max_retries=0))
    sent = []

    class Msg:
        content = "ok"

    class Choice:
        message = Msg()

    class Resp:
        choices = [Choice()]
        usage = None

    def create(**kw):
        sent.append(kw["extra_body"]["reasoning"])
        if kw["extra_body"]["reasoning"] == {"enabled": False}:
            req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
            raise BadRequestError(
                "Reasoning is mandatory for this endpoint and cannot be disabled.",
                response=httpx.Response(400, request=req), body=None)
        return Resp()

    monkeypatch.setattr(llm._client.chat.completions, "create", create)
    assert llm.complete("s", "u") == "ok"
    assert llm.complete("s", "u") == "ok"
    assert sent == [{"enabled": False}, {"effort": "low"}, {"effort": "low"}]
    assert llm.notes and "reasoning=low" in llm.notes[0]
