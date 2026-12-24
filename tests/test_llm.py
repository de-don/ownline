"""The HTTP back ends, against a local server."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ownline.llm import LLMError, check_llm, llm_name, make_llm, openai_settings

ANTHROPIC = [{"type": "message_start"}, {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi "}},
             {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "there"}}]
OPENAI = [{"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": {"content": "Hi "}}]},
          {"choices": [{"delta": {"content": "there"}}]}, {"choices": []}]


@pytest.fixture
def server(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((self.path, dict(self.headers), body))
            events = {"/v1/messages": ANTHROPIC, "/v1/chat/completions": OPENAI}.get(self.path)
            self.send_response(200 if events else 401)
            self.end_headers()
            for event in events or []:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n" if events else b"bad key")

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}"
    for name in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_KEY", "OWNLINE_OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("OWNLINE_OPENAI_BASE_URL", url + "/v1")
    yield url, seen
    http.shutdown()


def ask(llm, *turns):
    async def go():
        replies = ["".join([x async for x in llm.reply(t)]) for t in turns]
        await llm.close()
        return replies

    return asyncio.run(go())


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_streams_a_conversation(server, monkeypatch, name):
    monkeypatch.setenv("OWNLINE_LLM_MODEL", "some-model")
    llm = make_llm(name, "be brief")
    llm.remember("Hello", "Hi!")
    assert ask(llm, "One", "Two") == ["Hi there", "Hi there"]
    path, headers, body = server[1][-1]
    assert body["model"] == "some-model" and body["stream"]
    assert [m["content"] for m in body["messages"] if m["role"] != "system"] == ["Hello", "Hi!", "One", "Hi there", "Two"]
    assert (body.get("system") or body["messages"][0]["content"]) == "be brief"


def test_an_http_error_is_an_llm_error(server, monkeypatch):
    monkeypatch.setenv("OWNLINE_OPENAI_BASE_URL", server[0] + "/nothing")
    monkeypatch.setenv("OWNLINE_LLM_MODEL", "m")
    with pytest.raises(LLMError, match="401"):
        ask(make_llm("openai", "x"), "One")


def test_the_openai_key_stays_with_openai(server, monkeypatch):
    monkeypatch.setenv("OWNLINE_LLM_MODEL", "m")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    assert openai_settings()[1] == ""                       # a server named for ownline does not get it
    monkeypatch.delenv("OWNLINE_OPENAI_BASE_URL")
    assert openai_settings()[1] == "openai-secret"


def test_choice_and_missing_settings(monkeypatch):
    for name in ("OWNLINE_LLM", "OWNLINE_LLM_MODEL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert llm_name() == "claude" and llm_name("haiku") == "claude"
    monkeypatch.setenv("OWNLINE_LLM", "anthropic")
    assert llm_name() == "anthropic" and "ANTHROPIC_API_KEY" in check_llm()
    assert "OWNLINE_LLM_MODEL" in check_llm("openai") and "unknown" in check_llm("gpt")
