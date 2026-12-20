"""Exercise the Messages API and Brave adapter with a scripted model and no network beyond localhost."""
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

from smoke_auth import DEFAULT_SERVER, load_server, request

q = load_server(DEFAULT_SERVER)
KEY = "test-token"
HEADERS = {"x-api-key": KEY, "anthropic-version": "2023-06-01"}
MODEL = "nemochonk-nano"
WEB = dict(type="web_search_20250305", name="web_search", max_uses=2, allowed_domains=["example.org"])
BASE = dict(model=MODEL, max_tokens=1024, messages=[dict(role="user", content="Find something")])
SEARCH = '[TOOL_CALLS]web_search[ARGS]{"query":"example query"}'
READ = '[TOOL_CALLS]Read[ARGS]{"path":"test"}'
CLIENT = dict(name="Read", input_schema={"type": "object"})
SOURCE = "https://docs.example.org/article"


class Model:
    max_ctx = 1048576
    arch = "nemochonk"
    dialect = q.dialects.NemoChonk()
    vision = True
    img_cache = 3
    img_lock = threading.RLock()

    def __init__(self):
        self.answers = []
        self.prompts = []

    def render(self, messages, tools, kw, **kwargs):
        self.prompts.append((messages, tools, kw))
        return json.dumps([messages, tools, kw])

    def tokenize_chat_reuse(self, text):
        return list(text.encode())

    tokenize_chat = tokenize_chat_reuse

    def add_images(self, blobs):
        assert blobs == [b"test"]
        return [(1, 2, 2)]

    def expand_images(self, tokens, images):
        assert images == [(1, 2, 2)]
        return tokens + [1] * 5

    def drafter_name(self, drafted):
        return "plain"

    def generate(self, tokens, limit, callback, stop, *args, **kwargs):
        answer = self.answers.pop(0)
        finish = "stop"
        st = q.QzStats()
        st.n_prompt = len(tokens)
        if isinstance(answer, tuple):
            answer, finish = answer
        if stop:
            st.stop_sequence = stop[0]
        st.n_gen = min(limit, 5)
        for i in range(0, len(answer), 3):
            assert callback(answer[i:i + 3])
        return answer, [], st, finish


def fake_results(params, context):
    assert "q" in params and "messages" not in params
    if context:
        return {"grounding": {"generic": [{"url": SOURCE, "title": "Test", "snippets": ["Page excerpt"]}]}}
    return {"web": {"results": [
        {"url": SOURCE, "title": "Test", "description": "First snippet"},
        {"url": "https://example.org.bad.com", "title": "Wrong host"},
        {"url": "javascript:alert()", "title": "Invalid scheme"}]}}


def setup():
    q.Handler.key = KEY
    q.Handler.eng = Model()
    q.Handler.args = SimpleNamespace(temp=0, top_k=1, top_p=1, min_p=0, reasoning_effort="medium", tp=3)
    q.Handler.model_id = MODEL
    provider = q.brave_search.Brave("upstream-only-test-key")
    provider._post = fake_results
    q.Handler.search = provider
    return provider


def main():
    with patch.dict("os.environ", QZ_WEB_SEARCH="0", BRAVE_API_KEY="test"):
        assert q.brave_search.Brave.configured() is None
    with patch.dict("os.environ", QZ_WEB_SEARCH="1", BRAVE_API_KEY="test", QZ_BRAVE_API_KEY_FILE="",
                    QZ_SEARCH_RPM="1", QZ_SEARCH_CONTEXT="0"):
        backend = q.brave_search.Brave.configured()
        with patch("http.client.HTTPSConnection") as connect:
            response = connect.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(fake_results({"q": "test"}, False)).encode()
            hits = backend.search("test", blocked=q.brave_search.domains(["example.org"]))
            assert len(hits) == 1 and hits[0]["title"] == "Wrong host"
            connect.assert_called_once_with("api.search.brave.com", timeout=12)
            method, path, body, headers = connect.return_value.request.call_args.args
            assert method == "POST" and path == "/res/v1/web/search" and json.loads(body)["q"] == "test"
            assert headers["X-Subscription-Token"] == "test"
            try:
                backend.search("over quota")
            except q.brave_search.SearchError as exc:
                assert str(exc) == "unavailable"
            else:
                raise AssertionError("rate limit was not applied")
    provider = setup()
    engine = q.Handler.eng
    with q.QuartzHTTPServer(("127.0.0.1", 0), q.Handler) as httpd, q.brave_search.listener(provider, KEY, 0) as local:
        for server in (httpd, local):
            threading.Thread(target=server.serve_forever, daemon=True).start()

        def post(body, path="/v1/messages?beta=true", status=200, headers=HEADERS):
            code, head, data = request(httpd.server_port, "POST", path, headers, json.dumps(body))
            assert code == status and "request-id" in head, (code, data)
            assert provider.key.encode() not in data
            if head["content-type"] == "text/event-stream":
                events = []
                for packet in data.decode().strip().split("\n\n"):
                    kind, raw = packet.split("\n")
                    event = json.loads(raw.removeprefix("data: "))
                    assert kind == "event: " + event["type"]
                    events.append(event)
                return events
            result = json.loads(data)
            if code != 200:
                assert result["type"] == "error" and result["request_id"] == head["request-id"]
            return result

        assert post(BASE, status=401, headers={})["error"]["type"] == "authentication_error"
        assert post({}, status=400)["error"]["type"] == "invalid_request_error"
        post(dict(BASE, temperature=0), status=400, headers=dict(HEADERS, **{"anthropic-version": "2026-10-21"}))
        post(dict(BASE, messages=[dict(role="user", content=[dict(type="tool_result", tool_use_id="bad")])]), status=400)
        assert json.loads(request(httpd.server_port, "GET", "/v1/models/" + MODEL, HEADERS)[2])["id"] == MODEL
        assert "object" in json.loads(request(httpd.server_port, "GET", "/v1/models", {"x-api-key": KEY})[2])
        n = post(BASE, "/v1/messages/count_tokens")["input_tokens"]
        assert n and not engine.answers
        engine.answers.append("[THINK]private[/THINK]Hello")
        answer = post(BASE)
        assert answer["usage"]["input_tokens"] == n and answer["model"] == MODEL
        assert answer["content"] == [{"type": "text", "text": "Hello"}] and answer["stop_reason"] == "end_turn"
        img = dict(type="image", source=dict(type="base64", media_type="image/png", data="dGVzdA=="))
        image_req = dict(BASE, messages=[dict(role="user", content=[img])])
        n = post(image_req, "/v1/messages/count_tokens")["input_tokens"]
        engine.answers.append("test")
        assert post(image_req)["usage"]["input_tokens"] == n
        engine.answers.append("done")
        assert post(dict(BASE, stop_sequences=["STOP"]))["stop_sequence"] == "STOP"
        engine.answers.append(READ + READ)
        tools = post(dict(BASE, tools=[CLIENT]))
        assert tools["stop_reason"] == "tool_use" and len(tools["content"]) == 2
        results = [dict(type="tool_result", tool_use_id=c["id"], content="success") for c in tools["content"]]
        engine.answers.append("done")
        post(dict(BASE, tools=[CLIENT], messages=BASE["messages"] + [
            dict(role="assistant", content=tools["content"]), dict(role="user", content=results[::-1])]))
        assert engine.prompts[-1][0][-1]["tool_call_id"] == results[0]["tool_use_id"]
        engine.answers.append((READ[:-1], "length"))
        truncated = post(dict(BASE, tools=[CLIENT]))
        assert not truncated["content"] and truncated["stop_reason"] == "max_tokens"
        engine.answers.append(READ[:-1])
        assert post(dict(BASE, tools=[CLIENT], stream=True))[-1]["type"] == "error"
        engine.answers.append(READ)
        events = post(dict(BASE, tools=[CLIENT], stream=True))
        assert [e["type"] for e in events] == ["message_start", "content_block_start", "content_block_delta",
                                               "content_block_stop", "message_delta", "message_stop"]
        assert json.loads(events[2]["delta"]["partial_json"]) == {"path": "test"}
        assert events[-2]["delta"]["stop_reason"] == "tool_use"
        search_req = dict(BASE, tools=[WEB])
        post(dict(search_req, tools=[dict(WEB, blocked_domains=["other.org"])]), status=400)
        assert post(search_req, "/v1/messages/count_tokens?beta=true")["input_tokens"]
        assert not provider.stats()["requests"]
        engine.answers.extend([SEARCH, "Result [1]"])
        answer = post(search_req)
        use, result, text = answer["content"]
        assert use["type"] == "server_tool_use" and result["tool_use_id"] == use["id"]
        assert len(result["content"]) == 1 and text["citations"][0]["url"] == SOURCE
        assert answer["usage"]["server_tool_use"]["web_search_requests"] == 1
        assert "First snippet" in engine.prompts[-1][0][-1]["content"]
        assert q.anthropic_api.previous_searches(BASE["messages"] + [
            dict(role="assistant", content=answer["content"] + tools["content"]),
            dict(role="user", content=results)]) == 1
        engine.answers.append("again")
        post(dict(search_req, messages=BASE["messages"] + [dict(role="assistant", content=answer["content"]),
                                                          dict(role="user", content="followup")]))
        assert "First snippet" in engine.prompts[-1][0][-3]["content"]
        engine.answers.extend([SEARCH, "Result [1]"])
        events = post(dict(search_req, stream=True))
        assert [e["content_block"]["type"] for e in events if e["type"] == "content_block_start"] == [
            "server_tool_use", "web_search_tool_result", "text"]
        assert events[-1]["type"] == "message_stop"
        assert events[-4]["delta"]["type"] == "citations_delta"
        engine.answers.extend([SEARCH + SEARCH, "done"])
        limited = post(dict(BASE, tools=[dict(WEB, max_uses=1)]))
        assert limited["content"][3]["content"]["error_code"] == "max_uses_exceeded"
        with patch.object(provider, "_post", side_effect=TimeoutError("upstream-only-test-key")):
            engine.answers.extend([SEARCH, "unavailable"])
            assert post(search_req)["content"][1]["content"]["error_code"] == "unavailable"
        with patch.object(q.Handler, "search", None):
            post(search_req, status=400)
        assert not engine.answers and provider.stats()["requests"] == 4
        assert request(local.server_port, "POST", "/search", body="{}")[0] == 401
        auth = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
        code, _, data = request(local.server_port, "POST", "/context", auth, '{"query":"example"}')
        assert code == 200 and json.loads(data)["results"][0]["snippet"] == "Page excerpt"
        assert provider.stats()["requests"] == 5
        for server in (httpd, local):
            server.shutdown()
    print("PASS Messages, SSE, tools, search, citations, count_tokens and loopback API")


if __name__ == "__main__":
    main()
