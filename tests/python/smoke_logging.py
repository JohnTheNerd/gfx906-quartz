"""Exercise the real request logger and callback with a fake C API and private inputs."""
import ctypes
import io
import json
import sys
import tempfile
import threading
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

from smoke_auth import DEFAULT_SERVER, load_server, request

q = load_server(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER)
secret = "private-canary-8531"


class Stub:
    generate = q.Engine.generate
    max_ctx = 4096
    ctx = None
    eog = []

    def __init__(self):
        self.L = self

    def tokenize(self, text):
        return [42, 43]

    def piece(self, token, special):
        return secret.encode()  # even a verbatim echo must stay out of the log

    def drafter_name(self, drafted):
        return "plain"

    def qz_submit(self, ctx, req):
        self.req = ctypes.cast(req, ctypes.POINTER(q.QzReqC)).contents
        return 7

    def qz_wait(self, ctx, rid, stats):
        self.req.cb(None, (ctypes.c_int32 * 1)(987654321), 1)
        st = ctypes.cast(stats, ctypes.POINTER(q.QzStats)).contents
        st.req_id, st.n_prompt, st.n_cached, st.n_gen, st.stop = rid, 2, 1, 1, 1
        st.prefill_ms = 50
        return 0


def main():
    q.Handler.args = SimpleNamespace(temp=0, top_p=1, top_k=1, min_p=0, progress=10)
    q.Handler.eng = Stub()
    log = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, redirect_stderr(log):
        q.TRACE = tmp
        with q.QuartzHTTPServer(("127.0.0.1", 0), q.Handler) as server:
            port = server.server_port
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for stream in (False, True):
                    body = json.dumps(dict(prompt=secret, return_tokens=True, stream=stream))
                    status, _, data = request(port, "POST", "/v1/completions", {"x-session-id": secret}, body)
                    assert status == 200 and secret.encode() in data and b"987654321" in data
                assert request(port, "GET", "/stats?prompt=" + secret)[0] == 404
                assert request(port, secret, "/")[0] == 501

                def fail(*args, **kwargs):
                    raise RuntimeError(secret)

                q.Handler.eng.generate = fail
                assert request(port, "POST", "/v1/completions", body=json.dumps(dict(prompt=secret)))[0] == 500
            finally:
                server.shutdown()
        records = [p.read_text() for p in Path(tmp).glob("*.json")]
        assert len(records) == 2
        for text in records:
            record = json.loads(text)
            assert record["n_cached"] == 1 and record["ttft_ms"] is not None
            assert not {"request", "rendered", "ids", "raw", "content", "tool_calls"} & record.keys()
        for text in [log.getvalue(), *records]:
            assert secret not in text and "987654321" not in text
        for field in ("#7 start", "first token", "cached 1 (50%)", "ctx 3/4,096", "RuntimeError"):
            assert field in log.getvalue(), field
    print("PASS private logging, traces, streaming and error handling")


if __name__ == "__main__":
    main()
