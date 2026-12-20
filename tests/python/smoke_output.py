"""Check the output budget passed to generation without loading a model."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

from smoke_auth import DEFAULT_SERVER, load_server

q = load_server(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER)


class Configured(Exception):
    pass


def configure(value):
    with patch.dict(os.environ, QZ_MAX_OUTPUT=value), patch.object(sys, "argv", ["server", "--model", "stub"]), \
            patch.object(q, "preflight", side_effect=Configured):
        if not value:
            del os.environ["QZ_MAX_OUTPUT"]
        try:
            q.main()
        except Configured:
            return
    raise AssertionError("server did not reach preflight")


def budget(chat, **fields):
    h = q.Handler.__new__(q.Handler)
    h.eng = SimpleNamespace(max_ctx=1048576)
    h._stream = lambda rid, created, chat, prompt, max_new, *args: max_new
    return h._answer(dict(stream=True, **fields), chat, [42] * 100, None, [], False, None, [])


for chat in (True, False):
    configure("")
    assert budget(chat) == 1048476
    assert budget(chat, max_tokens=None, max_completion_tokens=None) == 1048476
    configure("8192")
    assert budget(chat) == 8192
    assert budget(chat, max_completion_tokens=None, max_tokens=65536) == 65536
    assert budget(chat, max_completion_tokens=12, max_tokens=64) == 12
    assert budget(chat, max_tokens=2000000) == 1048476
    configure("2000000")
    assert budget(chat) == 1048476
print("PASS chat and completion output defaults, client overrides and context bounds")
