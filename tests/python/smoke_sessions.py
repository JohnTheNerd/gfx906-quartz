"""Exercise TP3 page counters without GPUs, requests or an HTTP listener."""
import ctypes
import json
from types import SimpleNamespace
from unittest.mock import patch

from smoke_auth import DEFAULT_SERVER, load_server

q = load_server(DEFAULT_SERVER)


def stats(_ctx, ptr):
    out = ctypes.cast(ptr, ctypes.POINTER(q.QzSessionStats)).contents
    out.max_streams = 5
    out.page_tokens = 512
    out.active_pages = 1470
    out.shared_pages = 1
    out.host_budget_bytes = 4 << 30
    out.peak_batch = 5
    out.batch_rounds = 24
    out.batch_tokens = 107
    return 0


engine = SimpleNamespace(arch="nemochonk", max_ctx=1048576, ctx=None,
                         L=SimpleNamespace(qz_session_stats_get=stats),
                         sched_stats=lambda: (1, 5), kv_stats=lambda: (752640, 1048576))
engine.session_stats = lambda: q.Engine.session_stats(engine)
with patch.object(q.Handler, "eng", engine, create=True), \
        patch.object(q.Handler, "args", SimpleNamespace(lib="stub"), create=True), \
        patch.object(q.Handler, "model_id", "stub", create=True):
    response = json.loads(json.dumps(q.stats_json()))
    data = response["ctx"]["sessions"]
    assert data["active_pages"] * data["page_tokens"] == response["ctx"]["kv_resident"]
    assert data["host_budget_bytes"] == 4294967296
    assert response["queued"] == 1 and response["live"]["running"] == 5
    assert data["peak_batch"] == 5 and data["batch_rounds"] == 24
    assert all(isinstance(value, int) for value in data.values())
    engine.L = SimpleNamespace()
    assert "sessions" not in q.stats_json()["ctx"]
print("PASS TP3 session stats and old-library fallback")
