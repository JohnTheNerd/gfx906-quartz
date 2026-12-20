"""Replay a text-only OpenAI chat through TP3. Requires exclusive use of three GPUs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "quartz/server"))


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def repeated_tail(ids):
    """Detect a periodic suffix of at least 32 tokens and four copies."""
    for period in range(1, min(256, len(ids) // 4) + 1):
        n = period
        while n < len(ids) and ids[-n-1] == ids[period-n-1]:
            n += 1
        if n >= max(32, 4 * period):
            return f"{n} tokens (period {period})"
    return "-"


def replay(q, engine, request, limit, seed=None):
    h = q.Handler.__new__(q.Handler)
    h.eng, h.headers, h.connection = engine, {}, None
    h.args = SimpleNamespace(reasoning_effort=None, temp=1.0, top_k=20, top_p=.95, min_p=0)
    response = {}

    def capture(status, body, extra=()):
        if status != 200:
            raise RuntimeError(f"chat failed (HTTP {status})")
        response.update(body)

    h._json = capture
    req = dict(request, stream=False, return_tokens=True,
               ignore_eos=False, max_completion_tokens=limit)
    if seed is None:
        req["temperature"] = 0
    else:
        req["seed"] = seed
        if h._sampling(req)[0] is None:
            raise ValueError("seeded replay needs a valid non-greedy sampler")
    h._complete(req, chat=True)
    msg = response["choices"][0]["message"]
    return (response["tokens"], response["choices"][0]["finish_reason"],
            response["usage"]["prompt_tokens"], response["timings"],
            len(msg.get("content") or ""), len(msg.get("reasoning_content") or ""),
            len(msg.get("tool_calls") or []))


def run_group(group, args):
    # Engine construction latches paging, fast kernels, checkpoint budget and
    # MTP weight loading. Packed verification is read per request.
    for key in list(os.environ):
        if key.startswith("QZ_NC_"):
            del os.environ[key]
    cache = group in ("checkpoints", "cache")
    os.environ.update(QZ_TP="3", QZ_LINK="host", QZ_LOAD_THREADS="4", QZ_TRACE="",
                      QZ_NC_SAMPLING=str(int(args.seed is not None)),
                      QZ_SCHED_BATCH=str(int(group != "solo")), QZ_NC_BATCH="1",
                      QZ_NC_ROUTER_F32="1", QZ_NC_CACHE_MIB="4096" if cache else "0",
                      QZ_PROMPT_REUSE=str(int(group == "cache")),
                      QZ_NC_FAST_DECODE=str(int(group not in ("solo", "paged"))))
    if group in ("solo", "paged", "fast"):
        os.environ.update(QZ_NC_MTP="0", QZ_NC_PACKED="0")
    import quartz_server as q
    eng = q.Engine(str(args.lib), args.model, args.ctx)
    if eng.arch != "nemochonk" or (eng.session_stats() is None) != (group == "solo"):
        raise RuntimeError("unexpected architecture or scheduler")
    if (group == "mtp" or cache) and not eng.info.dspine:
        raise RuntimeError("MTP unavailable")
    results = {}

    def run(label):
        result = replay(q, eng, args.request, args.tokens, args.seed)
        if not cache and result[3]["cache_n"]:
            raise RuntimeError(f"unexpected cache hit in {label}")
        results[label] = result

    if group == "mtp":
        os.environ["QZ_NC_PACKED"] = "0"
        run("mtp")
        os.environ["QZ_NC_PACKED"] = "1"
        run("packed")
    elif cache:
        if args.prime:
            replay(q, eng, args.prime, args.tokens, args.seed)
        if group == "checkpoints":
            run("checkpoints")
        else:
            run("primed" if args.prime else "cold")
            run("repeat")
    else:
        run(group)
        if group == "solo" and args.native_turns:
            os.environ["QZ_NC_NATIVE_TURNS"] = "1"
            run("native-turns")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("request", type=Path, help="OpenAI chat completion request JSON")
    ap.add_argument("--prime", type=Path, help="previous chat request for the cache test")
    ap.add_argument("--lib", type=Path, default=ROOT / "build/tp3/libquartz.so")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, help="test target sampling with a fixed seed instead of greedy")
    ap.add_argument("--ctx", type=int, default=1048576)
    ap.add_argument("--native-turns", action="store_true", help="also test unmodified Nano history")
    args = ap.parse_args()
    if not 0 < args.tokens < args.ctx:
        ap.error("choose a positive token budget smaller than the context")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        ap.error("seed must be a uint32")
    args.request = json.loads(args.request.read_text())
    if args.prime:
        args.prime = json.loads(args.prime.read_text())
    for usage in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
        if int(usage.read_text()) > 2**30:
            ap.error(f"GPUs appear busy ({usage}), use an idle machine")
    previous = baseline = None
    groups = ["solo", "paged", "fast", "mtp"]
    if args.prime:
        groups.append("checkpoints")
    for group in groups + ["cache"]:
        # Exiting each worker releases the whole ROCm context before the next load.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = pool.submit(run_group, group, args).result()
        for label, (ids, finish, prompt, timing, answer, reasoning, calls) in results.items():
            if baseline is None:
                baseline = previous = ids
            print(f"{label:13} prompt={prompt} cached={timing['cache_n']} output={len(ids)} "
                  f"finish={finish} tokens/cycle={timing['tokens_per_cycle']} "
                  f"answer_chars={answer} reasoning_chars={reasoning} calls={calls} "
                  f"first_diff_solo={first_difference(baseline, ids)} "
                  f"first_diff_previous={first_difference(previous, ids)} "
                  f"repeated_tail={repeated_tail(ids)}", flush=True)
            if label != "native-turns":
                previous = ids


if __name__ == "__main__":
    main()
