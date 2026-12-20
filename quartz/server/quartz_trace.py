#!/usr/bin/env python3
"""Read QZ_TRACE records. `quartz_trace.py [dir]` lists the requests, * marking the
flagged ones. `quartz_trace.py <file.json>` shows one request."""
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def one(path):
    t = json.load(open(path))
    print("%s  %s  prompt %d (%d cached)  gen %d / max %d  finish %s  engine stop %s" % (
        t["time"], t["rid"], t["n_prompt"], t.get("n_cached", 0), t["n_gen"], t["max_new"], t["finish"], t["engine_stop"]))
    print("flags:", "; ".join(t["flags"]) or "none")
    if t.get("timings"):
        timing = t["timings"]
        print("prefill %.1f ms, %.1f t/s | decode %.1f ms, %.1f t/s | %d tool calls" % (
            timing["prompt_ms"], timing["prompt_per_second"], timing["predicted_ms"],
            timing["predicted_per_second"], t.get("n_tool_calls", 0)))


def listing(d):
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            t = json.load(open(p))
        except ValueError:
            continue
        print("%s %s  prompt %6d  gen %5d  %-10s %s" % (
            "*" if t["flags"] else " ", os.path.basename(p), t["n_prompt"], t["n_gen"], t["finish"],
            "; ".join(t["flags"])))


a = sys.argv[1:]
if a and a[0].endswith(".json"):
    one(a[0])
else:
    # default: logs/trace itself when it holds traces, else its newest subdirectory
    base = os.path.join(REPO, "logs/trace")
    subs = [p for p in glob.glob(os.path.join(base, "*")) if os.path.isdir(p)]
    d = a[0] if a else base if glob.glob(os.path.join(base, "*.json")) else max(subs, default=None, key=os.path.getmtime)
    if not d:
        sys.exit("no trace dir")
    print(d)
    listing(d)
