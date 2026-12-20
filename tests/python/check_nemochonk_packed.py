"""Offline TP3 parity and speed check. Needs exclusive access to the three GPUs."""
import argparse
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "quartz/server"))
import quartz_server as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    os.environ.update(QZ_TP="3", QZ_LINK="host", QZ_LOAD_THREADS="4",
                      QZ_NC_FAST_DECODE="1", QZ_NC_HOST_SUM="1")
    os.environ.pop("QZ_NC_MTP", None)
    engine = q.Engine(str(ROOT / "build/tp3/libquartz.so"), args.model, 1048576)
    assert engine.info.dspine
    totals = {mode: [0, 0.] for mode in ("old", "packed", "group")}
    errors = []

    def run(label, prompt, length, depth, order=("old", "group"), timed=False):
        reference = None
        if depth is None:
            os.environ.pop("QZ_NC_MTP", None)
        else:
            os.environ["QZ_NC_MTP"] = str(depth)
        for mode in order:
            os.environ["QZ_NC_PACKED"] = str(int(mode != "old"))
            os.environ["QZ_NC_PACKED_GDP"] = str(int(mode == "group"))
            _, ids, st, _ = engine.generate(prompt, length, lambda _: True, want_ids=True, ignore_eos=True)
            assert len(ids) == length
            if reference is None:
                reference = ids
            same = ids == reference
            if not same:
                errors.append((label, mode, next(i for i, pair in enumerate(zip(ids, reference)) if pair[0] != pair[1])))
            if timed:
                totals[mode][0] += length - 1
                totals[mode][1] += st.decode_ms
            print(f"{label:12} {mode:7} n={len(prompt):5} cached={st.n_cached:5} "
                  f"prefill={st.prefill_ms:.2f}ms decode={st.decode_ms:.2f}ms "
                  f"tps={(length-1)*1000/st.decode_ms:.1f} rounds={st.decode_cycles} "
                  f"same={same}", flush=True)

    texts = [
        "Write a story about a lighthouse and a lost ship. Include lots of dialogue.",
        "Write a Python implementation of a binary search tree with insert, delete and traversal methods.",
        "Explain why the sky looks blue, in a way that makes sense to a six year old.",
        "List the numbers from one to two hundred, one per line.",
    ]
    prompts = [engine.tokenize_chat(engine.render([{"role": "user", "content": t}],
                                                 kwargs={"reasoning_effort": "high"})) for t in texts]
    run("warmup", prompts[0], 16, 1)
    for i, p in enumerate(prompts):
        order = ("old", "packed", "group") if i % 2 == 0 else ("group", "packed", "old")
        run(f"auto-{i}", p, 192, None, order, timed=True)
    for depth in range(4):
        run(f"fixed-{depth}", prompts[1], 96, depth)
    rng = random.Random(3217)
    for n in (1, 2, 3, 4, 16, 513, 1026, 1539, 2044, 2048, 2052, 8193):
        run(f"edge-{n}", [rng.randrange(512, 64000) for _ in range(n)], 24, 3)
    # Reuse the snapshot at 16k for both decodes. The suffix changes only
    # between benchmarks, keeping the prefix load out of the decode comparison.
    base = [rng.randrange(512, 64000) for _ in range(16384)]
    run("prime", base, 2, None, ("group",))
    run("long", base + prompts[2], 128, None)
    for mode, (n, ms) in totals.items():
        print(f"adaptive {mode}: {n} timed tokens, {ms:.1f} ms, {1000*n/ms:.2f} tok/s")
    if errors:
        raise SystemExit(f"Different token IDs at (case, mode, position) {errors}")
    print("PASS exact greedy output parity")


if __name__ == "__main__":
    main()
