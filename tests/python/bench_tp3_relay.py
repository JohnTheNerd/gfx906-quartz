"""Compare TP3 reductions on identical uncached prompts, with a fresh model per mode."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]


def run(args, mode):
    # Set the mode before loading HIP. The baseline must never enable P2P.
    enabled = "1" if mode == "tuned" else "0"
    os.environ.update(QZ_TP="3", QZ_LINK="host", QZ_SCHED_BATCH="1", QZ_NC_NATIVE_TURNS="1",
                      QZ_NC_CACHE_MIB="0", QZ_NC_TRANSFER_BITS="32", QZ_NC_RELAY="host" if args.decode else mode,
                      QZ_NC_FAST_DECODE="1", QZ_NC_HOST_SUM="1", QZ_NC_SAMPLING="1",
                      QZ_NC_DECODE_MOE=enabled, QZ_NC_BATCH_SAMPLE=enabled)
    os.environ.pop("QZ_NC_MTP", None)
    sys.path.insert(0, str(ROOT / "quartz/server"))
    import quartz_server as q

    engine = q.Engine(str(args.lib), args.model, args.ctx)
    if args.vision:
        engine.attach_vision(args.vision)
    if not engine.info.dspine or engine.session_stats() is None:
        raise RuntimeError("Expected TP3 native MTP and the session scheduler")

    def tokenize(text):
        return engine.tokenize_chat(engine.render([{"role": "user", "content": text}],
                                                  kwargs={"reasoning_effort": "low"}))

    def shipments(seed):
        rng = random.Random(seed)
        rows = [f"Entry {i} lists a shipment of {rng.randrange(20, 200)} crates of fruit."
                for i in range(420)]
        rows[20] = "The local identifier for the harbor is VIOLET."
        rows[-60] = "The local identifier for the airport is LEMON."
        rows.append("What are the local identifiers for the harbor and the airport, respectively? "
                    "Return only the two words in order.")
        return tokenize("\n".join(rows))

    outputs = {}

    def measure(key, prompt, count, sampling=None):
        text, ids, st, _ = engine.generate(prompt, count, lambda _: True, want_ids=True,
                                            ignore_eos=key != "retrieve", special=True, sampling=sampling)
        if st.n_cached or (key != "retrieve" and len(ids) != count):
            raise RuntimeError(f"{key}: cached prefix or short generation")
        if key == "retrieve":
            answer = text.split("</s>")[0].split("[/THINK]")[-1].upper()
            if not 0 <= answer.find("VIOLET") < answer.find("LEMON"):
                raise RuntimeError("Retrieval failed")
        outputs[key] = ids
        rate = 1000 * len(prompt) / st.prefill_ms
        decode = 1000 * (len(ids) - 1) / st.decode_ms if st.decode_ms else 0
        print(f"{mode:6} {key:10} input={len(prompt)} generated={len(ids)} "
              f"prefill={rate:.1f} decode={decode:.1f} cycles={st.decode_cycles}", flush=True)
        time.sleep(args.pause)
        return rate, st.decode_ms

    prompts = [
        "Write a detailed story about a lighthouse and a lost ship. Include lots of dialogue.",
        "Write a Python function to parse CSV records and include five unit tests.",
        "List the first 80 elements of the periodic table with atomic numbers and symbols.",
    ]
    if args.decode:
        measure("warm", tokenize("What is 4 times 3? Explain with examples."), 36)
        for kind in ("greedy", "sample"):
            ms = 0
            for i, text in enumerate(prompts):
                spec = None
                if kind == "sample":
                    spec = q.QzSampling()
                    spec.temp, spec.top_k, spec.top_p, spec.min_p = 0.7, 20, 0.95, 0
                    spec.seed, spec.n_order = 16+i, 4
                    for j, op in enumerate((2, 3, 4, 7)):
                        spec.order[j] = op
                ms += measure(f"{kind}{i}", tokenize(text), 160, spec)[1]
            print(f"{mode} {kind} aggregate decode={159000*len(prompts)/ms:.2f} tokens/s", flush=True)
        if all(outputs[f"sample{i}"] == outputs[f"greedy{i}"] for i in range(len(prompts))):
            raise RuntimeError("Seeded sampling unexpectedly matched greedy on all prompts")
        return outputs

    measure("warm", shipments(6)[:513], 24)
    measure("retrieve", shipments(8), 100)
    prefill, decode_ms = [], 0
    for i, text in enumerate(prompts):
        prefill.append(measure(f"prefill{i}", shipments(90 + i)[:4866], 1)[0])
        decode_ms += measure(f"generate{i}", tokenize(text), 160)[1]
    print(f"{mode} median prefill={statistics.median(prefill):.1f} "
          f"aggregate decode={1000 * 159 * len(prompts) / decode_ms:.1f} tokens/s", flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--lib", type=Path, default=ROOT / "build/tp3/libquartz.so")
    parser.add_argument("--vision")
    parser.add_argument("--ctx", type=int, default=1048576)
    parser.add_argument("--pause", type=float, default=2, help="Seconds between requests")
    parser.add_argument("--hybrid", action="store_true", help="Also test verified peer ranks 0 and 1")
    parser.add_argument("--decode", action="store_true", help="Compare greedy and sampled TP3 decode with the host relay")
    parser.add_argument("--host-chunk", type=int, choices=range(512, 2561, 512),
                        help="Override QZ_NC_PREFILL for the host relay only (requires overlap for 2560)")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.decode and (args.hybrid or args.host_chunk):
        parser.error("--decode requires a fixed relay and chunk size")
    if args.worker:
        mode, path = args.worker
        Path(path).write_text(json.dumps(run(args, mode)))
        return

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ids.json"
        reference = None
        modes = ["0", "host", "hybrid"] if args.hybrid else ["0", "host"]
        for mode in (["original", "tuned"] if args.decode else modes):
            for usage in Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used"):
                if int(usage.read_text()) > 2**30:
                    raise SystemExit("GPUs appear busy")
            cmd = [sys.executable, __file__, *sys.argv[1:], "--worker", mode, str(path)]
            env = os.environ.copy()
            if mode == "host" and args.host_chunk:
                env["QZ_NC_PREFILL"] = str(args.host_chunk)
            proc = subprocess.run(cmd, env=env, stderr=subprocess.PIPE, text=True)
            sys.stderr.write(proc.stderr)
            proc.check_returncode()
            relay = "host" if args.decode else mode
            if relay != "0" and f"TP3 FP32 relay={relay}" not in proc.stderr:
                raise SystemExit(f"Requested {mode} relay was not active")
            if mode == "host" and args.host_chunk and f"TP3 chunk={args.host_chunk} " not in proc.stderr:
                raise SystemExit("Requested host chunk size was not active")
            results = json.loads(path.read_text())
            if reference is None:
                reference = results
            for key, ids in reference.items():
                if results.get(key) != ids:
                    raise SystemExit(f"{mode} {key} token mismatch")
            time.sleep(3)
    print("All generated IDs matched the baseline.")


if __name__ == "__main__":
    main()
