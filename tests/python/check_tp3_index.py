"""Offline TP3 retrieval, exact replay and timing with one model load. Needs three idle GPUs."""
import argparse
import os
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "quartz/server"))
import quartz_server as q


def check_prefill(engine, sweep):
    """Use the short and long prompt lengths reported in upstream PR 48."""
    rng = random.Random(533)

    def run(n, bits):
        os.environ["QZ_NC_TRANSFER_BITS"] = str(bits)
        data = "\n".join(f"Shipment {rng.randrange(1, 90000)} from depot {i} contains "
                         f"{rng.randrange(1, 500)} units." for i in range(480))
        chat = [{"role": "user", "content": data}]
        prompt = engine.tokenize_chat(engine.render(chat, kwargs={"reasoning_effort": "low"}))[:n]
        _, ids, st, _ = engine.generate(prompt, 1, lambda _: True, want_ids=True, ignore_eos=True)
        assert len(prompt) == n and len(ids) == 1 and st.n_cached == 0
        print(f"prompt={n} bits={bits} cached={st.n_cached} cycles={st.prefill_cycles} prefill_ms={st.prefill_ms:.2f} "
              f"tps={n*1000/st.prefill_ms:.2f} ttft_ms={st.ttft_ms:.2f}", flush=True)
        return n*1000/st.prefill_ms

    default = int(os.getenv("QZ_NC_TRANSFER_BITS", "32"))
    run(512, default)
    orders = ((32, 16, 8), (8, 32, 16), (16, 8, 32)) if sweep else [(default,)] * 3
    rates = {}
    for order in orders:
        for bits in order:
            for n in (1847, 4866):
                rates.setdefault((bits, n), []).append(run(n, bits))
    for (bits, n), values in rates.items():
        print(f"median bits={bits} prompt={n} tps={statistics.median(values):.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--lib", type=Path, default=ROOT / "build/tp3/libquartz.so")
    parser.add_argument("--vision")
    parser.add_argument("--ctx", type=int, default=1048576)
    parser.add_argument("--prefill", action="store_true", help="Only time uncached short prompts")
    parser.add_argument("--transfer-sweep", action="store_true", help="Time 32, 16 and 8-bit prefill transfers")
    args = parser.parse_args()
    for usage in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
        if int(usage.read_text()) > 2**30:
            parser.error("GPUs appear busy")
    os.environ.update(QZ_TP="3", QZ_LINK="host", QZ_LOAD_THREADS="4", QZ_SCHED_BATCH="1",
                      QZ_NC_NATIVE_TURNS="1", QZ_NC_CACHE_MIB="4096")
    os.environ.pop("QZ_NC_MTP", None)
    engine = q.Engine(str(args.lib), args.model, args.ctx)
    if args.vision:
        engine.attach_vision(args.vision)
    assert engine.info.dspine and engine.session_stats() is not None
    if args.prefill or args.transfer_sweep:
        return check_prefill(engine, args.transfer_sweep)
    rng = random.Random(5082)
    records = [f"Entry {i} lists a shipment of {rng.randrange(20, 200)} crates of fruit."
               for i in range(1400)]
    records[80] = "The local identifier for the harbor is VIOLET."
    records[1040] = "The local identifier for the airport is LEMON."
    records.append("What are the local identifiers for the harbor and the airport, respectively? "
                   "Return only the two words in order.")
    chat = [{"role": "user", "content": "\n".join(records)}]
    prompt = engine.tokenize_chat(engine.render(chat, kwargs={"reasoning_effort": "low"}))
    assert 16384 < len(prompt) < args.ctx - 128
    print(f"prompt={len(prompt)}", flush=True)
    reference = None
    passed = True
    for depth in ("0", "auto", "1", "2", "3", "auto"):
        if depth == "auto":
            os.environ.pop("QZ_NC_MTP", None)
        else:
            os.environ["QZ_NC_MTP"] = depth
        text, ids, stats, _ = engine.generate(prompt, 128, lambda _: True, want_ids=True, ignore_eos=True, special=True)
        assert len(ids) == 128
        # Keep a fixed timing window, but compare the answer through the stop
        # token. Report the first mismatch even in forced post-stop output.
        end = next((i + 1 for i, t in enumerate(ids) if t in engine.eog), len(ids))
        if reference is None:
            reference = ids
            reference_end = end
        else:
            assert stats.n_cached == len(prompt)
        first_diff = next((i for i, (a, b) in enumerate(zip(ids, reference)) if a != b), None)
        same = ids[:end] == reference[:reference_end]
        answer = text.split("</s>")[0].split("[/THINK]")[-1].upper()
        retrieved = 0 <= answer.find("VIOLET") < answer.find("LEMON")
        print(f"depth={depth} cached={stats.n_cached} prefill_ms={stats.prefill_ms:.1f} "
              f"decode_tps={127000/stats.decode_ms:.2f} cycles={stats.decode_cycles} "
              f"end={end} first_diff={first_diff} same_to_end={same} retrieved={retrieved}", flush=True)
        passed &= same and retrieved
    assert passed


if __name__ == "__main__":
    main()
