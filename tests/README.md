# Server gates

These gates need **no model, no GPU and no build**: they drive
`quartz/server/quartz_server.py` with a stub engine, a fake sysfs and a fake
`/proc`, so the server's HTTP surface — who gets in, what a path may reach — is
checked on any machine. The greedy A/B in [`../docs/testing.md`](../docs/testing.md)
cannot see any of it, because that comparison needs a model and two cards.

    python3 tests/python/smoke_logging.py   # private request logging and stats-only traces, including errors and SSE
    python3 tests/python/smoke_output.py    # optional output defaults, client limits and context bounds
    python3 tests/python/smoke_sessions.py  # TP3 session counters and older libraries without counters
    python3 tests/python/smoke_auth.py      # the access key: 401 without, 200 with, /health open, the key out of the log
    python3 tests/python/smoke_anthropic.py # Messages, SSE, tools, token counting and simulated Brave search
    python3 tests/python/smoke_static.py    # GET / and /static/: type by extension, no-store, and the traversal rule
    python3 tests/python/smoke_basic.py     # HTTP Basic, so a browser can load the UI it is served

Each gate takes the server file as its first argument and defaults to
`quartz/server/quartz_server.py` in this repository. Exit 0 = every case passed;
exit 1 = at least one failed, with the case named. Requirements: python3 with
nothing beyond the standard library.

    python3 tests/python/smoke_stats.py     # GET /stats: the card and host readers, on a fake sysfs and a fake /proc

    python3 tests/python/smoke_cpu.py       # the cpu block: a delta over two /proc/stat reads

    node    tests/node/sse_node_test.mjs      # the page's stream parser, on byte streams cut at hostile boundaries
    node    tests/node/monitor_node_test.mjs  # the monitor's shaping functions, on recorded and synthetic answers

Node 18+ is the only extra requirement. `tests/recorded/` carries real answers —
`/stats` from a 2× MI50 gfx906 box and two recorded SSE streams — so the readers
and parsers are judged on bytes a real engine produced and not only on shapes we
invented. The recordings carry no credential; the gates assert that.

## NemoChonk TP3 on gfx906

[Chat quality checks](../docs/nemochonk-quality.md) replay the same OpenAI chat
with individual optimizations enabled, including an optional preceding tool turn.
For the CPU checks, run `python3 tests/python/smoke_nemochonk_quality.py`
and build [the host sampler test](nemochonk_sampling.cpp) with HIP.

[The session tests](../docs/nemochonk-sessions.md#offline-verification) exercise
five-way decode, prefix sharing, cancellation, page eviction, capacity and replay.

[The offline fidelity audit](../docs/nemochonk-fidelity.md) compares routing,
expert activations and attention cache precision with one model load on three
free GPUs. It reports aggregate scores and timings only.

The commands in [nemochonk_tp3.cpp](nemochonk_tp3.cpp) check shard coverage, both
host reduction paths, dense and sparse attention, and recurrent snapshots for each
possible accepted prefix of a two- to four-row verification batch. No weights are needed.
Set `QZ_TEST_REPEATS=20` on the test binary for a longer transfer stress test.

To investigate unexpected numerical differences, run the independent
[FP16 round-trip check](tp3_fp16_roundtrip.cpp) on idle GPUs. It reports PCI
bus IDs because HIP and management tools may number the cards differently.
The second run shifts source and destination offsets and compares FP16
conversion, a host copy, and 32-bit and 64-bit GPU copies. It prints
allocation-relative offsets and returns 1 on data differences. A single
clean run cannot rule out intermittent errors.

```bash
hipcc -O2 --offload-arch=gfx906 tests/tp3_fp16_roundtrip.cpp -o build/test-fp16
build/test-fp16
build/test-fp16 --shift
```

With the local TP3 server idle on port 8090, run
`python3 tests/python/bench_nemochonk_tp3.py` to time four synthetic requests.
Set `QZ_TEST_URL` if the server uses a different address. This changes the prefix cache.
Compare rows with zero cached tokens across fresh launches of the NemoChonk preset with
`QZ_NC_MTP=0` and with its default settings. For the original single-token path, also set
`QZ_NC_FAST_DECODE=0`.

### Pixtral on TP3

- `python3 tests/python/smoke_projector.py` tests automatic projector selection without GPUs.
- [pixtral_tp3.cpp](pixtral_tp3.cpp) includes commands to test a real projector independently of the language model. It checks finite outputs, the full 1540-pixel size, row separators and repeatability.
- `python3 tests/python/smoke_pixtral.py` checks single and multiple images against the idle local MTP server on port 8090 (or `QZ_TEST_URL`). It submits synthetic PNGs, changes the prefix cache and prints only counts and elapsed times.

### Performance profiling

See [the TP3 profile](../docs/nemochonk-profile.md) for the standalone model trace,
ROCm CSV summarizer, launch delay experiment and isolated FP16 verification benchmark.

### TP3 packed projections

[tp3_packed.cpp](tp3_packed.cpp) compares the production kernels against the original
FP16 projection on randomized data. The build command is at the top of the file.
Run `build/test-packed 32` with three idle GPUs. It uses about 97 MiB on each card
in turn and checks exact float outputs across row counts, widths, scales and the
four grouped projections.

[check_nemochonk_packed.py](python/check_nemochonk_packed.py) needs the TP3 library,
Jinja2 and exclusive use of the cards. It loads the model once, compares greedy
token sequences with packing off and on, and times the variants with adaptive MTP.
Run with the HTTP server stopped.

```bash
make -s -j1 tp3
python3 tests/python/check_nemochonk_packed.py ~/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```

[bench_tp3_index.cpp](bench_tp3_index.cpp) times the three GPU steps in the sparse
indexer with synthetic keys, using one idle GPU and no model. It checks bounds
and uniqueness of the selected positions. Timings cover a single layer.

### TP3 mixed KV and sparse decode

Run the following checks with the server stopped and all three cards free.
The index benchmark checks the 24-bit cutoff and ordered ties against a CPU
reference, validates paged Q8 scores, and compares both selectors through
1,048,576 keys. Multirow Q8 scores are a kernel test only. Production TP3
uses Q8 scoring solely for the one-row draft.

```bash
hipcc -O2 -std=c++17 --offload-arch=gfx906 -fno-strict-aliasing -Iquartz \
    -Ithird_party -DQZ_NC=3 tests/bench_tp3_index.cpp -lrocblas -o build/test-index
for gpu in 0 1 2; do HIP_VISIBLE_DEVICES=$gpu build/test-index || break; done

make -s -j1 tp3
model="$HOME/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
vision="$HOME/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
QZ_NC_FP16_KV=8192 .venv/bin/python tests/python/check_tp3_index.py "$model" --vision "$vision"
QZ_NC_FP16_KV=524288 QZ_NC_SAMPLING=1 .venv/bin/python tests/python/check_tp3_index.py "$model" --vision "$vision" --prefill
QZ_NC_PREFILL=2048 QZ_NC_OVERLAP=1 QZ_NC_FP16_KV=524288 QZ_NC_SAMPLING=1 \
    .venv/bin/python tests/python/check_tp3_index.py "$model" --vision "$vision" --transfer-sweep
```

The retrieval test places two identifiers on opposite sides of the 8,192-row
boundary. It compares greedy generation with MTP off, adaptive MTP and all
three fixed draft depths, using the same prompt checkpoint for each replay.
It checks token IDs through the first stop token. The timing run continues
to 128 tokens and reports the first zero-based mismatch even after the stop.
The separate `--prefill` run warms up with 512 tokens, then measures three
uncached synthetic prompts each at 1,847 and 4,866 tokens.
The transfer sweep rotates FP32, FP16 and Q8 transfers in one process
and reports medians for both lengths. Every timed prompt must have zero
cached tokens.
For the [session checks](../docs/nemochonk-sessions.md#offline-verification),
use `QZ_NC_FP16_KV=8192` at 16K capacity to exercise spills across both
tiers, and `QZ_NC_FP16_KV=524288` at 1M capacity to check the production fit.

### TP3 relay comparison

Use three idle physical GPUs and stop any other model server first.
The commands below compare two host paths and need no P2P. For a topology
like the [published run](../docs/nemochonk-profile.md#tp3-fp32-relay-on-a-split-pcie-topology),
put the GPU with a separate upstream link last. Run from the repository
root in Bash with the preset's Python environment available.
After checking direct reads and writes both ways on logical ranks 0
and 1, you can add `hybrid` to the loop and `--hybrid` to the Python
command. Keep `QZ_LINK=host` even for the hybrid run.
The following build includes both gfx906 SRAM ECC variants. Replace both
paths below, or omit `--vision "$vision"` for a text-only benchmark.

```bash
model=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
vision=/path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
arch='--offload-arch=gfx906:sramecc- --offload-arch=gfx906:sramecc+'
(
set -e
make -j3 tp3 ARCH="$arch"
hipcc -O2 -std=c++17 $arch -fno-strict-aliasing -DQZ_NC=3 -Iquartz \
    -Ithird_party tests/nemochonk_tp3.cpp -lrocblas -o build/test_tp3
for mode in 0 host; do
    QZ_TP=3 QZ_LINK=host QZ_NC_RELAY=$mode QZ_TEST_REPEATS=2 \
        timeout 120 build/test_tp3
done
QZ_NC_FP16_KV=524288 QZ_NC_PREFILL=2048 QZ_NC_OVERLAP=1 QZ_LOAD_THREADS=4 \
    .venv/bin/python tests/python/bench_tp3_relay.py "$model" --vision "$vision"
)
```

The test checks partial stripes, repeated reductions, exact FP32 addition
order, and both transfer and compute streams. The benchmark loads the
model afresh per mode, disables prompt checkpoints, verifies retrieval
and compares every generated ID, including forced tokens after EOS. It
reports median prefill over three 4,866-token inputs and aggregate decode
over three 160-token generations. The first token counts toward prefill.
Add `--host-chunk 2560` to compare the host relay at 2,560 tokens with
the 2,048-token baseline. Changing chunk boundaries can change model
outputs. The benchmark reports any token mismatch.

For decode only, add `--decode` to the Python command above. Both runs use
the host relay. The second enables `QZ_NC_DECODE_MOE` and `QZ_NC_BATCH_SAMPLE`.
Each run compares three 160-token greedy generations with three seeded
generations on the same prompts (temperature 0.7, top-k 20, top-p 0.95).
The test checks generated IDs between builds for each prompt and sampling
mode separately. The two sampling modes should produce different results.

To compare every valid target logit with and without the host relay,
use three idle GPUs, the mixed-ECC `arch` variable and TP3 build above.
Run from the repository root so the audit can tokenize local prose and
source code. The test loads the model once, resets state between runs,
and checks FP32 bit patterns and finiteness at 70 rows per input. It
includes a single decode step and four verification rows per input.
Append `--decode` to the executable invocation to hold the host relay fixed
and compare the original and optimized MoE kernels. This variant also checks
two- and three-row verification, for a total of 75 rows per input.

```bash
hipcc -O2 -std=c++17 $arch -fno-strict-aliasing -DQZ_NC=3 -Iquartz -Ithird_party \
    -c tests/tp3_relay_logits.cpp -o build/relay-logits.o
hipcc $arch build/relay-logits.o build/tp3/obj/quartz/{loader,tokapi,core/link}.o \
    build/tp3/obj/third_party/llama-unicode/*.o -lrocblas -o build/relay-logits
QZ_TP=3 QZ_LINK=host QZ_NC_RELAY=host QZ_NC_PREFILL=2048 QZ_NC_OVERLAP=1 \
    QZ_NC_FP16_KV=524288 QZ_NC_TRANSFER_BITS=32 QZ_LOAD_THREADS=4 \
    build/relay-logits "$model"
```
