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
and uniqueness of the selected positions. The 800k case times an isolated layer,
not a full 800k-token request.
