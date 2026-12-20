# HANDOFF: nemochonk TP3 (run Mistral 5 Nano 95B-A7B on all 3 cards)

**Date:** 2026-12-19 · **Branch:** `nemochonk` (checked out, PR code in the tree) · **Status:** research done, nothing builds yet on this box

## Mission

Get the nemochonk model from the PR running on **this** machine's 3× gfx906 cards, and leave a `run.sh` in the repo root that starts the server on **host `0.0.0.0`, port `5001`** (the original user request). The PR (`pr/nemochonk-tp4`) was validated on 4 cards; `QZ_NC` is a compile-time card count that only allows **2 or 4** — **implementing TP=3 is the assigned task**.

TP2 alone is probably not enough (a ~95B model's weights don't fit comfortably in 2×32 GB — see Memory), which is why TP3 exists.

## Source of the PR code (already in the tree)

- Upstream PR: https://github.com/DByte308/gfx906-quartz/tree/pr/nemochonk-tp4 (HEAD `8fa8013`)
- Fetched and checked out here as branch `nemochonk`. `main` is the repo's base (remote `origin` = iacopPBK fork).
- 10 commits, ~13k added lines: `quartz/arch/nemochonk/*` (engine, kernels, MTP, decode graph, hyper-params), `quartz/vision/pixtral.{h,cpp}`, server/dialect/tokapi/loader plumbing, one Makefile line.

## Verified environment facts (measured on this box, 2026-12-19)

| Fact | Value |
|---|---|
| GPUs | 3× gfx906 (rocm-smi DID `0x66a3`, "Vega 20" in lspci), **32 GB VRAM each**, all idle |
| ROCm | **7.2.4 only** (`/opt/rocm` → 7.2.4, AMD clang 22.0.0git). `/opt/rocm-7.2.1` is a stub (lib dir only, no compiler). `hipcc` at `/usr/bin/hipcc` → 7.2.4 |
| Container | **LXC on a Proxmox host** (kernel `7.0.14-25-pve`). Host kernel params/IOMMU/ACS are not reachable from here |
| Python | 3.12.3 (server needs `jinja2`; check it's installed) |
| **P2P** | **NONE. `hipDeviceCanAccessPeer` is false for all 3 pairs (0-1, 0-2, 1-2).** Probe: `/tmp/p2p_probe/p2p_test.cpp` (rebuild: `hipcc -O2 --offload-arch=gfx906 p2p_test.cpp -o p2p_test && ./p2p_test`) |

**The no-P2P fact is the single most important constraint.** Consequences:

1. TP4-style P2P all-reduce kernels are unusable here.
2. The engine's *generic* all-reduce fallback (used by TP2 today) uses `hipMemcpyPeerAsync` — **it will also fail on this box**. So even stock TP2 nemochonk cannot run here without a host-link all-reduce (see Architecture below).
3. `QZ_LINK=host` support in `core/devices.h`/`core/link.h` is **two cards only** (explicit checks + a `c < 2` loop in `qz_xalloc`). TP3 needs a three-card host link.
4. If P2P could be enabled on the host (IOMMU/ACS, BIOS), a P2P ring for 3 cards would be the faster design — but from inside this LXC container it is not something you can fix; treat host-link as the required path and P2P-ring as optional extra work.

## Blocker A: pre-existing build break (fix first — nothing compiles on this ROCm)

`make` (and `make tp4`) **fail on this box, on `main` too** (verified: identical 20 errors on main's `qwen4_model.cpp`). It is not caused by the PR.

- Failing file: `quartz/kernels/dev.h:57` — the inline asm in `qz_s_store2_glc`:
  `s_store_dword %0, %1, 0x0 glc` with `: : "s"(v0), "s"(p0), ...`
- Error (×20, then -ferror-limit): `error: invalid operand for instruction`, instantiation shows `s_store_dword v4, s[22:23], 0x0 glc` — the 32-bit **data** operand landed in a **VGPR** (`v4`), which the gfx906 assembler rejects at that operand position.
- It is **context-dependent**: the exact same two helpers compile clean in isolation and in the qwen35/inkling2 TUs (those `.o` files built fine — 13 objects succeeded before make aborted in `quartz/arch/qwen4/qwen4_model.cpp`). Only large qwen4 megakernel instantiations of `qz_grid_barrier` (called from `kernels/xchg.h` templates, one instantiation per `T`) trigger it.
- Probes I ran (all in `/tmp/p2p_probe/`):
  - `asm_probe.cpp` — `s_store_dword <s-pair>, <s-reg>` (addr first) → **rejected**: first operand must be a single s-register, i.e. the ISA wants `S_STORE_DWORD SData, SAddr(S-pair), Soff` on gfx906/ROCm 7.2.4.
  - `asm_probe2.cpp` — verbatim `qz_s_store_glc`/`qz_s_store2_glc` replicas in a small kernel → **compiles** (allocator picked SGPRs there).
  - `asm_probe3.cpp` — constant `0u` data operand in isolation → compiles; a `__builtin_amdgcn_readfirstlane()`-wrapped variant compiles. So the constant-literal-VGPR theory is **not** confirmed in isolation; the trigger is something about the big-kernel context (register allocation under `__launch_bounds__`/pressure).
- Fix candidates (not yet verified against the real TU):
  1. Force the data operands into real SGPRs, e.g. wrap with `__builtin_amdgcn_readfirstlane()` before the asm (mirrors what `qz_dev_sptr` already does for the pointers on the same lines).
  2. Check for an LLVM intrinsic that emits `S_STORE_DWORD` from SGPRs directly.
  3. If neither works, dig into the failing instantiation (compile `qwen4_model.cpp` alone with `-ferror-limit=100`; the failing function comes from a `kernels/xchg.h` template inlined into a qwen4 kernel).
  4. Last resort: ask the user for a different ROCm/clang (the repo presumably built under an older one). **Do not silently work around it by deleting the barrier path** — the `#else` branch of `qz_grid_barrier` (atomic+spin) is the fallback and is probably slow; changing it changes performance semantics.
- Repro: `/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx906 -fno-strict-aliasing -fPIC -I quartz -I third_party/llama-unicode -I third_party -c -x hip quartz/arch/qwen4/qwen4_model.cpp -o /tmp/x.o` (takes a few minutes).
- A scratch copy of `main` lives at `/tmp/mainprobe/` if you need to diff against the PR.
- The failed `make` left a partial `build/bin/obj/` (13 valid objects) — keep or `make clean`, your choice.

## Blocker B: the model weights (not on this machine; ask the user)

- The PR documents **no download URL** for the model (no README/docs updates in the PR; I searched all of it).
- The file is a **GGUF** with `general.architecture == "nemochonk"` (that string is what `quartz/capi.cpp` dispatches on), MXFP4 tensors (`GGML_TYPE_MXFP4` was added to `quartz/gguf.h` for it), tokenizer `tokenizer.ggml.pre` = `tekken` (see `quartz/tokapi.cpp`). It is "Mistral 5 Nano 95B-A7B" — 95B total / ~7B active MoE with native MTP (blk.40). The Pixtral mmproj (optional, `--mmproj`) is a separate GGUF.
- Ask the user for the GGUF path once downloaded. Then **first step of the TP3 work itself**: dump the `nemochonk.*` hyperparameters and check TP3 divisibility.

### TP3 divisibility requirements (from `quartz/arch/nemochonk/nc_engine.h:352-364`, the `init()` checks)

All must hold (TP=3):
- `n_head % 3 == 0` (`nemochonk.attention.head_count`)
- `ssm_n_group % 3 == 0` (`nemochonk.ssm.group_count`) — note `ssm_d_inner == 64*ssm_n_group` is also enforced
- `moe_latent % 3 == 0` **and** the existing `% 32 == 0`, `32 ≤ moe_latent ≤ 768` (i.e. effectively a multiple of 96)
- `n_ff[il] % 3 == 0` for every block (`nemochonk.feed_forward_length[]`)
- `n_ff_exp[il] % 96 == 0` for every block (`nemochonk.expert_feed_forward_length[]`)
- Fixed/unsplittable: `n_embd ≤ 3072` and `% 32 == 0`, `head_dim == 256`, `idx_n_head == 4`, `idx_head_dim == 128`, `ssm_d_state == 128`, `ssm_d_conv == 4`, `hyper_connection.count == 3`, `n_expert ≤ 512`, `n_expert_used ≤ 10`
- Vocab is not required to divide: `nvl = ceil(n_vocab/TP)` with per-card `vocab_off`/`valid_vocab` padding (already generic).

If any dimension is not divisible by 3, TP3 is impossible for this model and the answer to the user is TP2-on-2-cards (if it fits) or "needs 4 cards" — report it back instead of hacking replicas.

## The TP3 change map (file → what)

The card count flows from one env var and one macro: server sets `QZ_TP` → `core/devices.h::qz_dev_select()` validates and fills `qz_dev[]` → the arch code is compiled with `-DQZ_NC=N` (`core/nc.h`). Everything below, in dependency order:

1. **`quartz/core/nc.h`** — `static_assert(QZ_NC == 2 || QZ_NC == 4, ...)` → allow 3.
2. **`Makefile`** — add a `tp3` target, mirroring `tp4`:
   `$(MAKE) BIN=build/tp3 CXXFLAGS="$(CXXFLAGS) -DQZ_NC=3" lib`.
   (The nemochonk objects already get `-fno-strict-aliasing` via the existing rule.)
3. **`quartz/core/devices.h`**
   - `qz_dev_select()`: the `(qz_ncard != 2 && qz_ncard != 4)` rejection + error text; `QZ_VIRT` stays 1-only for 3 (`qz_ncard/qz_virt < 2` and 3/2 aren't integral — QZ_VIRT emulates 4-on-2-GPUs and is irrelevant for 3).
   - `qz_dev_select_gpus()`: `if (n >= qz_nphys && qz_nphys == 4) return qz_dev_select4(p, n);` → add a `qz_nphys == 3` branch calling a new `qz_dev_select3()`: model it on `qz_dev_select4` but `sscanf(spec, "%d,%d,%d", ...)` from `QZ_DEVICES`, gfx906 check per card, **and the link decision for this box**: `qz_dev_select4` is P2P-on-every-pair-only (`QZ_LINK=host is two cards only`). For 3 you must either (a) require P2P on all 3 pairs (works on a 4-card P2P box, not here) or (b) accept `QZ_LINK=host`/`auto` and fall back to the host link when any pair lacks P2P (needed for **this** machine).
4. **`quartz/core/link.h`** — the host-link plumbing that TP3's all-reduce will ride on:
   - `qz_xalloc` (mailboxes): the "one pointer for both cards" check loops `c < 2` and errors if the two `hipHostGetDevicePointer` results differ. Generalize to all `qz_ncard` mappings. **First experiment to run:** on this box, are pinned coherent portable mapped allocations (`hipHostMallocCoherent|Portable|Mapped`) mapped at the **same address** by all 3 cards? If not, the shared-pointer mailbox protocol (used by the fine-grained flag kernels) doesn't extend, and the 3-card link must be copy-ring-only (`qz_xcopy`), which is enough for a bulk all-reduce but not for the xchg.h flag protocol.
   - `qz_xcopy`/`qz_xslot`/`qz_xring` (`[qz_dev_max][qz_dev_max][QZ_XRING=8]`): already index-generic over card pairs; the 2-card assumption is only in the mailbox path and the `qz_dev_host_pair()` helper in devices.h (host-link pair selection — 3 cards have no single "pair", define what it means or bypass it).
5. **`quartz/server/quartz_server.py`** (line numbers from the PR HEAD):
   - `2228`: `--tp` `choices=(2, 4)` → `(2, 3, 4)` (+ help text).
   - `2256`: lib default mapping → `tp==2: build/bin`, `tp==3: build/tp3`, `tp==4: build/tp4`.
   - `2068`: the die message ("run `make` … or `make tp4`") needs the tp3 case.
   - `2267`: `if args.tp not in (2, 4) and args.mmproj` → allow 3. **Pixtral is card-0-only** (`quartz/vision/pixtral.cpp:6` "Runs on card 0"; encoded rows are uploaded to every card in `nc_model.cpp::image_rows`, a generic `for c < TP` loop) — no vision work needed for TP3.
   - `1559`, `2312`: cosmetic (cards count / banner).
6. **`quartz/arch/nemochonk/nc_engine.h`** — the actual TP3 engine work:
   - `static constexpr int TP = QZ_NC;` (line 230) — generic, nothing to do.
   - `init()` divisibility checks (352-364) — generic, just start passing 3.
   - **`all_reduce()` (line 1171)** — the heart of it.
     - TP4 path: `if constexpr (TP == 4)` — 2-hop P2P flag kernels (`k_nc_p2p_allreduce_tp4`, `k_nc_p2p_allreduce_prefill_tp4`) or 4-hop Q4_0-packed SDMA reduce-scatter/all-gather for big `n`. All P2P. `ar_in[2][2]` / `ar_flag[2][2]` per card are 2-hops × parity — a 3-card **ring** (0→1→2→0, two steps) fits the same 2-slot layout if you ever get P2P.
     - Generic fallback (everything else, i.e. **what TP2/TP3 will use today**): host-synced card-0 star — `hipStreamSynchronize` all cards, `hipMemcpyPeerAsync` each card into card 0, add kernel, sync, broadcast back. **Fails on this box** (no P2P).
     - **TP3 deliverable:** a host-staging all-reduce built on `qz_xcopy` (D2H → pinned ring slot → event → H2D, fully stream-ordered, no host sync) — e.g. ring: each hop is `qz_xcopy` from peer + an add kernel, two rounds around the ring give all cards the sum; or a reduce-into-card-0 + broadcast shaped like the existing fallback but with `qz_xcopy`. Mind the traffic: per all-reduce you move `n` floats per hop through PCIe (host link ≈ 10-16 GB/s). Decode: `n = D ≤ 3072` floats (≈12 KB) × ~2×(n_layer + ffn layers) ARs per token — fine. **Prefill is where it hurts**: `n = m·D` with `M_MAX = 4096` → up to ~50 MB per AR. Mitigations to consider: reduce-scatter+allgather over the ring (halves per-hop bytes), Q8/FP16 packing of the payloads (the TP4 path already quantizes to Q4_0 for exactly this reason), or smaller prefill chunks for TP3.
   - `all_reduce_hc_write()` (1313) / `all_reduce_rmsnorm()` (1358): fused P2P kernels, **TP4-only bodies** — for TP≠4 they're no-ops *by construction of the decode path* (see below): TP2/TP3 decode never calls the fused path; it runs `forward_chunk` with plain `all_reduce()`. No work needed unless you port the fused path.
   - **Decode path topology (verified):** `run_decode_graph` (1626) — the HIP-graph decode, which calls `enqueue_dense_decode_step` (1379) — is reachable **only** through `if constexpr (TP == 4)` at 2206-2211. TP2/TP3 decode = the generic `forward_chunk()` single-row pass (ARs at ~2631/2685/2803/2808). So TP3 starts from the same (slow, generic) decode as TP2 — that's the baseline to make correct first.
   - **`has_mtp()` (1684): `if constexpr (TP != 4) return false;`** — MTP (the blk.40 native drafter, adaptive depth 1..3, see `nc_model.cpp` generate loop) is **off for TP2/TP3** as written. Expect ~1 token/step decode (no spec). Porting MTP to TP3 is optional follow-on, not required for "it runs".
   - Other TP4-only niceties you will *not* get for free (all `if constexpr (TP == 4)` or `TP == 4 &&`-gated): Q8_0 trunk shadows for 2× decode HBM2 bandwidth (866), the persistent megakernel `nc_cycle.h` args (997, `QZ_USE_CYCLE`), MoE routed-AR overlap on `st_ar` (2619-2631), ping-pong prefill (2736, `m ≥ 1536`). Fine for bring-up.
   - `on(c)` / `C[c].st` / `C[c].st_ar` (high-priority AR stream): the per-card stream/ledger conventions — follow them; the memory ledger (`qz_dmalloc`/`qz_mem_*`) tracks per-card VRAM and the server prints a per-card table.

### What the *other* archs do about QZ_NC=3 (don't break them)

`QZ_NC` is global per build: `make tp3` compiles **all** archs (qwen35, qwen4, inkling2, nemochonk) with `QZ_NC=3`. They all `static_assert` 2-or-4 today via `core/nc.h` — relaxing it means the other arches must either (a) still work for 3 (their xchg/TP code is 2/4-oriented; `core/link.h` host-link is 2-only) or (b) be rejected cleanly. The user only needs nemochonk on 3 cards, so the pragmatic scope: **make `QZ_NC=3` builds exist and work for nemochonk; the other arches may refuse to load at runtime** (e.g. the arch `init()` checks fail with a clear message) as long as they compile. Decide early and document it in the Makefile target comment.

## Memory estimate (why TP3, and what to expect)

Model name says 95B params, MXFP4 (4.25 bits/weight incl. E8M0 scale) → **~50 GB of weights total** (confirm against the actual GGUF file size when the user provides it).

- **TP2:** ~25 GB weights/card + F16 packed shadows (`w_qkvgab` etc.) + Q8 trunk shadows are **off** for TP2 (866 is TP4-only) + scratch. Against 32 GB → very tight; KV headroom probably single-digit GB at best. KV per attention-layer-token ≈ 908 B (FP16 idx-K 256 B + Q8 idx-K 128 B + Q8 K/V 512 B + scales), × (attention layers) × ctx, plus `dsa_scores` capped at 128 M floats (512 MB, `nc_engine.h:721`), recr slab + MTP snapshots for GDP layers. **Likely needs a small `--max-ctx`.**
- **TP3:** ~16.7 GB weights/card → **~12-13 GB headroom/card** for KV/scratch at 3×32 GB. Comfortable for tens of k context. This is the win that justifies the work.
- Host RAM: no engram-style pinned table for nemochonk (that's Qwen4); the host-link staging rings are small (8 slots/pair, grown on demand).

## Verification plan (follow `docs/testing.md`)

1. **Builds compile**: `make`, `make tp4` (regression), new `make tp3`.
2. **Startup**: server prints the per-card layout line and the "cards are not N gfx906 with 32 GB free" check passes (quartz_server.py ~2293). `GET /health` returns `{"status":"ok","cards":3}`.
3. **Correctness = greedy A/B** (docs/testing.md, the repo has no test suite): same prompts, `temperature 0`, `"return_tokens": true`, compare `tokens` arrays across builds. **TP3 greedy output must equal TP2 (and TP4, if you can run it elsewhere) token-for-token** — TP only partitions the math, greedy is deterministic. Use one short prompt, one 1-2k-token prompt, and a repeat of the first (prefix-cache path).
   - Caveat: if TP3 can't be compared against a working TP2 *on this box* (TP2 also needs the host-link AR first!), do the TP2-hostlink and TP3 work as one change and A/B against… whatever reference exists. Realistic order: (1) host-link AR for the generic path (fixes TP2 here), (2) `QZ_NC=3` plumbing, (3) A/B TP2-vs-TP3 on this box.
4. **Engine-free gates**: `tests/` has stub-engine HTTP-surface tests that run without GPUs — run them if you touch the server (you will, for `--tp`).
5. **Soak**: stream a long answer (watch for AR deadlocks — the `qz_link_wait` timeout machinery in link.h exists for exactly this; a stuck 3-card ring will hang, not crash), check `rocm-smi` VRAM per card and `GET /stats`.
6. Commit attribution (repo convention + session rule): end commit messages with `Co-Authored-By: Claude Code <noreply@anthropic.com>`. PR flow doc: `docs/prs.md`.

## Deliverable: `run.sh` (repo root)

When it works, leave this (adjust the GGUF path to wherever the user put the weights):

```bash
#!/usr/bin/env bash
# Run nemochonk (Mistral 5 Nano 95B-A7B) on all 3 cards: host 0.0.0.0, port 5001
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${1:-/path/to/nemochonk-95b-A7B-MXFP4.gguf}"   # ask the user for the real path
[ -x build/tp3/libquartz.so ] || make -j"$(nproc)" tp3
exec python3 quartz/server/quartz_server.py \
  --model "$MODEL" \
  --tp 3 --lib build/tp3/libquartz.so \
  --host 0.0.0.0 --port 5001
```

Notes for the user-facing doc: with no API key the server answers every request (README) — behind a firewall or set `QZ_API_KEY_FILE`. `--max-ctx` defaults to 262144 in the server; pick what VRAM allows (the engine clamps to the model's trained ctx). If `QZ_DEVICES` is ever needed (cards not in 0,1,2 order), export it before the server (it sets `QZ_TP` itself, but `QZ_DEVICES` is read by `qz_dev_select`).

## Quick reference — where things live

| What | Where |
|---|---|
| Card-count macro + 2-or-4 assert | `quartz/core/nc.h` |
| Device/link selection, QZ_TP/QZ_DEVICES/QZ_LINK/QZ_VIRT | `quartz/core/devices.h` (`qz_dev_select`, `qz_dev_select4`, `qz_dev_select_gpus`) |
| P2P/host mailboxes + copy rings | `quartz/core/link.h` (`qz_xalloc`, `qz_xcopy`, `qz_xring`) |
| TP4 build | `Makefile` (`tp4` target, `-DQZ_NC=4`) |
| nemochonk GGUF keys | `quartz/arch/nemochonk/nc_hparams.h` (`nemochonk.*`) |
| TP checks, AR, decode/prefill paths | `quartz/arch/nemochonk/nc_engine.h` (lines above) |
| MTP drafter (TP4-only today) | `quartz/arch/nemochonk/nc_mtp.h`, `nc_model.cpp` generate loop |
| Decoding loop + prefix cache | `quartz/arch/nemochonk/nc_model.cpp` |
| Server flags | `quartz/server/quartz_server.py` (`--tp`, `--lib`, `--host`, `--port`, `--mmproj`, `--max-ctx`) |
| Chat template / tool parsing | `quartz/server/dialects.py` (`NemoChonk`), `quartz/tokapi.cpp` (tekken BPE) |
| Test methodology | `docs/testing.md`; engine-free gates in `tests/` |
| My probes (P2P + asm) | `/tmp/p2p_probe/` (`p2p_test.cpp`, `asm_probe*.cpp`); `main` scratch copy `/tmp/mainprobe/` |

## Open questions to resolve in order

1. Does the GGUF's dimensions divide by 3? (needs the file — ask the user)
2. Do the 3 cards map pinned coherent host memory at one shared address? (extends the host-mailbox design; 10-line HIP probe)
3. Does the Blocker-A asm fix survive the real qwen4 TU?
4. Host-link AR latency in prefill (measure with the server's `/stats` tok/s vs the TP4 numbers in the PR commits, e.g. "3,186 t/s TP4 prefill") — set expectations with the user; it will be slower than P2P TP4, roughly like the README's "5-20% slower without P2P" but the prefill AR traffic is the real cost.
5. Whether to also lift MTP / Q8 trunk / graphs to TP3 — only after bring-up works.
