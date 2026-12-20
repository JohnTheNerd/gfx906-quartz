# Requirements

What quartz needs from the machine and the model files. Build and start
commands are in the [README](../README.md), flags and environment variables in
[configuration.md](configuration.md).

## What you supply

| | Item | Needed for |
|---|---|---|
| GPU | AMD MI50/MI60 (gfx906) 32 GB each. Use two by default, three for NemoChonk TP3, or four with peer access on every pair. | all |
| Toolchain | ROCm (`hipcc`, HIP runtime, rocBLAS, rocPRIM headers), GNU Make and a C++17 compiler. Tested on TheRock HIP 7.14. The TP3 benchmarks used ROCm 7.2.4. | build, run |
| Model (`--model`) | NemoChonk Nano 95B-A7B Preview MXFP4 GGUF | TP3 |
| Model (`--model`) | Qwen3.8-27B or a fine-tune as Q8_0 GGUF with the nextn (MTP) block, ~28 GB; Inkling-2-Mini as Q8_0 GGUF, ~28 GB; Qwen4-35B-A3B Q8_0 as a 2-file split GGUF (model 38.2 GB + engram table 21.8 GB), passed as its first file | Qwen or Inkling |
| Projector (`--mmproj`) | Matching Pixtral BF16 GGUF | NemoChonk images |
| Drafter (`--drafter`) | Qwen3.8: DSpine draft GGUF, ~2.1 GB. Inkling: DSpark draft GGUF, ~0.4 GB. Qwen4: DFlash2 draft GGUF (or omit to use the built-in MTP block) | speculative decode |
| Projector (`--mmproj`) | Qwen3.8: `qwen3vl_merger` GGUF, ~0.9 GB. Inkling: `inkling2v` GGUF, ~0.6 GB. Qwen4: the Qwen4-35B-A3B `qwen3vl_merger` GGUF, ~0.9 GB | images |
| Host RAM | Qwen4: about 25 GB free, for the 22.7 GB it pins | Qwen4 |
| Runtime | Python 3 with `jinja2` | server |

## Hardware

- **Two cards (default).** Quartz splits the model across one pair.
  Use `QZ_DEVICES` to select it when more GPUs are visible. A single card is unsupported.
- **Three cards (experimental, NemoChonk only).** The [TP3 preset](../README.md#nemochonk-nano-95b-a7b-preview--mxfp4)
  runs on three 32 GB cards with ROCm (tested with 7.2.4). All three GPUs
  must map shared pinned host memory at the same address in host mode.
  The preset uses this mode by default and requires no P2P links.
  `QZ_DEVICES=2,0,1` changes the logical order. The first GPU carries the
  largest shard. The [host relay](../README.md#tp3-performance-without-p2p)
  uses the third GPU to sum prefill data.
- **Four cards (experimental).** `make tp4` builds `build/tp4/libquartz.so`, and
  `--tp 4` (or `QZ_TP=4`) splits every layer four ways. Each card holds a quarter
  of the weights, which leaves room for more context. Every pair of the four must
  have peer access. The start checks each pair and prints a matrix of write
  bandwidth and flag round trip; the exchange is only as fast as the slowest
  pair. TP4 does not support images (`--mmproj`). It has run on a 4x MI50 machine
  with PCIe P2P on every pair, and emulated on two cards (`QZ_VIRT=2`,
  [configuration](configuration.md#environment)).
- **Two-card P2P performance.** With peer access the cards write into
  each other's VRAM. Without it they exchange through pinned host memory, with the
  same arithmetic and the same greedy output, only slower: roughly 5-20 %. `QZ_LINK=auto` (the default)
  takes a peer pair when there is one and host memory otherwise; `p2p` and
  `host` force a mode ([configuration](configuration.md)). Peer access only has
  to carry writes: quartz never reads the other card's memory, so boards whose
  root ports forward peer writes but not peer reads (Intel desktop boards with
  each card on its own CPU port) run the fast path.
- **gfx906 only.** The kernels use gfx906 instructions and need every block of
  a 60-block grid resident at once; the load fails on a card where they do not fit.
- **P2P setup.** The server sets `HSA_FORCE_FINE_GRAIN_PCIE=1` and
  `GPU_MAX_HW_QUEUES=8` unless already set; the host link does not need either.
  If you expect peer access and the start says `link host (no P2P)`, see
  [Troubleshooting](troubleshooting.md#cards).

## Memory

**NemoChonk TP3** shares a 1,048,576-token context across up to five
requests by default. The optional 512K FP16 pool adds 2,016 MiB of target KV
per card at that capacity. Allow extra space for vision and larger prefill
chunks. The [session guide](nemochonk-sessions.md#mixed-precision-kv)
details scratch buffers, KV storage and the on-demand host cache.

The server checks before the load that the requested context fits on every
card, and prints a per-card ledger after it (one line per GPU).

**Qwen3.8-27B** at the default context (262144) with DSpine: about 54 GB of the
~69 GB the two cards report (weights 27.7, KV cache 18.2, DSpine 5.4, buffers
3.1). Without DSpine, about 49 GB. With `--tp 4`, about 14.6 GB per card with
DSpine and 12.7 GB without. A smaller `--max-ctx` shrinks the KV cache.
The token embedding (1.35 GB) and the DSpine codebook (0.27 GB) are one copy in
pinned host RAM that every card reads (`QZ_EMB_VRAM=1` keeps them on each card
instead). The prefix cache takes about 1.2 GB of pinned host RAM. If less than 256 MB is
free after the load, batched prefill is off, and with it DSpine and image input.

**Inkling-2-Mini**, per card: the weights take about half of the file. The KV
page pool holds the 8 full-attention slots' K/V (16 KB per token) and the DSpark
context cache (6 KB per token, reserved with or without the drafter): 5.9 GB at
262144. The 40 sliding-window rings take a fixed 0.7 GB, and the 8 batch slots for
concurrent requests (`QZ_INK_SLOTS`) 1.3 GB more; the slots are allocated after the
load from what is left, fewer when it runs short. The DSpark drafter's weights are
split over both cards. At the default context: 23.6 GB per card, with DSpark
24.1 GB on card 0 and 23.9 GB on card 1. The vision encoder adds up
to 1.8 GB on card 0. The prefix cache takes
about 0.1 GB of pinned host RAM.

**Qwen4-35B-A3B**, per card: 19.1 GB of weights, 1.9 GB of state and buffers,
and the KV cache with the indexer keys: 0.35 GB at 16384, about 4.6 GB at 262144
(25.6 GB per card in all, the default). The token embedding and
the engram table are one copy in pinned host RAM, 22.3 GB, and the prefix
checkpoints 0.4 GB more. The start refuses when the pinned total is over 90 % of
the available host memory. With `--mmproj` the ledger adds the projector's file
size plus 1 GB per card, so a 262,144-token start may need a smaller context.

With four cards each card holds about a quarter of the weights (Qwen 8.3 GB,
Inkling 7.4 GB) plus its own share of the KV cache and the buffers, which do not
shrink: about 1.8 GB per card.

Without P2P none of the above changes, but the exchange takes a stretch of
pinned host RAM: a few MB for the exchange itself, a few hundred MB once
prefill has run (the bulk copies are staged through it), and about 0.3 GB more
with `--mmproj` on Qwen.

## Build

- `make tp3` builds `build/tp3/libquartz.so` for NemoChonk. The preset runs
  this build automatically and needs Python 3 with venv support or a
  `PYTHON` interpreter with Jinja2 installed.
- `make` builds `build/bin/libquartz.so` with `hipcc`; `make tp4` builds the
  4-card library into `build/tp4`. A library runs one card count only. rocBLAS serves the
  vision encoders and Qwen4's prefill indexer. There is no cmake, no submodule and no llama.cpp tree.
- Use `make -j"$(nproc)"` or `make -j"$(nproc)" tp4` to compile source files in
  parallel. Each build directory caches its own objects, and editing a header
  rebuilds the objects that include it.
- `hipcc` comes from `PATH`, else `$(ROCM_PATH)/bin/hipcc` (`ROCM_PATH`
  defaults to `/opt/rocm`). With only a versioned install and no `hipcc` on
  `PATH`, point the build at it: `make ROCM_PATH=/opt/rocm-<version>`. At run time
  `libamdhip64` and `librocblas` must resolve through the system loader.

## Models

See the [model matrix](adding-a-model.md#supported-architectures) for supported GGUF files.
NemoChonk TP3 uses MXFP4 weights, built-in MTP and an optional BF16 Pixtral projector.
For Qwen and Inkling use Q8_0 target and draft files and F16 projectors. Qwen4 checks its split GGUF tensor
shapes and types, including the BF16 indexer and Q8_0 engram table. Inkling also checks
each tensor's shape and type. Qwen3.8's loader rejects tensors it cannot slice.

- Qwen3.8: the target must have the MTP block. Decode drafts with MTP or DSpine;
  the plain token-by-token path (`QZ_PLAIN=1`) is a reference for A/B tests.
- Qwen3.8: the DSpine draft must come from the same base model; it reads the
  target's embeddings.
- Qwen3.8: images are resized to 8..4096 tokens and decode on MTP.
- Qwen4: pass the first file of the split GGUF; the loader opens the second
  (the engram table) next to it. Decode drafts with MTP unless `QZ_QWEN4_MTP=0`,
  or with DFlash2 when `--drafter` is passed. The default `--max-ctx` is 262,144
  (the engine supports up to 1M as VRAM allows). Images use the qwen3vl_merger mmproj
  (the same encoder as Qwen3.8's), resized to 8..4096 tokens, and need the
  batched prefill (`QWEN4_PREFILL=0` refuses `--mmproj`).
- Inkling: `general.architecture` must be `inkling2_loop` and the tensors must
  match [inkling2.md](inkling2.md); both are checked at load. Without a
  drafter, decode runs one token per step. The DSpark draft reads the target's
  embeddings and features, so it must match the target.
- Inkling: images keep their size, padded to a multiple of 40 px, and are
  scaled down only above 4096 tokens.

## Licensing

quartz is MIT licensed ([LICENSE](../LICENSE)). `third_party/llama-unicode` is
MIT with its notice kept; `third_party/stb/stb_image.h` is public domain.
