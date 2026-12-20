<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/brand/logo-dark.svg">
  <img src="docs/images/brand/logo-light.svg" alt="gfx906-quartz" width="560">
</picture>

<h3>built for AMD MI50 GPUs</h3>

<p>
<a href="#models">MODELS</a> &nbsp;·&nbsp;
<a href="#install"><b>INSTALL</b></a> &nbsp;·&nbsp;
<a href="#api">API</a> &nbsp;·&nbsp;
<a href="#documentation">DOCS</a>
</p>

<p>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-8b5cf6?style=for-the-badge" alt="License: MIT"></a>
<a href="https://discord.gg/sKjBBtNmJ"><img src="https://img.shields.io/badge/discord-gfx906%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="gfx906"></a>
</p>

quartz is a small inference engine for gfx906 (MI50/MI60 32 GB) systems.<br>
It runs selected **Q8_0** GGUF models and NemoChonk **MXFP4**.<br>
The default build uses two cards. Experimental builds support three cards for NemoChonk and four cards with P2P.

</div>

## Models

### NemoChonk Nano 95B-A7B Preview · MXFP4

**Three 32 GB gfx906 cards can run this model without PCIe peer access (P2P).**
Install the [build tools](docs/requirements.md#what-you-supply) and Python 3
with venv support. Run the TP3 preset from the repository root.

```bash
./run-nemochonk-tp3.sh /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```

The preset creates a repository-local `.venv` when needed, installs Jinja2, builds TP3,
and starts the server on **127.0.0.1:8090**. Pass `--host` or `--port` to the preset for
a different address, and set `QZ_API_KEY_FILE` before exposing it beyond your machine.
The preset uses pinned host RAM (`QZ_LINK=host`) even if some GPUs have
peer access. Look for `using pinned host memory for TP3 transfers` at startup.
Set `QZ_LINK=auto` to use P2P only when all three pairs report support.
For GPUs with different SRAM ECC modes, see the [mixed build instructions](docs/troubleshooting.md#nemochonk-tp3).

#### TP3 performance without P2P

These are **tuned** results on three 32 GB MI50s with ROCm 7.2.4, vision
loaded, adaptive MTP and a 1M context capacity. One pair supported P2P,
but these runs used host memory for every exchange.

| Workload | Tokens/s | How measured |
|---|---:|---|
| Uncached prefill | 1,844.9 | Median of three 4,866-token prompts |
| Retrieval prefill | 1,893.9 | One 5,911-token prompt |
| Greedy decode | 117.97 | Three 160-token generations |
| Sampled decode | 114.90 | Same prompts, temperature 0.7, top-k 20, top-p 0.95 |

Prefill and decode were measured separately. Decode excludes the first token
and varies with draft acceptance. The decode comparison disabled prompt
checkpoints. The 1M figure describes capacity shared across requests.
In [separate score checks](docs/nemochonk-fidelity.md#fp32-host-relay) at
fixed chunk size, all 55,050,240 logits in the relay comparison and
58,982,400 in the decode comparison matched their respective baselines bit for bit.

Use this command to try the tuned settings with FP32 transfers.

```bash
QZ_LINK=host QZ_NC_RELAY=host QZ_NC_PREFILL=2048 QZ_NC_OVERLAP=1 \
QZ_NC_TRANSFER_BITS=32 QZ_NC_FP16_KV=524288 \
QZ_NC_DECODE_MOE=1 QZ_NC_BATCH_SAMPLE=1 \
  ./run-nemochonk-tp3.sh /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```

Look for `TP3 FP32 relay=host` in the log. If VRAM is tight, start with the
plain preset above. It uses 512-token chunks, Q8 target KV and no relay.
See the [relay comparison](docs/nemochonk-profile.md#tp3-fp32-relay-on-a-split-pcie-topology),
[decode results and hardware caveats](docs/nemochonk-profile.md#tp3-decode-and-sampling)
and [benchmark commands](tests/README.md#tp3-relay-comparison).

#### TP3 configuration

The generic launcher accepts a model argument or `QZ_MODEL` and forwards additional
server options:

```bash
./run.sh /path/to/model.gguf --tp 3 --host 127.0.0.1 --port 8090
# or: QZ_MODEL=/path/to/model.gguf QZ_TP=3 ./run.sh
```

`run.sh` uses `PYTHON` when explicitly set, otherwise a repository-local `.venv`.
It does not discover another project's virtualenv, choose a model, enable Brave,
or expose a network port by itself. See [configuration](docs/configuration.md).

**Image input** loads automatically when `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`
is beside the model or in `~/models`. Override discovery with
`QZ_MMPROJ=/path/to/projector.gguf` or set `QZ_MMPROJ=0` before the launcher
command for text only. Check `model.vision` on `/stats` after startup.
Send base64 data URLs as `image_url` parts in chat requests.

The three cards hold 5, 13 and 12 consecutive Pixtral layers. Only the image activations
cross between stages, through a 4 MiB host buffer. The full 1540 × 1540 image size
produces 3,079 embedding rows including row separators. The launcher keeps eight
encoded images by default (about 289 MiB of host RAM at full resolution).
The active request also uses up to 36.1 MiB per full-size image on each GPU.
These GPU buffers stay allocated for reuse.

The TP3 build splits the 16 query heads into 6/5/5 and each expert's 4096 channels into
1408/1344/1344. The preset defaults to `QZ_MAX_CTX=1048576`. A 512-token prefill chunk limits the
pinned prefill buffers to 18 MiB across all three GPUs. Use `QZ_DEVICES=2,0,1` to change
card order. The first card holds the larger shard. The second card sums the
prefill vectors by default. The optional host relay uses the third card.

NemoChonk TP3 shares **1,048,576 context positions** across up to five
requests. One request can use the entire window. Requests that need more
space wait in the queue. The [session guide](docs/nemochonk-sessions.md)
covers prefix reuse, host memory, admission and timing. Check `live.running`,
`queued` and `ctx.sessions` on `/stats`.

To keep up to 512K target KV positions in FP16, set
`QZ_NC_FP16_KV=524288` before launching the TP3 preset. The default is all Q8.
The [FP16 pool](docs/nemochonk-sessions.md#mixed-precision-kv) is shared across
sessions. The target scores its sparse index in FP16. Only MTP drafts use Q8
index scoring. Set `QZ_NC_MTP_Q8_INDEX=0` to use FP16 for drafts too.

TP3 keeps the MoE router in FP32 by default. With MTP loaded, this skips 297 MiB
of FP16 buffers per card. Use `QZ_NC_ROUTER_F32=0` to restore fused FP16 prefill.
See the [routing benchmark](docs/nemochonk-fidelity.md) for the speed and precision tradeoffs.

**Native multi-token prediction (MTP)** is enabled by default when one stream
is decoding. Multiple streams share a target pass with one token per stream.
For solo decode the extra MTP layer drafts one to three tokens. The main model checks them in one pass.
It accepts drafts that match the target's greedy or [sampled](docs/nemochonk-quality.md#experimental-sampling)
tokens and restores the recurrent state at the first mismatch. The
server reports `mtp` and tokens per round in the request summary. Check `model.mtp`
in `/stats` to see whether the drafter is available.

Set `QZ_NC_MTP=0` to disable drafting and lower VRAM use. Set
`QZ_NC_MTP` to `1`, `2` or `3` for a fixed draft depth, or leave it unset to adapt.
The draft vocabulary projection uses a Q8 copy. Verification uses the original weights.

On TP3, verification converts each 3,072-wide input row once for large FP16 projections.
The recurrent mixer shares a single conversion and GPU launch across its query, key,
value and gate projections. These operations reuse the existing prefill scratch buffer.
Use `QZ_NC_PACKED=0` to compare against the previous projection and prompt
tail paths. See [measurements and tests](docs/nemochonk-profile.md).

During decode the cards exchange small vectors through two alternating
buffers in pinned host memory. Each GPU computes the same FP32 sum. Attention scores
keys in parallel and accumulates values in the original order. Set `QZ_NC_HOST_SUM=0`
to use the same synchronization as prefill, or `QZ_NC_FAST_DECODE=0` to disable both optimizations.
The MTP layer maintains its own key and value cache during prompt processing.

By default, generation can use the remaining context until a stop condition is reached.
Set `QZ_MAX_OUTPUT=65536` for an optional default. Client limits take precedence.
Leave the web UI's `max_tokens` field blank to use the server default.

To check transfers and compare decode attention against the original without loading weights,
follow the compile and run commands
in [tests/nemochonk_tp3.cpp](tests/nemochonk_tp3.cpp).

<details open>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/models/qwen3.8-27b-dark.svg"><img src="docs/images/models/qwen3.8-27b-light.svg" alt="Qwen3.8-27B · Q8_0" height="25" align="middle"></picture></summary>

<br>

| Role | Model |
|:---|:---|
| **Target** | [Qwen3.8-27B Q8_0](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF?show_file_info=Qwen3.8-27B-Q8_0.gguf), or any fine-tune quantised to Q8_0 that keeps the MTP block |
| **DSpine drafter** *(optional)* | [Qwen3.8-27B DSpine draft](https://huggingface.co/aj9o9/Qwen3.8-27B-DSpine-b16-GGUF?show_file_info=Qwen3.8-27B-DSpine-b16-Q8_0.gguf) |
| **Vision projector** *(optional)* | [Qwen3.8-27B mmproj](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/mmproj-F16.gguf) |

| Feature | Details |
|:---|:---|
| **Speculative decode** | Drafted tokens are verified by the target in one pass. **MTP** drafts with the target's own MTP block, **DSpine** with a separate draft model. With DSpine loaded, decode runs DSpine inside code blocks and file writes (a trigger table) and MTP elsewhere |
| **Persistent decode** | One kernel per card runs the whole model for each round |
| **Batched prefill** | 2048-token chunks |
| **Prefix cache** | Recurrent state snapshots in host memory |
| **Concurrent requests** | Continuous batching: 2-3 decoding requests share one verify round and a new one joins between rounds; each conversation's KV pages and state stay parked between turns ([concurrent serving](docs/concurrent-serving.md)) |
| **Vision** | Image input through the projector |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench/qwen3.8-27b-dark.svg">
  <img src="docs/images/bench/qwen3.8-27b-light.svg" alt="Qwen3.8-27B Q8_0 on 2x MI50: prefill and decode against llama.cpp, VRAM per card, perplexity" width="880">
</picture>

</details>

<br>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/models/inkling-2-mini-dark.svg"><img src="docs/images/models/inkling-2-mini-light.svg" alt="Inkling-2-Mini · Q8_0" height="25" align="middle"></picture></summary>

<br>

| Role | Model |
|:---|:---|
| **Target** | [Inkling-2-Mini Q8_0](https://huggingface.co/bartowski/thinkingmachines_Inkling-2-Mini-GGUF) (`inkling2_loop`) |
| **DSpark drafter** *(optional)* | An Inkling-2-Mini DSpark draft as Q8_0 GGUF, passed with `--drafter` |
| **Vision projector** *(optional)* | The Inkling-2-Mini `inkling2v` mmproj (F16), passed with `--mmproj` |

| Feature | Details |
|:---|:---|
| **Speculative decode** | Each DSpark round drafts up to 7 tokens and verifies them with the anchor in one pass, its width set by the recent acceptance. Greedy output equals plain decoding (in a batch of streams too, unless its round runs in the wide verify: [concurrent serving](docs/concurrent-serving.md#output)); sampled output keeps the sampler's distribution (speculative sampling). Decode runs one token per step while that is faster than the rounds |
| **Persistent decode** | One kernel per card runs the 48 layer applications (24 layers, 12 of them looped 3 times) |
| **Batched prefill** | 2048-token chunks, grouped expert GEMMs |
| **Prefix cache** | Conv history snapshots in host memory; a snapshot is used while its sliding-window rows are still on the cards |
| **Vision** | Image input at the image's own resolution, up to 4096 tokens |
| **Concurrent requests** | Continuous batching: up to 8 decoding requests share one verify round of up to 48 rows, each with its own DSpark drafts, and a new one joins between rounds; each conversation's KV pages, conv history and sliding window stay parked between turns ([concurrent serving](docs/concurrent-serving.md)) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench/inkling-2-mini-dark.svg">
  <img src="docs/images/bench/inkling-2-mini-light.svg" alt="Inkling-2-Mini Q8_0 on 2x MI50: prefill, decode in the three modes, VRAM per card" width="880">
</picture>

The forward pass quartz implements is in [docs/inkling2.md](docs/inkling2.md).

</details>

<br>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/models/qwen4-35b-a3b-dark.svg"><img src="docs/images/models/qwen4-35b-a3b-light.svg" alt="Qwen4-35B-A3B · Q8_0" height="25" align="middle"></picture></summary>

<br>

| Role | Model |
|:---|:---|
| **Target** | [Qwen4-35B-A3B Q8_0](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/Q8_0) (`qwen4exp`): the 2-file split GGUF, the model and its engram table. Pass the first file (`…-00001-of-00002.gguf`) |
| **DFlash2 drafter** *(optional)* | A Qwen4-35B-A3B DFlash2 draft GGUF, passed with `--drafter` |
| **Vision projector** *(optional)* | The Qwen4-35B-A3B `qwen3vl_merger` mmproj (F16, ~0.9 GB), passed with `--mmproj` |

| Feature | Details |
|:---|:---|
| **Speculative decode** | **MTP** is on by default (`QZ_QWEN4_MTP=0` turns it off): the model's own MTP block drafts one token per round and verifies it with the anchor in one 2-row pass. With a **DFlash2** `--drafter`, decode runs up to 8-row verify rounds (`QZ_QWEN4_DFLASH2_T`) with the width picked per round from the drafter's confidence, and dynamically switches between MTP and DFlash2 on MTP saturation and measured wall-time throughput (`QZ_QWEN4_SWITCH=0` or `QZ_NO_SWITCH=1` keeps DFlash2 for the whole answer). **Prompt lookup** (`QZ_QWEN4_PL`) drafts up to 7 tokens copied from earlier context when the output repeats it (code edits, quoting). All modes keep greedy output bit-identical to plain decoding and preserve the sampler's distribution. Sampling is keyed by position (`QZ_Q4_KEYED`): a seeded request gives the same tokens whatever drafts it got |
| **Sparse attention** | Past the first 2,051 positions the model's indexer keeps the best 2,048 keys for each query (QSA). Prefill skips the key tiles no query sees, and decode reads only the kept positions |
| **Engram table** | The 21.8 GB n-gram embedding table stays in pinned host RAM; each token reads its 16 rows from there |
| **Persistent decode** | One kernel per card runs the whole model for each token, or each MTP round |
| **Batched prefill** | 4096-token chunks, grouped expert GEMMs |
| **Prefix cache** | Up to six recurrent-state checkpoints in host memory; a prompt that extends one reuses its KV rows on the cards |
| **Context** | Default 262,144 tokens (engine supports up to 1M as VRAM allows) |
| **Images** | With `--mmproj`: the qwen3vl_merger encoder, images in chat as on Qwen3.8 (8..4096 tokens each) |
| **Four cards** | Experimental (`make tp4`): two TP2 pairs in a pipeline, plain or MTP only; not yet validated on four physical GPUs |
| **Concurrent serving** | A sequence store and continuous batching of up to 8 requests, greedy or sampled, with or without images; a new request joins a running batch between rounds. DFlash2 verifies up to 24 rows when acceptance is high; optional batch MTP gives each stream one proposal, all picked in one shared vocabulary pass. Without drafting each stream gets one row per round. Every stream gives exactly its solo tokens, greedy and seeded sampled. 2 / 4 / 8 streams with the drafter: about 300 / 378 / 478 tok/s in total ([concurrent serving](docs/concurrent-serving.md)) |

<img src="docs/images/bench/qwen4-35b-a3b.jpg" alt="Qwen4-35B-A3B Q8_0 on 2x MI50: session prompt processing, token generation, and context up to 264K tokens" width="880">

<img src="docs/images/bench/qwen4-35b-a3b-switch.png" alt="Qwen4-35B-A3B Q8_0 on 2x MI50: 128K Pi session comparing MTP, DFlash2, and dynamic Switch" width="880">

<img src="docs/images/bench/qwen4-35b-a3b-batch.png" alt="Qwen4-35B-A3B Q8_0 on 2x MI50: nine Pi agent sessions at once, prompt processing, aggregate decode over all streams, concurrent streams and context per request" width="880">

Speculative and batched decoding on the three models:

| | Qwen3.8 | Inkling | Qwen4 |
|:---|:---|:---|:---|
| Streams per batch | 2-3 | up to 8 | up to 8 |
| Rows per stream | 4 (the anchor and 3 drafts) | 1-8, set by each stream's acceptance | 1-8, set by each stream's acceptance (1 without the drafter) |
| Rows per round | 8-12 | up to 8 exact, up to 48 in the wide verify | up to 16 with drafts, else one per stream |
| Drafter in the batch | MTP (DSpine drafts only for a request decoding alone) | DSpark, each stream with its own context | DFlash2, each stream with its own context (none without `--drafter`) |
| Batched drafting | one kernel for the greedy streams | one DSpark pass for all streams | one DFlash2 pass for all streams |
| Accept | greedy on the GPU, sampled on the host (p / q) | greedy and sampled, the solo rules per stream | a draft is kept when it equals its row's pick (greedy, or keyed sampled with the stream's own chain and seed) |
| Sampled requests batch | yes | yes | yes |
| Spare rows go to drafts | no (fixed width) | yes, the row budget split by expected tokens per round | yes, to the likeliest drafts first |
| New request joins a running batch | no (a solo slice first) | no | yes, between rounds |
| Batched output equals solo | greedy: yes (the DSpine path) | greedy: yes in rounds of up to 8 rows | greedy and seeded sampled: yes, every batch size |

Without the drafter a batched Qwen4 stream gets one token per round (MTP does not draft
in a batch), where a request alone gets about 1.8 with MTP.

The forward pass is described in [docs/architecture.md](docs/architecture.md#qwen4-35b-a3b).

</details>

## Install

### Requirements

- ROCm and 32 GB AMD MI50/MI60 cards. The default build uses two cards.
  [NemoChonk TP3](#nemochonk-nano-95b-a7b-preview--mxfp4) uses three.
  Both support pinned host memory. Four-card builds require P2P on every pair.
- A C++17 compiler, Python 3 with `jinja2`
- The target model GGUF; optionally the draft and the vision projector
- For Qwen4, about 25 GB of free host RAM: its engram table is pinned there

Memory per model and context is in the [requirements guide](docs/requirements.md).

### 1. Build

The [TP3 preset](#nemochonk-nano-95b-a7b-preview--mxfp4) builds and starts
NemoChonk automatically. The commands below are for the two-card build.

```bash
make
```

This produces `build/bin/libquartz.so`.

### 2. Run

```bash
# target only
python3 quartz/server/quartz_server.py --model <target.gguf>
```

```bash
# Qwen4: the first file of the split GGUF
python3 quartz/server/quartz_server.py --model Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

```bash
# with drafter and vision
python3 quartz/server/quartz_server.py \
  --model  <target.gguf> \
  --drafter <draft.gguf> \
  --mmproj <projector.gguf>
```

The server listens on `127.0.0.1:8090` (`--host 0.0.0.0` exposes it). With no key
set it answers every request, so keep it behind a firewall or a reverse proxy, or
set an access key (`QZ_API_KEY_FILE`; [server](docs/server.md)). It also serves a
web UI (chat and a monitor) at `/`, and the monitor's numbers at `GET /stats`. Concurrent
requests decode together in batches, a new one joining between rounds
([concurrent serving](docs/concurrent-serving.md)).

If it does not start, see [Troubleshooting](docs/troubleshooting.md).

<details>
<summary><b>Logs and per-request traces</b></summary>

<br>

The server logs timings, token counts, cache hits, context usage and available RAM to stderr.
The TP3 launcher reports decode progress every 10 seconds. Set `QZ_PROGRESS=0` to disable it.
Optional `QZ_TRACE` files contain statistics and diagnostic flags only.


```bash
mkdir -p logs && QZ_TRACE=logs/trace python3 quartz/server/quartz_server.py \
  --model <target.gguf> --drafter <draft.gguf> 2>&1 | tee logs/server.log
```

`python3 quartz/server/quartz_trace.py logs/trace` lists the requests;
pass one file to see its timings and tool call count.

</details>

## API

OpenAI-compatible chat completions:

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Write a haiku about GPUs"}],
    "stream": true
  }'
```

Images use OpenAI content parts. NemoChonk TP3 discovers its projector automatically.
For Qwen3.8, Inkling and Qwen4, pass `--mmproj` at startup.

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "What is in this image?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}}
    ]}]
  }'
```

`tools` are rendered through the model's chat template and tool calls come back
as OpenAI `tool_calls`. The [server reference](docs/server.md) lists the
endpoints and request fields.

## Documentation

- [NemoChonk TP3 performance](docs/nemochonk-profile.md) and [benchmark commands](tests/README.md#tp3-relay-comparison)
- [TP3 sessions and KV memory](docs/nemochonk-sessions.md), [sampling](docs/nemochonk-quality.md) and [numerical checks](docs/nemochonk-fidelity.md)
- [Requirements](docs/requirements.md): hardware, model files, memory, toolchain
- [Configuration](docs/configuration.md): flags and environment variables
- [Troubleshooting](docs/troubleshooting.md): start-up failures
- [Architecture](docs/architecture.md): how a request becomes tokens on two cards
- [Server](docs/server.md): endpoints, request fields, responses, traces
- [Concurrent serving](docs/concurrent-serving.md): the request queue, parked sequences, continuous batching
- [Testing](docs/testing.md): checking a change
- [Adding a model](docs/adding-a-model.md): the per-architecture layout
- [Inkling-2-Mini](docs/inkling2.md): the forward pass quartz implements
- [HIP graphs](docs/hip-graphs.md): the start-up graph check and the captured drafter rounds

## Credits

Credits to the gfx906 discord server community and to the mothership [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
