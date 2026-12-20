# NemoChonk TP3 performance profile

Measured on 19 December 2026 with ROCm 7.2.4 and the Nano 95B-A7B Preview MXFP4 GGUF.
All inputs were synthetic. The original profile below is the baseline for the
[TP3 follow-up measurements](#tp3-follow-up-measurements). The current default
packs FP16 inputs and groups recurrent projections.

## Optimization history

TP3 now defaults to the [FP32 MoE router](nemochonk-fidelity.md). The speed
results below used fused FP16 prefill routing unless a row specifies FP32.
The stages overlap, so their percentages cannot be added. Multi-request rates
use total timed tokens divided by total decode time.

| Change | Measurement | Earlier → later | Gain or cost |
|---|---|---:|---:|
| Local GGUF instead of network storage | TP3 startup, 16k capacity, text only | 1,243.2 → 54.9 s | 22.6× faster in these two loads |
| Uneven three-card sharding with host transfers | 1,313-token input, TP2 → TP3, local model | 989.7 → 1,058 prefill tok/s, 33.4 → 35.5 decode tok/s | +6.9%, +6.3% |
| Exchange small FP32 vectors through mapped host memory, score keys in parallel and share value reads across heads | Plain decode after 23,832 tokens | 28.22 → 52.98 tok/s | +87.7% together |
| Parallel running maxima over 64 keys with ordered value accumulation | Same long input, plain decode | 52.98 → 68.72 tok/s | +29.7% |
| Native adaptive MTP with batched target verification and recurrent rollback | Five prompts, first implementation | 79.68 → 90.83 tok/s | +14.0%, some outputs changed |
| Q8 draft head, direct latent slice reads and matched recurrent arithmetic | Same five prompts, tuned MTP | 90.83 → 94.26 tok/s | +3.8%, final outputs matched plain decode |
| GPU 1 sums large FP32 transfers and broadcasts to its peers | Prefill, two 23,832-token passes per build | 1,037.6 → 1,085.2 tok/s | +4.6% vs pre-redesign |
| Pack verification inputs once, reuse scratch | Four adaptive workloads | 90.58 → 101.48 tok/s | +12.0% |
| Group recurrent query, key, value and gate projections | Same four workloads with packing | 101.48 → 105.52 tok/s | +4.0% |
| Small transfers for prompt tails plus packing and grouping | 1 to 4 fresh tokens | 19.0–30.8 → 13.6–21.1 ms | 29–33% less time |
| Deterministic sparse selection | Repeated tied scores | 61 changing sets in 288 legacy repeats → 360/360 CPU checks passed | About 0.23 ms extra per layer in the isolated 800k test on card 0 |
| Final verification changes including batched vocabulary argmax | Eight HTTP requests, vision loaded | 91.28 → 107.21–107.62 tok/s | +17.5–17.9% together |
| Native FP32 routing and separate latent projection | 512-token standalone prefill | 1,228.7 → 1,201.2 tok/s | −2.2%, 297 MiB fewer buffers per GPU with MTP |

For an end-to-end comparison, the same uncached 5,132-token synthetic request
with 128 output tokens ran at **29.6 → 115.6–116.1 decode tok/s** and
**1,071.3 → 1,117.5–1,121.9 prefill tok/s** across the original and final
FP16-router builds. The prompt was identical. Generated text changed across
builds, affecting MTP acceptance. Both long-input decode comparisons above
average two passes per build. The early TP2 and TP3 runs used 4,096 and
16,384 tokens of allocated capacity respectively.

| Capacity or memory change | Result |
|---|---|
| Shard 16 query heads 6/5/5 and 4,096 expert channels 1,408/1,344/1,344 | Three GPUs work without peer access. The final configuration reserves 1,048,576 context positions with MTP and vision. |
| Bound TP3 prefill to 512 rows, use three shared transfer slots | 18 MiB pinned prefill staging, down from 192 MiB in the initial four-link design. |
| Reduce host prefix snapshots from 16 to 4 | 75% less snapshot storage at the cost of retaining fewer checkpoints. |
| Distribute Pixtral across 5/13/12 layers and reuse scratch | The 3.38 GB projector fits alongside the language model. Stage transfers use a 4 MiB host buffer. |
| Limit encoded-image cache to eight entries in the launcher | About 289 MiB at full size, 93.75% fewer entries than the 128-entry library default. |
| Original single-sequence scheduling | Superseded by the [TP3 session pool](nemochonk-sessions.md) with up to five streams. |

The early local records are in `build/server*.log`, `build/answers2.json`,
`build/local_answers3.json`, `build/speed-*.log`, and `build/mtp-*.log`.
The later comparisons use `build/packed-ab.log`, `build/live-*.json` and
`build/fidelity.log`. These are local build artifacts. The final router
change has an isolated benchmark only.

## Hardware and live service

- The Intel Xeon E5-2699 v4 has 22 physical cores, 44 logical CPUs, 32 KiB L1 data and 256 KiB L2 per core, and 55 MiB shared L3. The process can use logical CPUs 0–42. Linux exposes one NUMA node.
- The container reports 8 GiB RAM and no swap. A 384 MiB OpenMP array triad measured 11.0, 32.1, 41.8 and 41.7 GB/s at 1, 4, 12 and 22 threads. These are best-of-five logical read/write rates. DIMM population and memory clock were unavailable.
- All three cards identify as Radeon Instinct MI50, Vega 20, device 0x66a3. Each reports 34,342,961,152 bytes of VRAM (32,752 MiB). Card 2's product string says 16 GB despite its reported capacity and observed allocation above 31 GiB.
- Per card, rocminfo reports gfx906, 60 CUs, 4 SIMDs/CU, 64 lanes/wave, 16 KiB L1, 8 MiB L2, 64-byte cache lines, 64 KiB group memory and a 1,730 MHz clock ceiling. HBM ran at 1,000 MHz.
- PCI addresses 10:00.0 and 0d:00.0 (cards 0 and 1) share the PCIe 3.0 ×16 upstream link through 09:00.0. Card 2 (08:00.0) uses a separate ×16 root port. No peer access. The current prefill reduction on card 1 lets the simultaneous transfers on cards 0 and 2 use different upstream links.

Two uncached requests ran on the live 1,048,576-context server with vision and adaptive MTP loaded. The process and sysfs counters were sampled roughly every 90 ms. The CPU column adds user and system time across server threads and includes polling.

| Phase | Tokens | Tokens/s | CPU cores | GPU busy, cards 0 / 1 / 2 |
|---|---:|---:|---:|---|
| Decode after 32 prompt tokens | 320 | 84.6 | 1.67 | 96 / 96 / 96% |
| Prefill | 8,872 | 1,109.1 | 1.78 | 73 / 77 / 63% |
| Decode after 8,872 prompt tokens | 384 | 78.3 | 1.65 | 97 / 96 / 96% |

Short and longer prompts gave 1.74 and 1.69 tokens per round respectively. The two busiest threads accumulated 40 and 108 ms of scheduler delay over the 13.05 s longer request. Busy GPU time includes kernels polling for peers. Prompt content, context and draft acceptance all affect throughput. These measurements cover short to moderate contexts.

## CPU sensitivity

The standalone driver links the service's TP3 objects, with the same context capacity and no vision projector. It counts direct launches and host waits on the scheduler thread. With ROCm tracing paused, each test produced 49 tokens including the first token from prefill. The driver adds a 1 μs busy wait before each direct HIP kernel launch in the middle run. Controls immediately before and after use the same repeated token pattern at adjacent positions near 4,612. Launch and round counts matched within each triplet.

| Draft depth | Rounds | Direct launches | Control mean ms | Delayed ms | Change |
|---|---:|---:|---:|---:|---:|
| Off | 48 | 137,376 | 695.74 | 757.66 | +8.9% |
| 1 | 24 | 71,640 | 457.59 | 457.04 | −0.1% |
| 2 | 16 | 49,776 | 392.43 | 394.06 | +0.4% |
| 3 | 16 | 51,711 | 485.50 | 487.43 | +0.4% |
| Adaptive | 17 | 53,415 | 443.72 | 445.57 | +0.4% |

For adaptive MTP, time inside hipStreamSynchronize fell from about 258 ms to 202 ms as CPU work increased. Most of the extra work overlapped GPU execution. The test measures sensitivity to slower submission. It gives no direct speedup estimate for removing launch overhead. The fixed-depth rankings are specific to a highly repetitive input.

## GPU command trace

rocprofv3 recorded 78,656 dispatches, 113,068 HIP API events and 842 copy records. ROCTx markers separate prefill from decode at the first token callback. Tracing has substantial overhead. For example, single-token sparse decode took 34.9 ms/round with tracing and about 14.5 ms/round with collection paused. Use these traces for attribution, with the live service and paused runs as speed references.

| Prefill window | Wall ms | Time with host copies or bulk reduction active | CPU stream waits | Calls to bulk sum |
|---|---:|---:|---:|---:|
| 512 fresh tokens | 404.5 | 174.3 ms (43.1%) | 306 | 100 |
| 493 fresh after 4,115 cached | 446.0 | 170.8 ms (38.3%) | 303 | 100 |

The percentages use the union of intervals across cards. They include transfers for snapshots and can overlap useful work. Only about 3% of prefill wall time had no traced kernel or copy active anywhere. The first chunk issued 1,926 MiB of explicit CPU↔GPU copies, including approximately 30 MiB of snapshot data. Mapped host reads/writes by the reduction kernel add traffic. Card 1 spent 88.0 ms in the bulk sum alone. The host already delegates the addition to the GPU.

The three-row sparse verification trace contained 9,333 direct launches in three decode rounds. On card 0 the FP16 verification kernel took 29.4 ms of 119.5 ms, including 5.0 ms projecting to vocabulary logits. The host-memory exchange kernel accounted for 20.4%, 18.2% and 6.5% on the three cards. Those intervals include waiting for other cards and are sensitive to profiling overhead.

## Isolated verification experiment

The baseline converts FP32 activations inside each output wave. The candidate packs each input to FP16 once with an existing GPU kernel, then uses the same dot products and reduction order with a loop unrolled twice. Four rows need 24 KiB of packed data. The benchmark rotates through a 96 MiB weight allocation and includes packing in the timed section. Results below are medians of eight runs on card 0. The large case approximates a slice of the output projection.

| Rows | Output width | Current μs | Packed, unroll 2 μs | Kernel speedup |
|---:|---:|---:|---:|---:|
| 2 | 512 | 10.97 | 11.21 | 0.98× |
| 3 | 1,408 | 27.62 | 21.15 | 1.31× |
| 3 | 3,072 | 57.87 | 36.66 | 1.58× |
| 3 | 16,384 | 325.19 | 156.51 | 2.08× |
| 4 | 16,384 | 435.59 | 162.77 | 2.68× |

For three rows and 16,384 outputs, the packed candidate took 152.78–156.51 μs across the three cards. The standalone L2 counters on card 0 for the multiply kernel showed the following.

| Implementation | L2 hits | L2 misses | Hit rate | VGPRs |
|---|---:|---:|---:|---:|
| Current | 5,467,304 | 1,576,808 | 77.6% | 28 |
| Packed, unroll 2 | 1,072,073 | 1,576,359 | 40.5% | 36 |

Total L2 requests fell by 62% while misses stayed almost constant. This explains why optimizing the hit percentage alone would be misleading. These counters exclude the packing kernel. They apply to the isolated multiply, not the entire model.

**Correctness caveat.** Both fully unrolled experimental versions produced intermittent differences on card 0 during testing. The final benchmark exited 2 on card 0 because the unpacked, fully unrolled version differed on one two-row, 512-output run. The cause remains unresolved. The original kernel repeated consistently. The packed, unroll-2 version matched bitwise on 3 cards × 5 output widths × 3 row counts × 32 repeats with one deterministic input pattern. The integrated version received additional randomized and full-model checks below.

## TP3 follow-up measurements

The current build packs 3,072-wide activations into existing GPU scratch with the unroll-2 variant. For one row, only the vocabulary-sized projection and the grouped recurrent mixer use this path. For two through four rows, individual output widths of at least 1,024 qualify. Four recurrent projections share a single pack and one multiply launch. The vocabulary argmax runs one block per row in a single launch. This avoids capturing changing mailbox sequence numbers in a HIP graph. No new permanent weight or activation allocation is required.

### Whole-model comparison

The standalone test loaded the 1,048,576-token engine once and alternated paths. Each adaptive prompt generated 192 tokens. The first token is counted in prefill, leaving 764 timed decode tokens across four prompts. Rates below are tokens/s. All variants used the same ordered selector and batched argmax. The disabled column sets `QZ_NC_PACKED=0`.

| Workload | Disabled | Packing alone | Packing and grouping |
|---|---:|---:|---:|
| Story | 90.7 | 102.0 | 106.1 |
| Code | 95.6 | 107.8 | 111.5 |
| Explanation | 81.1 | 89.7 | 93.6 |
| List | 96.7 | 108.9 | 113.2 |
| Combined, total tokens / total time | 90.58 | 101.48 | 105.52 |
| Separate 16,384-token cached prefix | 74.7 | — | 84.5 |

The full comparison matched greedy output tokens across all tested variants with adaptive and fixed MTP depths, MTP disabled, prompt tails, the 2,048-token sparse threshold, and a cached 16k prefix. The 8,193-token prefill took 7.38 s with packing off and 7.37 s with it on. The one- to four-token prefill cases dropped from 19.0–30.8 ms to 13.6–21.1 ms.

### Live server comparison

Eight synthetic HTTP requests with greedy decoding, adaptive MTP, vision loaded and no cached prompt tokens generated 1,375 timed decode tokens per run. Combined decode rose from 91.28 tokens/s on the original build to 107.21 and 107.62 tokens/s on successive runs of the new build. The code-generation case improved from 103.9 to 123.7 and 124.1 tokens/s. Prefill of 5,132 and 16,022 tokens together took 19.24 s originally and 19.21 s after the change.

The six shorter responses matched the original token IDs. Both sparse responses changed across builds, so the live results include differences in generated content. All eight outputs matched exactly between runs of the new build. The single-image and two-image checks passed. With the server idle afterward, host memory available was 6,420 MiB and the three cards had 724, 646 and 582 MiB free.

### Numerical checks

The integrated projections matched the old FP16 kernels bitwise across 3,072 randomized cases on the three cards. This includes the grouped outputs, a partial final workgroup and FP16 subnormal inputs. The two fully unrolled experiments remain outside the engine.

The first model comparison exposed three output differences at or beyond 2,048 prompt tokens. The legacy sparse selector assigned output slots using shared-memory atomics. On identical inputs its order varied in 263 of 288 repeats across the cards. In 61 repeats even the set of selected keys changed, because tied positions raced for the final slots. These are synthetic stress cases, including all-equal scores.

TP3 now counts winners per wave, assigns disjoint output ranges, and emits in position order above the original 24-bit score cutoff. Positions tied at that cutoff fill the remaining slots in increasing order. This rule also applies with packing disabled. Long generations can differ from older builds. The new selector matched a CPU implementation in 360 checks across the cards.

### Prefill and long contexts

Splitting a 6 MiB reduction into two equal pieces with HIP events took about 2.04 ms versus 2.08 ms for a single transfer in the isolated benchmark. For 1.5 MiB it took 639 μs versus 577 μs. Three- and four-way splits failed to give a consistent win. The production path keeps the large transfers intact and uses the existing GPU exchange mailbox for small vectors up to 12,288 floats. This also helps a final partial chunk after a long cached prefix.

The following are isolated single-layer timings in μs for three verification rows, measured on GPU 1. The benchmark creates random keys directly on the GPU. These numbers exclude the rest of the model.

| Visible keys | Index GEMM | Combine scores | Ordered top-2,048 |
|---:|---:|---:|---:|
| 8,192 | 49 | 9 | 41 |
| 16,384 | 81 | 9 | 70 |
| 65,536 | 146 | 11 | 209 |
| 262,144 | 506 | 19 | 900 |
| 800,000 | 1,475 | 43 | 3,211 |

At 800k, ordered selection alone took about 3.15–3.21 ms per layer on the three cards, compared with 2.92 ms for the original selector on card 0. Near 16k the two implementations were within a few μs. A good target for very long contexts is parallelizing the selector across more workgroups while retaining the same cutoff and deterministic tie handling. No full 800k generation was timed.

See [the test commands](../tests/README.md#tp3-packed-projections) to reproduce the projection checks, full-model comparison and index timings.

### TP3 sparse decode update

On 20 December 2026 the three MI50s ran the extended index benchmark.
The parallel selector distributes both histogram passes across workgroups,
then assigns disjoint offsets for winners and ties in position order. Both
selectors matched the CPU reference on all 360 checks across the cards.
The benchmark also verified exact Q8 scores on quantized synthetic data
with contiguous and shuffled page mappings.

These are median microseconds on card 0 for selection alone on identical
synthetic scores with three rows. The parallel column includes clearing
scratch and building both histograms. Production verification uses FP16
index scoring, while only draft proposals use the Q8 scorer.

| Visible keys | Single workgroup per row | Parallel |
|---:|---:|---:|
| 4,096 | 23.04 | 29.60 |
| 16,384 | 61.60 | 36.32 |
| 65,536 | 208.80 | 67.20 |
| 262,144 | 898.88 | 197.44 |
| 800,000 | 3,151.83 | 534.56 |
| 1,048,576 | 4,124.79 | 714.08 |

The crossover depends on row count and score distribution. The default
switches at 16,384 visible keys during decode. Prefill retains the
single-workgroup selector. These timings exclude the rest of the model.
See [the reproduction commands](../tests/README.md#tp3-mixed-kv-and-sparse-decode).

### Uncached TP3 prefill with the 512K FP16 pool

On 20 December 2026, the 1M configuration with vision loaded, native MTP,
FP32 routing and 524,288 FP16 target KV positions gave the following
medians. Each length had three distinct text inputs with zero cached tokens
after a 512-token warmup. The [test](../tests/README.md#tp3-mixed-kv-and-sparse-decode)
uses the lengths in [upstream PR 48](https://github.com/iacopPBK/gfx906-quartz/pull/48).
Prompt contents and hardware differ.

| Prompt tokens | TP3 prefill ms | TP3 tokens/s | Reported TP4 tokens/s |
|---:|---:|---:|---:|
| 1,847 | 1,662.49 | 1,111 | 3,186 |
| 4,866 | 4,453.01 | 1,093 | 2,676 |

By default TP3 processes 512 tokens per chunk and exchanges FP32 activations through
pinned host memory. TP4 can use larger chunks, direct Q4 transfers overlapping
computation and Q8 dense projections. The shorter prompt fits entirely
within the 2,048-key dense attention window on both systems. Parallel sparse
top-K during decode cannot explain the prefill difference.

### Larger TP3 chunks and overlapping host transfers

On the same machine, `QZ_NC_PREFILL=2048 QZ_NC_OVERLAP=1` divides a large
chunk into two microbatches. The first microbatch records a same-device
event. The host queues independent work on the compute stream before
waiting for the transfer streams. GPU 1 sums FP32 contributions in the
original order. The second microbatch reuses the first's mixer and expert
workspace. The pinned transfer buffer takes 36 MiB.

These are median tokens/s over three uncached text prompts per length and
transfer format. The scheduler and checkpoint cache were enabled, with the
1M context, 512K FP16 pool, vision and MTP loaded. The inputs are synthetic
and vary across runs. Use the [transfer sweep](../tests/README.md#tp3-mixed-kv-and-sparse-decode)
to reproduce the larger chunk rows.

| Prompt | 512 FP32 baseline | 2,048 FP32 | 2,048 FP16 | 2,048 Q8 |
|---:|---:|---:|---:|---:|
| 1,847 | 1,111 | 1,651 | 1,697 | 1,943 |
| 4,866 | 1,093 | 1,529 | 1,589 | 1,760 |

Forcing a 512-token checkpoint at the start of long prompts reduced the
2,048-row FP32 medians to 1,415 and 1,454 tokens/s. The scheduler now
uses the [larger first checkpoint](nemochonk-sessions.md) for long solo
inputs. The earlier exploratory sweep with checkpoints disabled measured
1,459 tokens/s at 1,847 tokens with a single 2,048-row FP32 chunk and
1,684 with overlap. Those two rates are single observations.

The experimental compressed modes publish one contribution per GPU and
sum in rank order on every card. The [fidelity comparison](nemochonk-fidelity.md#tp3-prefill-transfer-comparison)
found some changes in top predictions. A standalone GPU check also found
intermittent data errors on one of the three cards, including in integer
copies. Treat the throughput numbers as timings only.

## TP3 FP32 relay on a split PCIe topology

Two gfx906 cards (logical ranks 0 and 1) shared a PCIe switch with working
bidirectional peer access. Rank 2 had a separate upstream link and no peer
access. The host relay sends 4 KiB stripes through pinned RAM to rank 2,
which sums them on the GPU in rank order and publishes the results. This
lets communication start while the other microbatch is still computing.
The hybrid path instead reduces on rank 1 and exchanges data with rank 0
by writing directly into peer VRAM.

| `QZ_NC_RELAY` | Median prefill (tokens/s) | Retrieval prefill (tokens/s) | Aggregate decode (tokens/s) |
| --- | ---: | ---: | ---: |
| `0` | 1,547.8 | 1,554.8 | 107.9 |
| `host` | 1,823.9 | 1,887.1 | 111.6 |
| `hybrid` | 1,536.0 | 1,588.8 | 111.1 |

These are local measurements with a 32-block relay, NemoChonk Nano 95B A7B MXFP4, native
MTP with Q8 draft scoring, a 1,048,576-token capacity, a shared 524,288-token
FP16 KV pool, vision loaded, overlap and 2,048-token chunks. The
[benchmark](../tests/README.md#tp3-relay-comparison) disabled prompt reuse.
Each mode ran three 4,866-token prefills, one 5,911-token retrieval and
three 160-token generations after warmup. Every generated ID matched
across modes. Decode depends on the prompt and MTP acceptance.

In a separate 12 MiB write test from rank 0, median throughput was
9.76 GB/s to peer VRAM and 14.14 GB/s to pinned RAM. Peer access alone
doesn't predict which route wins on a given machine.

### Tuning chunk size and transfer parallelism

With 2,048-token chunks, reducing the number of concurrent host relay
blocks from 32 to 16 raised prefill from 1,801–1,812 to 1,870 tokens/s
on one repeated 4,866-token prompt. Increasing to 64 blocks dropped it
to 1,585. The host path now uses up to 16 blocks. Hybrid still uses 32.

With prompt checkpoints enabled and 16 blocks, 2,560-token chunks let
the same three 4,866-token prompts finish in two passes. Median prefill
reached 2,001 tokens/s. The third prompt predicted token 34 instead of
1476. The comparison stopped at this mismatch. Treat 2,560 as experimental
when comparing outputs across chunk sizes. A separate 3,072-token
prototype left just 164 MiB free on the tightest GPU after text prefill
with vision loaded, so this size is unavailable in the launcher build.

The final local run used 16 host relay blocks, 2,048-token chunks and
prompt checkpoints enabled. The eight original requests had zero cached
tokens and matched all baseline output IDs. Median prefill was 1,844.9
tokens/s, retrieval prefill was 1,893.9 and aggregate decode was 109.7.
Two subsequent retrieval replays reused all 5,911 input tokens and matched
the uncached result. A 1,540 × 1,540 image encoded successfully with
453 MiB free on the tightest card afterward.

## TP3 decode and sampling

On 20 December 2026 the 95B model ran with the 16-block host relay,
2,048-token chunks, FP32 transfers, 1M capacity, the 512K FP16 pool,
adaptive MTP, and vision loaded. Prompt checkpoints were disabled. A
test build switched kernels between requests, rotating the order across
three 160-token generations. The results count 477 timed tokens per
column. The first token of each generation belongs to prefill.

| Implementation | Greedy tokens/s | Sampled tokens/s |
| --- | ---: | ---: |
| Original | 111.82 | 107.33 |
| Specialized expert selection only | 114.06 | — |
| All three MoE changes | 117.97 | 112.93 |
| MoE changes and batched sampling | 117.97 | 114.90 |

The greedy path skips sampling. Its last two table entries share the
same measurement. Sampled requests used temperature 0.7, top-k 20,
top-p 0.95, min-p 0 and seeds 16, 17 and 18. Token IDs and round counts
matched across implementations within each sampling mode. Individual
rates depend on how many drafts the target accepts.

Separate runs of the original and final launcher libraries yielded
112.30 → 118.08 tokens/s greedy and 107.65 → 114.77 sampled. All
1,188 generated IDs matched across nine requests including warmup,
a longer prompt and a plain decode check. The final run recorded seven
new correctable UMC errors on GPU 0, zero uncorrectable errors and no
listed bad pages. The earlier rotating comparison and the separate
logit check had zero UMC counter increases. Matching outputs on these
inputs do not establish hardware reliability.

`QZ_NC_DECODE_MOE=1` shares FP32 router weights across verification rows,
specializes selection for ten of 512 experts, and divides each expert
down projection between two groups. Each group computes independent
expert contributions. Combining them in the original order preserves
the FP32 accumulation. `QZ_NC_BATCH_SAMPLE=1` collects candidates for
all verification rows in one GPU pass per card. The CPU uses the same
sampling chain and draws only through the first rejected draft.
See the [score comparison](nemochonk-fidelity.md#tp3-decode-comparison)
and [benchmark commands](../tests/README.md#tp3-relay-comparison).

## Reproduce

Run from the repository root with ROCm 7.2.4. The **full trace requires exclusive use of the three GPUs**. Do not launch a second copy of the model alongside the server. Use an empty output directory for each trace. The driver prints counts and timings only. Set `QZ_NC_PACKED=0` for the old projection path. The new selector remains active for TP3.

```bash
make -s -j1 tp3
hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz tests/profile_nemochonk_tp3.cpp -c -o build/profile-tp3.o
hipcc --offload-arch=gfx906 build/profile-tp3.o $(find build/tp3/obj -name '*.o') \
  -Wl,--wrap=hipStreamSynchronize,--wrap=hipLaunchKernel,--wrap=hipMemcpyAsync \
  -lrocblas -lrocprofiler-sdk-roctx -o build/profile-tp3
QZ_TP=3 QZ_LOAD_THREADS=4 QZ_LINK=host /opt/rocm/bin/rocprofv3 \
  --kernel-trace --hip-runtime-trace --memory-copy-trace --marker-trace \
  --output-format csv -d build/roc-full -- build/profile-tp3 \
  ~/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
python3 tests/python/profile_nemochonk_tp3.py build/roc-full
```

The isolated benchmark needs no GGUF. Run on one idle GPU at a time. Its four columns show the current kernel, full unrolling, full unrolling with packing, and packing with unroll 2. Exit status 2 indicates a mismatch in any column. The counters mode samples just two widths and skips timing.

```bash
hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz -Ithird_party \
  -fno-strict-aliasing -DQZ_NC=3 tests/bench_tp3_verify.cpp -o build/bench-verify
HIP_VISIBLE_DEVICES=0 build/bench-verify
/opt/rocm/bin/rocprofv3 --output-format csv -d build/roc-verify \
  --kernel-include-regex 'verify' --pmc L2CacheHit TCC_HIT_sum TCC_MISS_sum \
  -- build/bench-verify counters
```
