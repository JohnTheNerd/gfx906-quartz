# NemoChonk TP3 routing and fidelity

Measured on three MI50s with the local Nano 95B-A7B Preview MXFP4 GGUF, ROCm
7.2.4 and host transfers. TP3 uses the original FP32 router by default.
To opt back into fused FP16 prefill, use

```bash
QZ_NC_ROUTER_F32=0 ./run-nemochonk-tp3.sh /path/to/model.gguf
```

The default path uses rocBLAS SGEMM
on the original FP32 router weights and FP32 input for batches of 16 or more
tokens. It computes the latent projection separately in FP16. The weights
already needed for TP3 decode stay in place. The skipped FP16 router copies
and packed router/latent matrices total **297 MiB per card** with MTP loaded,
calculated from their allocated shapes. The audit kept both variants resident
to switch without reloading, so this is a buffer saving, not a measured change
in free VRAM.

## Speed

Each number uses the median time of six warm prefill passes in alternating
order, with recurrent state reset before timing. Timings cover the entire
forward pass through the output head. The standalone engine had 4,096 tokens
of capacity and native MTP enabled. No projector or HTTP service ran in the
benchmark process.

| Tokens starting at position 0 | Fused FP16 tok/s | FP32 router tok/s | Throughput change | Added time |
|---:|---:|---:|---:|---:|
| 512 | 1228.7 | 1201.2 | −2.2% | 9.6 ms |
| 128 | 719.5 | 637.2 | −11.4% | 23.0 ms |
| 32 | 347.5 | 313.7 | −9.7% | 9.9 ms |
| 16 | 213.0 | 186.6 | −12.4% | 10.6 ms |

512 is the maximum TP3 chunk size. The 128-token FP32 timings were noisy,
ranging from 189 to 238 ms. One 2,560-token pass took 2.211 s with the fused
path and 2.258 s with the FP32 router. These timings do not predict the cost
of attention at hundreds of thousands of tokens.

Batches below 16 tokens already use FP32 routing on TP3. With identical inputs
and reset state, every valid logit matched bit for bit at one token and in
four-row MTP verification. Different prefill states can still change generated
tokens and draft acceptance. This check did not measure end-to-end decode speed.

## What changed

For each token and MoE layer, the audit compared both sets of expert IDs
on the same hidden vector on card 0, continuing the pass with the FP32 choice.
The latent input came from the original packed projection throughout this
control. Across 114,688 token-layer decisions, 11,606 (10.12%) changed at
least one expert. Of 1,146,880 selected expert slots, 11,710 (1.02%) were
replaced. Counting changes of order as well gave 38,024 decisions (33.15%).
These are differences in routing, not an error rate on answers.

The reference enabled all three precision changes together. It still uses
the original MXFP4 weights, the engine's mixed-precision trunk and output
head, and the same attention indexer. KL is the average divergence from
the reference distribution to the tested distribution, in nats per token.
NLL is the average negative log probability of the actual next token.
Lower values are better for each metric.

| Mode | Change from FP16 baseline | KL | NLL | Top choice agrees with reference | Correct next tokens |
|---:|---|---:|---:|---:|---:|
| 0 | None | .004787 | 1.94643 | 184/192 | 111/192 |
| 1 | FP32 router, separate latent projection (default) | .003186 | 1.94849 | 185/192 | 111/192 |
| 8 | FP32 router, original packed latent projection | .003833 | 1.95065 | 188/192 | 110/192 |
| 2 | Floating-point expert activations | .004241 | 1.94209 | 187/192 | 113/192 |
| 4 | FP16 attention keys and values | .004592 | 1.95048 | 188/192 | 110/192 |
| 7 | Modes 1, 2 and 4 combined | 0 | 1.94015 | 192/192 | 112/192 |

The test scored 64 fixed positions each from the first 512 tokens of
`docs/architecture.md`, the first 512 tokens of `quartz/tokapi.cpp` and the
last chunk of a 2,560-token pass over the same architecture document. It uses
teacher forcing and the full vocabulary. All modes also got 56/56 on a
separate synthetic last-digit addition task with ten possible answers.
The sample is small and concentrated in one repository. The FP32 option
reduced KL by about 33% while slightly increasing NLL. It showed no clear
task accuracy improvement. Modes 1 and 8 picked different top tokens at
3/192 positions, so splitting the latent computation also affects rounding.

Modes 2, 4, 7 and 8 are offline diagnostics. Mode 2 uses FP32 arithmetic
for both expert projections after the latent projection, changing accumulation
order and avoiding both Q8 activation conversions and FP16 intermediate slot
stores. Its 512-token pass took about 1.26 s. Mode 4 stores an additional
FP16 KV copy and reads that copy with the generic attention kernel. A full
FP16 KV cache would exceed the available VRAM at the live context capacity.
No user requests, prompt logs or network model reads were used.

## Reproduce

Use a free set of three cards. Build serially from the repository root in Bash.
The test loads one model and reuses the same buffers between comparisons.

```bash
make -s -j1 tp3
hipcc -O2 -std=c++17 --offload-arch=gfx906 -fno-strict-aliasing -DQZ_NC=3 \
  -Iquartz -Ithird_party -c tests/fidelity_tp3.cpp -o build/fidelity.o
hipcc --offload-arch=gfx906 build/fidelity.o build/tp3/obj/quartz/{loader,tokapi,core/link}.o \
  build/tp3/obj/third_party/llama-unicode/*.o -lrocblas -o build/fidelity
QZ_TP=3 QZ_LINK=host QZ_LOAD_THREADS=4 QZ_NC_ROUTER_F32=0 QZ_NC_MTP=1 \
  build/fidelity "$HOME/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
```

Each speed line lists chunk length, repetition, baseline seconds and FP32
seconds. For the accuracy table, average the three 64-position reports per
mode and sum the counts. Mode 8 synchronizes to read both sets of expert
IDs and should be excluded from speed comparisons.
