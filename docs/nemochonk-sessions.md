# NemoChonk TP3 sessions

The default pool holds **1,048,576 tokens across up to five running requests**.
One request can use all of it. Each request must fit its own prompt, image
rows and requested generation in that window. There is no fixed per-user
partition. The Python server submits independent requests to the scheduler,
so the normal chat and completions APIs need no batch parameter.

## Scheduling

The engine admits requests in arrival order. Admission reserves the rendered
prompt plus up to 512 initial output tokens, rounded to whole 512-row pages.
It checks physical space before taking a request off the queue. Five independent
150,000-token inputs use 1,465 pages just for input. With the full initial
output allowances they reserve 1,470 of 2,048 pages, leaving 295,936 rows
for further growth. Two 800,000-token inputs cannot run together. The second
stays queued. A full pool of inactive checkpoints can be reclaimed for a
single large request.

The engine thread alternates one prefill chunk with a decode round for streams
ready to generate. New streams can join between rounds. Each GPU keeps five
independent recurrent states. Multiple ready streams share the recurrent
projections, feed-forward and expert calculations, reductions and vocabulary
projection. Indexed attention uses each stream's own positions and keys.
The single ready stream path uses native adaptive MTP. A multi-stream pass
predicts one target token per stream and maintains the MTP history for when
one stream remains. An image request can run with text requests. The server
serializes access to the shared image encoder and image input buffer.

If simultaneous outputs exhaust all pages, the newest stream yields. It
returns to the front of the queue with its emitted tokens accounted for.
The remaining streams drain before admission resumes. If the checkpoint is
evicted, the continuation recomputes its prefix. Prefill and decode times
include interleaved work. Large concurrent prompts can substantially increase
time to first token and gaps between tokens. Allow for this in client timeouts.

## Reuse and eviction

The design follows the block mapping and sharing ideas in the
[PagedAttention paper](https://arxiv.org/abs/2309.06180) and
[vLLM prefix cache](https://docs.vllm.ai/en/latest/design/prefix_caching/).
TP3 also needs the 32 recurrent layers and the shifted MTP hidden state.
It restores the deepest checkpoint with an exactly matching sequence of
token and image keys. A checkpoint includes the predicted next token, so a
repeat can reuse the entire prompt. Reuse is content-based across requests
to the same engine. Session IDs do not provide cache isolation.

The engine saves up to 24 recent checkpoints, including prompt and decode
boundaries and selected chunk ends at 512, 8,192 and 65,536 when reached.
With a larger `QZ_NC_PREFILL`, a long solo prompt uses the configured chunk
limit for its first checkpoint. Prompts shorter than 1,024 tokens still
stop at 512. This can reduce reuse for sessions sharing only a short prefix.
The scheduler limits prefill to 512 rows per turn alongside active decode
and stops early at agreed fork positions for simultaneous prompts.
A shorter shared prefix without a matching checkpoint can still miss.
When cold prompts enter together, a follower can wait for a matching chunk
boundary in the first prompt and reuse its state. Completed pages are shared.
Each branch keeps its own final writable page because the MTP block writes
one position behind the main model. The sparse indexer uses fixed logical
tiles of up to 98,304 rows to keep rocBLAS matrix dimensions independent of
physical fragmentation. It reads contiguous tiles directly and gathers
fragmented tiles into an existing 24 MiB GPU buffer. Top-k selection uses
logical positions.

Each checkpoint needs about 30.22 MiB of recurrent and MTP state plus its
token keys. The host budget defaults to 4,096 MiB for these data and evicted
pages together. It grows on demand. A spilled page saves the exact bytes
from all three cards. With MTP and Q8 draft scoring, each 512-position
page uses about 10.05 MiB for Q8 target KV or 15.96 MiB for FP16 target KV. The engine reclaims
inactive pages starting at the least recently used checkpoint. Under memory
pressure it drops checkpoints. It checks Linux MemAvailable before growing
this cache to leave 1,536 MiB of headroom. This check concerns optional
cache allocations only. Other processes and request buffers can still consume
memory. Restarting the process clears the cache.

## Mixed precision KV

```bash
QZ_NC_FP16_KV=524288 ./run-nemochonk-tp3.sh /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```

A fresh solo request uses FP16 for the first 524,288 positions and Q8 for
the remainder of the 1,048,576-token window. This includes generated tokens.
The engine allocates each target KV row in one format. It keeps the draft
block’s KV in Q8 and the eight target blocks’ index keys in FP16 throughout.
The draft vocabulary projection has its own independent `QZ_NC_MTP_Q8_HEAD` switch.

The FP16 capacity is shared. Each request prefers FP16 for its initial pages,
then Q8. If other streams occupy the preferred pool, a new page can use the
other format. Existing pages retain their precision on forks and reloads.
When the matching pool cannot accommodate a cached prefix or a private
writable tail, the scheduler can recompute a prefix. Different allocation
patterns can change model output. Set `QZ_NC_FP16_KV=0` to use Q8 everywhere
for target KV.

At 1M capacity the 512K FP16 pool adds 2,016 MiB per card for the eight
target layers. Keeping one index format per layer saves 1,312 MiB compared
with the old dual-index allocation when using Q8 draft scores. The engine also
limits index scratch to 128 MiB with an FP16 pool, down from 512 MiB, and
sizes expert scratch to each card’s actual shard. Leave room for image
embeddings and other processes. Reduce the FP16 pool if memory is tight.

## Monitoring

`GET /stats` reports `queued`, `live.running`, `ctx.kv_resident` and
`ctx.sessions`. The session counters contain no prompt content or token IDs.

| Field in `ctx.sessions` | Meaning |
|---|---|
| `max_streams`, `page_tokens` | Admission limit and page size |
| `active_pages`, `shared_pages` | Unique pages allocated to active streams and the subset shared by multiple active streams |
| `checkpoints` | Saved recurrent states, including multiple positions of a conversation |
| `host_bytes`, `host_budget_bytes` | Checkpoint and spill payload bytes and their configured budget |
| `prefill_tokens` | Total rows actually processed in prefill since startup |
| `batch_rounds`, `batch_tokens`, `peak_batch` | Multi-stream target passes, their total rows and largest observed decode width |
| `preemptions`, `spill_pages`, `reload_pages` | Cumulative yields for capacity, GPU pages saved to RAM and pages restored |

During a test, increases in `batch_rounds` confirm actual batched decode.
`live.running` includes prompt processing. `ctx.kv_resident` includes inactive
GPU pages and reservations. `ctx.used` sums logical request lengths, which can
include queued work and count shared prefixes more than once. For an individual
request use `timings.cache_n` or `usage.prompt_tokens_details.cached_tokens`.

## Measurements on three MI50s

With the projector loaded and native MTP enabled, five independent synthetic
150,000-token prompts finished cold prefill in 792.7 to 795.3 seconds from
admission. Combined throughput was about 943 input tokens/s. Each request
generated 24 tokens. The engine ran 25 shared decode passes covering 113
target rows, with peak width five. No pages spilled and no requests had to
pause. The final 24 checkpoints used 739 MiB of host cache payload.
Replaying the prompts one at a time gave five full
150,000-token hits with about 5 ms of engine prefill per hit. All 120 output
tokens matched their respective batched runs. Minimum observed Linux
MemAvailable was 5,793 MiB. These are direct engine measurements. They
exclude HTTP, tokenization and model startup.

In a 16,384-token pool, two 7,680-token inputs grew beyond their combined
output allowance. The second request paused after 513 output tokens and
resumed to finish all 531. Its output exactly matched both a cached solo
replay and an independent cold replay after checkpoint eviction. The
16k suite also exercised image changes, cancellation and a cold prefix
shared between two requests. The minimum observed MemAvailable was 5,097 MiB.

During development, splitting rocBLAS work at physical page boundaries gave
a cold replay that diverged at output token 57. The logical tiles above
fixed that regression in this test. This comparison covers synthetic greedy
generations and does not establish bitwise equality for every input.

The 1M admission test reserved all 2,048 pages for a 1,048,575-token input
and one output token. The second request waited and then completed after
cancellation of the first. This test checks reservation and queueing only.

## Offline verification

With the GPUs free, build serially and run the synthetic checks from the
repository root. The 16k test forces page eviction and continuation without
needing long inputs. The 1M test checks admission of a window-filling request
and cancels it after reservation. The large run processes five full prompts
and checks their replays.

```bash
make -s -j1 tp3
g++ -std=c++17 -O2 -Iquartz tests/nemochonk_sessions.cpp -Lbuild/tp3 -lquartz -o build/test-sessions
export QZ_TP=3 QZ_LINK=host QZ_LOAD_THREADS=4 QZ_IMG_CACHE=8
export LD_LIBRARY_PATH="$PWD/build/tp3:${LD_LIBRARY_PATH:-}"
model="$HOME/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
vision="$HOME/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
build/test-sessions "$model" 16384 "$vision"
build/test-sessions "$model" 1048576 "$vision"
QZ_TEST_LARGE=1 build/test-sessions "$model" 1048576 "$vision"
```
