# Diagnosing repeated NemoChonk answers

For a tool-using client, capture the request immediately **after** a tool result.
The visible transcript can combine several generations. Each one may have ended
normally at EOS. Preserve the system messages, assistant text, tool calls and
results in their original order. Keep private request JSON outside the repository.

## Compare launches

The NemoChonk preset enables sampling and native chat history by default, including
in baseline mode. Set either switch to zero to isolate its effect.
With the GPUs free, run one configuration at a time. Repeat the same OpenAI
chat in a new conversation. Keep the client, prompt, tools, reasoning effort,
and output budget constant. Replace `$MODEL` with the model GGUF path:

```bash
MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
./run-nemochonk-tp3.sh "$MODEL"
QZ_NC_BASELINE=1 ./run-nemochonk-tp3.sh "$MODEL"
QZ_NC_BASELINE=1 QZ_NC_SAMPLING=0 ./run-nemochonk-tp3.sh "$MODEL"
QZ_NC_BASELINE=1 QZ_NC_NATIVE_TURNS=0 ./run-nemochonk-tp3.sh "$MODEL"
```

The baseline runs one sequence through the older contiguous path. It disables
native multi-token prediction (MTP), fast decode, packed projections, the
host mailbox, saved prefix states and Python token reuse. It keeps FP32 routing,
the model weights, Q8 KV storage, sparse attention and the usual EOS and output
limits. It can be substantially slower. Explicit environment overrides win.

The Nano template can group adjacent assistant messages itself. When a client
splits narration from a tool call, the older role repair can insert blank user
turns between calls. If a user immediately follows a tool result it can also
insert a blank assistant and EOS. Compare native rendering separately.
With narration and tool calls in a single assistant message the prompts can
already be identical.

## Replay one chat offline

Use the same Python environment as the server with Jinja2 installed. This
loads the model five times in succession, or six with a previous request.
It requires exclusive GPU access. It does not connect to a server or run tools.

```bash
make -j1 tp3
model="$HOME/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
python3 tests/python/check_nemochonk_quality.py "$model" chat.json --native-turns
python3 tests/python/check_nemochonk_quality.py "$model" chat.json --prime previous.json --seed 42
```

Supply text-only OpenAI chat completion request bodies. The runner uses the
non-streaming handler, respects EOS, and limits each test generation to
`--tokens` (default 1024). This budget only applies to the runner. It reports
counts and zero-based token differences. No prompt, response text or token IDs
are printed. With `--seed`, use a positive temperature and top-k of 2 through
64. Otherwise the runner forces greedy decoding.

| Row | Change relative to the previous standard row |
|---|---|
| solo | Contiguous baseline |
| native-turns | Optional separate comparison against solo, then revert the rendering change |
| paged | Page pool with one active sequence and no retained checkpoints |
| fast | Fast decode and host exchange |
| mtp | Adaptive MTP without packed verification |
| packed | Packed verification and grouped projections |
| checkpoints | With a previous request, warm the native cache without Python token reuse |
| primed or cold | Enable Python reuse and checkpoints in a fresh worker, optionally replay the previous request first |
| repeat | Replay the target in that same worker |

A first difference locates a change in generation. Small numerical changes can
alter a close decision, so inspect answer quality separately before attributing
a regression. Check the cached token count to confirm reuse. The repeated-tail
check looks for at least four consecutive copies spanning 32 or more tokens
with a period up to 256. It misses paraphrases across tool calls. Check
`finish`, `calls`, `answer_chars` and `reasoning_chars` for those cases.

## Experimental sampling

With `QZ_NC_SAMPLING=1`, TP3 merges target candidates from all three cards.
The existing Quartz sampler applies top-k, top-p, min-p and temperature.
A fixed seed keys each draw by token position. MTP drafts stay greedy and
are accepted only when they agree with the target draw. Greedy requests
still use the argmax. Repetition and frequency penalties remain unsupported.

A saved checkpoint contains only the greedy next token. Sampled requests
therefore reuse strictly shorter prefixes and compute their own final logits.
This can add prefill work. Target candidate extraction also adds GPU work
and host transfers. Run the [session tests](nemochonk-sessions.md#offline-verification)
with `QZ_NC_SAMPLING=1` to check seeded replay and greedy cache isolation.
