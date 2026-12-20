# Claude Code with Quartz

The server serves Anthropic Messages alongside the existing routes. The NemoChonk
preset uses the model ID `nemochonk-nano`; Brave search is off unless explicitly enabled.

## Start the server

Keep two separate credentials. The Quartz key authenticates your clients. Only
the server needs the Brave key. Store each key on the first line of its own
private file, with permissions such as `chmod 600`.

Start the NemoChonk preset on its default loopback address:

```bash
export QZ_API_KEY_FILE="$HOME/.config/quartz/server.key"
./run-nemochonk-tp3.sh /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```

To expose it on another address, pass `--host` and `--port` explicitly. Without
a Quartz key, anyone who can reach the server can run inference and spend enabled
search quota. Brave additionally requires `QZ_WEB_SEARCH=1` and either
`QZ_BRAVE_API_KEY_FILE` or `BRAVE_API_KEY`; no key file is discovered automatically.

In a second terminal, point Claude Code at the server root. The client adds
`/v1/messages` itself. Use the local Quartz credential here.

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8090
export ANTHROPIC_API_KEY="$(head -n 1 "$HOME/.config/quartz/server.key")"
export ANTHROPIC_MODEL=nemochonk-nano
export ANTHROPIC_DEFAULT_HAIKU_MODEL=nemochonk-nano
export CLAUDE_CODE_WEB_SEARCH_MODEL=inherit
claude --model nemochonk-nano
```

Select the model explicitly. Claude Code may warn about an unknown model and assume
a 1M context. If you changed `--max-ctx`, check the [Claude Code context window settings](https://code.claude.com/docs/en/model-config#correct-the-window-for-a-gateway-or-custom-model-id).
Use normal mode for WebSearch. Claude Code 2.1.353 omitted the tool in a test with
`--bare`. This is a local compatibility integration. Anthropic doesn't support
routing Claude Code to third-party models through a gateway.

## Check the protocol

```bash
curl -sS "$ANTHROPIC_BASE_URL/v1/messages" \
  -H "x-api-key: $ANTHROPIC_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model":"nemochonk-nano","max_tokens":1024,"messages":[{"role":"user","content":"Hello"}]}'
```

- `POST /v1/messages` and `POST /v1/messages/count_tokens` accept the Claude Code
  `?beta=true` query. Counting renders the actual local template including tools and
  image expansion. It never runs generation or calls Brave.
- `stream: true` sends named SSE events and periodic pings. Tool arguments are buffered
  until a complete JSON object is available. A truncated call cannot trigger a search.
- Send `anthropic-version` on `GET /v1/models` or `GET /v1/models/nemochonk-nano` for
  Anthropic model metadata. The server accepts `2023-06-01` and `2026-10-21` for
  Messages, defaulting to the former. The latter rejects sampling parameters.
- Supply `system`, user and assistant messages, text, base64 images with a loaded
  projector, and client tools with `input_schema`. Return client tool results in the
  next user message, before any user text, with matching `tool_use_id` values.
  Claude Code performs these actions with its own permissions.
- Messages requires a positive `max_tokens`. Usage counts local input and generated
  tokens. Search continuations share one output budget. The reported input count
  covers the initial prompt.

## Web search

Claude Code handles its own `WebSearch` tool and makes a separate Messages request
with a server tool. Direct clients can include the following field in a Messages
request to offer the same search capability.

```json
{
  "tools": [
    {
      "type": "web_search_20250305",
      "name": "web_search",
      "max_uses": 3,
      "allowed_domains": ["docs.python.org"]
    }
  ]
}
```

Quartz calls Brave only for this declared server tool. It sends the model's query
and optional country. Queries can contain private details from the conversation.
The server filters results locally by host and optional path prefix. Use either
`allowed_domains` or `blocked_domains`. No result URLs are fetched by Quartz.
Treat retrieved content as untrusted and review client tool permissions.

The model sees numbered excerpts and can cite them with `[1]`, `[2]` and so on.
Quartz adds citation blocks for valid references. Results and citations use
opaque local references in `encrypted_content` and `encrypted_index`. They work
only in the same process while the result is among its last 1,024 entries.
Rate limits and upstream failures return a search tool error inside the message.
See [configuration](configuration.md#environment) for budgets and provider settings.

The optional listener on `127.0.0.1:5002` shares the same in-process backend,
credential and rate limit. `GET /health` is open. `GET /stats`, `POST /search`
and `POST /context` accept the Quartz bearer key when configured. Both POST
routes take JSON with `query` and optional `allowed_domains`, `blocked_domains`
and `country`. Each POST can use Brave quota.

```bash
curl -sS http://127.0.0.1:5002/search \
  -H "Authorization: Bearer $ANTHROPIC_API_KEY" \
  -H "Content-Type: application/json" -d '{"query":"Python pathlib documentation"}'
```

## Compatibility limits

This implements a subset of [Messages](https://platform.claude.com/docs/en/api/messages/create)
and [basic web search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool).
Quartz uses local reasoning effort and suppresses private thinking. It cannot
produce Anthropic signatures or restore foreign encrypted reasoning. Cache hints,
thinking budgets, context management and beta headers do not enable hosted
features. Tool selection relies on the model followed by validation. Strict
schema enforcement, hosted safeguards, PDFs, dynamic filtering, server code
execution and other hosted tools are outside this implementation.

The search backend uses [Brave Web Search](https://api-dashboard.search.brave.com/documentation/services/web-search)
by default. The separate `/context` route uses [Brave LLM Context](https://api-dashboard.search.brave.com/app/documentation/llm-context/get-started),
which may require different plan access.
