# SpecProxy

Speculative tool execution for any MCP agent. A proxy that sits between an MCP client (Claude Code,
Cursor, Antigravity) and upstream MCP servers, forwards every call unchanged, and (in `on` mode) runs the
agent's *likely next read-only calls* during its think gap, serving them instantly if guessed right.
Lossless by construction: deny-by-default eligibility, exact-match cache, invalidation on any write.

Status: M0-M2 (pass-through proxy, ledger, `analyze`). Cache/speculation/predictors/dashboard are not built yet.

## Setup
```
uv sync
uv run pytest -q
cp examples/specproxy.example.yaml specproxy.yaml   # edit upstreams
```

## Register with a client
The proxy speaks MCP over stdio: `specproxy serve -c <config>`. Tools from all upstreams appear under one server.

**Claude Code** (syntax checked against `claude mcp add --help`, v2.1):
```
claude mcp add specproxy -- uv --directory D:\dev\specproxy run specproxy serve -c D:\dev\specproxy\specproxy.yaml
```
Add `-s user` for all projects (default scope is `local`). Tools show up as `mcp__specproxy__<tool>`.
Remove the original upstream servers from the client so the agent only uses the proxy.

**Generic JSON (Cursor `mcp.json`, Antigravity MCP config, Claude Desktop):**
```json
{
  "mcpServers": {
    "specproxy": {
      "command": "uv",
      "args": ["--directory", "D:\dev\specproxy", "run", "specproxy", "serve", "-c", "D:\dev\specproxy\specproxy.yaml"]
    }
  }
}
```
(Exact file location/key names vary per client; I only verified the Claude Code CLI syntax.)

## Record and analyse
Run in `mode: off` to record a ledger to `<ledger_dir>/ledger-<timestamp>.jsonl` (git-ignored, secrets redacted), then:
```
uv run specproxy analyze data/ledger-20260101-120000.jsonl
```
Prints calls, tool time, think gaps and the **oracle ceiling**, the sum over calls of
`min(think_gap, tool_duration)`: the most time perfect speculation could save.
