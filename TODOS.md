# TODOS

## P2: Adaptive Rate Limit Detection
**What:** When the LLM limiter is set too high and 429s still occur, automatically lower the RPM and persist the learned limit.
**Why:** Makes the system zero-config for any DeepSeek plan tier instead of requiring manual tuning.
**Depends on:** Rate limiter (shipped).
**Effort:** M

## P3: Multi-Process Rate Limit Coordination via Valkey
**What:** Use the existing Valkey/Redis instance for shared rate limit counters across processes.
**Why:** If MCP server and CLI extract_runner run simultaneously, they each use full RPM budget, doubling actual load. Shared counters in Valkey would coordinate.
**Depends on:** Rate limiter (shipped) + multi-process usage pattern emerging.
**Effort:** M
