# Handoff: token usage counter (DFlash Console)

Written 2026-12-04 at the end of a Claude session, for the next agent (Cursor).
Nothing below is committed yet; `git status` shows every file listed here.

## Goal (from Ilan)

One place in DFlash Console that shows how many tokens every app uses:
local models (free) and cloud services (cost / quota), each app with its own
report. Local apps are counted at the gateway or from their logs; cloud apps
from their own logs or from the gateway when their calls pass through it.

## What exists now

### Data sources (Python, `core/`)
| File | What it reads | Notes |
|---|---|---|
| `core/usage_log.py` | Every chat request through the OpenAI gateway (port 8001), appended to `logs/usage.jsonl` when the response finishes | Fields: ts, day, app (client label), model, route (`local`/`external`/`cloud`), target, prompt/cached/completion/total tokens, duration, stream. Rotates at 20 MB x5. Never raises. Handles OpenAI, llama-server and DeepSeek (`prompt_cache_hit_tokens`) usage shapes. |
| `core/claude_code_usage.py` | Claude Code session logs: `~/.claude/projects/*/*.jsonl` (also `$CLAUDE_CONFIG_DIR`) | Read-only. Dedupes repeated message ids. Skips `<synthetic>`. |
| `core/harness_usage.py` | DeepSeek Harness logs: `C:/dev/deepseek-harness/.dsh/sessions/<workspace>/<session>/session.v4.jsonl.zstd` | Files are many concatenated zstd frames: uses `compression.zstd` (Python 3.14) or `zstandard` with `read_across_frames=True`. Caches decoded files by mtime. Providers in `LOCAL_PROVIDERS` (dflash, ...) count as local. ~10 s for 7 days of logs on first read. |
| `core/app_usage.py` | Combines the three into one report per app | An app with its own log source (DeepSeek Harness, Claude Code) is counted only from those logs; its gateway rows are skipped (`LOG_SOURCE_ALIASES`) so nothing is double counted. One failing source goes to `errors`, the rest still render. |

### Gateway hook (`api/gateway.py`)
`_forward_chat` and `_forward_cloud_chat` take `usage_meta={app, model, route, target}`.
Streams pass through `_metered_stream` (keeps only the last 64 KB to find the usage chunk);
non-stream bodies are parsed directly. `request_usage_body` adds
`stream_options.include_usage=true` to streaming requests that did not set it.
All four call sites in `chat_completions` pass `usage_meta` (cloud, runtime, external launcher, local server).

### Endpoints (`api/app.py`, Console port 8900, all local-only in `core/access_control.py`)
- `GET /api/usage?by=app,model,route,day,target&days=7&raw=1` — gateway totals
- `GET /api/usage/claude-code?by=day,model,project&days=30`
- `GET /api/usage/apps?days=7` — one report per app: totals, by_provider, by_model, by_day, kind (local/cloud/mixed), last_seen

### UI (`static/`)
- Sidebar **Token usage** (`data-tab="usage"`, `js/usage-live.js`): local / cloud / Claude Code cards, tables by day, app, model.
- Sidebar **App usage** (`data-tab="apps"`, `js/apps-usage-live.js`): one card per app with kind badge, source, sparkline, provider and model bars.
- `usage` and `apps` added to `validTabs` in `js/dflash-console-ui.js`; styles appended to `css/dflash-console.css` (`.df-usage-*`, `.df-apps-*`).
- Both pages refresh on open, on range change (Today / 7 / 30 / All) and every 30-60 s while visible.

### Tests
`tests/test_usage_log.py`, `tests/test_claude_code_usage.py`, `tests/test_harness_usage.py`,
`tests/test_app_usage.py` (16 tests) plus `tests/test_access_control.py` — all passed.
Run: `pytest tests/test_usage_log.py tests/test_claude_code_usage.py tests/test_harness_usage.py tests/test_app_usage.py tests/test_access_control.py`.
(`tests/test_gateway_routing.py` fails only on Linux because it creates `C:\` paths; unrelated.)

## Status

- Gateway logging and `/api/usage` are live (Console restarted from this folder at 05:47 UTC).
- `/api/usage/claude-code`, `/api/usage/apps` and both pages need **one more Console restart**: `restart-console.cmd` (runs `run.ps1 -Restart`).
- Real-data check (7 days): DeepSeek Harness 117 requests, 3.76M tokens: 3.73M local via DFlash, 30K cloud (deepseek-official). Claude Code could not be previewed from the sandbox; it reads `~/.claude` when the Console runs on Windows.
- `logs/gateway-access.log` stopped being written on 2026-10-31 (route logging at request time, `status=0 ms=0`); not investigated, `usage.jsonl` replaces it for tokens.

## Next steps (suggested)

1. Restart the Console, open both pages, check numbers against `logs/usage.jsonl` and a harness session.
2. Point every app that calls a cloud API at the gateway (`http://127.0.0.1:8001/v1`) so its cloud calls are counted, or add a log reader for it like `harness_usage.py`.
3. Map more apps: Autobot (uses `local-dflash` at 8001 by default, will show as a gateway app), OneVoice, Cursor, Colibri, OmniRoute. Give each a stable `X-DFlash-Client` header so its card has a clear name.
4. Optional: cost estimates per cloud model, daily budget alerts, CSV export.
5. Commit on a branch (AGENTS.md: inspect before changing, run tests, explain changes).

## Related work in the same session (DeepSeek Harness, `C:\dev\deepseek-harness`)

All fork-owned add-ons, mounted in `.dsh/profiles/web/cordis.patch.yml` (backup: `cordis.patch.yml.bak-before-full-access-grant`):
- `extensions/light-mode/` — `/light on|off`, hides 29 rarely used tools and adds `load_tools`. A/B on Strata: 31% smaller requests, same answers. Currently **off** (`.dsh/light-mode.json`).
- `extensions/full-access-grant/` — when the user approves a full-access escalation, the session preset switches to `danger-full-access` (dropdown shows it).
- `Mobile_app/apps/android-companion/src/server.ts` — the companion's `executionPolicy: allow` no longer auto-approves full-access escalations (root cause of 12 ms auto-approvals).
- Known issue: the Windows sandbox fails `SetNamedSecurityInfoW (5)` on `C:\dev\<workspace>`; fix with the harness skill `diagnose-windows-sandbox-acl` (needs Ilan's approval, changes folder permissions).
