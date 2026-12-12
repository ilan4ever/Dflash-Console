# External API reference

DFlash Console exposes two loopback APIs. Use the Console API for lifecycle and
hardware control, and use the OpenAI-compatible gateway for normal AI client
traffic.

```text
Console control API: http://127.0.0.1:8900
OpenAI gateway:      http://127.0.0.1:8001/v1
```

The ports can be changed in `config.json`. Discover the exact ports and every
route at runtime:

```http
GET http://127.0.0.1:8900/api/endpoints
GET http://127.0.0.1:8900/openapi.json
GET http://127.0.0.1:8900/api/docs/catalog
GET http://127.0.0.1:8900/api/gateway
```

`/api/endpoints` includes a `gateway` section, so an external application does
not need to hard-code the gateway port or guess which routes are available.
Swagger is available at `/docs` and the gateway has its own `/openapi.json`.

## Request identity

Send `X-DFlash-Client` on every load, chat, embedding, or runtime request. The
value is shown on the Engines card and in API logs. Optional component headers
are also forwarded:

```http
X-DFlash-Client: MyApp
X-DFlash-Component: myapp.worker
X-DFlash-Role: chat
```

## Sign-in and machine keys

Programs on the same PC (loopback) never authenticate; nothing changes for
them. A request from any other computer must carry one of:

- a machine key: `Authorization: Bearer dfk_…`, created in **Settings → Sign-in &
  keys**. Keys work only on the GPU-sharing routes (health, GPU list, status,
  catalog, load, unload, chat, embeddings, speech, transcription) and on every
  gateway `/v1` route, just like an OpenAI key;
- the owner's browser session cookie, from `POST /api/auth/login`. Every
  POST/PUT/PATCH/DELETE then also needs `X-CSRF-Token` (the `dflash_csrf`
  cookie's value) and a matching `Origin`.

Shutdown, file browsing, config import and export, engine install and
uninstall, and anything that runs a program answer 403 to other computers. The
full table is in `core/access_control.py`; see the security model in
[ARCHITECTURE.md](./ARCHITECTURE.md#security-model).

| Method | Route | Use |
|---|---|---|
| GET | `/login` | Sign-in page |
| GET | `/api/auth/status` | Whether this caller is local, signed in, or must sign in |
| POST | `/api/auth/login` | `{"password": "…"}`; sets the session and CSRF cookies; 429 when locked |
| POST | `/api/auth/logout` | End this browser's session |
| GET | `/api/security` | Password state, signed-in browsers, machine keys (owner only) |
| PUT | `/api/security/password` | Set or change the owner password |
| POST | `/api/security/password/remove` | Remove it (signs every browser out) |
| DELETE | `/api/security/sessions` | Sign out every other browser |
| DELETE | `/api/security/sessions/{session_id}` | Sign out one browser |
| POST | `/api/security/keys` | Create a machine key; the full key is returned only here |
| PATCH | `/api/security/keys/{key_id}` | Rename; "May download models here"; disk limit; reset usage |
| DELETE | `/api/security/keys/{key_id}` | Revoke a key |
| GET | `/api/config/export` | Full config for backup (this PC only) |

## Gateway API: OpenAI-compatible traffic

Base URL: `http://127.0.0.1:8001/v1`

| Method | Route | Use |
|---|---|---|
| GET | `/v1/models` | All public local, runtime, embedding, and configured cloud model IDs |
| POST | `/v1/chat/completions` | Chat; supports streaming SSE and first-request JIT loading |
| POST | `/v1/embeddings` | Embeddings through the configured embedding engine |
| POST | `/v1/audio/speech` | Piper text-to-speech, returns WAV |
| POST | `/v1/audio/transcriptions` | Whisper speech-to-text, multipart `file=audio` |
| GET | `/health` | Gateway and Console liveness |
| GET | `/` | Gateway capabilities and URL hints |

Example chat:

```powershell
$body = @{
  model = 'underdog-saluki-27b-1.0-iq2-mix'
  messages = @(@{ role = 'user'; content = 'Hello' })
  max_tokens = 256
  stream = $false
} | ConvertTo-Json -Depth 8
Invoke-RestMethod http://127.0.0.1:8001/v1/chat/completions `
  -Method Post -ContentType 'application/json' `
  -Headers @{ 'X-DFlash-Client' = 'MyApp' } -Body $body
```

The gateway accepts a configured server ID, canonical model ID, dotted model
ID, hyphenated model ID, or a registered alias. It does not silently substitute
a different selected model. Use `X-DFlash-Strict-Model: 1` when a mismatch must
be rejected with HTTP 409.

## Console control API

Base URL: `http://127.0.0.1:8900`

### Health, discovery, reports, and logs

| Method | Route | Use |
|---|---|---|
| GET | `/api/health` | Version, boot ID, UI URL, setup state |
| GET | `/api/endpoints` | Live Console and gateway route inventory |
| GET | `/api/gateway` | Gateway URL, running state, default server, and route list |
| GET | `/api/system-stats` | CPU, RAM, GPU utilization, and VRAM totals |
| GET | `/api/status/loaded` | Loaded model inventory |
| GET | `/api/status/report` | Full machine/runtime/engine report; `include_external=false` omits external-app scan |
| GET | `/api/gpu/contention` | GPU processes and other-app contention |
| GET | `/api/gpu/budget` | Free VRAM, reserve policy, loaded engines, and guardrail inputs |
| GET | `/api/console/logs?tail=200&errors_only=true` | Structured Console, engine, startup, and API-call logs |
| GET | `/api/diagnostics/bundle?output=json` | Redacted diagnostic bundle |
| GET | `/api/diagnostics/bundle?output=text` | Human-readable diagnostic report |
| POST | `/api/diagnostics/report` | Build a report with `user_note`, `reproduction`, and optional private upload |
| GET | `/api/release-notice` | Newer release notice for cloned/pip installs |

### Engines and model lifecycle

Replace `{server_id}` with the ID returned by `GET /api/servers`.

| Method | Route | Use |
|---|---|---|
| GET | `/api/servers` | All configured engines with status, loaded IDs, GPU, and readiness |
| GET | `/api/servers/{server_id}/status` | One engine status |
| GET | `/api/servers/{server_id}/chat-ready` | Authoritative chat readiness and retry reason |
| GET | `/api/servers/{server_id}/load-plan` | VRAM estimate, already-loaded state, and `unload_first` suggestions |
| PATCH | `/api/servers/{server_id}` | Update port, context, GPU index, load settings, and inference settings |
| POST | `/api/servers/{server_id}/listen` | Start an idle router without loading weights |
| POST | `/api/servers/{server_id}/engine/start` | Alias for `listen` |
| POST | `/api/servers/{server_id}/load` | Load the configured or requested checkpoint |
| POST | `/api/servers/{server_id}/unload` | Unload weights while keeping the listener when supported |
| POST | `/api/servers/{server_id}/start` | Start/load an engine through the generic lifecycle path |
| POST | `/api/servers/{server_id}/stop` | Stop the engine process |
| POST | `/api/servers/{server_id}/engine/stop` | Alias for `stop` |
| POST | `/api/servers/{server_id}/reload` | Stop and restart using saved settings |
| POST | `/api/servers/{server_id}/cancel-inference` | Cancel active inference |
| GET | `/api/servers/{server_id}/inference-stats` | Current/last inference counters |
| GET | `/api/logs/{server_id}?tail=200` | Engine log tail |
| DELETE | `/api/logs/{server_id}` | Clear one engine log |

Load example:

```json
{
  "model_path": "C:\\models\\model.gguf",
  "model_id": "my-model",
  "gpu_device": "auto",
  "context_size": 32768,
  "load_settings": {"gpu_layers": 99, "flash_attention": true},
  "inference_settings": {"temperature": 0.7, "max_tokens": 4096}
}
```

Chat through one engine directly:

```http
POST /api/servers/{server_id}/v1/chat/completions
POST /api/servers/{server_id}/v1/embeddings
POST /api/servers/{server_id}/embed/batch
```

The direct engine chat route performs readiness/JIT loading. Poll
`/api/servers/{server_id}/chat-ready` when an external app wants a progress UI.

### Catalog, files, and downloads

| Method | Route | Use |
|---|---|---|
| GET | `/api/models` | Full local catalog; `source`, `quick`, and `refresh` filters |
| POST | `/api/models/load` | Load a catalog row by `path`, `model_id`, `server_id`, or `runtime_id` |
| POST | `/api/models/auto-register` | Register a discovered model |
| POST | `/api/models/auto-setup` | Register/setup a discovered model stack |
| POST | `/api/models/import-into-console` | Import an external model into Console ownership |
| DELETE | `/api/models/file` | Delete a permitted model file/folder |
| POST | `/api/models/cleanup` | Clean safe stale model artifacts |
| GET | `/api/models/import-progress/{progress_id}` | Import progress |
| GET | `/api/model-libraries/scan` | Scan configured libraries |
| GET | `/api/model-libraries/preview` | Preview a library path |
| GET | `/api/model-libraries/import-plan` | Plan an import |
| POST | `/api/model-libraries/import` | Import a library |
| GET | `/api/fs/browse` | Browse permitted filesystem roots |
| POST | `/api/fs/reveal` | Reveal a permitted path |
| GET | `/api/hf/search` | Search Hugging Face |
| GET | `/api/hf/models/{repo_id}` | Model detail and files |
| GET | `/api/hf/files` | Repository files |
| GET | `/api/hf/readme` | Repository README |
| GET | `/api/hf/repo-sizes` | Repository size estimates |
| GET | `/api/hf/local-match` | Match a Hub model to local files |
| GET | `/api/hf/local-installs` | Local installs for a Hub repository |
| POST | `/api/hf/download` | Start a file/repository download |
| GET | `/api/hf/download/{job_id}` | Download status |
| GET | `/api/hf/downloads` | Current/history downloads |
| POST | `/api/hf/downloads/resume` | Resume pending downloads |
| POST | `/api/hf/downloads/{job_id}/resume` | Resume one job |
| DELETE | `/api/hf/downloads/{job_id}` | Clear one completed job |
| DELETE | `/api/hf/downloads` | Clear completed history |
| POST | `/api/hf/install` | Search/download and optionally load a model |

### Hardware, runtimes, providers, and nodes

| Method | Route | Use |
|---|---|---|
| GET/PATCH | `/api/hardware` | Hardware policy and enabled GPUs |
| GET | `/api/gpu-devices` | Detected GPUs with stable indices |
| GET | `/api/remote-gpus` | Shared GPUs |
| POST | `/api/remote-gpus/load` | Load on a shared GPU |
| GET | `/api/runtimes` | Runtime adapters and health |
| GET | `/api/runtimes/manifests` | Runtime bundle manifests |
| GET | `/api/runtimes/{runtime_id}` | One runtime |
| GET | `/api/runtimes/{runtime_id}/voices` | TTS voices |
| POST | `/api/runtimes/{runtime_id}/install` | Install an on-demand runtime |
| POST | `/api/runtimes/{runtime_id}/uninstall` | Uninstall an on-demand runtime |
| POST | `/api/runtimes/{runtime_id}/load` | Load a runtime |
| POST | `/api/runtimes/{runtime_id}/unload` | Unload a runtime |
| POST | `/api/runtimes/{runtime_id}/start` | Start a runtime |
| POST | `/api/runtimes/{runtime_id}/stop` | Stop a runtime |
| GET | `/api/runtimes/{runtime_id}/logs` | Runtime logs |
| POST | `/api/runtimes/{runtime_id}/v1/audio/speech` | Direct TTS |
| POST | `/api/runtimes/{runtime_id}/v1/audio/transcriptions` | Direct STT |
| GET/PUT/DELETE | `/api/api-providers` | Manage configured external OpenAI-compatible providers |
| POST | `/api/api-providers/fetch-models` | Fetch provider model IDs before saving |
| POST | `/api/api-providers/{provider_id}/test` | Test credentials/base URL |
| GET | `/api/nodes` | Remote Console nodes |
| GET | `/api/nodes/connect/wizard` | Connection wizard defaults |
| POST | `/api/nodes/connect/test` | Test a node connection |
| POST | `/api/nodes/connect/ssh-command` | Build an SSH command |
| POST | `/api/nodes` | Add a node |
| PATCH | `/api/nodes/{node_id}` | Update a node |
| DELETE | `/api/nodes/{node_id}` | Delete a node |
| POST | `/api/nodes/{node_id}/health` | Probe a node |
| POST | `/api/nodes/{node_id}/v1/chat/completions` | Chat on a node's GPU, the node's own apps first (see below) |
| GET | `/api/nodes/{node_id}/v1/models` | Models a remote job can use on the node (OpenAI list) |
| GET | `/api/nodes/{node_id}/health` | Cached node state, one node in the report format (`?fresh=1` checks now) |
| GET | `/api/nodes/report` | Every node: online, GPUs, loaded models, OneVoice busy/idle, queue, today's jobs |

### DFlash stacks and presets

| Method | Route | Use |
|---|---|---|
| GET | `/api/stacks/capable-targets` | Targets that can accept a draft |
| GET | `/api/stacks/preflight` | Validate a target/draft pair |
| GET | `/api/stacks/match` | Match a target to a draft |
| POST | `/api/stacks/find-draft` | Find a compatible draft |
| POST | `/api/stacks/find-and-attach-draft` | Find and attach a draft |
| POST | `/api/stacks/{server_id}/replace-draft` | Replace a server draft |
| POST | `/api/stacks/ensure` | Ensure a server stack |
| GET | `/api/stacks/suggest-port` | Suggest a free engine port |
| GET/POST | `/api/servers/profiles` | Inspect server profiles |
| POST | `/api/servers` | Register a new server profile |
| GET | `/api/presets/export` | Export presets |
| POST | `/api/presets/import` | Import presets |

## Claude-style messages (this PC only)

| Method | Path |
|---|---|
| POST | `/api/servers/{server_id}/v1/messages` and `/v1/messages/count_tokens` |
| POST | `/api/external/launchers/{launcher_id}/v1/messages` and `/v1/messages/count_tokens` |

The body and the JSON or SSE reply pass unchanged to the engine's own
`/v1/messages` (llama-server, Strata). These routes never load a model: they
answer `409 model_not_loaded` with the reason. A llama-server engine needs
`model` to name the loaded model. Request text is not logged.

## Models that share a card

An engine or launcher with `"share_gpu": true` loads only while the card stays
at or under 90 % of its memory, counting what is in use (`vram_need_mib` is the
room it needs); otherwise the load answers `409 vram_budget`. Loading it never
unloads or shrinks another model. The Console itself unloads it after
`idle_unload_minutes` without requests. A Strata launcher may name a
`config_base`, `engine_args`, `lib_dirs`, `gpu_index` and
`reserve_over_used_mib`: its `config` file is then written at every start, with
`--reserve-mib` set to the memory in use at that moment plus that number.

## Borrowing a node's GPU (OneVoice first)

A node is another DFlash Console (for example DEVELOPER with an RTX 4090 D and a
TITAN RTX) that this Console (for example OMAN) sends work to. Setup and the
tunnel are in [NODES.md](NODES.md). Code: `core/node_borrow.py`.

Point any OpenAI client at `http://127.0.0.1:8900/api/nodes/<node_id>/v1`:

- `POST .../chat/completions`: streaming and non-streaming, tools / `tool_calls`,
  images (only on a model with vision). `model` may name a model on the node, or be
  empty / `auto` for the largest loaded model on a GPU that is free. The response
  headers `X-DFlash-Node` and `X-DFlash-Node-Server` say where it ran.
- `GET .../models`: the loaded models (plus TITAN models that may load on demand),
  each with `dflash.server_id`, `gpu_index`, `vision`, `loaded`, `context_size`.

Rules, enforced by the calling Console:

1. **The node's own apps win.** A job starts only while no local client (OneVoice
   Speak/Echo, OneVoice AI, ...) is generating on that engine or on any engine on the
   same GPU, and the GPU is not busy with work outside the Console (load at or above
   `gpu_busy_percent`). Otherwise it waits up to `max_wait_seconds`.
2. **One remote job per node at a time**, the rest wait in a queue.
3. **Long jobs give way.** If a local app starts while a job has run at least
   `preempt_after_seconds`, the job is cancelled (the node stops generating).
4. **Borrow, don't load.** Only loaded engines are used. A model that is not loaded
   is loaded only when its engine is pinned to the node's TITAN and the free VRAM
   there covers it plus `titan_reserve_gb` for OneVoice.
5. **Offline fails fast.** A poller checks every node (15 s online, 30 s offline);
   a request to a node seen offline is refused at once.

Errors are OpenAI-shaped: `{"error": {"code": ..., "type": ..., "message": ...}}`.

| HTTP | `error.code` | Meaning |
|---|---|---|
| 503 | `node_offline` | The node is off or unreachable (`retry_after_seconds`). |
| 503 | `node_busy_local` | The node's own apps kept the GPU busy for `max_wait_seconds`; `onevoice_busy` says if OneVoice was among them. |
| 503 | `node_busy_queue` | Another remote job held the node for `max_wait_seconds`. |
| 503 | `preempted_by_local` | Cancelled mid-answer for a local app (in a stream: a final `data:` error frame). |
| 409 | `no_loaded_model` / `model_not_loaded` | Nothing loaded that fits; `loaded_models` lists what is. |
| 404 | `model_not_found` | No engine on the node for that `model`. |
| 400 | `vision_unsupported` | Images sent to a model without vision. |
| 502 | `node_error` | The node answered with an error or the connection broke. |

Settings: optional `node_borrow` object in `config.json` (all optional):
`poll_seconds` 15, `offline_poll_seconds` 30, `health_timeout_seconds` 6,
`offline_after_failures` 2, `max_wait_seconds` 120, `preempt_after_seconds` 15, `watch_seconds` 2,
`gpu_busy_percent` 80, `allow_remote_load` true, `remote_load_gpu` "titan",
`titan_reserve_gb` 6, `read_timeout_seconds` 600, `client_label`
(default `Remote node: <hostname>`, the name the node's engine cards show).

### `GET /api/nodes/report` (stable, schema 1)

For Nexus and dashboards. Read from the poller's cache, so it answers at once.
New fields may be added; existing ones keep their meaning while `schema` is 1.

```json
{
  "success": true,
  "schema": 1,
  "generated_at": 1796720000.0,
  "client_label": "Remote node: oman-linux",
  "count": 1,
  "nodes": [{
    "id": "developer",
    "label": "DEVELOPER",
    "online": true,
    "status": "online",
    "checked_at": 1796719995.2,
    "last_online_at": 1796719995.2,
    "latency_ms": 41,
    "error": "",
    "remote_version": "0.3.303",
    "gpus": [{
      "index": 0, "name": "NVIDIA GeForce RTX 4090 D", "display_name": "RTX4090",
      "vram_total_gb": 48.0, "vram_used_gb": 22.7, "vram_free_gb": 25.3,
      "load_percent": 4, "local_busy": false
    }],
    "loaded_models": [{
      "server_id": "gemma-31b-it-quant-dflash", "model_id": "gemma-31b-it-quant",
      "label": "Gemma 4 31B", "gpu_index": 0, "vision": true,
      "generating": false, "local_busy": false
    }],
    "onevoice": {"busy": false, "local_busy": false, "state": "idle", "reasons": []},
    "queue": {"length": 0, "waiting": 0, "running": null},
    "today": {
      "date": "2026-12-08", "done": 12, "failed": 0, "preempted": 1,
      "rejected_busy": 2, "rejected_offline": 0,
      "prompt_tokens": 48211, "completion_tokens": 9120, "seconds": 311.4
    }
  }]
}
```

- `status`: `online`, `offline`, `error` (answered but refused, see `error`),
  `disabled`, or `unknown` (not checked yet).
- `onevoice.busy`: a OneVoice client is generating there now. `onevoice.local_busy`
  / `state`: anything local is (remote jobs wait for either).
- `queue.running`: `{server_id, model_id, started_at, elapsed_seconds, stream}` while
  a job runs.
- `today`: counters since local midnight (kept in `logs/node-borrow-stats.json`);
  `seconds` is time spent running jobs.

## GPU/RAM exhaustion behavior

Before loading, Console estimates weights, KV cache, GPU layers, configured
desktop reserve, and currently loaded engines. Use `/api/gpu/budget` and the
server `load-plan` endpoint to show this decision before calling `load`.

When a load cannot fit, the API returns a structured error containing:

```json
{
  "error": "insufficient_vram",
  "message": "...",
  "vram_free_gb": 4.5,
  "gpu_required_gb": 24.0,
  "unload_first": [{"server_id": "...", "label": "..."}],
  "retryable": false
}
```

Console does not kill unrelated applications automatically. An external app can
present `unload_first`, ask the user, unload a Console-owned engine, and retry.
If memory is temporarily busy or a model is still loading, use the readiness
response and retry after the supplied state transition rather than changing the
selected model.

## Error contract

Direct Console routes use FastAPI's standard envelope:

```json
{"detail": {"error": "model_not_loaded", "message": "...", "retryable": true}}
```

The gateway normalizes upstream failures into an OpenAI-shaped envelope:

```json
{
  "error": {
    "message": "Model loading is still in progress",
    "type": "unavailable_error",
    "code": 503,
    "reason": "model_loading",
    "retryable": true
  }
}
```

Typical status meanings:

| Status | Meaning |
|---|---|
| 400 | Invalid request or impossible setting |
| 401 | Another computer without a valid sign-in or machine key (`auth_required`, `invalid_key`, `session_expired`) |
| 403 | Refused for this caller: `local_only`, `key_not_allowed`, `download_not_allowed`, `download_limit`, `not_catalog`, `csrf_failed`, `origin_mismatch` |
| 404 | Unknown model, server, route, or job |
| 409 | Model mismatch, duplicate ownership, or lifecycle conflict |
| 422 | Validation error; fix the request fields |
| 429 | Temporary concurrency/rate limit; retry with backoff |
| 500/502 | Engine/provider failure; inspect `/api/console/logs?errors_only=true` |
| 503 | Not ready, loading, unavailable, or insufficient service capacity; retry only when `retryable=true` |

Never treat a model-not-loaded 400 as a readiness poll. JIT-capable chat routes
wait for the shared load operation; a genuine load failure is returned as a
retryable or terminal structured readiness error.
