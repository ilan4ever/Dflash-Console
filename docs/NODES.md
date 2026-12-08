# Nodes: use another PC's GPUs (OneVoice first)

OMAN (always on, 6 GB GPU) runs the local learning loop and other Nexus jobs. It
borrows the big GPUs on DEVELOPER (RTX 4090 D 48 GB + TITAN RTX 24 GB) through
DEVELOPER's DFlash Console. API and rules: [API.md → Borrowing a node's GPU](API.md#borrowing-a-nodes-gpu-onevoice-first).

```
OMAN Console :8900  ──/api/nodes/developer/v1/chat/completions──►  127.0.0.1:18901 (OMAN)
                                                                        │ reverse SSH tunnel (over Tailscale)
                                                                        ▼
                                                     DEVELOPER Console 127.0.0.1:8900 ─► loaded engine (e.g. Gemma :8908)
```

## How the connection works

DEVELOPER's Console listens on 127.0.0.1 only. DEVELOPER opens a **reverse SSH
tunnel** to OMAN, so OMAN's own `127.0.0.1:18901` reaches DEVELOPER's Console. Nothing
is opened to the LAN or the tailnet, and no SSH key is added on DEVELOPER.

- DEVELOPER: `scripts/node-tunnel/node-tunnel.ps1`, started hidden at logon
  (HKCU Run entry "DFlash node tunnel (oman-linux)"), log in
  `%LOCALAPPDATA%\DFlash Console\node-tunnel\tunnel-oman-linux.log`. It reconnects
  every 15 s when the link drops, and frees a stale port on OMAN first.
- OMAN: node `developer`, `base_url` `http://127.0.0.1:18901`.

**At night** DEVELOPER is off: the tunnel is gone, OMAN's poller marks the node
`offline` after two missed checks (under a minute), and requests get `503 node_offline` at once (no hangs).
**In the morning** DEVELOPER logs in, the tunnel comes back, and the next poll (≤ 30 s)
marks the node `online`.

### Install / remove (on DEVELOPER, no admin)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\node-tunnel\Install-NodeTunnel.ps1             # install + start
powershell -ExecutionPolicy Bypass -File scripts\node-tunnel\Install-NodeTunnel.ps1 -Uninstall  # stop + remove
```

### Add the node (on OMAN)

```bash
curl -s -X POST http://127.0.0.1:8900/api/nodes -H 'Content-Type: application/json' \
  -d '{"id": "developer", "label": "DEVELOPER", "base_url": "http://127.0.0.1:18901"}'
```

Check: `curl -s http://127.0.0.1:8900/api/nodes/report | jq '.nodes[0] | {status, onevoice, queue}'`.

## Use it from a job on OMAN

Any OpenAI client, base URL `http://127.0.0.1:8900/api/nodes/developer/v1`:

```bash
curl -s http://127.0.0.1:8900/api/nodes/developer/v1/models
curl -s http://127.0.0.1:8900/api/nodes/developer/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 200}'
```

Handle `503` with `error.code` `node_offline`, `node_busy_local`, `node_busy_queue`
or `preempted_by_local` by retrying later (`retry_after_seconds`) or running the job
locally.

## What "OneVoice first" covers, and what it does not

Covered: OneVoice (and any other local app) requests that go through DEVELOPER's
Console (engine cards show them as active clients), any engine generating on the same
GPU, and heavy GPU load outside the Console (speech) before a job starts.

Not covered: a local app that talks to a llama-server port directly while a remote job
runs on that same engine. Its request waits inside llama-server until the remote job
ends. Keep remote jobs short, or set a lower `preempt_after_seconds`.

## Production as a node (NOT DONE: needs Ilan's OK)

Production is the live trading server (TITAN RTX). Nothing below has been run.
The plan reads only, borrows only the model OneVoice AI already keeps loaded there,
and never loads, downloads or stops anything.

1. **Before anything:** Ilan's OK for each step that touches production. Check the
   trading bot first and after: ports 5007, 5008, 5009, 5010, 8085, 8086 and 27017
   listening and unchanged (`netstat -ano | findstr "5007 5008 5009 5010 8085 8086 27017"`).
   The tunnel never uses or forwards those ports.
2. **Tunnel (on production, as user `Production`, no admin):** copy
   `scripts\node-tunnel\` there and run
   `Install-NodeTunnel.ps1 -SshHost oman-linux -RemotePort 18902`. This needs
   production → OMAN SSH (a key for `ilan@oman-linux`; check with
   `ssh -o BatchMode=yes oman-linux true`). It forwards only OMAN's
   `127.0.0.1:18902` → production `127.0.0.1:8900` (the Console).
3. **Node (on OMAN), read-only borrowing:**
   ```bash
   curl -s -X POST http://127.0.0.1:8900/api/nodes -H 'Content-Type: application/json' \
     -d '{"id": "production", "label": "Production", "base_url": "http://127.0.0.1:18902"}'
   ```
   and in OMAN's `config.json`:
   ```json
   "node_borrow": {"nodes": {"production": {
     "allow_remote_load": false, "preempt_after_seconds": 5, "max_wait_seconds": 30
   }}}
   ```
   `allow_remote_load: false` means a job runs only on a model that is already loaded
   (the Gemma OneVoice AI keeps there); otherwise it gets `model_not_loaded`.
4. **Check:** `GET /api/nodes/report` shows production `online`, its TITAN, the loaded
   Gemma, `onevoice.state`. Send one short chat. Then re-check the Autobot ports.
5. **Undo:** `Install-NodeTunnel.ps1 -SshHost oman-linux -RemotePort 18902 -Uninstall`
   on production, `DELETE /api/nodes/production` on OMAN.
