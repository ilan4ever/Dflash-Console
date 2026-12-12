# Engine locks and reserved cards

- `gpu_locked` (per engine): the Console never changes that engine's `gpu_device`, and refuses a request naming another GPU.
- `hardware_settings.reserved_gpu_indices`: cards kept for something else. No model over 1 GB is placed there.
- `hardware_settings.reserved_allow_server_ids`: engines that may use a reserved card anyway. It covers only the listed engine loading its own `target_path`; another model sent through that engine is still refused. Changing this list alone reloads nothing.

The Console's OpenAI chat route loads an engine that is on when a request arrives. A listed engine pinned to a reserved card can therefore be loaded there by any such request, not only by an explicit load. The Claude-style `/v1/messages` route never loads.

## Current exception on DEVELOPER

Ilan, 12 December 2026, 17:32 (IST): `nexus-qwen38-rco` (port 8912) may run on GPU 1, the TITAN that is otherwise reserved for dictation, **only while he is near the PC**. When he goes out, this is decided again. GPU 1 stays reserved for every other model.

To start it on GPU 1, stop first, then load:

1. `POST /api/servers/nexus-qwen38-rco/stop` (removes the idle router; no model is in it)
2. `POST /api/servers/nexus-qwen38-rco/load` (starts a new router on GPU 1 and loads the model)

A load reuses a router that is already running and does not compare its GPU, so a bare `load` after the GPU setting changed can put the model on the old card.

A `share_gpu` engine is a deliberate second copy of a model file: the Console's start-up duplicate checks leave it alone.

To end the exception:

1. Unload the engine: `POST /api/servers/nexus-qwen38-rco/unload`
2. `PATCH /api/servers/nexus-qwen38-rco` with `{"gpu_device": "0", "gpu_locked": false}`, then with `{"gpu_locked": true}`
3. `PATCH /api/hardware` with `{"reserved_allow_server_ids": []}`
