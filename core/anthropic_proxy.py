"""Pass Claude-style ``/v1/messages`` calls to an engine's own endpoint.

The body and the reply (JSON or SSE) go through byte for byte. These routes
never load a model, and nothing here logs request text.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Callable, Mapping

import httpx
from fastapi import HTTPException, Request
from starlette.responses import Response, StreamingResponse

from core.shared_card import loaded_model_ids

_FORWARDED_HEADERS = ('content-type', 'accept', 'anthropic-version', 'anthropic-beta')


def is_sleeping(api_url: str, model: str) -> bool:
    """llama-server dropped the weights after its idle time; a call would reload them."""
    from core.runtime import api_base_url

    query = urllib.parse.urlencode({'model': model, 'autoload': 'false'})
    try:
        with urllib.request.urlopen(f'{api_base_url(api_url)}/props?{query}', timeout=2.5) as response:
            return json.loads(response.read().decode('utf-8', 'replace')).get('is_sleeping') is True
    except Exception:
        return False


def not_loaded_reason(server: Mapping[str, Any], body: bytes) -> str:
    """Why forwarding this call would load a model, or '' when it would not."""
    label = str(server.get('label') or server.get('id') or 'This engine')
    api_url = str(server.get('api_url') or '')
    how = f"Load it first (POST /api/servers/{server.get('id')}/load); this route never loads."
    loaded = loaded_model_ids(api_url)
    if not loaded:
        return f'{label} has no model loaded. {how}'
    try:
        requested = str(json.loads(body).get('model') or '').strip()
    except (ValueError, AttributeError):
        requested = ''
    if requested and requested not in loaded:
        return f"{label} has '{loaded[0]}' loaded, not '{requested[:80]}'. Name the loaded model."
    if is_sleeping(api_url, requested or loaded[0]):
        return f'{label} unloaded its model after being idle. {how}'
    return ''


async def forward(request: Request, url: str, body: bytes, *, on_close: Callable[[], None]) -> Response:
    """POST ``body`` to ``url`` and relay the reply; ``on_close`` runs once when it ends."""
    if request.url.query:
        url = f'{url}?{request.url.query}'
    headers = {name: request.headers[name] for name in _FORWARDED_HEADERS if name in request.headers}
    headers['accept-encoding'] = 'identity'
    client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0), trust_env=False)

    async def close(upstream: httpx.Response | None) -> None:
        try:
            if upstream is not None:
                await upstream.aclose()
            await client.aclose()
        finally:
            on_close()

    try:
        upstream = await client.send(
            client.build_request('POST', url, content=body, headers=headers), stream=True,
        )
    except BaseException as exc:
        await close(None)
        if isinstance(exc, httpx.HTTPError):
            raise HTTPException(status_code=502, detail=f'the engine did not answer ({type(exc).__name__})') from exc
        raise

    content_type = upstream.headers.get('content-type') or 'application/json'
    if not content_type.startswith('text/event-stream'):
        try:
            data = await upstream.aread()
        finally:
            await close(upstream)
        return Response(content=data, status_code=upstream.status_code, headers={'content-type': content_type})

    async def relay():
        try:
            async for chunk in upstream.aiter_raw():
                # Caller gone: closing the upstream stops the generation.
                if await request.is_disconnected():
                    break
                yield chunk
        finally:
            await close(upstream)

    return StreamingResponse(
        relay(),
        status_code=upstream.status_code,
        headers={'content-type': content_type, 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )
