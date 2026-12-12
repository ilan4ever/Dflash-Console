"""Engine GPU locks and reserved cards.

* ``gpu_locked`` on an engine: its ``gpu_device`` is never changed by the Console
  itself, and a request naming another GPU is refused.
* ``hardware_settings.reserved_gpu_indices``: cards kept for something else (for
  example dictation). No model over ``RESERVED_MAX_MODEL_GB`` is placed there.
* ``hardware_settings.reserved_allow_server_ids``: engines that may use a
  reserved card anyway, with their own model only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

RESERVED_MAX_MODEL_GB = 1.0


class GpuPlacementRefused(RuntimeError):
    def __init__(self, detail: dict[str, Any]) -> None:
        self.detail = detail
        super().__init__(str(detail.get('message') or 'GPU placement refused'))


def reserved_gpus(hardware: dict[str, Any] | None) -> set[int]:
    out: set[int] = set()
    for item in (hardware or {}).get('reserved_gpu_indices') or []:
        try:
            out.add(int(item))
        except (TypeError, ValueError):
            continue
    return out


def reserved_label(hardware: dict[str, Any] | None) -> str:
    return str((hardware or {}).get('reserved_gpu_label') or '').strip() or 'another app'


def is_locked(server: dict[str, Any] | None) -> bool:
    return bool(server) and server.get('gpu_locked') is True


def _explicit_index(raw: Any) -> int | None:
    text = str(raw if raw is not None else '').strip()
    return int(text) if text.isdigit() else None


def lock_refusal(server: dict[str, Any] | None, requested: Any) -> dict[str, Any] | None:
    """A request for a GPU other than the one a locked engine is pinned to."""
    if requested is None or not is_locked(server):
        return None
    pinned = str(server.get('gpu_device') or 'auto').strip().lower()
    wanted = str(requested).strip().lower()
    if wanted == pinned:
        return None
    name = str(server.get('label') or server.get('id') or 'This engine')
    return {
        'error': 'gpu_locked',
        'server_id': str(server.get('id') or ''),
        'gpu_device': pinned,
        'message': (
            f'{name} is locked to GPU {pinned}; request for GPU {wanted} refused. '
            'Unlock the engine first (gpu_locked: false).'
        ),
    }


def allowed_on_reserved(
    hardware: dict[str, Any] | None,
    server: dict[str, Any] | None,
    model_path: str = '',
) -> bool:
    """A listed engine, loading its own model (not another one through it)."""
    server_id = str((server or {}).get('id') or '').strip()
    if not server_id or server_id not in ((hardware or {}).get('reserved_allow_server_ids') or []):
        return False
    wanted = str(model_path or '').strip()
    if not wanted:
        return True
    own = str(server.get('target_path') or '').strip()
    return bool(own) and Path(wanted).resolve() == Path(own).resolve()


def reserved_refusal(
    hardware: dict[str, Any] | None,
    requested: Any,
    size_gb: float | None,
    server: dict[str, Any] | None = None,
    *,
    model_path: str = '',
) -> dict[str, Any] | None:
    """A large (or unsized) model aimed at a reserved card."""
    index = _explicit_index(requested)
    if index is None or index not in reserved_gpus(hardware):
        return None
    if allowed_on_reserved(hardware, server, model_path):
        return None
    if size_gb is not None and 0 < size_gb <= RESERVED_MAX_MODEL_GB:
        return None
    return {
        'error': 'gpu_reserved',
        'gpu_device': str(index),
        'message': (
            f'GPU {index} is reserved for {reserved_label(hardware)}; models over '
            f'{RESERVED_MAX_MODEL_GB:g} GB are not loaded there.'
        ),
    }


def path_size_gb(path: str) -> float | None:
    from core.memory_guardrails import _path_size_gb

    text = str(path or '').strip()
    if not text or not Path(text).exists():
        return None
    return _path_size_gb(text) or None


def server_model_size_gb(server: dict[str, Any], cfg: dict[str, Any]) -> float | None:
    from core.memory_guardrails import _load_components

    parts = _load_components(server, cfg)
    return (parts['target_gb'] + parts['draft_gb']) or None


def check_engine_patch(
    existing: dict[str, Any],
    patch: dict[str, Any],
    *,
    cfg: dict[str, Any],
) -> None:
    """Raise when a change to a stored engine breaks its lock or a reserved card."""
    if 'gpu_device' not in patch:
        return
    wanted = str(patch.get('gpu_device') or 'auto').strip().lower()
    if wanted == str(existing.get('gpu_device') or 'auto').strip().lower():
        return
    if patch.get('gpu_locked') is not False:
        refusal = lock_refusal(existing, wanted)
        if refusal:
            raise GpuPlacementRefused(refusal)
    hardware = cfg.get('hardware_settings')
    if _explicit_index(wanted) in reserved_gpus(hardware):
        size = server_model_size_gb({**existing, **patch}, cfg)
        refusal = reserved_refusal(hardware, wanted, size, existing)
        if refusal:
            raise GpuPlacementRefused(refusal)


def runtime_gpu_choice(
    cfg: dict[str, Any],
    *,
    requested: str | None,
    configured: str | None,
    model_path: str,
) -> str | None:
    """GPU to hand a non-llama runtime so a large model stays off reserved cards.

    Returns ``requested`` unchanged when nothing is reserved. On ``auto`` it names
    the first free card, because the runtime would otherwise pick on its own.
    """
    hardware = cfg.get('hardware_settings') or {}
    reserved = reserved_gpus(hardware)
    if not reserved:
        return requested
    size = path_size_gb(model_path)
    effective = requested if requested not in (None, '', 'auto') else configured
    if effective not in (None, '', 'auto'):
        refusal = reserved_refusal(hardware, effective, size)
        if refusal:
            raise GpuPlacementRefused(refusal)
        return requested
    if size is not None and size <= RESERVED_MAX_MODEL_GB:
        return requested
    from core.gpu_devices import query_gpu_devices

    enabled = {int(i) for i in hardware.get('enabled_gpu_indices') or []}
    for device in query_gpu_devices():
        index = int(device['index'])
        if index not in reserved and (not enabled or index in enabled):
            return str(index)
    return requested


def hidden_reserved_env(
    hardware: dict[str, Any] | None,
    main_gpu: int,
    split_mode: str,
) -> dict[str, str]:
    """CUDA settings that hide reserved cards from an engine placed elsewhere.

    ``--split-mode none`` alone still opens a CUDA context on every card.
    Empty when nothing applies, including when hiding would renumber ``main_gpu``.
    """
    reserved = reserved_gpus(hardware)
    if not reserved or split_mode != 'none' or main_gpu in reserved:
        return {}
    from core.gpu_devices import query_gpu_devices

    visible = [
        int(device['index']) for device in query_gpu_devices()
        if int(device['index']) not in reserved
    ]
    if main_gpu >= len(visible) or visible[main_gpu] != main_gpu:
        return {}
    return {
        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
        'CUDA_VISIBLE_DEVICES': ','.join(str(index) for index in visible),
    }


def mark_reserved(gpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add ``reserved_for`` to GPU rows shown in the UI and read by other Consoles."""
    from core.config import load_config

    try:
        hardware = load_config().get('hardware_settings') or {}
    except Exception:
        return gpus
    reserved = reserved_gpus(hardware)
    for row in gpus:
        if isinstance(row, dict) and str(row.get('index')) in {str(i) for i in reserved}:
            row['reserved_for'] = reserved_label(hardware)
    return gpus
