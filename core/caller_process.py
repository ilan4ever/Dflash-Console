"""Which program on this PC sent a request to the Console.

Apps often send the same ``X-DFlash-Client`` name (two OneVoice checkouts both
say "OneVoice AI"), so the name alone cannot tell them apart.  For a loopback
request the TCP table names the process that owns the client end of the
connection; its executable path or command line usually sits in a project
folder such as ``C:\\dev\\OneVoice-AI-NEW``, which tells the copies apart.

Windows only for now (other platforms return an empty identity).  Never raises.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from typing import Any

_IS_WIN = sys.platform == 'win32'
_LOOPBACK = {'127.0.0.1', '::1', 'localhost', '::ffff:127.0.0.1'}
# <drive>:\dev\<project>\...  (also forward slashes)
_PROJECT_RE = re.compile(r'(?i)\b[a-z]:[\\/]+dev[\\/]+([^\\/"\s]+)')
_INFO_CACHE: dict[int, tuple[float, dict[str, str]]] = {}
_INFO_TTL = 600.0
_LOCK = threading.Lock()


def project_from_text(*texts: str) -> str:
    """``C:\\dev\\<project>`` folder named in an exe path or command line."""
    for text in texts:
        match = _PROJECT_RE.search(str(text or ''))
        if match:
            return match.group(1)
    return ''


def _tcp_owner_pid(local_port: int, remote_port: int) -> int | None:
    """PID owning the IPv4 connection 127.0.0.1:local_port -> :remote_port."""
    import ctypes
    from ctypes import wintypes

    iphlp = ctypes.WinDLL('iphlpapi')
    size = wintypes.DWORD(0)
    # AF_INET=2, TCP_TABLE_OWNER_PID_CONNECTIONS=4
    iphlp.GetExtendedTcpTable(None, ctypes.byref(size), False, 2, 4, 0)
    for _ in range(3):
        buf = ctypes.create_string_buffer(size.value + 8192)
        size = wintypes.DWORD(len(buf))
        rc = iphlp.GetExtendedTcpTable(buf, ctypes.byref(size), False, 2, 4, 0)
        if rc == 0:
            break
        if rc != 122:  # ERROR_INSUFFICIENT_BUFFER
            return None
    else:
        return None
    count = ctypes.c_uint32.from_buffer(buf, 0).value
    rows = (ctypes.c_uint32 * (6 * count)).from_buffer(buf, 4)

    def port(raw: int) -> int:
        return ((raw & 0xFF) << 8) | ((raw >> 8) & 0xFF)

    for i in range(count):
        _state, _laddr, lport, _raddr, rport, pid = rows[i * 6:(i + 1) * 6]
        if port(lport) == local_port and port(rport) == remote_port and pid > 0:
            return int(pid)
    return None


def _process_info(pid: int) -> dict[str, str]:
    now = time.time()
    with _LOCK:
        cached = _INFO_CACHE.get(pid)
        if cached and now - cached[0] < _INFO_TTL:
            return cached[1]
    info = {'pid': str(pid), 'process': '', 'project': ''}
    try:
        from core.fast_probe import _PQLI, _k32, _process_command_line, process_image_path

        exe = process_image_path(pid) or ''
        cmd = ''
        handle = _k32.OpenProcess(_PQLI, False, int(pid))
        if handle:
            try:
                cmd = _process_command_line(handle)
            finally:
                _k32.CloseHandle(handle)
        info['process'] = exe.replace('/', '\\').rsplit('\\', 1)[-1]
        info['project'] = project_from_text(exe, cmd)
    except Exception:
        pass
    with _LOCK:
        if len(_INFO_CACHE) > 512:
            _INFO_CACHE.clear()
        _INFO_CACHE[pid] = (now, info)
    return info


def caller_identity(request: Any) -> dict[str, str]:
    """``{'pid', 'process', 'project'}`` of the local program behind *request*.

    Empty strings when the caller is remote, the platform is not Windows, or
    the lookup fails.
    """
    empty = {'pid': '', 'process': '', 'project': ''}
    if not _IS_WIN or request is None:
        return empty
    try:
        client = getattr(request, 'client', None)
        host = str(getattr(client, 'host', '') or '')
        client_port = int(getattr(client, 'port', 0) or 0)
        server = (getattr(request, 'scope', None) or {}).get('server') or ()
        server_port = int(server[1]) if len(server) > 1 else 0
        if host not in _LOOPBACK or client_port <= 0 or server_port <= 0:
            return empty
        pid = _tcp_owner_pid(client_port, server_port)
        return _process_info(pid) if pid else empty
    except Exception:
        return empty
