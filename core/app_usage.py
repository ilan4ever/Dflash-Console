"""One token-usage report per app, from whichever source knows that app best.

Sources:
- ``gateway``: requests through this Console's OpenAI gateway, attributed by the
  calling app's client label (``logs/usage.jsonl``).
- ``claude-code``: Claude Code's own session logs on this PC (cloud, Anthropic).
- ``deepseek-harness``: the harness's own session logs, which also cover the
  calls it sends straight to cloud APIs.

An app with its own log source is reported from that source only, and its
gateway rows are skipped, so nothing is counted twice.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

TOKEN_FIELDS = ('prompt_tokens', 'cached_tokens', 'completion_tokens', 'total_tokens')
HARNESS_APP = 'DeepSeek Harness'
CLAUDE_APP = 'Claude Code'
# Gateway client labels that mean the same app as a log source.
LOG_SOURCE_ALIASES = {HARNESS_APP: {'deepseek harness', 'dsh', 'deepseek-harness'}}


def _blank() -> dict[str, Any]:
    return {'requests': 0, **{f: 0 for f in TOKEN_FIELDS}}


def _add(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    bucket['requests'] += 1
    for f in TOKEN_FIELDS:
        bucket[f] += int(row.get(f) or 0)


def build_report(app: str, source: str, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Totals plus provider and model breakdowns for one app's rows."""
    totals = _blank()
    providers: dict[tuple[str, str], dict[str, Any]] = {}
    models: dict[tuple[str, str], dict[str, Any]] = {}
    days: dict[str, dict[str, Any]] = {}
    last = 0.0
    for row in rows:
        _add(totals, row)
        prov = str(row.get('provider') or row.get('target') or row.get('route') or '')
        route = str(row.get('route') or '')
        _add(providers.setdefault((prov, route), {'provider': prov, 'route': route, **_blank()}), row)
        _add(models.setdefault((str(row.get('model') or ''), route), {'model': str(row.get('model') or ''), 'route': route, **_blank()}), row)
        _add(days.setdefault(str(row.get('day') or ''), {'day': str(row.get('day') or ''), **_blank()}), row)
        last = max(last, float(row.get('ts') or 0))
    routes = {k[1] for k in providers}
    kind = 'mixed' if {'local', 'cloud'} <= routes or ('external' in routes and 'cloud' in routes) else (
        'cloud' if routes == {'cloud'} else 'local')
    order = lambda d: sorted(d.values(), key=lambda b: b['total_tokens'], reverse=True)  # noqa: E731
    return {
        'app': app, 'source': source, 'kind': kind if totals['requests'] else 'none',
        'totals': totals, 'by_provider': order(providers), 'by_model': order(models)[:12],
        'by_day': sorted(days.values(), key=lambda b: b['day']), 'last_seen': last or None,
    }


def claude_rows(rows: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    """Claude Code rows in the common token shape."""
    for r in rows:
        prompt = r['input_tokens'] + r['cache_creation_input_tokens'] + r['cache_read_input_tokens']
        yield {
            'ts': r.get('ts'), 'day': r.get('day'), 'model': r.get('model'), 'provider': 'anthropic', 'route': 'cloud',
            'entrypoint': r.get('entrypoint', ''),
            'prompt_tokens': prompt, 'cached_tokens': r['cache_read_input_tokens'],
            'completion_tokens': r['output_tokens'], 'total_tokens': prompt + r['output_tokens'],
        }


def app_title(label: str, folder: str, shared: bool) -> str:
    """Card title: the app's own name, plus its project folder when another
    program sends the same name (two OneVoice checkouts both say "OneVoice AI")."""
    if not folder or not shared:
        return label
    return f'{label} ({folder})'


def gateway_report(label: str, folder: str, rows: list[dict[str, Any]],
                   groups: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, Any]:
    shared = sum(1 for key in groups if key[0] == label) > 1
    report = build_report(app_title(label, folder, shared), 'gateway', rows)
    report['project'] = folder
    processes = sorted({str(r.get('process') or '') for r in rows} - {''})
    report['processes'] = processes
    return report


def _is_log_app(label: str) -> bool:
    low = label.strip().lower()
    return any(low in aliases or low == app.lower() for app, aliases in LOG_SOURCE_ALIASES.items())


def build_all(days: float = 7) -> dict[str, Any]:
    """Reports for every app seen in any source within ``days`` (0 = all)."""
    from core import claude_code_usage, harness_usage, omniroute_usage, usage_log

    since = time.time() - days * 86400.0 if days and days > 0 else None
    reports: list[dict[str, Any]] = []
    errors: dict[str, str] = {}

    try:
        gateway: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in usage_log.iter_usage_rows(since=since):
            label = str(row.get('app') or 'unknown')
            if not _is_log_app(label):
                gateway.setdefault((label, str(row.get('source') or '')), []).append(row)
        # Rows logged before the calling program was recorded have no folder:
        # give them the app's folder when the app has exactly one.
        for label in {key[0] for key in gateway}:
            folders = [key[1] for key in gateway if key[0] == label and key[1]]
            if len(folders) == 1 and (label, '') in gateway:
                gateway[(label, folders[0])] += gateway.pop((label, ''))
        reports += [gateway_report(label, folder, rows, gateway) for (label, folder), rows in gateway.items()]
    except Exception as exc:  # one broken source must not hide the others
        errors['gateway'] = str(exc)

    try:
        roots = harness_usage.default_roots()
        if roots:
            reports.append(build_report(HARNESS_APP, 'deepseek-harness', harness_usage.iter_usage_rows(roots, since=since)))
    except Exception as exc:
        errors['deepseek-harness'] = str(exc)

    try:
        db = omniroute_usage.default_db()
        if db is not None:
            by_key: dict[str, list[dict[str, Any]]] = {}
            for row in omniroute_usage.iter_usage_rows(db, since=since):
                by_key.setdefault(row['app'], []).append(row)
            reports += [build_report(f'OmniRoute · {key}' if key else 'OmniRoute', 'omniroute', rows)
                        for key, rows in by_key.items()]
    except Exception as exc:
        errors['omniroute'] = str(exc)

    try:
        roots = claude_code_usage.default_roots()
        if roots:
            # One card per Claude Code surface (Cursor, desktop app, terminal).
            by_surface: dict[str, list[dict[str, Any]]] = {}
            for row in claude_rows(claude_code_usage.iter_usage_rows(roots, since=since)):
                name = claude_code_usage.surface_name(row.get('entrypoint', ''))
                by_surface.setdefault(name, []).append(row)
            reports += [build_report(f'{CLAUDE_APP} · {name}', 'claude-code', rows) for name, rows in by_surface.items()]
    except Exception as exc:
        errors['claude-code'] = str(exc)

    reports.sort(key=lambda r: r['totals']['total_tokens'], reverse=True)
    grand = _blank()
    for r in reports:
        for k in grand:
            grand[k] += r['totals'][k]
    local = sum(p['total_tokens'] for r in reports for p in r['by_provider'] if p['route'] != 'cloud')
    return {'days': days, 'apps': reports, 'totals': grand, 'local_tokens': local,
            'cloud_tokens': grand['total_tokens'] - local, 'errors': errors}
