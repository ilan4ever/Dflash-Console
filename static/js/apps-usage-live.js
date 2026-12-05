/** App usage page: one token report card per app (gateway, DeepSeek Harness logs, Claude Code logs). */
(function () {
  'use strict'
  let days = 7
  const fmt = (n) => {
    const v = Number(n || 0)
    if (v >= 1e9) return (v / 1e9).toFixed(2) + 'B'
    if (v >= 1e6) return (v / 1e6).toFixed(2) + 'M'
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'K'
    return String(v)
  }
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))
  const KIND = { local: ['On this PC', 'df-kind-local'], cloud: ['Cloud', 'df-kind-cloud'], mixed: ['Local + cloud', 'df-kind-mixed'], none: ['No traffic', 'df-kind-none'] }
  const SOURCE = { gateway: 'Through DFlash Console', 'deepseek-harness': 'Harness session logs', 'claude-code': 'Claude Code logs', omniroute: 'OmniRoute call log' }
  const ROUTE = { local: 'local', external: 'local', cloud: 'cloud' }
  const ago = (ts) => {
    if (!ts) return '—'
    const s = Date.now() / 1000 - ts
    if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`
    if (s < 86400) return `${Math.round(s / 3600)} h ago`
    return `${Math.round(s / 86400)} d ago`
  }

  function spark(byDay) {
    if (!byDay.length) return ''
    const max = Math.max(...byDay.map(d => d.total_tokens), 1)
    return '<div class="df-apps-spark" title="Tokens per day">' + byDay.map(d =>
      `<span style="height:${Math.max(4, Math.round(d.total_tokens / max * 100))}%" title="${esc(d.day)}: ${fmt(d.total_tokens)}"></span>`).join('') + '</div>'
  }

  function rows(list, key) {
    const max = Math.max(...list.map(r => r.total_tokens), 1)
    return list.slice(0, 6).map(r => `<div class="df-apps-row"><span class="df-apps-name">${esc(r[key] || '—')}`
      + ` <em class="df-route-${esc(ROUTE[r.route] || r.route)}">${esc(ROUTE[r.route] || r.route || '')}</em></span>`
      + `<span class="df-apps-meter"><i style="width:${Math.max(2, Math.round(r.total_tokens / max * 100))}%"></i></span>`
      + `<b>${fmt(r.total_tokens)}</b></div>`).join('')
  }

  function card(r) {
    const [kindLabel, kindCls] = KIND[r.kind] || KIND.none
    const t = r.totals
    const cacheShare = t.prompt_tokens ? Math.round(t.cached_tokens / t.prompt_tokens * 100) : 0
    return `<article class="df-usage-card df-apps-card">
      <header class="df-apps-cardhead"><div><h3>${esc(r.app)}</h3><span>${esc(SOURCE[r.source] || r.source)}${r.project ? ` · <b title="Project folder of the calling program">${esc(r.project)}</b>` : ''}${r.processes && r.processes.length ? ` · ${esc(r.processes.join(', '))}` : ''} · last ${ago(r.last_seen)}</span></div>
        <span class="df-kind ${kindCls}">${kindLabel}</span></header>
      <div class="df-usage-big">${fmt(t.total_tokens)}<small> tokens</small></div>
      <div class="df-apps-stats"><span>${fmt(t.requests)} requests</span><span>in ${fmt(t.prompt_tokens)}</span><span>out ${fmt(t.completion_tokens)}</span><span>${cacheShare}% cached</span></div>
      ${spark(r.by_day)}
      ${r.by_provider.length ? `<h4>Providers</h4>${rows(r.by_provider, 'provider')}` : ''}
      ${r.by_model.length ? `<h4>Models</h4>${rows(r.by_model, 'model')}` : ''}
    </article>`
  }

  // The report shows on the App usage page and in Settings > Token reports per app.
  function isShown(page) {
    const view = document.body.dataset.activeView
    if (page.dataset.appsUsage === 'settings') {
      return view === 'settings' && !!page.closest('.lm-settings-panel.active')
    }
    return view === 'usage'
  }

  async function load(page) {
    if (!page) {
      document.querySelectorAll('[data-apps-usage]').forEach(p => { if (isShown(p)) load(p) })
      return
    }
    if (page._busy) return
    page._busy = true
    const summary = page.querySelector('[data-apps-summary]')
    const grid = page.querySelector('[data-apps-grid]')
    if (!grid.children.length) {
      summary.innerHTML = '<div class="df-apps-loading">Reading token logs of every app…</div>'
    }
    try {
      const res = await fetch(`/api/usage/apps?days=${page._days ?? days}`, { credentials: 'same-origin' })
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
      const data = await res.json()
      const errs = Object.entries(data.errors || {}).map(([k, v]) => `<p class="lm-hint">${esc(k)}: ${esc(v)}</p>`).join('')
      summary.innerHTML = `<div class="df-apps-totals">
        <div><span>All apps</span><b>${fmt(data.totals.total_tokens)}</b></div>
        <div><span>On this PC</span><b>${fmt(data.local_tokens)}</b></div>
        <div><span>Cloud</span><b>${fmt(data.cloud_tokens)}</b></div>
        <div><span>Apps</span><b>${data.apps.length}</b></div></div>${errs}`
      grid.innerHTML = data.apps.length ? data.apps.map(card).join('') : '<p class="lm-hint">No app traffic in this range yet.</p>'
    } catch (error) {
      summary.innerHTML = `<p class="lm-hint">Could not load app usage: ${esc(error.message)}</p>`
    } finally {
      page._busy = false
    }
  }

  function init() {
    const pages = [...document.querySelectorAll('[data-apps-usage]')]
    if (!pages.length) return
    for (const page of pages) {
      page._days = days
      page.querySelectorAll('.df-usage-range button').forEach(btn => btn.addEventListener('click', () => {
        page._days = Number(btn.dataset.days)
        page.querySelectorAll('.df-usage-range button').forEach(b => b.classList.toggle('active', b === btn))
        load(page)
      }))
    }
    const refreshShown = () => pages.forEach(p => { if (isShown(p)) load(p) })
    new MutationObserver(refreshShown).observe(document.body, { attributes: true, attributeFilter: ['data-active-view'] })
    // Settings switches panels by toggling .active on them.
    pages.forEach(p => {
      const panel = p.closest('.lm-settings-panel')
      if (panel) new MutationObserver(() => { if (isShown(p)) load(p) }).observe(panel, { attributes: true, attributeFilter: ['class'] })
    })
    setInterval(() => { if (!document.hidden) refreshShown() }, 60000)
    refreshShown()
  }

  document.addEventListener('DOMContentLoaded', init)
  window.DFlashAppsUsage = { load }
})()
