/** Token usage page: gateway traffic per provider/app/model plus Claude Code logs. */
(function () {
  'use strict'
  let days = 7
  let loading = false

  const fmt = (n) => {
    const v = Number(n || 0)
    if (v >= 1e9) return (v / 1e9).toFixed(2) + 'B'
    if (v >= 1e6) return (v / 1e6).toFixed(2) + 'M'
    if (v >= 1e3) return (v / 1e3).toFixed(1) + 'K'
    return String(v)
  }
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))
  const ROUTE_LABEL = { local: 'Local engines', external: 'Local launchers (Strata etc.)', cloud: 'Cloud via gateway' }

  async function getJson(url) {
    const res = await fetch(url, { credentials: 'same-origin' })
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
    return res.json()
  }

  function card(title, sub, total, parts) {
    const rows = parts.map(([k, v]) => `<div><span>${esc(k)}</span><b>${fmt(v)}</b></div>`).join('')
    return `<article class="df-usage-card"><header><h3>${esc(title)}</h3><span>${esc(sub)}</span></header>`
      + `<div class="df-usage-big">${fmt(total)}<small> tokens</small></div><div class="df-usage-parts">${rows}</div></article>`
  }

  function table(groups, cols) {
    if (!groups.length) return '<p class="lm-hint">No requests in this range yet.</p>'
    const max = Math.max(...groups.map(g => g.total_tokens || 0), 1)
    const head = cols.map(c => `<th${c.num ? ' class="num"' : ''}>${esc(c.label)}</th>`).join('')
    const body = groups.map(g => '<tr>' + cols.map(c => {
      if (c.bar) return `<td class="df-usage-barcell"><span class="df-usage-bar" style="width:${Math.max(2, Math.round((g.total_tokens || 0) / max * 100))}%"></span></td>`
      const v = g[c.key]
      return `<td${c.num ? ' class="num"' : ''}>${c.num ? fmt(v) : esc(c.map ? c.map(v) : v || '—')}</td>`
    }).join('') + '</tr>').join('')
    return `<table class="df-usage-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`
  }

  const TOKEN_COLS = [
    { key: 'requests', label: 'Requests', num: true },
    { key: 'prompt_tokens', label: 'Prompt', num: true },
    { key: 'cached_tokens', label: 'Cached', num: true },
    { key: 'completion_tokens', label: 'Output', num: true },
    { key: 'total_tokens', label: 'Total', num: true },
    { bar: true, label: '' },
  ]

  async function load() {
    if (loading) return
    loading = true
    const q = `days=${days}`
    const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html }
    try {
      const [routes, apps, models, byDay, cc, ccModels] = await Promise.all([
        getJson(`/api/usage?by=route,target&${q}`),
        getJson(`/api/usage?by=app&${q}`),
        getJson(`/api/usage?by=model,route&${q}`),
        getJson(`/api/usage?by=day&${q}`),
        getJson(`/api/usage/claude-code?by=day&${q}`).catch(() => null),
        getJson(`/api/usage/claude-code?by=model&${q}`).catch(() => null),
      ])
      const sum = (route) => routes.groups.filter(g => g.route === route).reduce((a, g) => a + (g.total_tokens || 0), 0)
      const cloudParts = routes.groups.filter(g => g.route === 'cloud').map(g => [g.target || 'cloud', g.total_tokens])
      const localParts = routes.groups.filter(g => g.route !== 'cloud').map(g => [g.target || ROUTE_LABEL[g.route], g.total_tokens])
      const cards = [
        card('Local models', 'Engines and launchers on this PC — no cost', sum('local') + sum('external'), localParts.slice(0, 5)),
        card('Cloud APIs', 'Routed through the gateway', sum('cloud'), cloudParts.slice(0, 5)),
      ]
      if (cc && cc.found) {
        const t = cc.totals
        cards.push(card('Claude Code', 'From session logs on this PC', t.total_tokens, [
          ['Input', t.input_tokens], ['Output', t.output_tokens],
          ['Cache write', t.cache_creation_input_tokens], ['Cache read', t.cache_read_input_tokens],
        ]))
      } else {
        cards.push(`<article class="df-usage-card df-usage-empty"><header><h3>Claude Code</h3></header><p class="lm-hint">No Claude Code logs found on this PC.</p></article>`)
      }
      set('dfUsageCards', cards.join(''))
      set('dfUsageDays', table(byDay.groups, [{ key: 'day', label: 'Day' }, ...TOKEN_COLS]))
      set('dfUsageApps', table(apps.groups, [{ key: 'app', label: 'App' }, ...TOKEN_COLS]))
      set('dfUsageModels', table(models.groups, [
        { key: 'model', label: 'Model' }, { key: 'route', label: 'Where', map: v => ROUTE_LABEL[v] || v }, ...TOKEN_COLS]))
      set('dfUsageClaude', ccModels && ccModels.found ? table(ccModels.groups, [
        { key: 'model', label: 'Model' }, { key: 'messages', label: 'Messages', num: true },
        { key: 'input_tokens', label: 'Input', num: true }, { key: 'output_tokens', label: 'Output', num: true },
        { key: 'cache_creation_input_tokens', label: 'Cache write', num: true },
        { key: 'cache_read_input_tokens', label: 'Cache read', num: true },
        { key: 'total_tokens', label: 'Total', num: true }, { bar: true, label: '' },
      ]) : '<p class="lm-hint">No Claude Code logs found.</p>')
    } catch (error) {
      set('dfUsageCards', `<p class="lm-hint">Could not load usage: ${esc(error.message)}</p>`)
    } finally {
      loading = false
    }
  }

  function init() {
    const page = document.getElementById('dfUsagePage')
    if (!page) return
    page.querySelectorAll('.df-usage-range button').forEach(btn => btn.addEventListener('click', () => {
      days = Number(btn.dataset.days)
      page.querySelectorAll('.df-usage-range button').forEach(b => b.classList.toggle('active', b === btn))
      load()
    }))
    const view = document.querySelector('.lm-view[data-view="usage"]')
    const visible = () => document.body.dataset.activeView === 'usage'
    new MutationObserver(() => { if (visible()) load() }).observe(document.body, { attributes: true, attributeFilter: ['data-active-view'] })
    setInterval(() => { if (visible() && !document.hidden) load() }, 30000)
    if (visible() || view?.classList.contains('active')) load()
  }

  document.addEventListener('DOMContentLoaded', init)
  window.DFlashUsageLive = { load }
})()
