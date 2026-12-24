'use strict';
// Real access log of a window left on Settings, one slow call right after another:
// [2026-12-24 10:35:33] GET /api/hardware -> 200 (15249.48 ms) client=DFlash Console
// [2026-12-24 10:35:49] GET /api/hardware -> 200 (15110.9 ms) client=DFlash Console
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '..', 'static', 'js', 'settings-live.js'), 'utf8');

/** Runs the page script on a fake clock; hardware calls take `callMs`. */
function page({ callMs, focused = true, hidden = false }) {
  let now = 0;
  let seq = 0;
  const timers = new Map();
  const stats = { starts: [], running: 0, maxRunning: 0 };
  const add = (fn, ms, every) => { timers.set(++seq, { fn, at: now + (ms || 0), every }); return seq; };
  const drop = (id) => timers.delete(id);
  const api = (url) => {
    if (url !== '/api/hardware') return Promise.resolve({});
    stats.starts.push(now);
    stats.running += 1;
    stats.maxRunning = Math.max(stats.maxRunning, stats.running);
    return new Promise((resolve) => add(() => { stats.running -= 1; resolve({ gpus: [] }); }, callMs));
  };
  const document = {
    hidden,
    hasFocus: () => focused,
    body: { dataset: { activeView: 'settings' } },
    getElementById: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener() {},
  };
  const window = {
    ConsoleApi: { api },
    setTimeout: (fn, ms) => add(fn, ms),
    setInterval: (fn, ms) => add(fn, ms, ms),
    clearTimeout: drop,
    clearInterval: drop,
    addEventListener() {},
  };
  const FakeDate = class extends Date { static now() { return now; } };
  vm.runInNewContext(source, {
    window, document, console, Date: FakeDate, performance: { now: () => now }, navigator: {},
    setTimeout: window.setTimeout, setInterval: window.setInterval, clearTimeout: drop, clearInterval: drop,
  });
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  return {
    stats,
    document,
    live: window.DFlashSettingsLive,
    async run(ms) {
      const end = now + ms;
      await settle();
      for (;;) {
        const next = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
        if (!next || next[1].at > end) break;
        now = Math.max(now, next[1].at);
        if (next[1].every) next[1].at += next[1].every; else timers.delete(next[0]);
        next[1].fn();
        await settle();
      }
      now = end;
    },
  };
}

test('a slow hardware call is never overlapped and gets a rest after it', async () => {
  const p = page({ callMs: 15000 });
  p.live.onViewEnter();
  await p.run(5 * 60 * 1000);
  assert.equal(p.stats.maxRunning, 1);
  assert.ok(p.stats.starts.length >= 3, 'still polls');
  assert.ok(p.stats.starts.length <= 5, `${p.stats.starts.length} calls in 5 minutes`);
});

test('a fast call keeps the live rate while the window is in front', async () => {
  const p = page({ callMs: 30 });
  p.live.onViewEnter();
  await p.run(60 * 1000);
  assert.ok(p.stats.starts.length >= 13 && p.stats.starts.length <= 16, `${p.stats.starts.length} calls`);
});

test('a window in the background polls slower', async () => {
  const p = page({ callMs: 30, focused: false });
  p.live.onViewEnter();
  await p.run(60 * 1000);
  assert.ok(p.stats.starts.length >= 2 && p.stats.starts.length <= 5, `${p.stats.starts.length} calls`);
});

test('a hidden page does not poll', async () => {
  const p = page({ callMs: 30, hidden: true });
  p.live.onViewEnter();
  await p.run(60 * 1000);
  assert.ok(p.stats.starts.length <= 1, `${p.stats.starts.length} calls`);
});

test('leaving Settings during a call stops the poll', async () => {
  const p = page({ callMs: 15000 });
  p.live.onViewEnter();
  await p.run(1000);
  p.live.onViewLeave();
  p.document.body.dataset.activeView = 'server';
  await p.run(5 * 60 * 1000);
  assert.equal(p.stats.starts.length, 1);
});
