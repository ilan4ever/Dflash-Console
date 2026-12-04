/** DFlash Console — voice in Chat: mic (speech to text) and read aloud (Piper). */
(function () {
  'use strict';

  const SKIP_VOICE_KEY = 'df-chat-voice-skip-download';
  let recording = null; // { stream, context, processor, chunks }
  let busy = false;
  let sttRuntime = 'faster-whisper';
  let sttReady = null; // promise of the model load started with the recording
  let player = null; // { audio, url, btn }

  const $ = (id) => document.getElementById(id);

  function setStatus(text) {
    const el = $('chatStatus');
    if (el) el.textContent = text || '';
  }

  async function getJson(url, options = {}) {
    const res = await fetch(url, { credentials: 'same-origin', ...options });
    let body = null;
    try { body = await res.json(); } catch (_err) { body = null; }
    if (!res.ok) throw new Error(body?.detail || body?.error || `${url} failed (${res.status})`);
    return body || {};
  }

  const speechStatus = () => getJson('/api/speech/status');

  function gb(bytes) {
    const n = Number(bytes) || 0;
    return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`;
  }

  // ---- dialog -------------------------------------------------------------

  function dialog({ title, body, actions }) {
    return new Promise((resolve) => {
      const wrap = document.createElement('div');
      wrap.className = 'df-voice-modal';
      wrap.innerHTML = `<div class="df-voice-modal-card" role="dialog" aria-modal="true">
        <h3></h3><div class="df-voice-modal-body"></div>
        <div class="df-voice-progress" hidden><div class="df-voice-progress-bar"></div></div>
        <div class="df-voice-progress-text"></div>
        <div class="df-voice-modal-actions"></div></div>`;
      wrap.querySelector('h3').textContent = title;
      wrap.querySelector('.df-voice-modal-body').innerHTML = body;
      const row = wrap.querySelector('.df-voice-modal-actions');
      const close = (value) => { wrap.remove(); resolve(value); };
      for (const action of actions) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `lm-btn${action.primary ? ' primary df-voice-primary' : ''}`;
        btn.textContent = action.label;
        btn.addEventListener('click', () => {
          if (action.keepOpen) action.onClick?.(wrap, close);
          else close(action.value);
        });
        row.appendChild(btn);
      }
      wrap.addEventListener('keydown', (event) => { if (event.key === 'Escape') close(null); });
      document.body.appendChild(wrap);
      row.querySelector('.df-voice-primary, button')?.focus();
    });
  }

  /** Start the download and show its progress inside the open dialog. */
  function runDownload(kind, wrap, close) {
    const bar = wrap.querySelector('.df-voice-progress');
    const fill = wrap.querySelector('.df-voice-progress-bar');
    const text = wrap.querySelector('.df-voice-progress-text');
    wrap.querySelectorAll('.df-voice-modal-actions button').forEach((b) => { b.disabled = true; });
    const primary = wrap.querySelector('.df-voice-primary');
    const primaryLabel = primary?.textContent || '';
    if (primary) {
      primary.classList.add('is-downloading');
      primary.innerHTML = '<span class="df-voice-spinner" aria-hidden="true"></span>Downloading…';
    }
    bar.hidden = false;
    text.textContent = 'Starting download…';
    const show = (job) => {
      const done = Number(job?.done_bytes) || 0;
      const total = Number(job?.total_bytes) || 0;
      const pct = total ? Math.min(100, (done / total) * 100) : 0;
      fill.style.width = `${pct.toFixed(1)}%`;
      text.textContent = `${gb(done)} of ${gb(total)} · ${pct.toFixed(0)}%`;
    };
    getJson(`/api/speech/${kind}/download`, { method: 'POST' })
      .then(async (first) => {
        if (first.already_installed) { close(true); return; }
        show(first.download);
        for (;;) {
          await new Promise((r) => setTimeout(r, 1000));
          const st = await speechStatus();
          const job = st[kind]?.download;
          if (!job) continue;
          show(job);
          if (job.state === 'done') { close(true); return; }
          if (job.state === 'error') throw new Error(job.error || 'download failed');
        }
      })
      .catch((err) => {
        text.textContent = `Download failed: ${err.message || err}`;
        if (primary) {
          primary.classList.remove('is-downloading');
          primary.textContent = `Try again · ${primaryLabel}`;
        }
        const btns = wrap.querySelectorAll('.df-voice-modal-actions button');
        btns.forEach((b) => { b.disabled = false; });
      });
  }

  // ---- speech to text -----------------------------------------------------

  /** Model ready to use: true when loaded, a model row to load, or null. */
  async function findStt() {
    let st = await speechStatus();
    sttRuntime = st.stt?.runtime || sttRuntime;
    if (st.stt?.loaded) return true;
    let models = st.stt?.models || [];
    if (!models.length) {
      const rec = st.stt.recommended;
      const ok = await dialog({
        title: 'Turn on speech to text',
        body: `<p>Speaking to Chat needs a Whisper model, and none is on this PC yet.</p>
          <p><strong>${rec.label}</strong> · ${gb(rec.size_bytes)}<br><span class="df-voice-muted">${rec.note}</span></p>
          <p class="df-voice-muted">It runs on the CPU, so it never waits for the big models on the GPU.</p>`,
        actions: [
          { label: 'Not now', value: false },
          { label: `Download (${gb(rec.size_bytes)})`, primary: true, keepOpen: true, onClick: (wrap, close) => runDownload('stt', wrap, close) },
        ],
      });
      if (!ok) return null;
      st = await speechStatus();
      models = st.stt?.models || [];
      if (!models.length) return null;
    }
    return models[0];
  }

  async function loadStt(model) {
    const data = await getJson(`/api/runtimes/${sttRuntime}/load`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      // Small model on the CPU: loads in seconds and never queues behind GPU work.
      body: JSON.stringify({ path: model.path, load_settings: { device: 'cpu', compute_type: 'int8' } }),
    });
    if (!data?.success) throw new Error(data?.error || 'could not load the Whisper model');
    return true;
  }

  function micButton() { return $('chatMicBtn'); }

  async function startRecording() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const context = new (window.AudioContext || window.webkitAudioContext)();
    // Created after awaits (download, model load), so the browser may start it
    // suspended: it would then record nothing.
    if (context.state === 'suspended') await context.resume();
    const source = context.createMediaStreamSource(stream);
    const processor = context.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    processor.onaudioprocess = (event) => chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
    source.connect(processor);
    processor.connect(context.destination);
    recording = { stream, context, processor, chunks };
    micButton()?.classList.add('is-recording');
    micButton()?.setAttribute('aria-label', 'Stop and transcribe');
    setStatus('Listening… press the mic again when you finish.');
  }

  async function stopRecording() {
    const rec = recording;
    recording = null;
    const btn = micButton();
    btn?.classList.remove('is-recording');
    btn?.setAttribute('aria-label', 'Speak instead of typing');
    if (!rec) return;
    const rate = rec.context.sampleRate || 16000;
    try { rec.processor.disconnect(); } catch (_err) { /* already closed */ }
    try { rec.context.close(); } catch (_err) { /* already closed */ }
    rec.stream.getTracks().forEach((t) => t.stop());
    const total = rec.chunks.reduce((n, c) => n + c.length, 0);
    if (!total) { setStatus('No audio was recorded.'); return; }
    const samples = new Float32Array(total);
    let at = 0;
    for (const c of rec.chunks) { samples.set(c, at); at += c.length; }
    const encode = window.DFlashSpeakLive?.encodeWav;
    if (!encode) { setStatus('Recording failed: the audio encoder is missing.'); return; }
    const form = new FormData();
    form.append('file', encode(samples, rate), 'mic.wav');
    form.append('model', 'whisper-1');
    form.append('response_format', 'json');
    btn?.classList.add('is-busy');
    try {
      if (sttReady) {
        setStatus('Getting dictation ready…');
        await sttReady;
      }
      setStatus('Transcribing…');
      const data = await getJson(`/api/runtimes/${sttRuntime}/v1/audio/transcriptions`, { method: 'POST', body: form });
      const raw = String(data?.text || '').trim();
      // Silence or noise comes back as dots or brackets only: treat it as nothing heard.
      const text = /[\p{L}\p{N}]/u.test(raw) ? raw : '';
      const input = $('chatInput');
      if (text && input) {
        input.value = input.value ? `${input.value.trimEnd()} ${text}` : text;
        input.dispatchEvent(new Event('input', { bubbles: true }));
        if (!input.disabled) input.focus();
      }
      setStatus(text ? '' : 'No speech was heard.');
    } finally {
      btn?.classList.remove('is-busy');
    }
  }

  async function onMic() {
    if (recording) {
      try { await stopRecording(); } catch (err) { setStatus(`Transcription failed: ${err.message || err}`); }
      finally { sttReady = null; }
      return;
    }
    if (busy) return;
    busy = true;
    micButton()?.classList.add('is-busy');
    try {
      const model = await findStt();
      if (!model) return;
      // Record at once; the model loads meanwhile (first time only, a few seconds).
      sttReady = model === true ? null : loadStt(model);
      sttReady?.catch(() => {});
      await startRecording();
    } catch (err) {
      setStatus(`Speech to text: ${err.message || err}`);
    } finally {
      busy = false;
      micButton()?.classList.remove('is-busy');
    }
  }

  // ---- read aloud ---------------------------------------------------------

  async function pickVoice() {
    const st = await speechStatus();
    const rec = st.tts?.recommended;
    const voices = st.tts?.voices || [];
    if (rec?.ready) return rec.id;
    if (voices.length && localStorage.getItem(SKIP_VOICE_KEY) === '1') return voices[0];
    const choice = await dialog({
      title: 'Read answers aloud',
      body: `<p>The recommended voice is <strong>${rec.label}</strong> · ${gb(rec.size_bytes)}.<br>
        <span class="df-voice-muted">${rec.note}</span></p>
        ${voices.length ? `<p class="df-voice-muted">You can also use the voice already here: ${voices.join(', ')}.</p>` : ''}`,
      actions: [
        ...(voices.length ? [{ label: 'Use current voice', value: 'current' }] : [{ label: 'Not now', value: null }]),
        { label: `Download ${rec.label.split(' ')[0]} (${gb(rec.size_bytes)})`, primary: true, keepOpen: true, onClick: (wrap, close) => runDownload('tts', wrap, close) },
      ],
    });
    if (choice === true) return rec.id;
    if (choice === 'current' && voices.length) {
      localStorage.setItem(SKIP_VOICE_KEY, '1');
      return voices[0];
    }
    return '';
  }

  function stopPlayback() {
    if (!player) return;
    player.audio.pause();
    URL.revokeObjectURL(player.url);
    player.btn?.classList.remove('is-playing', 'is-busy');
    player = null;
  }

  function messageText(article) {
    const body = article.querySelector('.df-chat-bubble-text');
    return String(body?.innerText || '').replace(/\s+\n/g, '\n').trim();
  }

  async function onSpeak(btn) {
    const article = btn.closest('.df-chat-msg');
    const wasThis = player?.btn === btn;
    stopPlayback();
    if (wasThis || !article) return;
    const text = messageText(article);
    if (!text) return;
    btn.classList.add('is-busy');
    try {
      const voice = await pickVoice();
      if (!voice) return;
      const res = await fetch('/api/runtimes/piper/v1/audio/speech', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: 'tts-1', input: text, voice, response_format: 'wav', speed: 1 }),
      });
      if (!res.ok) {
        let detail = `Read aloud failed (${res.status})`;
        try { detail = (await res.json())?.detail || detail; } catch (_err) { /* keep */ }
        throw new Error(detail);
      }
      const url = URL.createObjectURL(await res.blob());
      const audio = new Audio(url);
      player = { audio, url, btn };
      audio.addEventListener('ended', () => { if (player?.audio === audio) stopPlayback(); });
      btn.classList.add('is-playing');
      await audio.play();
    } catch (err) {
      stopPlayback();
      setStatus(err.message || String(err));
    } finally {
      btn.classList.remove('is-busy');
    }
  }

  function bind() {
    micButton()?.addEventListener('click', () => void onMic());
    $('chatMessages')?.addEventListener('click', (event) => {
      const btn = event.target.closest('[data-chat-speak]');
      if (btn) void onSpeak(btn);
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();
})();
