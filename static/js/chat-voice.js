/** DFlash Console — voice in Chat: mic (speech to text) and read aloud (Piper). */
(function () {
  'use strict';

  const SKIP_VOICE_KEY = 'df-chat-voice-skip-download';
  let recording = null; // { stream, context, processor, chunks }
  let busy = false;
  let sttRuntime = 'faster-whisper';
  let dictation = null; // the recording until its last phrase is written
  let sttReady = null; // promise of the model load started with the recording
  let player = null; // { audio, url, btn }

  const $ = (id) => document.getElementById(id);

  // Dictation and read-aloud have their own label by the mic: the chat's
  // status line is rewritten by model updates and would hide these messages.
  function setStatus(text) {
    const el = $('chatDictationStatus');
    if (!el) return;
    const value = String(text || '');
    el.textContent = value;
    el.hidden = !value;
    el.classList.toggle('is-listening', /^Listening/.test(value));
    el.classList.toggle('is-waiting', /ready|Finishing|Loading/i.test(value));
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
      body: JSON.stringify({ path: model.path, load_settings: { device: 'cpu', compute_type: 'int8', vad_filter: true } }),
    });
    if (!data?.success) throw new Error(data?.error || 'could not load the Whisper model');
    return true;
  }

  function micButton() { return $('chatMicBtn'); }

  // Live dictation, the way OneVoice does it: while you speak, the current
  // phrase is re-transcribed every PARTIAL_STEP and shown in the box; after
  // FINALIZE_SILENCE of quiet the phrase is fixed and a new one starts.
  const TARGET_RATE = 16000;
  const MIN_PARTIAL = 1.0; // seconds of phrase audio before the first partial
  const PARTIAL_STEP = 0.8; // seconds between partials
  const FINALIZE_SILENCE = 0.9; // quiet that ends a phrase
  const MAX_PHRASE = 15; // seconds: longest audio sent in one request (Whisper repeats itself on long chunks)
  const VOICE_MAX_THRESHOLD = 0.006; // RMS that always counts as voice
  const SILENCE_FLOOR = 0.0025;

  function toMono16k(chunks, from, to, rate) {
    const length = to - from;
    const ratio = rate / TARGET_RATE;
    const out = new Float32Array(Math.max(0, Math.floor(length / ratio)));
    // Walk the chunk list once, averaging each group of input samples.
    let chunkIdx = 0;
    let chunkStart = 0;
    const sampleAt = (index) => {
      while (chunkIdx < chunks.length && index >= chunkStart + chunks[chunkIdx].length) {
        chunkStart += chunks[chunkIdx].length;
        chunkIdx += 1;
      }
      return chunkIdx < chunks.length ? chunks[chunkIdx][index - chunkStart] : 0;
    };
    for (let i = 0; i < out.length; i++) {
      const a = from + Math.floor(i * ratio);
      const b = Math.min(to, from + Math.floor((i + 1) * ratio));
      let sum = 0;
      for (let j = a; j < b; j++) sum += sampleAt(j);
      out[i] = b > a ? sum / (b - a) : 0;
    }
    return out;
  }

  const hasWords = (text) => /[\p{L}\p{N}]/u.test(text);

  const wordKey = (word) => word.toLowerCase().replace(/[^\p{L}\p{N}']/gu, '');

  // Whisper invents words from noise (the mic click, breath, silence): most
  // often one short phrase repeated ("Okay. Okay. Okay."). Returns the phrase
  // when the whole text is 1-3 words said 3+ times, else ''.
  function repeatedOnly(text) {
    const words = String(text || '').split(/\s+/).filter((w) => wordKey(w));
    for (let size = 1; size <= 3; size++) {
      if (words.length < size * 3 || words.length % size) continue;
      const unit = words.slice(0, size).map(wordKey).join(' ');
      let same = true;
      for (let i = size; i < words.length && same; i += size) {
        same = words.slice(i, i + size).map(wordKey).join(' ') === unit;
      }
      if (same) return words.slice(0, size).join(' ').replace(/[.,!?;:]+$/, '');
    }
    return '';
  }

  /** Collapse runs of the same word said 3+ times in a row to one. */
  function collapseRepeats(text) {
    const words = String(text || '').split(/\s+/).filter(Boolean);
    const out = [];
    let run = 0;
    for (const word of words) {
      const key = wordKey(word);
      const prev = out.length ? wordKey(out[out.length - 1]) : null;
      run = key && key === prev ? run + 1 : 0;
      if (run >= 2) continue; // keep at most two in a row ("no no" is real speech)
      out.push(word);
    }
    return out.join(' ');
  }

  /** Clean one result; partial previews drop pure repetition entirely. */
  function cleanTranscript(text, { partial = false } = {}) {
    const raw = String(text || '').trim();
    if (!raw) return '';
    if (repeatedOnly(raw)) return ''; // noise, not speech
    return collapseRepeats(raw);
  }

  async function transcribeRange(rec, from, to) {
    const encode = window.DFlashSpeakLive?.encodeWav;
    if (!encode || to - from <= 0) return '';
    const form = new FormData();
    form.append('file', encode(toMono16k(rec.chunks, from, to, rec.rate), TARGET_RATE), 'mic.wav');
    form.append('model', 'whisper-1');
    form.append('response_format', 'json');
    const data = await getJson(`/api/runtimes/${sttRuntime}/v1/audio/transcriptions`, { method: 'POST', body: form });
    const raw = String(data?.text || '').trim();
    return hasWords(raw) ? raw : '';
  }

  function render(rec) {
    const input = $('chatInput');
    // Cleared with the X: results still on their way must not write it back.
    if (!input || rec.cleared) return;
    const parts = [rec.base.trimEnd(), rec.committed, rec.partial].filter(Boolean);
    input.value = parts.join(' ');
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.scrollTop = input.scrollHeight;
  }

  function commit(rec, text) {
    if (text) rec.committed = [rec.committed, text].filter(Boolean).join(' ');
    rec.partial = '';
    render(rec);
  }

  async function tick(rec) {
    if (rec !== recording || rec.inflight) return;
    const now = performance.now() / 1000;
    const phrase = (rec.total - rec.phraseStart) / rec.rate;
    const quiet = now - rec.lastVoiceAt;
    if (!rec.phraseVoiced) {
      // Nothing said yet: keep only a short lead-in so silence is never sent
      // (also while the model is still loading, so no silent backlog builds up).
      if (phrase > 2.5) rec.phraseStart = Math.max(rec.phraseStart, rec.total - Math.floor(1.0 * rec.rate));
      return;
    }
    if (!rec.ready) return;
    // A backlog (speech while the model loaded) goes out in MAX_PHRASE pieces.
    const maxSamples = Math.floor(MAX_PHRASE * rec.rate);
    const long = rec.total - rec.phraseStart > maxSamples;
    const end = long ? rec.phraseStart + maxSamples : rec.total;
    const finalize = long || quiet >= FINALIZE_SILENCE;
    if (!finalize && (phrase < MIN_PARTIAL || now - rec.lastPartialAt < PARTIAL_STEP)) return;
    const from = rec.phraseStart;
    const phraseId = rec.phraseId;
    const epoch = rec.epoch;
    if (finalize) {
      rec.phraseStart = end;
      if (!long) rec.phraseVoiced = false;
      rec.phraseId += 1;
    }
    rec.inflight = true;
    rec.lastPartialAt = now;
    try {
      const text = await transcribeRange(rec, from, end);
      if (epoch !== rec.epoch) return; // the box was cleared meanwhile
      if (finalize) commit(rec, cleanTranscript(text));
      else if (phraseId === rec.phraseId && rec === recording) {
        const clean = cleanTranscript(text, { partial: true });
        // Keep the previous preview rather than flash noise words.
        if (clean || !rec.partial) {
          rec.partial = clean;
          render(rec);
        }
      }
    } catch (err) {
      setStatus(`Dictation: ${err.message || err}`);
    } finally {
      rec.inflight = false;
    }
  }

  async function startRecording() {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const context = new (window.AudioContext || window.webkitAudioContext)();
    // Created after awaits, so the browser may start it suspended: it would then
    // record nothing.
    if (context.state === 'suspended') await context.resume();
    const source = context.createMediaStreamSource(stream);
    const processor = context.createScriptProcessor(4096, 1, 1);
    const rec = {
      stream, context, processor,
      rate: context.sampleRate || 48000,
      chunks: [], total: 0,
      phraseStart: 0, phraseVoiced: false, phraseId: 0,
      lastVoiceAt: 0, lastPartialAt: 0, noiseFloor: SILENCE_FLOOR,
      base: $('chatInput')?.value || '', committed: '', partial: '',
      inflight: false, ready: !sttReady, timer: 0, epoch: 0, cleared: false,
    };
    processor.onaudioprocess = (event) => {
      const data = new Float32Array(event.inputBuffer.getChannelData(0));
      rec.chunks.push(data);
      rec.total += data.length;
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
      const rms = Math.sqrt(sum / data.length);
      const threshold = Math.min(VOICE_MAX_THRESHOLD, Math.max(rec.noiseFloor * 3, SILENCE_FLOOR * 2));
      if (rms >= threshold) {
        if (!rec.phraseVoiced) rec.phraseVoiced = true;
        rec.lastVoiceAt = performance.now() / 1000;
      } else {
        rec.noiseFloor = Math.max(SILENCE_FLOOR, rec.noiseFloor * 0.95 + rms * 0.05);
      }
    };
    source.connect(processor);
    processor.connect(context.destination);
    recording = rec;
    dictation = rec;
    if (sttReady) {
      setStatus('Listening… (getting dictation ready)');
      sttReady.then(() => { rec.ready = true; if (recording === rec) setStatus('Listening… press the mic to stop.'); })
        .catch((err) => { setStatus(`Speech to text: ${err.message || err}`); void stopRecording(); });
    } else {
      setStatus('Listening… press the mic to stop.');
    }
    rec.timer = setInterval(() => void tick(rec), 150);
    micButton()?.classList.add('is-recording');
    micButton()?.setAttribute('aria-label', 'Stop dictation');
  }

  async function stopRecording() {
    const rec = recording;
    recording = null;
    const btn = micButton();
    btn?.classList.remove('is-recording');
    btn?.setAttribute('aria-label', 'Speak instead of typing');
    if (!rec) return;
    clearInterval(rec.timer);
    try { rec.processor.disconnect(); } catch (_err) { /* already closed */ }
    try { rec.context.close(); } catch (_err) { /* already closed */ }
    rec.stream.getTracks().forEach((t) => t.stop());
    btn?.classList.add('is-busy');
    try {
      if (!rec.ready && sttReady) {
        setStatus('Getting dictation ready…');
        await sttReady;
      }
      while (rec.inflight) await new Promise((r) => setTimeout(r, 50));
      if (rec.phraseVoiced && rec.total > rec.phraseStart) {
        setStatus('Finishing…');
        const piece = Math.floor(MAX_PHRASE * rec.rate);
        while (rec.phraseStart < rec.total && !rec.cleared) {
          const end = Math.min(rec.total, rec.phraseStart + piece);
          const text = await transcribeRange(rec, rec.phraseStart, end);
          rec.phraseStart = end;
          commit(rec, cleanTranscript(text));
        }
      } else {
        commit(rec, '');
      }
      if (!rec.cleared) setStatus(rec.committed ? '' : 'No speech was heard.');
      else setStatus('');
      const input = $('chatInput');
      if (input && !input.disabled) input.focus();
    } finally {
      btn?.classList.remove('is-busy');
      if (dictation === rec) dictation = null;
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
      // Reuse a load already started when the Chat page opened.
      if (!sttReady && model !== true) sttReady = loadStt(model);
      if (model === true) sttReady = null;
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

  /** Load the dictation model in the background when Chat opens. */
  let warming = false;
  async function warmStt() {
    if (warming || sttReady || recording) return;
    warming = true;
    try {
      const st = await speechStatus();
      sttRuntime = st.stt?.runtime || sttRuntime;
      const model = st.stt?.models?.[0];
      if (st.stt?.loaded || !model || sttReady) return;
      const load = loadStt(model);
      sttReady = load;
      load.catch(() => {}).finally(() => { if (sttReady === load && !recording) sttReady = null; });
    } catch (_err) {
      /* the mic button will try again */
    } finally {
      warming = false;
    }
  }

  function watchChatView() {
    const view = document.querySelector('.lm-view[data-view="chat"]');
    if (!view) return;
    const check = () => { if (view.classList.contains('active')) void warmStt(); };
    new MutationObserver(check).observe(view, { attributes: true, attributeFilter: ['class'] });
    check();
  }

  function bind() {
    watchChatView();
    micButton()?.addEventListener('click', () => void onMic());
    $('chatTextClearBtn')?.addEventListener('click', () => {
      const input = $('chatInput');
      if (!input) return;
      input.value = '';
      if (recording) {
        // Still dictating: carry on from an empty box.
        const rec = recording;
        rec.base = '';
        rec.committed = '';
        rec.partial = '';
        // Words already spoken belong to the cleared text: start a new phrase
        // and ignore any answer still on its way.
        rec.phraseStart = rec.total;
        rec.phraseVoiced = false;
        rec.phraseId += 1;
        rec.epoch += 1;
      } else if (dictation) {
        // Stopped but the last phrase is still being transcribed: drop it.
        dictation.cleared = true;
      }
      input.dispatchEvent(new Event('input', { bubbles: true }));
      if (!input.disabled) input.focus();
    });
    $('chatMessages')?.addEventListener('click', (event) => {
      const btn = event.target.closest('[data-chat-speak]');
      if (btn) void onSpeak(btn);
    });
  }

  // Chat calls this before sending (and before the load pop-up): the mic must
  // not keep writing into the box once the message is on its way.
  async function finishDictation() {
    if (recording) {
      try { await stopRecording(); } catch (err) { setStatus(`Transcription failed: ${err.message || err}`); }
      finally { sttReady = null; }
    }
    // Stopped already, but the last phrase may still be on its way.
    while (dictation) await new Promise((r) => setTimeout(r, 50));
  }

  window.DFlashChatVoice = {
    isDictating: () => Boolean(recording || dictation),
    finishDictation,
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();
})();
