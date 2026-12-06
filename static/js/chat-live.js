/** Playground — load checkpoints and chat against inference engines */
(function () {
  const { toast, api, setSelectLoading } = window.ConsoleApi;
  const STORAGE_KEY = 'dflashConsole.chatSessions';
  const ACTIVE_KEY = 'dflashConsole.chatActiveId';
  const CHECKPOINT_KEY = 'dflashConsole.chatCheckpointKey';
  // The model the user picked in Chat. Written only by a real choice, so a
  // fallback (list not ready, filter changed) never replaces it.
  const PREFERRED_KEY = 'dflashConsole.chatPreferredModel';

  let sessions = [];
  let activeId = localStorage.getItem(ACTIVE_KEY) || '';
  let selectedCheckpointKey = localStorage.getItem(CHECKPOINT_KEY) || '';
  let selectedSource = '';
  let allServers = [];
  let serverById = new Map();
  let catalogModels = [];
  let sending = false;
  let loadingCheckpoint = false;
  let pollTimer = null;
  let generationPollTimer = null;
  let generationPollInFlight = false;
  let chatRenderFrame = null;
  let pendingAttachments = [];
  let pipelineStandby = true;

  const ENGINE_STANDBY_MSG = (
    'Engines are off. Open the Engines tab and turn on the engine toggle before loading or using models.'
  );

  function consolePipelineActive() {
    return !pipelineStandby;
  }

  /** Playground may chat when a checkpoint is loaded even if engine toggles look off. */
  function playgroundChatAllowed() {
    return consolePipelineActive() || !!chatReadyEngine();
  }

  const MAX_ATTACHMENTS = 5;
  const MAX_TEXT_FILE_BYTES = 250 * 1024;
  const MAX_IMAGE_FILE_BYTES = 8 * 1024 * 1024;
  const MAX_IMAGE_DATA_URL_CHARS = 2_500_000;
  const MAX_PENDING_ATTACHMENT_CHARS = 3_500_000;
  const MAX_IMAGE_DIMENSION = 1600;
  const IMAGE_CAPABILITY_PATTERN = /vision|multimodal|image|ocr|chandra|ovis|paddleocr|olmocr|[-_]vl[-_]/;
  const TEXT_FILE_PATTERN = /\.(txt|md|markdown|json|csv|tsv|log|py|js|ts|tsx|jsx|html|css|xml|yaml|yml|toml|ini|cfg|sql|sh|ps1)$/i;

  function escapeHtml(value) {
    return String(value || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function renderMarkdown(text) {
    if (!text || !window.marked) return escapeHtml(text || '').replace(/\n/g, '<br>');
    const raw = window.marked.parse(String(text), { breaks: true, gfm: true });
    return window.DOMPurify ? window.DOMPurify.sanitize(raw) : raw;
  }

  function attachmentKind(file) {
    if (String(file?.type || '').toLowerCase().startsWith('image/')) return 'image';
    if (String(file?.type || '').toLowerCase().startsWith('text/') || TEXT_FILE_PATTERN.test(file?.name || '')) {
      return 'text';
    }
    return '';
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.addEventListener('load', () => resolve(String(reader.result || '')));
      reader.addEventListener('error', () => reject(new Error(`Could not read ${file.name}`)));
      reader.readAsDataURL(file);
    });
  }

  function resizeImageDataUrl(file, dataUrl) {
    if (typeof createImageBitmap !== 'function') return Promise.resolve(dataUrl);
    return createImageBitmap(file).then((bitmap) => {
      const longest = Math.max(bitmap.width, bitmap.height);
      if (longest <= MAX_IMAGE_DIMENSION) {
        bitmap.close?.();
        return dataUrl;
      }
      const scale = MAX_IMAGE_DIMENSION / longest;
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      const context = canvas.getContext('2d');
      context?.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      bitmap.close?.();
      return canvas.toDataURL('image/jpeg', 0.86);
    }).catch(() => dataUrl);
  }

  async function readAttachment(file) {
    const kind = attachmentKind(file);
    if (!kind) {
      throw new Error(`${file.name} is not a supported image or text file`);
    }
    const maxBytes = kind === 'image' ? MAX_IMAGE_FILE_BYTES : MAX_TEXT_FILE_BYTES;
    if (file.size > maxBytes) {
      const limit = kind === 'image' ? '8 MB' : '250 KB';
      throw new Error(`${file.name} is larger than the ${limit} limit`);
    }
    if (kind === 'text') {
      return {
        id: uid(),
        kind,
        name: file.name,
        type: file.type || 'text/plain',
        size: file.size,
        text: await file.text(),
      };
    }
    const dataUrl = await readFileAsDataUrl(file);
    const normalizedDataUrl = await resizeImageDataUrl(file, dataUrl);
    if (normalizedDataUrl.length > MAX_IMAGE_DATA_URL_CHARS) {
      throw new Error(`${file.name} is too large after image conversion`);
    }
    return {
      id: uid(),
      kind,
      name: file.name,
      type: file.type || 'image/*',
      size: file.size,
      dataUrl: normalizedDataUrl,
    };
  }

  function renderAttachmentTray() {
    const tray = document.getElementById('chatAttachmentTray');
    if (!tray) return;
    tray.classList.toggle('hidden', !pendingAttachments.length);
    tray.innerHTML = pendingAttachments.map((attachment) => {
      const preview = attachment.kind === 'image'
        ? `<img src="${escapeHtml(attachment.dataUrl)}" alt="">`
        : '<span aria-hidden="true">▤</span>';
      return `
        <span class="df-chat-attachment-chip">
          ${preview}
          <span class="df-chat-attachment-name" title="${escapeHtml(attachment.name)}">${escapeHtml(attachment.name)}</span>
          <button type="button" class="df-chat-attachment-remove" data-attachment-id="${escapeHtml(attachment.id)}" aria-label="Remove ${escapeHtml(attachment.name)}">×</button>
        </span>`;
    }).join('');
    tray.querySelectorAll('[data-attachment-id]').forEach((button) => {
      button.addEventListener('click', () => {
        pendingAttachments = pendingAttachments.filter((item) => item.id !== button.dataset.attachmentId);
        renderAttachmentTray();
        updateComposerState();
      });
    });
  }

  function clearPendingAttachments() {
    pendingAttachments = [];
    const picker = document.getElementById('chatFilePick');
    if (picker) picker.value = '';
    renderAttachmentTray();
  }

  async function addAttachments(fileList) {
    const files = [...(fileList || [])];
    if (!files.length) return;
    const engine = chatReadyEngine();
    const canImages = imageInputSupported(engine);
    const allowed = files.filter((file) => {
      const isImage = /^image\//.test(file.type || '') || /\.(png|jpe?g|gif|webp|bmp)$/i.test(file.name || '');
      if (isImage && !canImages) {
        toast(`${file.name}: this model does not support image input`, false);
        return false;
      }
      return true;
    });
    if (!allowed.length) {
      updateComposerState();
      return;
    }
    const remaining = MAX_ATTACHMENTS - pendingAttachments.length;
    if (allowed.length > remaining) {
      toast(`You can attach up to ${MAX_ATTACHMENTS} files`, false);
    }
    for (const file of allowed.slice(0, Math.max(0, remaining))) {
      try {
        const attachment = await readAttachment(file);
        const nextSize = pendingAttachments.reduce((total, item) => (
          total + (item.kind === 'image' ? item.dataUrl.length : item.text.length)
        ), 0) + (attachment.kind === 'image' ? attachment.dataUrl.length : attachment.text.length);
        if (nextSize > MAX_PENDING_ATTACHMENT_CHARS) {
          throw new Error('The selected files exceed the attachment size limit');
        }
        pendingAttachments.push(attachment);
      } catch (err) {
        toast(err.message || `Could not attach ${file.name}`, false);
      }
    }
    renderAttachmentTray();
    updateComposerState();
  }

  function contentText(content) {
    if (Array.isArray(content)) {
      return content
        .filter((part) => part?.type === 'text')
        .map((part) => String(part.text || ''))
        .join('\n\n');
    }
    return String(content || '');
  }

  function renderUserMessage(msg) {
    const text = contentText(msg.content);
    const attachments = Array.isArray(msg.attachments) ? msg.attachments : [];
    const previews = attachments.map((attachment) => {
      if (attachment.kind === 'image' && attachment.dataUrl) {
        return `<figure class="df-chat-msg-attachment">
          <img src="${escapeHtml(attachment.dataUrl)}" alt="${escapeHtml(attachment.name || 'Attached image')}">
          <figcaption class="df-chat-attachment-name">${escapeHtml(attachment.name || 'Image')}</figcaption>
        </figure>`;
      }
      return `<span class="df-chat-msg-file">▤ ${escapeHtml(attachment.name || 'Attached file')}</span>`;
    }).join('');
    return `${text ? `<div class="df-chat-bubble-text">${escapeHtml(text).replace(/\n/g, '<br>')}</div>` : ''}`
      + (previews ? `<div class="df-chat-msg-attachments">${previews}</div>` : '');
  }

  function imageInputSupported(engine) {
    if (engine?.supportsVision || engine?.mmprojPath) return true;
    if (Array.isArray(engine?.capabilities) && engine.capabilities.includes('vision')) return true;
    const model = selectedCatalogModel()
      || catalogModels.find((entry) => entry.server_id === engine?.id || entry.id === engine?.modelId);
    const capabilities = Array.isArray(model?.capabilities) ? model.capabilities : [];
    const haystack = [
      model?.label,
      model?.filename,
      model?.id,
      model?.path,
      model?.pipeline_tag,
      ...capabilities,
    ].join(' ').toLowerCase();
    return capabilities.some((item) => IMAGE_CAPABILITY_PATTERN.test(String(item).toLowerCase()))
      || IMAGE_CAPABILITY_PATTERN.test(haystack);
  }

  function buildMessageContent(text, attachments) {
    const parts = [];
    if (text) parts.push({ type: 'text', text });
    attachments.forEach((attachment) => {
      if (attachment.kind === 'text') {
        parts.push({
          type: 'text',
          text: `[Attached file: ${attachment.name}]\n${attachment.text}`,
        });
      } else if (attachment.kind === 'image') {
        parts.push({ type: 'image_url', image_url: { url: attachment.dataUrl } });
      }
    });
    return parts.length === 1 && parts[0].type === 'text' ? parts[0].text : parts;
  }

  function uid() {
    return `chat-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  }

  function modelCatalogKey(model) {
    return model?.chat_model_key || model?.server_id || model?.path || model?.id || '';
  }

  function normalizeModelToken(value) {
    return String(value || '')
      .replace(/\\/g, '/')
      .trim()
      .toLowerCase()
      .replace(/^library-file:/, '');
  }

  function modelIdentityTokens(model) {
    const tokens = [model?.id, model?.model_id, model?.filename, model?.path]
      .map(normalizeModelToken)
      .filter(Boolean);
    const extras = [];
    for (const token of tokens) {
      const base = token.split('/').pop();
      if (base && base !== token) extras.push(base);
    }
    return [...new Set([...tokens, ...extras])];
  }

  function tokenSetsOverlap(left, right) {
    return left.some((token) => right.includes(token)
      || right.some((other) => other.endsWith(token) || token.endsWith(other)));
  }

  function modelMatchesLoadedServer(model, server) {
    if (!model || !server) return false;
    const loadedTokens = [
      ...(Array.isArray(server.loaded_models) ? server.loaded_models : []),
      server.active_model_id,
    ].map(normalizeModelToken).filter(Boolean);
    const modelTokens = modelIdentityTokens(model);
    const live = server.status === 'loaded' || loadedTokens.length > 0;
    if (live && tokenSetsOverlap(loadedTokens, modelTokens)) return true;

    const boundServerId = String(model.server_id || model.bound_profile_id || '').trim();
    if (boundServerId && boundServerId === String(server.id || '') && live) return true;

    const modelPath = normalizeModelToken(model.path || model.model_path || '');
    if (modelPath && live) {
      const serverPaths = [
        server.target_path,
        server.model_catalog?.target_path,
        ...(Array.isArray(server.model_stack) ? server.model_stack.map((row) => row?.path) : []),
        ...(Array.isArray(server.visible_cards) ? server.visible_cards.map((row) => row?.path) : []),
      ].map(normalizeModelToken).filter(Boolean);
      if (serverPaths.some((row) => row === modelPath || row.endsWith(modelPath) || modelPath.endsWith(row))) {
        return true;
      }
    }

    // Older llama-server builds do not expose loaded_models consistently, but
    // the configured profile checkpoint is still unambiguous.
    const configuredTokens = [
      server.model_id,
      server.model_catalog?.api_model_id,
      server.model_catalog?.target_model_id,
      server.model_catalog?.target_path,
      server.target_path,
    ].map(normalizeModelToken).filter(Boolean);
    return live
      && tokenSetsOverlap(configuredTokens, modelTokens);
  }

  function findLoadedServerForModel(model) {
    if (!model) return null;
    const preferred = String(model.server_id || model.bound_profile_id || '').trim();
    if (preferred) {
      const server = serverById.get(preferred);
      if (modelMatchesLoadedServer(model, server)) return server;
    }
    for (const server of serverById.values()) {
      if (modelMatchesLoadedServer(model, server)) return server;
    }
    return null;
  }

  function modelLoadState(model) {
    if (isCloudCatalogModel(model)) return 'loaded';
    const loaded = findLoadedServerForModel(model);
    if (loaded) {
      if (loaded.status === 'booting' || loaded.booting || loaded.load_progress != null) return 'loading';
      return 'loaded';
    }
    const preferred = serverById.get(String(model?.server_id || model?.bound_profile_id || ''));
    if (preferred && (preferred.status === 'booting' || preferred.booting || preferred.load_progress != null)) {
      return 'loading';
    }
    return 'idle';
  }

  function isChatModel(model) {
    const modality = String(model?.modality || '').trim().toLowerCase();
    const task = String(model?.task || '').trim().toLowerCase();
    return !['embedding', 'stt', 'tts', 'audio'].includes(modality)
      && !['embed', 'embedding', 'transcribe', 'speech', 'tts'].includes(task);
  }

  // DFlash/DSpark accelerator (draft) checkpoints are small companion files, not
  // standalone chat models — never expose them in the Playground pickers. A real
  // DFlash stack (dflash_stack / draft_path / "dflash" capability) is a chat
  // model and must stay visible.
  function isAcceleratorOnlyModel(model) {
    if (window.DFlashModelGroups?.isAcceleratorOnlyModel) {
      return window.DFlashModelGroups.isAcceleratorOnlyModel(model);
    }
    if (!model) return false;
    if (model.dflash_stack || model.draft_path) return false;
    if (model.plain_llm || model.is_adhoc || String(model.role || '') === 'loaded-model') return false;
    const size = Number(model.size_gb);
    if (Number.isFinite(size) && size > 8) return false;
    if (model.accelerator_only === true) return true;
    const name = `${model.filename || ''} ${model.path || ''}`.toLowerCase();
    return /\.gguf/i.test(name) && /dflash|dspark|(?:^|[^a-z])draft(?:[^a-z]|$)/.test(name);
  }

  function appendLoadedChatModels(models) {
    const result = models.filter((model) => (
      isCloudCatalogModel(model)
      || !model.chat_model_key
      || modelMatchesLoadedServer(model, serverById.get(String(model.server_id || '')))
    ));
    const catalogServerIds = new Set(
      result.map((model) => String(model.server_id || '').trim()).filter(Boolean),
    );
    for (const server of allServers) {
      if (server.engine_mode === 'embedding' || server.model_kind === 'embedding') continue;
      if (catalogServerIds.has(String(server.id || ''))) continue;
      const loadedIds = Array.isArray(server.loaded_models) ? server.loaded_models : [];
      for (const loadedId of loadedIds) {
        const token = normalizeModelToken(loadedId);
        if (!token) continue;
        if (result.some((model) => model.server_id === server.id && modelMatchesLoadedServer(model, server))) continue;
        const rows = [
          ...(Array.isArray(server.visible_cards) ? server.visible_cards : []),
          ...(Array.isArray(server.model_stack) ? server.model_stack : []),
        ];
        const row = rows.find((entry) => [entry?.id, entry?.model_id, entry?.path, entry?.model_path]
          .map(normalizeModelToken).includes(token));
        const path = row?.path || row?.model_path || '';
        const label = row?.title || row?.label || loadedId || server.label || server.id;
        result.push({
          id: loadedId,
          model_id: loadedId,
          chat_model_key: `${server.id}::${loadedId}`,
          server_id: server.id,
          label,
          filename: path.split(/[\\/]/).pop() || loadedId,
          path,
          loadable: !!path,
          source: 'loaded',
          modality: 'llm',
          task: 'chat',
          capabilities: row?.capabilities || [],
          size_gb: row?.size_gb,
        });
      }
    }
    return result;
  }

  function checkpointLabel(model) {
    if (window.DFlashModelGroups?.defaultOptionLabel) {
      return window.DFlashModelGroups.defaultOptionLabel(model);
    }
    const label = model.label || model.filename || model.id || 'Model';
    const filename = String(model.filename || '').trim();
    const title = filename && label && filename.localeCompare(label, undefined, { sensitivity: 'base' }) !== 0
      ? `${label} — ${filename}`
      : label;
    const parts = [title];
    if (model.quant && model.quant !== '—') parts.push(model.quant);
    return parts.join(' · ');
  }

  function engineStatusLabel(server) {
    if (!server) return 'unknown';
    if (server.status === 'loaded') return 'loaded';
    if (server.status === 'booting' || server.booting) return 'loading';
    if (server.running || server.status === 'running') return 'idle';
    return 'stopped';
  }

  function isCloudCatalogModel(model) {
    return !!(model && (model.cloud === true || model.always_ready === true || model.source === 'cloud' || model.cloud_provider || model.provider_id));
  }

  function chatReadyEngine() {
    const selected = selectedCatalogModel();
    if (isCloudCatalogModel(selected)) {
      const modelId = String(selected.id || selected.model_id || '').trim();
      const providerId = String(selected.cloud_provider || selected.provider_id || '').trim();
      if (!modelId || !providerId) return null;
      return {
        id: `cloud:${providerId}`,
        label: selected.label || modelId,
        port: 0,
        modelId,
        inference: {},
        supportsVision: false,
        mmprojPath: '',
        capabilities: Array.isArray(selected.capabilities) ? selected.capabilities : [],
        cloud: true,
        cloudProvider: providerId,
      };
    }
    const live = findLoadedServerForModel(selected);
    const pick = document.getElementById('chatEnginePick');
    if (live && pick && pick.value !== live.id) {
      pick.value = live.id;
      syncSessionEngine();
    }
    const serverId = String(live?.id || pick?.value || '').trim();
    const server = serverById.get(serverId);
    if (!server || server.status !== 'loaded') return null;
    const loadedModels = Array.isArray(server.loaded_models) ? server.loaded_models : [];
    const modelId = String(
      (selected && modelLoadState(selected) === 'loaded'
        ? selected.id || selected.model_id || selected.filename
        : '')
      || server.active_model_id
      || loadedModels[0]
      || server.model_id
      || '',
    ).trim();
    if (!modelId) return null;
    return {
      id: server.id,
      label: server.label || server.id,
      port: server.port,
      modelId,
      inference: server.inference_settings || {},
      supportsVision: server.supports_vision === true,
      mmprojPath: String(server.mmproj_path || '').trim(),
      capabilities: Array.isArray(server.capabilities) ? server.capabilities : [],
    };
  }

  function loadSessions() {
    try {
      const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
      sessions = Array.isArray(parsed) ? parsed : [];
    } catch {
      sessions = [];
    }
    if (!sessions.length) {
      const first = createSession();
      sessions.push(first);
      activeId = first.id;
    }
    if (!sessions.some((s) => s.id === activeId)) {
      activeId = sessions[0]?.id || '';
    }
    persist();
  }

  function persist() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    if (activeId) localStorage.setItem(ACTIVE_KEY, activeId);
    if (selectedCheckpointKey) localStorage.setItem(CHECKPOINT_KEY, selectedCheckpointKey);
  }

  function activeSession() {
    return sessions.find((s) => s.id === activeId) || null;
  }

  function createSession() {
    const first = allServers[0];
    return {
      id: uid(),
      title: 'New chat',
      serverId: first?.id || '',
      modelId: '',
      messages: [],
      createdAt: Date.now(),
      pinned: false,
    };
  }

  function sessionTitle(session) {
    if (session.title && session.title !== 'New chat') return session.title;
    const first = session.messages.find((m) => m.role === 'user');
    const text = contentText(first?.content).trim().replace(/\s+/g, ' ');
    if (!text) {
      const names = (first?.attachments || []).map((attachment) => attachment.name).filter(Boolean);
      return names.length ? names.join(', ') : 'New chat';
    }
    return text.length > 42 ? `${text.slice(0, 42)}…` : text;
  }

  function selectedCatalogModel() {
    const loadable = playgroundLoadableModels();
    return loadable.find((m) => modelCatalogKey(m) === selectedCheckpointKey)
      || catalogModels.find((m) => (
        modelCatalogKey(m) === selectedCheckpointKey && !m.library_file
      ))
      || null;
  }

  function syncEngineToModel(model = selectedCatalogModel()) {
    const live = findLoadedServerForModel(model);
    const serverId = String(live?.id || model?.server_id || model?.bound_profile_id || '').trim();
    if (!serverId || !serverById.has(serverId)) return '';
    const enginePick = document.getElementById('chatEnginePick');
    if (enginePick) enginePick.value = serverId;
    const session = activeSession();
    if (session) session.serverId = serverId;
    return serverId;
  }

  let catalogRefreshGen = 0;
  let catalogLoaded = false;
  let catalogRetryTimer = null;
  let catalogRetryAttempt = 0;

  function catalogSignature(models) {
    return models.map((m) => modelCatalogKey(m)).join('\n');
  }

  function catalogStateSignature(models) {
    return models.map((model) => `${modelCatalogKey(model)}:${modelLoadState(model)}`).join('\n');
  }

  function sourceOptionsFor(models) {
    if (window.DFlashModelGroups?.sourceOptions) {
      return window.DFlashModelGroups.sourceOptions(models);
    }
    const seen = new Map();
    for (const model of models || []) {
      const id = String(model?.source || model?.provider || model?.library || 'Local').trim() || 'Local';
      if (!seen.has(id)) {
        const label = id.replace(/[-_]+/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
        seen.set(id, label);
      }
    }
    return [...seen.entries()].sort((a, b) => a[1].localeCompare(b[1]));
  }

  function playgroundLoadableModels() {
    const loadEngine = window.DFlashModelsLive?.getLoadEngine?.() || 'dflash';
    const hfFilter = window.DFlashModelsLive?.isHfEngineModel;
    const readyModels = catalogModels.filter((model) => (
      (isCloudCatalogModel(model) || model.loadable !== false)
      && model.path_missing !== true
      && model.draft_path_missing !== true
    ));
    const loadableModels = readyModels.filter((model) => (
      window.DFlashModelGroups?.isPickerVisibleModel?.(model, catalogModels)
      ?? !isAcceleratorOnlyModel(model)
    ));
    return window.DFlashModelGroups?.modelsForLoadPicker?.(
      loadableModels,
      loadEngine,
      hfFilter,
    ) || loadableModels;
  }

  function scheduleCatalogRetry() {
    if (catalogRetryTimer || catalogRetryAttempt >= 5 || document.body.dataset.activeView !== 'chat') return;
    const delay = Math.min(5000, 750 * (2 ** catalogRetryAttempt));
    catalogRetryAttempt += 1;
    catalogRetryTimer = window.setTimeout(() => {
      catalogRetryTimer = null;
      void refreshCatalog({ force: true });
    }, delay);
  }

  function noteCatalogResult() {
    if (catalogLoaded) document.body.dataset.chatCatalog = 'ready';
    if (catalogModels.length) {
      catalogRetryAttempt = 0;
      if (catalogRetryTimer) {
        window.clearTimeout(catalogRetryTimer);
        catalogRetryTimer = null;
      }
    } else {
      scheduleCatalogRetry();
    }
  }

  // Live engine status arrives from several requests that can finish out of
  // order. Each one takes a ticket when it starts; an older answer never
  // overwrites a newer one (that made Chat flip Loaded / Not loaded).
  let serversTicket = 0;
  let serversAppliedTicket = 0;
  let haveLiveServers = false;

  function takeServersTicket() {
    serversTicket += 1;
    return serversTicket;
  }

  function applyServersData(serversData, { ticket = 0, profilesOnly = false } = {}) {
    if (!profilesOnly) {
      if (ticket && ticket < serversAppliedTicket) return false;
      if (ticket) serversAppliedTicket = ticket;
    }
    let nextServers = (serversData.servers || []).filter((s) => s.enabled !== false);
    if (!nextServers.length) {
      nextServers = (serversData.all_servers || []).filter((s) => s.enabled !== false);
    }
    if (profilesOnly && haveLiveServers) {
      // Profiles carry no load status: keep what the last live answer said.
      nextServers = nextServers.map((s) => (serverById.has(s.id) ? { ...s, ...serverById.get(s.id) } : s));
    }
    if (!profilesOnly) haveLiveServers = true;
    allServers = nextServers;
    serverById = new Map(allServers.map((s) => [s.id, s]));
    if (typeof serversData?.pipeline_standby === 'boolean') {
      pipelineStandby = serversData.pipeline_standby;
    } else {
      pipelineStandby = !allServers.some((s) => s.engine_on === true);
    }
    renderStandbyBanner();
    return true;
  }

  function renderStandbyBanner() {
    const banner = document.getElementById('chatStandbyBanner');
    if (!banner) return;
    banner.classList.toggle('hidden', consolePipelineActive());
  }

  function gotoEnginesTab() {
    window.DFlashShell?.setView?.('server');
  }

  async function refreshCatalog({ force = false } = {}) {
    const gen = ++catalogRefreshGen;
    if (force && catalogRetryTimer) {
      window.clearTimeout(catalogRetryTimer);
      catalogRetryTimer = null;
    }
    const enginePick = document.getElementById('chatEnginePick');
    const modelPick = document.getElementById('chatCheckpointPick');
    const loadBtn = document.getElementById('chatLoadBtn');
    const showLoading = force || !catalogLoaded;

    if (showLoading) {
      setSelectLoading(enginePick, true, 'Loading engines…');
      setSelectLoading(modelPick, true, 'Loading models…');
      if (loadBtn) loadBtn.disabled = true;
      window.DFlashStatusFeed?.setTransient?.('Loading engines and models…', {
        secondary: 'Scanning local model libraries',
        ttlMs: 30000,
      });
    }

    try {
      const loadEngine = window.DFlashModelsLive?.getLoadEngine?.() || 'dflash';
      const modelsPath = (loadEngine === 'vllm' || loadEngine === 'transformers')
        ? '/api/models'
        : '/api/models?quick=1';
      const [profilesData, quickModelsData] = await Promise.all([
        api('/api/servers/profiles', { timeoutMs: 15000 }),
        api(modelsPath, { timeoutMs: loadEngine === 'vllm' || loadEngine === 'transformers' ? 60000 : 15000 }),
      ]);
      if (gen !== catalogRefreshGen) return;
      applyServersData(profilesData, { profilesOnly: true });
      catalogModels = (quickModelsData.models || [])
        .filter((m) => (m.path || m.server_id || m.id) && isChatModel(m) && !isAcceleratorOnlyModel(m));
      catalogModels = appendLoadedChatModels(catalogModels);
      catalogLoaded = true;
      noteCatalogResult();
      renderPickers();
      if (showLoading) {
        setSelectLoading(enginePick, false);
        setSelectLoading(modelPick, false);
      }
      updateComposerState();
    } catch {
      if (gen !== catalogRefreshGen) return;
      if (!catalogLoaded) {
        allServers = [];
        serverById = new Map();
        catalogModels = [];
        renderPickers();
        setSelectLoading(enginePick, false);
        setSelectLoading(modelPick, false);
        scheduleCatalogRetry();
      }
    }

    try {
      const serversTicketNow = takeServersTicket();
      const [serversData, modelsData] = await Promise.all([
        api('/api/servers?include_external=0', { timeoutMs: 15000 }),
        api('/api/models', { timeoutMs: 30000 }),
      ]);
      if (gen !== catalogRefreshGen) return;
      applyServersData(serversData, { ticket: serversTicketNow });
      const nextModels = (modelsData.models || [])
        .filter((m) => (m.path || m.server_id || m.id) && isChatModel(m) && !isAcceleratorOnlyModel(m));
      const mergedModels = appendLoadedChatModels(nextModels);
      const modelsChanged = catalogSignature(mergedModels) !== catalogSignature(catalogModels);
      catalogModels = mergedModels;
      catalogLoaded = true;
      noteCatalogResult();
      if (modelsChanged || showLoading) renderPickers();
      else {
        renderEnginePicker();
        renderCheckpointPicker();
      }
      updateComposerState();
      window.DFlashStatusFeed?.refresh?.();
    } catch {
      if (gen !== catalogRefreshGen) return;
      if (!catalogLoaded) {
        window.DFlashStatusFeed?.note?.('Could not load engines and models', 'Try again in a moment');
        scheduleCatalogRetry();
      }
    }
  }

  async function refreshStatus({ fresh = false } = {}) {
    try {
      const ticket = takeServersTicket();
      const serversData = await api(
        `/api/servers?include_external=0${fresh ? '&fresh=1' : ''}`,
        { timeoutMs: fresh ? 30000 : 15000 },
      );
      if (!applyServersData(serversData, { ticket })) return;
      catalogModels = appendLoadedChatModels(catalogModels);
      renderEnginePicker();
      renderCheckpointPicker();
      updateComposerState();
    } catch {
      /* keep last known state */
    }
  }

  function renderEnginePicker() {
    const pick = document.getElementById('chatEnginePick');
    if (!pick) return;

    const session = activeSession();
    const prev = pick.value || session?.serverId || '';
    const options = ['<option value="">Select engine…</option>'];
    for (const server of allServers) {
      const status = engineStatusLabel(server);
      const suffix = ` · ${status}`;
      const selected = server.id === prev ? ' selected' : '';
      options.push(
        `<option value="${escapeHtml(server.id)}"${selected}>${escapeHtml(server.label || server.id)}${escapeHtml(suffix)}</option>`,
      );
    }
    const nextHtml = options.join('');
    if (pick.innerHTML !== nextHtml) pick.innerHTML = nextHtml;
    if (prev && allServers.some((s) => s.id === prev)) pick.value = prev;
    else if (allServers[0]) pick.value = allServers[0].id;
  }

  function renderCheckpointPicker() {
    const pick = document.getElementById('chatCheckpointPick');
    if (!pick) return;

    const storedKey = readCheckpointKeyFromStorage();
    if (storedKey && storedKey !== selectedCheckpointKey) {
      selectedCheckpointKey = storedKey;
    }
    const prev = pick.value || selectedCheckpointKey || '';
    const sourceKey = String(selectedSource || '').trim().toLowerCase();
    const loadEngine = window.DFlashModelsLive?.getLoadEngine?.() || 'dflash';
    const sig = `${catalogSignature(catalogModels)}:${catalogStateSignature(catalogModels)}:${sourceKey}:${loadEngine}`;
    if (pick.dataset.catalogSig === sig && prev && playgroundLoadableModels().some((m) => modelCatalogKey(m) === prev)) {
      return;
    }
    pick.dataset.catalogSig = sig;

    const engineModels = playgroundLoadableModels();
    const visibleModels = selectedSource
      ? engineModels.filter((m) => String(window.DFlashModelGroups?.sourceIdFor?.(m) || '').trim().toLowerCase() === sourceKey)
      : engineModels;
    const visibleKeys = new Set(visibleModels.map((m) => modelCatalogKey(m)));
    const preferred = readPreferredModel();
    // A model on this PC's GPU beats a cloud model (cloud always counts as loaded).
    const loadedVisible = visibleModels.find((m) => !isCloudCatalogModel(m) && modelLoadState(m) === 'loaded')
      || visibleModels.find((m) => modelLoadState(m) === 'loaded');
    // The remembered choice wins; then what was shown; then a loaded model; then the first.
    const want = (preferred && visibleKeys.has(preferred) && preferred)
      || (prev && visibleKeys.has(prev) && prev)
      || (loadedVisible && modelCatalogKey(loadedVisible))
      || (visibleModels[0] && modelCatalogKey(visibleModels[0]))
      || '';
    if (window.DFlashModelGroups?.renderGroupedSelectOptions) {
      pick.innerHTML = window.DFlashModelGroups.renderGroupedSelectOptions(visibleModels, {
        catalogKey: modelCatalogKey,
        consoleFirst: true,
        optionLabel: (model) => {
          const state = modelLoadState(model);
          const suffix = state === 'loaded' ? ' · Loaded' : state === 'loading' ? ' · Loading…' : '';
          return `${checkpointLabel(model)}${suffix}`;
        },
        optionClass: (model) => (modelLoadState(model) === 'loaded' ? 'is-loaded' : ''),
        placeholder: 'Select model…',
        selectedKey: want,
      });
    } else {
      const sorted = window.DFlashModelGroups?.sortModels?.(visibleModels, {
        optionLabel: (model) => checkpointLabel(model),
      }) || visibleModels.slice().sort((a, b) => String(a.label || '').localeCompare(String(b.label || '')));
      const options = ['<option value="">Select model…</option>'];
      for (const model of sorted) {
        const key = modelCatalogKey(model);
        const selected = key === want ? ' selected' : '';
        const state = modelLoadState(model);
        const suffix = state === 'loaded' ? ' · Loaded' : state === 'loading' ? ' · Loading…' : '';
        options.push(
          `<option value="${escapeHtml(key)}"${selected}>${escapeHtml(`${checkpointLabel(model)}${suffix}`)}</option>`,
        );
      }
      pick.innerHTML = options.join('');
    }
    window.DFlashSelectTheme?.syncSelect?.(pick);

    if (want) {
      pick.value = want;
      selectedCheckpointKey = want;
      window.DFlashSelectTheme?.syncSelect?.(pick);
    }
  }

  function renderPickers() {
    renderEnginePicker();
    renderSourcePicker();
    renderCheckpointPicker();
  }

  function renderSourcePicker() {
    const pick = document.getElementById('chatSourcePick');
    if (!pick) return;
    const loadableModels = playgroundLoadableModels();
    const options = ['<option value="">All providers</option>'];
    for (const [id, label] of sourceOptionsFor(loadableModels)) {
      options.push(`<option value="${escapeHtml(id)}">${escapeHtml(label)}</option>`);
    }
    pick.innerHTML = options.join('');
    pick.value = selectedSource;
    pick.disabled = false;
    pick.classList.remove('is-loading');
    window.DFlashSelectTheme?.syncSelect?.(pick);
  }

  function syncSessionEngine() {
    const session = activeSession();
    const pick = document.getElementById('chatEnginePick');
    if (!session || !pick) return;
    session.serverId = pick.value || '';
    const ready = chatReadyEngine();
    session.modelId = ready?.modelId || '';
    persist();
  }

  function sessionSort(a, b) {
    const pinOrder = Number(Boolean(b.pinned)) - Number(Boolean(a.pinned));
    if (pinOrder) return pinOrder;
    return (b.createdAt || 0) - (a.createdAt || 0);
  }

  function hideSessionContextMenu() {
    const menu = document.getElementById('chatSessionContextMenu');
    if (!menu) return;
    menu.classList.add('hidden');
    menu.setAttribute('aria-hidden', 'true');
    menu.innerHTML = '';
  }

  function commitSessionRename(session, value) {
    const title = String(value || '').trim();
    if (!title) {
      toast('Session name cannot be empty', false);
      return false;
    }
    session.title = title.slice(0, 80);
    persist();
    renderSessionList();
    toast('Session renamed');
    return true;
  }

  function openSessionRenameCard(left, top, session) {
    const menu = document.getElementById('chatSessionContextMenu');
    if (!menu || !session) return;
    menu.innerHTML = `
      <form class="df-chat-session-rename-form">
        <div class="df-chat-session-rename-title">Rename session</div>
        <input class="df-chat-session-rename-input" type="text" maxlength="80" value="${escapeHtml(sessionTitle(session))}" aria-label="Session name">
        <div class="df-chat-session-rename-actions">
          <button type="button" class="lm-btn ghost small" data-cmd="cancel-rename">Cancel</button>
          <button type="submit" class="lm-btn primary small" data-cmd="confirm-rename">Rename</button>
        </div>
      </form>`;
    menu.classList.remove('hidden');
    menu.setAttribute('aria-hidden', 'false');
    const input = menu.querySelector('.df-chat-session-rename-input');
    const boundedLeft = Math.min(left, Math.max(8, window.innerWidth - menu.offsetWidth - 8));
    const boundedTop = Math.min(top, Math.max(8, window.innerHeight - menu.offsetHeight - 8));
    menu.style.left = `${boundedLeft}px`;
    menu.style.top = `${boundedTop}px`;
    input?.focus();
    input?.select();
    const form = menu.querySelector('form');
    form?.addEventListener('click', (clickEvent) => clickEvent.stopPropagation());
    form?.addEventListener('submit', (submitEvent) => {
      submitEvent.preventDefault();
      if (commitSessionRename(session, input?.value)) hideSessionContextMenu();
    });
    menu.querySelector('[data-cmd="cancel-rename"]')?.addEventListener('click', (clickEvent) => {
      clickEvent.stopPropagation();
      hideSessionContextMenu();
    });
    input?.addEventListener('keydown', (keyEvent) => {
      if (keyEvent.key === 'Escape') {
        keyEvent.preventDefault();
        hideSessionContextMenu();
      }
    });
  }

  function openSessionContextMenu(event, session) {
    const menu = document.getElementById('chatSessionContextMenu');
    if (!menu || !session) return;
    menu.innerHTML = `
      <button type="button" data-cmd="rename">Rename session</button>
      <button type="button" data-cmd="pin">${session.pinned ? 'Unpin from top' : 'Pin to top'}</button>
      <hr>
      <button type="button" data-cmd="delete">Delete session</button>`;
    menu.classList.remove('hidden');
    menu.setAttribute('aria-hidden', 'false');
    const left = Math.min(event.clientX, Math.max(8, window.innerWidth - menu.offsetWidth - 8));
    const top = Math.min(event.clientY, Math.max(8, window.innerHeight - menu.offsetHeight - 8));
    menu.style.left = `${left}px`;
    menu.style.top = `${top}px`;
    menu.querySelectorAll('button[data-cmd]').forEach((button) => {
      button.addEventListener('click', (clickEvent) => {
        clickEvent.stopPropagation();
        if (button.dataset.cmd === 'rename') {
          const rect = menu.getBoundingClientRect();
          openSessionRenameCard(rect.left, rect.top, session);
          return;
        }
        void runSessionContextCommand(button.dataset.cmd, session);
        hideSessionContextMenu();
      });
    });
  }

  async function runSessionContextCommand(command, session) {
    if (!session) return;
    if (command === 'pin') {
      session.pinned = !session.pinned;
      persist();
      renderSessionList();
      toast(session.pinned ? 'Session pinned to top' : 'Session unpinned');
      return;
    }
    if (command === 'delete') {
      if (!window.confirm(`Delete session “${sessionTitle(session)}”?`)) return;
      const wasActive = session.id === activeId;
      sessions = sessions.filter((entry) => entry.id !== session.id);
      if (!sessions.length) {
        const replacement = createSession();
        sessions.push(replacement);
        activeId = replacement.id;
      } else if (wasActive) {
        activeId = sessions.slice().sort(sessionSort)[0]?.id || '';
      }
      persist();
      renderAll();
      toast('Session deleted');
    }
  }

  function renderSessionList() {
    const list = document.getElementById('chatSessionList');
    if (!list) return;
    list.innerHTML = sessions
      .slice()
      .sort(sessionSort)
      .map((session) => {
        const active = session.id === activeId ? ' active' : '';
        const meta = session.messages.length ? `${session.messages.length} msgs` : 'Empty';
        return `<button type="button" class="df-chat-session${active}" data-chat-id="${escapeHtml(session.id)}">
          <span class="df-chat-session-title">${escapeHtml(sessionTitle(session))}</span>
          <span class="df-chat-session-meta">${escapeHtml(meta)}</span>
        </button>`;
      })
      .join('');

    list.querySelectorAll('[data-chat-id]').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeId = btn.dataset.chatId || '';
        clearPendingAttachments();
        persist();
        renderAll();
      });
      btn.addEventListener('contextmenu', (event) => {
        event.preventDefault();
        event.stopPropagation();
        const session = sessions.find((entry) => entry.id === btn.dataset.chatId);
        if (session) openSessionContextMenu(event, session);
      });
    });
  }

  const SPEAK_BUTTON = '<button type="button" class="df-chat-speak-btn" data-chat-speak title="Listen" aria-label="Read this message aloud">'
    + '<svg class="df-ico" viewBox="0 0 24 24" width="17" height="17" aria-hidden="true">'
    + '<path d="M4 9.2h3.2L12 5v14l-4.8-4.2H4a1 1 0 0 1-1-1v-3.6a1 1 0 0 1 1-1z" fill="url(#dfIcoSpeaker)"/>'
    + '<path class="df-wave" d="M15.5 9a4.2 4.2 0 0 1 0 6" fill="none" stroke="url(#dfIcoSpeaker)" stroke-width="2" stroke-linecap="round"/>'
    + '<path class="df-wave" d="M18.3 6.3a8 8 0 0 1 0 11.4" fill="none" stroke="url(#dfIcoSpeaker)" stroke-width="2" stroke-linecap="round"/></svg></button>';

  function renderMessages() {
    const box = document.getElementById('chatMessages');
    const welcome = document.getElementById('chatWelcome');
    const session = activeSession();
    if (!box || !welcome) return;

    const messages = session?.messages || [];
    welcome.classList.toggle('hidden', messages.length > 0);
    box.innerHTML = messages.map((msg, idx) => {
      const role = msg.role === 'user' ? 'user' : 'assistant';
      const body = role === 'assistant'
        ? `<div class="df-chat-bubble-text df-chat-markdown">${renderMarkdown(msg.content || '')}</div>`
        : renderUserMessage(msg);
      const stats = msg.stats
        ? `<div class="df-chat-msg-stats">${escapeHtml(msg.stats)}</div>`
        : '';
      const pending = msg.pending
        ? '<span class="df-chat-typing"><span class="df-chat-typing-label">Generating</span><span>.</span><span>.</span><span>.</span></span>'
        : '';
      const pendingClass = msg.pending ? ' is-generating' : '';
      return `<article class="df-chat-msg df-chat-msg-${role}${pendingClass}" data-msg-idx="${idx}"${msg.pending ? ' aria-live="polite"' : ''}>
        <div class="df-chat-msg-label"><span>${role === 'user' ? 'You' : 'Assistant'}</span>${msg.pending ? '' : SPEAK_BUTTON}</div>
        <div class="df-chat-bubble">${body}${pending}${stats}</div>
      </article>`;
    }).join('');

    box.scrollTop = box.scrollHeight;
  }

  function queueChatRender() {
    if (chatRenderFrame != null) return;
    const render = () => {
      chatRenderFrame = null;
      renderMessages();
      updateComposerState();
    };
    if (typeof window.requestAnimationFrame === 'function') {
      chatRenderFrame = window.requestAnimationFrame(render);
    } else {
      chatRenderFrame = window.setTimeout(render, 0);
    }
  }

  function setStatus(text) {
    const el = document.getElementById('chatStatus');
    if (el) el.textContent = text || '';
  }


  function pathLeafHint(value) {
    const raw = String(value || '').trim().replace(/[\\/]+$/, '');
    if (!raw) return '';
    const parts = raw.split(/[\\/]/);
    return parts[parts.length - 1] || raw;
  }

  function activeModelSecondaryHint(model, engine) {
    if (!model) return '';
    if (isCloudCatalogModel(model)) {
      return String(model.id || model.model_id || engine?.modelId || '').trim();
    }
    const filename = String(model.filename || '').trim();
    const pathHint = pathLeafHint(model.path || model.model_path || filename);
    if (filename && pathHint && pathLeafHint(filename) !== pathHint) {
      return pathHint;
    }
    return pathHint || pathLeafHint(filename) || String(model.id || model.model_id || engine?.modelId || '').trim();
  }

  function renderActiveModelChip() {
    const chip = document.getElementById('chatActiveModel');
    const titleEl = document.getElementById('chatActiveModelTitle');
    const idEl = document.getElementById('chatActiveModelId');
    const tagEl = document.getElementById('chatActiveModelTag');
    if (!chip || !titleEl || !idEl || !tagEl) return;

    const model = selectedCatalogModel();
    const engine = chatReadyEngine();
    const cloud = isCloudCatalogModel(model);

    if (!model) {
      chip.hidden = false;
      chip.classList.add('is-empty');
      titleEl.textContent = 'Select a model above';
      idEl.textContent = '';
      tagEl.textContent = '';
      tagEl.hidden = true;
      tagEl.classList.remove('is-api');
      return;
    }

    const title = String(
      (window.DFlashModelGroups?.defaultOptionLabel?.(model)
        || model.label
        || model.filename
        || model.id
        || 'Model')
    ).trim() || 'Model';
    const secondary = activeModelSecondaryHint(model, engine);
    const showSecondary = secondary
      && secondary.localeCompare(title, undefined, { sensitivity: 'base' }) !== 0;

    chip.hidden = false;
    chip.classList.remove('is-empty');
    titleEl.textContent = title;
    idEl.textContent = showSecondary ? secondary : '';

    let tag = '';
    if (cloud) {
      tag = 'API';
    } else if (engine) {
      const loadEngine = String(window.DFlashModelsLive?.getLoadEngine?.() || '').trim().toLowerCase();
      const engineHints = new Set(['vllm', 'transformers', 'exllama', 'exllamav2', 'ollama']);
      tag = engineHints.has(loadEngine) ? loadEngine : 'Loaded';
    } else if (modelLoadState(model) === 'loading' || loadingCheckpoint) {
      tag = 'Loading';
    }

    tagEl.textContent = tag;
    tagEl.hidden = !tag;
    tagEl.classList.toggle('is-api', cloud && !!tag);
  }

  function updateComposerState() {
    const input = document.getElementById('chatInput');
    const sendBtn = document.getElementById('chatSendBtn');
    const loadBtn = document.getElementById('chatLoadBtn');
    const clearBtn = document.getElementById('chatClearBtn');
    const attachBtn = document.getElementById('chatAttachBtn');
    const session = activeSession();
    renderStandbyBanner();
    renderActiveModelChip();

    if (!playgroundChatAllowed()) {
      if (input) {
        // Typing and dictation work without a model; only Send waits for one.
        input.disabled = false;
        input.placeholder = ENGINE_STANDBY_MSG;
      }
      if (sendBtn) sendBtn.disabled = true;
      if (loadBtn) {
        loadBtn.disabled = true;
        loadBtn.title = ENGINE_STANDBY_MSG;
      }
      if (clearBtn) clearBtn.disabled = !session?.messages?.length;
      if (attachBtn) attachBtn.disabled = true;
      return;
    }

    const engine = chatReadyEngine();
    const selectedModel = selectedCatalogModel();
    const selectedState = modelLoadState(selectedModel);
    const ready = !!engine && !sending && !loadingCheckpoint;
    const loadEngine = window.DFlashModelsLive?.getLoadEngine?.() || 'dflash';
    const hfEngine = loadEngine === 'vllm' || loadEngine === 'transformers';
    const canLoad = (hfEngine || !!document.getElementById('chatEnginePick')?.value)
      && !!selectedModel
      && !sending
      && !loadingCheckpoint;

    if (input) {
      // Always editable: dictated or typed text can be fixed before a model is
      // loaded. Send stays disabled until one is ready.
      input.disabled = false;
      if (loadingCheckpoint) input.placeholder = 'Loading model…';
      else if (!ready) input.placeholder = 'Load a model above to start chatting…';
      else if (sending) input.placeholder = 'Waiting for reply…';
      else {
        const friendly = String(
          selectedModel
            ? (window.DFlashModelGroups?.defaultOptionLabel?.(selectedModel)
              || selectedModel.label
              || selectedModel.filename
              || selectedModel.id
              || '')
            : '',
        ).trim();
        const shortName = friendly.length > 28 ? `${friendly.slice(0, 28)}…` : friendly;
        input.placeholder = shortName
          ? `Message ${shortName}…`
          : 'Message the model… (Enter to send, Shift+Enter for newline)';
      }
    }
    const hasDraft = !!String(input?.value || '').trim() || pendingAttachments.length > 0;
    // Send also works before the model is loaded: it asks to load it first.
    const canSendAfterLoad = !!selectedModel && selectedState !== 'loading' && !sending && !loadingCheckpoint;
    if (sendBtn) {
      sendBtn.disabled = !hasDraft || !(ready || canSendAfterLoad);
      sendBtn.title = ready && selectedState === 'loaded' ? 'Send (Enter)' : 'Load the model and send (Enter)';
    }
    renderNoModelNote(selectedModel, selectedState);
    if (loadBtn) {
      const usingChat = selectedState === 'loaded';
      loadBtn.textContent = usingChat
        ? '✓ Loaded'
        : selectedState === 'loading' || loadingCheckpoint
          ? 'Loading…'
          : 'Load';
      loadBtn.disabled = !canLoad || selectedState === 'loading' || usingChat;
      loadBtn.classList.toggle('is-ready', usingChat);
      loadBtn.title = usingChat ? 'This model is loaded — you can chat now' : 'Load the selected model';
    }
    if (clearBtn) clearBtn.disabled = !session?.messages?.length;
    if (attachBtn) {
      attachBtn.disabled = sending || loadingCheckpoint;
      attachBtn.title = imageInputSupported(chatReadyEngine())
        ? 'Attach images or text files'
        : 'Text files only — this model does not support image input';
    }
  }

  function renderNoModelNote(model, state) {
    const note = document.getElementById('chatNoModelNote');
    const composer = document.querySelector('.lm-view[data-view="chat"] .df-chat-composer');
    const idle = playgroundChatAllowed() && state !== 'loaded' && !loadingCheckpoint && state !== 'loading';
    composer?.classList.toggle('is-idle', idle);
    if (!note) return;
    note.hidden = !idle;
    if (!idle) return;
    const name = model ? checkpointLabel(model) : '';
    note.innerHTML = name
      ? `<span class="df-chat-note-dot" aria-hidden="true"></span><span><strong>${escapeHtml(name)} isn't loaded.</strong> Press <em>Load</em> above, or just send — Chat will ask to load it first.</span>`
      : '<span class="df-chat-note-dot" aria-hidden="true"></span><span><strong>No model loaded.</strong> Pick a model above to start chatting.</span>';
  }

  /** GPU memory the model needs (GB), from the library's estimate or file size. */
  function modelVramNeedGb(model) {
    const est = Number(model?.estimated_vram_mb) || 0;
    if (est > 0) return est / 1024;
    const size = Number(model?.size_gb) || (Number(model?.size_bytes) || 0) / 1024 ** 3;
    return size > 0 ? size + 1 : 0;
  }

  function chatConfirm({ title, body, confirmLabel }) {
    return new Promise((resolve) => {
      const wrap = document.createElement('div');
      wrap.className = 'df-voice-modal df-chat-confirm';
      wrap.innerHTML = `<div class="df-voice-modal-card" role="dialog" aria-modal="true">
        <h3></h3><div class="df-voice-modal-body"></div>
        <div class="df-voice-modal-actions">
          <button type="button" class="lm-btn" data-answer="no">Cancel</button>
          <button type="button" class="lm-btn primary df-voice-primary" data-answer="yes"></button>
        </div></div>`;
      wrap.querySelector('h3').textContent = title;
      wrap.querySelector('.df-voice-modal-body').innerHTML = body;
      wrap.querySelector('[data-answer="yes"]').textContent = confirmLabel;
      const close = (value) => { wrap.remove(); resolve(value); };
      wrap.querySelectorAll('[data-answer]').forEach((btn) => {
        btn.addEventListener('click', () => close(btn.dataset.answer === 'yes'));
      });
      wrap.addEventListener('click', (event) => { if (event.target === wrap) close(false); });
      wrap.addEventListener('keydown', (event) => { if (event.key === 'Escape') close(false); });
      document.body.appendChild(wrap);
      wrap.querySelector('[data-answer="yes"]')?.focus();
    });
  }

  let confirmingLoad = false;

  /** Warn when loading would swap out a model another app may be using. */
  function replaceNote(model) {
    const serverId = String(model?.server_id || model?.bound_profile_id || '').trim();
    const server = serverId ? serverById.get(serverId) : null;
    const others = Array.isArray(server?.loaded_models) ? server.loaded_models.filter(Boolean) : [];
    if (!server || server.status !== 'loaded' || !others.length) return '';
    return `<p class="df-chat-confirm-fit warn">This replaces <strong>${escapeHtml(others.join(', '))}</strong> on the ${escapeHtml(server.label || server.id)} engine. Other apps using it will lose it.</p>`;
  }

  /** Ask before loading the selected model for a message; shows GPU room. */
  async function confirmLoadForSend(model) {
    const name = checkpointLabel(model);
    const need = modelVramNeedGb(model);
    let gpus = [];
    try {
      const resp = await fetch('/api/gpu-devices', { cache: 'no-store' });
      const data = await resp.json();
      gpus = Array.isArray(data?.gpus) ? data.gpus : [];
    } catch (_err) { /* show the question without GPU numbers */ }
    const free = gpus.map((gpu) => Number(gpu.vram_free_gb) || 0);
    const totalFree = free.reduce((sum, value) => sum + value, 0);
    const bestFree = free.length ? Math.max(...free) : 0;
    const fmt = (value) => `${value.toFixed(1)} GB`;
    const freeList = gpus
      .map((gpu) => `${escapeHtml(gpu.display_name || gpu.name || `GPU ${gpu.index}`)} ${fmt(Number(gpu.vram_free_gb) || 0)}`)
      .join(' · ');
    let fit = '';
    if (need && gpus.length) {
      if (need <= bestFree) fit = '<p class="df-chat-confirm-fit ok">Fits on one GPU.</p>';
      else if (need <= totalFree) fit = '<p class="df-chat-confirm-fit warn">Too big for one GPU — it will be split across your GPUs.</p>';
      else fit = '<p class="df-chat-confirm-fit bad">Not enough free GPU memory. Loading may fail, or spill into RAM and run very slowly. Unload another model first.</p>';
    }
    const body = `
      <p><strong>${escapeHtml(name)}</strong> isn't loaded yet. Load it now and send your message?</p>
      <div class="df-chat-confirm-facts">
        ${need ? `<span><span class="df-chat-confirm-key">Needs</span> about ${fmt(need)} of GPU memory</span>` : ''}
        ${freeList ? `<span><span class="df-chat-confirm-key">Free now</span> ${freeList}</span>` : ''}
      </div>
      ${fit}${replaceNote(model)}`;
    return chatConfirm({ title: 'Load model to chat?', body, confirmLabel: 'Load and send' });
  }

  function formatInferenceStats(stats, { live = false } = {}) {
    const source = stats && typeof stats === 'object' ? stats : {};
    const parts = [];
    const generating = live || source.generating === true;
    if (generating) parts.push('Generating');

    const tokens = generating ? source.generating_tokens : source.generation_tokens;
    const tps = generating
      ? source.generating_tokens_per_second
      : source.tokens_per_second;
    if (tokens != null) parts.push(`${Number(tokens) || 0} tok`);
    if (tps != null && Number.isFinite(Number(tps))) {
      parts.push(`${Number(tps).toFixed(1)} t/s`);
    } else if (generating && source.prefill_tokens != null && Number(tokens || 0) <= 0) {
      parts.push(`${Number(source.prefill_tokens) || 0} prefill`);
    }
    return parts.join(' · ');
  }

  function updatePendingAssistantStats(stats) {
    const session = activeSession();
    const pending = [...(session?.messages || [])].reverse().find((msg) => msg?.pending);
    if (!pending) return;
    const label = formatInferenceStats(stats, { live: true }) || 'Generating';
    pending.stats = label;
    if (stats?.generating) setStatus(label);
    queueChatRender();
  }

  async function refreshInferenceStats(serverId, { render = true } = {}) {
    if (!serverId) return null;
    // A remembered id from an older config (e.g. a removed profile) must not
    // keep polling an endpoint that answers 404.
    if (!serverById.has(serverId)) return null;
    const data = await api(
      `/api/servers/${encodeURIComponent(serverId)}/inference-stats`,
      { timeoutMs: 2500 },
    );
    const stats = data?.inference_stats && typeof data.inference_stats === 'object'
      ? data.inference_stats
      : {};
    const server = serverById.get(serverId);
    if (server) server.inference_stats = stats;
    if (render && sending) updatePendingAssistantStats(stats);
    return stats;
  }

  function stopGenerationPolling() {
    if (generationPollTimer) {
      window.clearInterval(generationPollTimer);
      generationPollTimer = null;
    }
    generationPollInFlight = false;
  }

  function startGenerationPolling(serverId) {
    stopGenerationPolling();
    if (!serverId || !serverById.has(serverId)) return;
    const poll = async () => {
      if (!sending || generationPollInFlight) return;
      generationPollInFlight = true;
      try {
        await refreshInferenceStats(serverId);
      } catch {
        /* The stream itself remains authoritative if slot polling is unavailable. */
      } finally {
        generationPollInFlight = false;
      }
    };
    void poll();
    generationPollTimer = window.setInterval(poll, 500);
  }

  function renderAll() {
    renderSessionList();
    renderPickers();
    renderAttachmentTray();
    renderMessages();
    updateComposerState();
  }

  function newChat() {
    const session = createSession();
    sessions.unshift(session);
    activeId = session.id;
    clearPendingAttachments();
    persist();
    renderAll();
    document.getElementById('chatInput')?.focus();
  }

  function clearChat() {
    const session = activeSession();
    if (!session) return;
    session.messages = [];
    session.title = 'New chat';
    clearPendingAttachments();
    persist();
    renderAll();
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  // When the engine reports no progress (a shared router can't measure one
  // model), the bar moves on an estimate from the file size instead of
  // sitting at 8% and looking stuck. A real number always wins.
  const loadModalState = { timer: 0, startedAt: 0, sizeGb: 0, shownPct: 8, realPct: null, label: '' };

  function formatElapsed(ms) {
    const secs = Math.max(0, Math.round(ms / 1000));
    return `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}`;
  }

  function paintLoadModal() {
    const text = document.getElementById('chatLoadModalText');
    const bar = document.getElementById('chatLoadModalBar');
    const elapsedMs = Date.now() - loadModalState.startedAt;
    let pct = loadModalState.realPct;
    if (!Number.isFinite(pct)) {
      // Roughly 3 s per GB from disk to GPU; ease toward 92% and wait there.
      const tau = Math.max(8, (loadModalState.sizeGb || 8) * 3);
      pct = 8 + 84 * (1 - Math.exp(-(elapsedMs / 1000) / tau));
    }
    loadModalState.shownPct = Math.max(loadModalState.shownPct, Math.min(100, pct));
    if (bar) bar.style.width = `${loadModalState.shownPct.toFixed(1)}%`;
    if (text && !loadModalState.warming) {
      const pctLabel = Number.isFinite(loadModalState.realPct) ? ` ${Math.round(loadModalState.realPct)}%` : '';
      text.textContent = `Loading ${loadModalState.label}…${pctLabel} · ${formatElapsed(elapsedMs)}`;
    }
  }

  function showLoadModal(label, detail, sizeGb = 0) {
    window.clearInterval(loadModalState.timer);
    Object.assign(loadModalState, {
      startedAt: Date.now(), sizeGb: Number(sizeGb) || 0, shownPct: 8, realPct: null,
      label: label || 'model', warming: false,
    });
    loadModalState.timer = window.setInterval(paintLoadModal, 500);
    const modal = document.getElementById('chatLoadModal');
    const title = document.getElementById('chatLoadModalTitle');
    const text = document.getElementById('chatLoadModalText');
    const hint = document.getElementById('chatLoadModalHint');
    const bar = document.getElementById('chatLoadModalBar');
    if (!modal) return;
    if (title) title.textContent = 'Loading model';
    if (text) text.textContent = `Loading ${label || 'model'}…`;
    if (hint) hint.textContent = detail || 'Reading weights into GPU. Large models can take a minute.';
    if (bar) bar.style.width = '8%';
    modal.classList.add('open');
    modal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');
  }

  function updateLoadModal(server) {
    const text = document.getElementById('chatLoadModalText');
    const hint = document.getElementById('chatLoadModalHint');
    const bar = document.getElementById('chatLoadModalBar');
    const norm = window.DFlashLoadProgress?.normalize?.(server?.load_progress) || {
      pct: Number.isFinite(Number(server?.load_progress)) ? Number(server.load_progress) : null,
      detail: '',
    };
    const progress = norm.pct;
    const label = server?.model_id || server?.label || server?.active_model_id || 'model';
    const warming = server?.warming || server?.runtime_id === 'freetoken';
    loadModalState.warming = Boolean(warming);
    if (Number.isFinite(progress) && progress > 0) {
      loadModalState.realPct = progress;
      if (warming) {
        if (bar) bar.style.width = `${Math.min(100, Math.max(8, progress))}%`;
        if (text) text.textContent = `Warming ${label}… ${Math.round(progress)}%`;
      } else {
        paintLoadModal();
      }
      if (hint) {
        hint.textContent = warming
          ? (norm.detail || 'Building expert banks in WSL. Chat stays disabled until warmup finishes.')
          : (progress >= 90 ? 'Finishing GPU setup…' : 'Reading weights into GPU.');
      }
      return;
    }
    if (warming && text && !text.textContent.includes('%')) {
      text.textContent = `Warming ${label}…`;
    }
    if (hint && warming && norm.detail) hint.textContent = norm.detail;
  }

  function hideLoadModal() {
    window.clearInterval(loadModalState.timer);
    loadModalState.timer = 0;
    const modal = document.getElementById('chatLoadModal');
    if (!modal) return;
    modal.classList.remove('open');
    modal.setAttribute('aria-hidden', 'true');
    if (!document.querySelector('.lm-modal.open')) {
      document.body.classList.remove('modal-open');
    }
  }

  function setupChatSidebarResize() {
    const sidebar = document.querySelector('.df-chat-sidebar');
    const handle = document.getElementById('chatSidebarResizeHandle');
    if (!sidebar || !handle) return;
    const widthMin = 140;
    const widthMax = 420;
    const applyStored = () => {
      const stored = window.DFlashUiLayout?.getNumber?.('chat_sidebar_width');
      if (Number.isFinite(stored) && stored >= widthMin) {
        const width = clamp(stored, widthMin, widthMax);
        sidebar.style.width = `${width}px`;
        sidebar.style.flexBasis = `${width}px`;
      }
    };
    applyStored();
    window.DFlashUiLayout?.whenReady?.().then(applyStored);

    const startResize = (clientX) => {
      const startX = clientX;
      const startW = sidebar.getBoundingClientRect().width;
      document.body.classList.add('lm-resizing-chat-sidebar');
      const onMove = (ev) => {
        const x = ev.clientX ?? ev.touches?.[0]?.clientX;
        if (x == null) return;
        if (ev.cancelable) ev.preventDefault();
        const next = clamp(startW + (x - startX), widthMin, widthMax);
        sidebar.style.width = `${next}px`;
        sidebar.style.flexBasis = `${next}px`;
      };
      const onUp = () => {
        document.body.classList.remove('lm-resizing-chat-sidebar');
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
        window.removeEventListener('touchmove', onMove);
        window.removeEventListener('touchend', onUp);
        const width = Math.round(sidebar.getBoundingClientRect().width);
        window.DFlashUiLayout?.setNumber?.('chat_sidebar_width', width);
      };
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
      window.addEventListener('touchmove', onMove, { passive: false });
      window.addEventListener('touchend', onUp);
    };

    handle.addEventListener('mousedown', (e) => {
      e.preventDefault();
      startResize(e.clientX);
    });
    handle.addEventListener('touchstart', (e) => {
      const touch = e.touches[0];
      if (!touch) return;
      e.preventDefault();
      startResize(touch.clientX);
    }, { passive: false });
  }

  async function loadCheckpoint() {
    if (!playgroundChatAllowed()) {
      toast(ENGINE_STANDBY_MSG, false);
      return;
    }
    const model = selectedCatalogModel();
    const loadEngine = window.DFlashModelsLive?.getLoadEngine?.() || 'dflash';
    if ((loadEngine === 'vllm' || loadEngine === 'transformers') && model) {
      if (!window.DFlashModelsLive?.isHfEngineModel?.(model)) {
        toast('vLLM and Transformers need a Hugging Face model folder, not a GGUF file.', false);
        return;
      }
      loadingCheckpoint = true;
      const label = model.label || model.id;
      showLoadModal(label, `Loading on ${loadEngine === 'vllm' ? 'vLLM' : 'Transformers'}…`);
      setStatus(`Loading ${label} on ${loadEngine === 'vllm' ? 'vLLM' : 'Transformers'}…`);
      renderAll();
      try {
        await window.DFlashModelsLive.loadModel({ ...model, runtime_id: loadEngine });
        await refreshStatus({ fresh: true });
        const pick = document.getElementById('chatEnginePick');
        if (pick) pick.value = loadEngine;
        syncSessionEngine();
        setStatus('Model loaded — you can chat now');
      } catch (err) {
        toast(err.message || 'Load failed', false);
        setStatus('');
      } finally {
        loadingCheckpoint = false;
        hideLoadModal();
        renderAll();
      }
      return;
    }
    if (!model) {
      toast('Select an engine and model', false);
      return;
    }
    if (!window.DFlashServerLive?.loadModelOnServer) {
      toast('Engine loader is not ready', false);
      return;
    }

    const live = findLoadedServerForModel(model);
    if (live) {
      const pick = document.getElementById('chatEnginePick');
      if (pick) pick.value = live.id;
      syncSessionEngine();
      setStatus('Model already loaded — you can chat now');
      updateComposerState();
      document.getElementById('chatInput')?.focus();
      toast('Model already loaded');
      return;
    }

    const serverId = syncEngineToModel(model)
      || document.getElementById('chatEnginePick')?.value;
    if (!serverId) {
      toast('Select an engine and model', false);
      return;
    }

    loadingCheckpoint = true;
    const label = model.label || model.id;
    showLoadModal(label, '', modelVramNeedGb(model) || model.size_gb);
    setStatus(`Loading ${label}…`);
    renderAll();
    try {
      const loaded = await window.DFlashServerLive.loadModelOnServer(serverId, model, {
        onProgress: (server) => updateLoadModal(server || { label }),
      });
      if (!loaded) {
        setStatus('');
        return;
      }
      await refreshStatus({ fresh: true });
      syncSessionEngine();
      setStatus('Model loaded — you can chat now');
    } catch (err) {
      toast(err.message || 'Load failed', false);
      setStatus('');
    } finally {
      loadingCheckpoint = false;
      hideLoadModal();
      renderAll();
    }
  }

  function responseText(value) {
    if (typeof value === 'string') return value;
    if (Array.isArray(value)) {
      return value
        .map((part) => {
          if (typeof part === 'string') return part;
          return String(part?.text || part?.content || '');
        })
        .join('');
    }
    if (value && typeof value === 'object') {
      return String(value.text || value.content || '');
    }
    return '';
  }

  function streamDeltaText(payload) {
    const choice = payload?.choices?.[0] || {};
    const delta = choice.delta || {};
    return responseText(delta.content ?? delta.text ?? choice.text ?? choice.message?.content);
  }

  function streamMessageText(payload) {
    const choice = payload?.choices?.[0] || {};
    return responseText(choice.message?.content ?? choice.text ?? payload?.content);
  }

  function parseSseBlock(block) {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n')
      .trim();
    if (!data || data === '[DONE]') return null;
    try {
      const parsed = JSON.parse(data);
      return parsed && typeof parsed === 'object' ? parsed : null;
    } catch {
      return null;
    }
  }

  async function readChatResponse(resp, onDelta) {
    const contentType = String(resp.headers.get('content-type') || '').toLowerCase();
    const isStream = contentType.includes('text/event-stream')
      && resp.body
      && typeof resp.body.getReader === 'function';
    if (!isStream) {
      let payload = null;
      try {
        payload = await resp.json();
      } catch {
        payload = {};
      }
      return {
        payload,
        content: streamMessageText(payload),
        usage: payload?.usage || null,
        timings: payload?.timings || null,
      };
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let content = '';
    let usage = null;
    let timings = null;

    const consume = (block) => {
      const payload = parseSseBlock(block);
      if (!payload) return;
      if (payload.usage && typeof payload.usage === 'object') usage = payload.usage;
      if (payload.timings && typeof payload.timings === 'object') timings = payload.timings;
      const delta = streamDeltaText(payload);
      if (delta) {
        content += delta;
        onDelta?.(content, delta, payload);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || '';
      blocks.forEach(consume);
    }
    buffer += decoder.decode();
    if (buffer.trim()) consume(buffer);

    return { payload: null, content, usage, timings };
  }

  async function responseError(resp) {
    let payload = null;
    try {
      payload = await resp.json();
    } catch {
      try {
        const text = await resp.text();
        payload = text ? { error: text } : null;
      } catch {
        payload = null;
      }
    }
    const detail = payload?.detail || payload?.error?.message || payload?.error || `HTTP ${resp.status}`;
    return typeof detail === 'string' ? detail : JSON.stringify(detail);
  }

  let finishingDictation = false;

  async function sendMessage() {
    const input = document.getElementById('chatInput');
    const session = activeSession();
    if (!input || !session || sending || finishingDictation) return;

    // Stop the mic first and wait for its last words, so the whole spoken
    // text is sent and nothing keeps typing into the box afterwards.
    if (window.DFlashChatVoice?.isDictating?.()) {
      finishingDictation = true;
      try {
        await window.DFlashChatVoice.finishDictation();
      } finally {
        finishingDictation = false;
      }
    }

    const text = String(input.value || '').trim();
    const attachments = pendingAttachments.slice();
    if (!text && !attachments.length) return;

    const selected = selectedCatalogModel();
    const selectedState = modelLoadState(selected);
    if (selected && selectedState === 'loading') {
      toast('The model is still loading — send again in a moment', false);
      return;
    }
    if (selected && selectedState !== 'loaded') {
      if (confirmingLoad) return;
      confirmingLoad = true;
      let yes = false;
      try {
        yes = await confirmLoadForSend(selected);
      } finally {
        confirmingLoad = false;
      }
      if (!yes) return;
      await loadCheckpoint();
      if (modelLoadState(selectedCatalogModel()) !== 'loaded') return;
    }

    const engine = chatReadyEngine();
    if (!engine) {
      toast('Load a model first', false);
      return;
    }
    if (!engine.cloud && !playgroundChatAllowed()) {
      toast(ENGINE_STANDBY_MSG, false);
      return;
    }
    if (attachments.some((attachment) => attachment.kind === 'image') && !imageInputSupported(engine)) {
      toast('The selected model does not support image or OCR input. Choose a vision/OCR model.', false);
      return;
    }

    session.serverId = engine.id;
    session.modelId = engine.modelId;
    if (session.title === 'New chat') {
      session.title = (text || attachments.map((attachment) => attachment.name).join(', ')).slice(0, 42);
    }

    const messageContent = buildMessageContent(text, attachments);
    const attachmentMeta = attachments.map((attachment) => ({
      kind: attachment.kind,
      name: attachment.name,
      type: attachment.type,
      size: attachment.size,
      ...(attachment.kind === 'image' ? { dataUrl: attachment.dataUrl } : {}),
    }));
    session.messages.push({ role: 'user', content: messageContent, attachments: attachmentMeta });
    const history = session.messages
      .filter((m) => !m.pending && m.content)
      .map((m) => ({ role: m.role, content: m.content }));
    const assistantMessage = { role: 'assistant', content: '', pending: true };
    session.messages.push(assistantMessage);
    input.value = '';
    pendingAttachments = [];
    renderAttachmentTray();
    sending = true;
    persist();
    renderAll();
    setStatus('Generating…');

    const body = {
      model: engine.modelId,
      messages: history,
      max_tokens: Number(engine.inference?.max_tokens) || 2048,
      temperature: Number(engine.inference?.temperature ?? 0.7),
      top_p: Number(engine.inference?.top_p ?? 0.9),
      stream: true,
    };

    if (!engine.cloud) startGenerationPolling(engine.id);
    try {
      const chatUrl = engine.cloud
        ? `/api/providers/${encodeURIComponent(engine.cloudProvider)}/v1/chat/completions`
        : `/api/servers/${encodeURIComponent(engine.id)}/v1/chat/completions`;
      const resp = await fetch(chatUrl, {
        method: 'POST',
        headers: window.ConsoleApi?.requestHeaders?.() || {
          'Content-Type': 'application/json',
          'X-DFlash-Client': 'DFlash Console',
        },
        body: JSON.stringify(body),
        cache: 'no-store',
      });
      if (!resp.ok) {
        const errText = await responseError(resp);
        throw new Error(errText);
      }

      const result = await readChatResponse(resp, (partialText) => {
        assistantMessage.content = partialText;
        assistantMessage.stats = assistantMessage.stats || 'Generating';
        queueChatRender();
      });
      const choice = result.content || streamMessageText(result.payload) || '';
      const usage = result.usage || result.payload?.usage || {};
      const timings = result.timings || result.payload?.timings || {};
      const gen = usage.completion_tokens;
      const tps = timings.predicted_per_second != null
        ? Number(timings.predicted_per_second).toFixed(1)
        : null;
      const statsParts = [];
      if (gen != null) statsParts.push(`${gen} tok`);
      if (tps) statsParts.push(`${tps} t/s`);
      if (!statsParts.length) {
        const completedStats = formatInferenceStats(
          serverById.get(engine.id)?.inference_stats,
          { live: false },
        ).replace(/^Generating\s*·?\s*/, '');
        if (completedStats) statsParts.push(completedStats);
      }
      assistantMessage.pending = false;
      assistantMessage.content = choice || '(empty response)';
      // Signature: model name · tokens/speed · completion time.
      const modelName = String(engine.modelId || '').trim();
      const finishedAt = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const sigParts = [];
      if (modelName) sigParts.push(modelName);
      if (statsParts.length) sigParts.push(statsParts.join(' · '));
      if (finishedAt) sigParts.push(finishedAt);
      assistantMessage.stats = sigParts.join(' · ') || undefined;
      setStatus(statsParts.length ? `Last reply · ${statsParts.join(' · ')}` : 'Reply complete');
      void refreshStatus();
      void window.DFlashServerLive?.refresh?.();
    } catch (err) {
      assistantMessage.pending = false;
      assistantMessage.content = `**Error:** ${err.message || 'Request failed'}`;
      assistantMessage.stats = undefined;
      toast(err.message || 'Chat failed', false);
    } finally {
      stopGenerationPolling();
      sending = false;
      persist();
      renderAll();
      input.focus();
    }
  }

  function startPolling() {
    if (pollTimer) return;
    pollTimer = window.setInterval(() => {
      if (document.body.dataset.activeView !== 'chat') return;
      void refreshStatus();
    }, 2500);
  }

  function bind() {
    document.getElementById('chatNewBtn')?.addEventListener('click', newChat);
    document.getElementById('chatClearBtn')?.addEventListener('click', clearChat);
    document.getElementById('chatAttachBtn')?.addEventListener('click', () => {
      document.getElementById('chatFilePick')?.click();
    });
    document.getElementById('chatFilePick')?.addEventListener('change', (event) => {
      void addAttachments(event.target.files);
      event.target.value = '';
    });
    document.getElementById('chatSendBtn')?.addEventListener('click', () => void sendMessage());
    // Welcome suggestions fill the box; the user still presses Send.
    document.getElementById('chatWelcome')?.addEventListener('click', (event) => {
      const chip = event.target.closest('[data-chat-suggestion]');
      const input = document.getElementById('chatInput');
      if (!chip || !input) return;
      input.value = chip.dataset.chatSuggestion || '';
      input.dispatchEvent(new Event('input', { bubbles: true }));
      if (!input.disabled) input.focus();
    });
    document.getElementById('chatLoadBtn')?.addEventListener('click', () => void loadCheckpoint());
    document.getElementById('chatGotoEnginesBtn')?.addEventListener('click', gotoEnginesTab);
    setupChatSidebarResize();

    document.getElementById('chatEnginePick')?.addEventListener('change', () => {
      syncSessionEngine();
      updateComposerState();
    });
    window.addEventListener('dflash-load-engine', () => {
      selectedCheckpointKey = '';
      const loadEngine = window.DFlashModelsLive?.getLoadEngine?.() || 'dflash';
      if (loadEngine === 'vllm' || loadEngine === 'transformers') {
        void refreshCatalog({ force: true, shouldRender: true });
      } else {
        renderCheckpointPicker();
      }
      updateComposerState();
    });
    document.getElementById('chatSourcePick')?.addEventListener('change', (e) => {
      selectedSource = e.target.value || '';
      selectedCheckpointKey = '';
      renderCheckpointPicker();
      updateComposerState();
    });

    document.getElementById('chatCheckpointPick')?.addEventListener('change', (e) => {
      selectedCheckpointKey = e.target.value || '';
      rememberModel(selectedCheckpointKey);
      syncEngineToModel();
      persist();
      updateComposerState();
    });
    document.addEventListener('click', hideSessionContextMenu);
    document.addEventListener('scroll', hideSessionContextMenu, true);
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') hideSessionContextMenu();
    });

    const input = document.getElementById('chatInput');
    input?.addEventListener('input', () => {
      input.style.height = 'auto';
      input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
      updateComposerState();
    });
    input?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!document.getElementById('chatSendBtn')?.disabled) void sendMessage();
      }
    });
  }

  async function onViewEnter() {
    const storedKey = readCheckpointKeyFromStorage();
    if (storedKey) selectedCheckpointKey = storedKey;
    await refreshCatalog({ force: !catalogLoaded });
    syncEngineToModel();
    syncSessionEngine();
    renderAll();
    startPolling();
    if (chatReadyEngine()) document.getElementById('chatInput')?.focus();
  }

  document.addEventListener('DOMContentLoaded', () => {
    loadSessions();
    bind();
    if (document.body.dataset.activeView === 'chat') void onViewEnter();
  });


  function readPreferredModel() {
    try {
      return String(localStorage.getItem(PREFERRED_KEY) || '').trim();
    } catch (_err) {
      return '';
    }
  }

  function rememberModel(key) {
    const value = String(key || '').trim();
    if (!value) return;
    try { localStorage.setItem(PREFERRED_KEY, value); } catch (_err) { /* ignore */ }
  }

  function readCheckpointKeyFromStorage() {
    try {
      return String(localStorage.getItem(CHECKPOINT_KEY) || '').trim();
    } catch (_err) {
      return '';
    }
  }

  function selectCheckpoint(key, { persistSelection = true } = {}) {
    const next = String(key || '').trim();
    if (!next) return false;
    selectedCheckpointKey = next;
    try { localStorage.setItem(CHECKPOINT_KEY, next); } catch (_err) { /* ignore */ }
    rememberModel(next);
    if (persistSelection) persist();
    renderPickers();
    syncEngineToModel();
    syncSessionEngine();
    updateComposerState();
    const pick = document.getElementById('chatCheckpointPick');
    if (pick && [...pick.options].some((opt) => opt.value === next)) {
      pick.value = next;
      return true;
    }
    return false;
  }

  window.DFlashChatLive = {
    onViewEnter,
    refreshEngines: () => refreshCatalog({ force: true }),
    selectCheckpoint,
  };

})();
