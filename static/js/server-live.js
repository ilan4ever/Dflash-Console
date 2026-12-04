/** Live Server tab — polls /api/servers and renders model stack cards */
(function () {
  const { api, toast, setSelectLoading } = window.ConsoleApi;

  const SPEC_PROFILES = new Set(['gemma-chat', 'gemma-12-dflash', 'qwen-dflash', 'bonsai-spec']);
  const PROFILE_CTX_MAX = {
    'nomic-embed': 2048,
  };

  function modelContextCap(row) {
    const fromModel = Number(row?.model_context_max || row?.context_max);
    if (Number.isFinite(fromModel) && fromModel >= 2048) return fromModel;
    const profile = row?.profile || '';
    if (PROFILE_CTX_MAX[profile] != null) return PROFILE_CTX_MAX[profile];
    return 131072;
  }
  const EMBEDDING_PROFILES = new Set(['nomic-embed']);

  let servers = [];
  let allServers = [];
  let externalGpuLoads = [];
  let gpuOtherUsage = null;
  let gpuOtherMissingPolls = 0;
  let gpus = [];
  let totalVramGb = null;
  let showDflashEngines = true;
  let showExternalEngines = true;
  let engineCardsFilter = 'both';
  let engineFiltersReady = false;

  const ENGINE_FILTER_CYCLE = ['both', 'dflash', 'external'];
  const ENGINE_FILTER_LABELS = {
    both: 'All models',
    dflash: 'This app',
    external: 'External apps',
  };
  let activeId = localStorage.getItem('dflashConsole.activeServerId') || '';
  let pollTimer = null;
  const serverActions = new Map();
  const pendingLoads = new Map();
  const launcherRestartJobs = new Map();
  const ENGINE_STARTUP_GRACE_MS = 120000;
  let engineStartupGraceUntil = 0;
  let engineStartupSeenLiveId = '';
  let engineStartupActiveId = '';
  const PREFS_KEY = 'dflashConsole.modelPrefs';
  // Engines page pins are separate from Model-library pins: a pinned engine
  // card always sorts to the top while it is present on the page.
  const ENGINE_PINS_KEY = 'dflashConsole.pinnedEngines';

  function loadEnginePinnedSet() {
    // Shared across clients (Electron window + browser) via /api/ui-state;
    // localStorage is only the instant-paint mirror.
    const shared = window.DFlashUiState?.getPins?.('engines');
    if (Array.isArray(shared)) return new Set(shared);
    try {
      const list = JSON.parse(localStorage.getItem(ENGINE_PINS_KEY) || '[]');
      return new Set(Array.isArray(list) ? list.filter(Boolean).map(String) : []);
    } catch {
      return new Set();
    }
  }

  function saveEnginePinnedSet(set) {
    const list = [...set];
    try {
      localStorage.setItem(ENGINE_PINS_KEY, JSON.stringify(list));
    } catch {
      /* storage full/blocked — pinning is best effort */
    }
    if (window.DFlashUiState?.setPins) void window.DFlashUiState.setPins('engines', list);
  }

  function enginePinKey(server, row) {
    const path = String(row?.model_path || row?.path || '').trim();
    if (path) return `path:${path.replace(/\\/g, '/').toLowerCase()}`;
    const serverId = String(server?.id || '').trim();
    if (serverId) return `server:${serverId.toLowerCase()}`;
    const modelId = String(row?.model_id || row?.model_name || server?.model_id || '').trim();
    return modelId ? `model:${modelId.toLowerCase()}` : '';
  }

  function isEnginePinned(server, row) {
    const key = enginePinKey(server, row);
    return Boolean(key) && loadEnginePinnedSet().has(key);
  }

  function toggleEnginePin(server, row) {
    const key = enginePinKey(server, row);
    if (!key) return false;
    const pinned = loadEnginePinnedSet();
    const next = !pinned.has(key);
    if (next) pinned.add(key);
    else pinned.delete(key);
    saveEnginePinnedSet(pinned);
    return next;
  }
  let catalogModels = [];
  let suppressRunningToggle = false;
  let selectedLoadedKey = localStorage.getItem('dflashConsole.selectedLoadedKey') || '';
  let selectedModelKey = '';
  let currentLoadPlan = null;
  let currentLoadPlanKey = '';
  let loadPlanRequestKey = '';
  const ENGINE_MODEL_PLACEHOLDER = 'Model to load';
  let initialStatusSettled = false;
  let pollInFlight = false;
  let latestStatusRevision = 0;
  let latchedStatusBootId = '';
  let externalFetchPending = false;
  let externalInitialFetchDone = false;
  let externalScanError = '';
  let gpuRescanPending = false;
  // Separate from the model list. "pending" until that search publishes a result,
  // so an empty page is not treated as "nothing on the GPU" while a scan is still running.
  let gpuModelsScan = 'pending';
  let gpuOtherScan = 'pending';
  let gpuScanRevision = 0;
  let lastStatusTrace = [];
  let lastStatusBuildMs = 0;
  let externalMissingPolls = 0;
  let externalPollCounter = 0;
  let inferenceStatsTimer = null;
  const LIVE_STATS_INTERVAL_MS = 250;

  let pipelineStandby = true;

  function consolePipelineActive() {
    return !pipelineStandby;
  }

  function ingestGpuOtherUsage(block) {
    if (!block || !Array.isArray(block.processes) || !block.processes.length) return;
    mergeGpuOtherUsage(block);
    if (enginesViewActive()) {
      renderCards();
      updateEnginePageNotice();
    }
  }

  function ingestExternalGpuLoads(rows, data = null) {
    if (!Array.isArray(rows) || !rows.length) return;
    pipelineStandby = false;
    mergeExternalGpuLoads(rows);
    if (data?.gpu_other_usage) {
      mergeGpuOtherUsage(data.gpu_other_usage);
    }
    gpuRescanPending = false;
    externalFetchPending = false;
    noteGpuScanState(data);
    if (gpuScansSettled()) externalInitialFetchDone = true;
    if (enginesViewActive()) {
      renderCards();
      updateEnginePageNotice();
    }
  }

  function syncPipelineStandbyFromFeed(standby) {
    if (typeof standby !== 'boolean') return;
    pipelineStandby = standby;
    if (!consolePipelineActive()) {
      clearStandbyGpuSnapshots();
      if (enginesViewActive()) {
        renderCards();
        updateEnginePageNotice();
      }
    }
  }

  function syncPipelineStandbyFromPayload(data) {
    if (!data || typeof data !== 'object') return;
    if (typeof data.pipeline_standby === 'boolean') {
      pipelineStandby = data.pipeline_standby;
      return;
    }
    const rows = Array.isArray(data.servers) ? data.servers : servers;
    pipelineStandby = !rows.some((s) => s.enabled !== false && s.engine_on === true);
  }

  function applyExternalPayload(data, { mergeExternal = true } = {}) {
    syncPipelineStandbyFromPayload(data);
    if (!mergeExternal) return;

    noteGpuScanState(data);
    const externalRows = Array.isArray(data?.external_gpu_loads) ? data.external_gpu_loads : [];
    if (externalRows.length) {
      pipelineStandby = false;
      gpuRescanPending = false;
      externalFetchPending = false;
      if (gpuScansSettled()) externalInitialFetchDone = true;
      mergeExternalGpuLoads(externalRows);
      if (data?.gpu_other_usage) {
        mergeGpuOtherUsage(data.gpu_other_usage);
      }
      return;
    }
    if (!consolePipelineActive()) {
      clearStandbyGpuSnapshots();
      // Idle engines still report desktop/app GPU processes (throttled) so the
      // page is never blank; only the external MODEL scan is skipped.
      if (Array.isArray(data?.gpu_other_usage?.processes) && data.gpu_other_usage.processes.length) {
        mergeGpuOtherUsage(data.gpu_other_usage);
        if (enginesViewActive()) {
          renderCards();
          updateEnginePageNotice();
        }
      }
      return;
    }
    mergeExternalGpuLoads(externalRows);
    if (data?.gpu_other_usage) {
      mergeGpuOtherUsage(data.gpu_other_usage);
    }
  }

  function clearStandbyGpuSnapshots() {
    externalGpuLoads = [];
    externalMissingPolls = 0;
    gpuOtherUsage = { processes: [], total_other_vram_gb: 0 };
    gpuModelsScan = 'skipped';
    gpuOtherScan = 'skipped';
    if (window.DFlashStatusFeed?.setGpuOtherUsage) {
      window.DFlashStatusFeed.setGpuOtherUsage(gpuOtherUsage);
    }
  }

  function enginesViewActive() {
    return document.body.dataset.activeView === 'server';
  }

  function anyExternalLoading() {
    return externalGpuLoads.some((row) => row?.card_state === 'loading');
  }

  function anyExternalGpuBusy() {
    return externalGpuLoads.some((row) => inferenceIsGenerating(row?.inference_stats));
  }

  function enginesNeedFastRefresh() {
    if (!consolePipelineActive()) {
      return anyServerLoading()
        || hasPendingEngineActions()
        || anyServerGenerating();
    }
    return anyServerLoading()
      || hasPendingEngineActions()
      || anyServerGenerating()
      || anyExternalLoading();
  }
  // Console OpenAI gateway — one stable OpenAI-compatible base URL shown on the
  // toolbar API badge / copy button instead of the raw per-engine port.
  let gatewayUrl = '';
  let gatewayUrlFetch = null;

  function syncServerWebAddress() {
    const el = document.getElementById('serverWebAddress');
    if (!el) return;
    el.textContent = `${window.location.protocol}//${window.location.host}/`;
  }

  async function loadGatewayUrl({ rerender = false } = {}) {
    if (gatewayUrlFetch) return gatewayUrlFetch;
    gatewayUrlFetch = (async () => {
      try {
        const data = await api('/api/config', { timeoutMs: 8000 });
        const cfg = data?.config || {};
        gatewayUrl = `http://127.0.0.1:${Number(cfg.gateway_port) || 8001}/v1`;
      } catch (_err) {
        gatewayUrl = '';
      } finally {
        gatewayUrlFetch = null;
      }
      if (rerender) {
        const urlEl = document.getElementById('serverReachableUrl');
        if (urlEl) urlEl.textContent = gatewayUrl || '—';
      }
    })();
    return gatewayUrlFetch;
  }

  const MODEL_GROUPS = window.DFlashModelGroups?.GROUPS || [
    { id: 'dflash', label: 'DFlash 1' },
    { id: 'llm', label: 'LLM' },
  ];
  let inspectorBound = null;
  let inspectorFilling = false;
  let inspectorDirty = false;
  let inspectorLoadedOnGpu = false;
  let inspectorPendingReload = false;
  let inspectorActiveTab = 'info';
  let autoSaveTimer = null;
  let saveInFlight = null;
  let logsFollowTail = true;
  let logsScrollBound = false;
  let logsFilterBound = false;
  let logsJumpObserver = null;
  let lastLogsServerId = '';
  let logLinesRaw = [];
  let logFilterId = localStorage.getItem('dflashConsole.logFilter') || 'all';
  let logsSourceId = localStorage.getItem('dflashConsole.logSource') || 'engine';
  let logsSourceBound = false;
  const LOG_FETCH_TAIL = 500;
  const LOG_SCROLL_THRESHOLD = 32;

  function logsAtBottom(box) {
    if (!box) return true;
    return box.scrollHeight - box.scrollTop - box.clientHeight <= LOG_SCROLL_THRESHOLD;
  }

  function bindLogsFilterDropdown() {
    const trigger = document.getElementById('serverLogsFilterTrigger');
    const menu = document.getElementById('serverLogsFilterMenu');
    const label = document.getElementById('serverLogsFilterLabel');
    if (!trigger || !menu || logsFilterBound) return;
    logsFilterBound = true;

    function syncFilterUi() {
      const filterLabel = window.DFlashLogFormat?.filterLabel?.(logFilterId) || 'All lines';
      if (label) label.textContent = filterLabel;
      menu.querySelectorAll('.lm-logs-filter-item').forEach((item) => {
        const active = item.dataset.filter === logFilterId;
        item.classList.toggle('active', active);
        item.setAttribute('aria-selected', active ? 'true' : 'false');
      });
    }

    function closeMenu() {
      menu.hidden = true;
      trigger.setAttribute('aria-expanded', 'false');
    }

    function positionMenu() {
      const rect = trigger.getBoundingClientRect();
      menu.style.minWidth = `${Math.max(rect.width, 170)}px`;
      menu.style.left = `${Math.max(8, rect.left)}px`;
      menu.style.top = `${Math.max(8, rect.top - menu.offsetHeight - 4)}px`;
    }

    function openMenu() {
      menu.hidden = false;
      trigger.setAttribute('aria-expanded', 'true');
      positionMenu();
    }

    function setLogFilter(nextId, shouldRender = true) {
      logFilterId = nextId || 'all';
      localStorage.setItem('dflashConsole.logFilter', logFilterId);
      syncFilterUi();
      closeMenu();
      if (shouldRender) renderLogs(logLinesRaw);
    }

    trigger.addEventListener('click', (e) => {
      e.stopPropagation();
      if (menu.hidden) openMenu();
      else closeMenu();
    });

    menu.addEventListener('click', (e) => e.stopPropagation());

    menu.querySelectorAll('.lm-logs-filter-item').forEach((item) => {
      item.addEventListener('click', () => setLogFilter(item.dataset.filter || 'all'));
    });

    document.addEventListener('click', closeMenu);
    window.addEventListener('resize', closeMenu);

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closeMenu();
    });

    setLogFilter(logFilterId, false);
  }

  function bindLogsSourceDropdown() {
    const trigger = document.getElementById('serverLogsSourceTrigger');
    const menu = document.getElementById('serverLogsSourceMenu');
    const label = document.getElementById('serverLogsSourceLabel');
    if (!trigger || !menu || logsSourceBound) return;
    logsSourceBound = true;

    const sourceLabels = {
      engine: 'Engine',
      console: 'Console API',
      api: 'API access',
      journal: 'Support journal',
      all: 'All merged',
    };

    function syncSourceUi() {
      if (label) label.textContent = sourceLabels[logsSourceId] || 'Engine';
      menu.querySelectorAll('.lm-logs-filter-item').forEach((item) => {
        const active = item.dataset.source === logsSourceId;
        item.classList.toggle('active', active);
        item.setAttribute('aria-selected', active ? 'true' : 'false');
      });
    }

    function closeMenu() {
      menu.hidden = true;
      trigger.setAttribute('aria-expanded', 'false');
    }

    function positionMenu() {
      const rect = trigger.getBoundingClientRect();
      menu.style.minWidth = `${Math.max(rect.width, 170)}px`;
      menu.style.left = `${Math.max(8, rect.left)}px`;
      menu.style.top = `${Math.max(8, rect.top - menu.offsetHeight - 4)}px`;
    }

    function openMenu() {
      menu.hidden = false;
      trigger.setAttribute('aria-expanded', 'true');
      positionMenu();
    }

    function setLogSource(nextId) {
      logsSourceId = nextId || 'engine';
      localStorage.setItem('dflashConsole.logSource', logsSourceId);
      syncSourceUi();
      closeMenu();
      void refreshLogs().catch(() => {});
    }

    trigger.addEventListener('click', (e) => {
      e.stopPropagation();
      if (menu.hidden) openMenu();
      else closeMenu();
    });
    menu.addEventListener('click', (e) => e.stopPropagation());
    menu.querySelectorAll('.lm-logs-filter-item').forEach((item) => {
      item.addEventListener('click', () => setLogSource(item.dataset.source || 'engine'));
    });
    document.addEventListener('click', closeMenu);
    window.addEventListener('resize', closeMenu);
    syncSourceUi();
  }

  function flattenConsoleLogsPayload(data, serverId) {
    const lines = [];
    const push = (prefix, row) => {
      const text = String(row || '').trim();
      if (text) lines.push(prefix ? `[${prefix}] ${text}` : text);
    };
    const sources = data?.sources || {};
    if (logsSourceId === 'journal') {
      return (data?.journal || []).map((line) => String(line || ''));
    }
    if (logsSourceId === 'console') {
      for (const key of ['console', 'console_err', 'startup']) {
        for (const line of (sources[key]?.lines || [])) push(key, line);
      }
      return lines;
    }
    if (logsSourceId === 'api') {
      for (const line of (sources.api_access_file?.lines || [])) push('api', line);
      for (const row of (data?.api_calls || [])) {
        if (!row || typeof row !== 'object') continue;
        push('call', `${row.method || 'GET'} ${row.path || ''} -> ${row.status || ''} (${row.client || ''})`);
      }
      return lines;
    }
    if (logsSourceId === 'all') {
      for (const key of ['console', 'console_err', 'startup', 'api_access_file']) {
        for (const line of (sources[key]?.lines || [])) push(key, line);
      }
      const engines = sources.engines || {};
      const engineLines = engines[serverId]?.lines || [];
      for (const line of engineLines) push(`engine:${serverId}`, line);
      for (const line of (data?.journal || [])) push('journal', line);
      return lines;
    }
    return [];
  }

  function positionLogsJumpButton() {
    const box = document.getElementById('serverLogsBody');
    const btn = document.getElementById('serverLogsJumpBottom');
    if (!box || !btn) return;
    const rect = box.getBoundingClientRect();
    const scrollbarWidth = Math.max(0, box.offsetWidth - box.clientWidth);
    const btnSize = btn.offsetWidth || 34;
    const gap = 8;
    btn.style.left = `${Math.max(12, rect.right - scrollbarWidth - btnSize - gap)}px`;
    btn.style.top = `${Math.max(12, rect.bottom - btnSize - gap)}px`;
  }

  function updateLogsJumpButton() {
    const box = document.getElementById('serverLogsBody');
    const btn = document.getElementById('serverLogsJumpBottom');
    if (!box || !btn) return;
    const show = box.scrollHeight > box.clientHeight + 8 && !logsAtBottom(box);
    btn.classList.toggle('is-visible', show);
    if (show) positionLogsJumpButton();
  }

  function scrollLogsToBottom() {
    const box = document.getElementById('serverLogsBody');
    if (!box) return;
    logsFollowTail = true;
    box.scrollTop = box.scrollHeight;
    window.requestAnimationFrame(updateLogsJumpButton);
  }

  function ensureLogsJumpSentinel() {
    const box = document.getElementById('serverLogsBody');
    if (!box) return;
    let sentinel = box.querySelector('.lm-logs-jump-sentinel');
    if (!sentinel) {
      sentinel = document.createElement('div');
      sentinel.className = 'lm-logs-jump-sentinel';
      sentinel.setAttribute('aria-hidden', 'true');
    }
    box.appendChild(sentinel);
    if (!logsJumpObserver) {
      logsJumpObserver = new IntersectionObserver(
        ([entry]) => {
          if (entry) logsFollowTail = entry.isIntersecting;
          updateLogsJumpButton();
        },
        { root: box, threshold: 0 },
      );
    }
    logsJumpObserver.disconnect();
    logsJumpObserver.observe(sentinel);
  }

  function bindLogsAutoScroll() {
    const box = document.getElementById('serverLogsBody');
    if (!box || logsScrollBound) return;
    logsScrollBound = true;
    box.addEventListener('scroll', () => {
      logsFollowTail = logsAtBottom(box);
      updateLogsJumpButton();
    }, { passive: true });
    window.addEventListener('resize', updateLogsJumpButton);
    document.getElementById('serverLogsJumpBottom')?.addEventListener('click', scrollLogsToBottom);
  }

  function escapeHtml(value) {
    return String(value || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // The import endpoint accepts GGUF files and actual faster-whisper model
  // directories. Do not infer a faster-whisper directory from a path alone:
  // external app runtimes (for example F5-TTS) also expose checkpoint paths.
  function isImportableSttDir(pathValue, row) {
    const text = String(pathValue || '').trim();
    if (!text) return false;
    const kind = String(row?.model_kind || '').trim().toLowerCase();
    const runtime = String(row?.runtime_id || '').trim().toLowerCase();
    const metadata = [
      row?.component_role,
      row?.component_key,
      row?.component_label,
      row?.model_name,
      row?.title,
      row?.command_line,
    ].filter(Boolean).join(' ').toLowerCase();
    const isStt = kind === 'stt'
      || runtime === 'faster-whisper'
      || /faster[-_ ]whisper/.test(metadata);
    if (!isStt) return false;
    const last = String(text.split(/[\\/]/).pop() || '');
    if (/\.gguf$/i.test(text)) return false; // handled by the .gguf branch
    if (/\.(?:safetensors?|bin|pt|pth|onnx|ckpt|zip)$/i.test(last)) return false;
    return true;
  }

  function getServerAction(serverId) {
    return serverId ? (serverActions.get(serverId) || null) : null;
  }

  function setServerAction(serverId, action) {
    if (!serverId) return;
    if (action) serverActions.set(serverId, action);
    else serverActions.delete(serverId);
    updateEnginePageNotice();
    reschedulePoll();
  }

  function launcherRestartJobFor(server, row) {
    const launcherId = String(row?.launcher_id || server?.launcher_id || server?.id || '').trim();
    return launcherId ? (launcherRestartJobs.get(launcherId) || null) : null;
  }

  function clearLauncherRestartJob(launcherId) {
    launcherRestartJobs.delete(launcherId);
  }

  function hasPendingEngineActions() {
    return serverActions.size > 0 || pendingLoads.size > 0;
  }

  function modelPickerRefreshPaused() {
    const pick = document.getElementById('serverModelPick');
    const sourcePick = document.getElementById('serverSourcePick');
    if (window.DFlashSelectTheme?.isMenuOpen?.(pick)) return true;
    if (window.DFlashSelectTheme?.isMenuOpen?.(sourcePick)) return true;
    return hasPendingEngineActions();
  }

  function isServerBusy(serverId) {
    return !!getServerAction(serverId);
  }

  function cardActionBusy(server, row, actionKey) {
    const direct = getServerAction(actionKey);
    if (direct === 'ejecting' || direct === 'stopping') return true;
    const serverId = server?.id || '';
    if (!row?.external && !server?.external && serverId && actionKey !== serverId) {
      const parent = getServerAction(serverId);
      if (parent === 'ejecting' || parent === 'stopping') return true;
    }
    return false;
  }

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

  function currentLoadEngine() {
    return window.DFlashModelsLive?.getLoadEngine?.() || 'dflash';
  }

  function canLoadModel(model) {
    if (!model) return false;
    if (isAcceleratorOnlyModel(model)) return false;
    const loadEngine = currentLoadEngine();
    if (loadEngine === 'vllm' || loadEngine === 'transformers' || loadEngine === 'freetoken') {
      return !!model.path;
    }
    const serverId = model.server_id || activeServer()?.id;
    if (!serverId) return false;
    if (isServerBusy(serverId)) return false;
    const server = servers.find((s) => s.id === serverId) || allServers.find((s) => s.id === serverId);
    if (server?.status === 'booting' || server?.booting) return false;
    if (model.loadable && model.server_id) return true;
    return !!model.path;
  }

  function anyServerLoading() {
    return pendingLoads.size > 0 || servers.some((s) => s.status === 'booting' || s.booting || s.warming);
  }

  function normalizeLoadProgress(raw) {
    return window.DFlashLoadProgress?.normalize?.(raw) || {
      pct: Number.isFinite(Number(raw)) ? Number(raw) : null,
      detail: '',
      phase: '',
      eta_seconds: null,
      elapsed_seconds: null,
      expert_present: null,
      expert_total: null,
    };
  }

  function serverIsWarming(server) {
    return window.DFlashLoadProgress?.isWarming?.(server)
      || !!(server?.warming || server?.booting || server?.status === 'booting');
  }

  function hasDflashLoadingCards() {
    return servers.some((server) => {
      const cards = loadedRowsForServer(server);
      return cards.some((row) => row?.card_state === 'loading');
    }) || pendingLoads.size > 0;
  }

  function hasStatusFeedLoadActivity() {
    const feedServers = window.DFlashStatusFeed?.getServers?.();
    if (!Array.isArray(feedServers)) return false;
    return feedServers.some((server) => {
      const cards = Array.isArray(server?.visible_cards) ? server.visible_cards : [];
      return server?.status === 'loading'
        || serverIsWarming(server)
        || cards.some((row) => row?.card_state === 'loading');
    });
  }

  function hasEngineLoadActivity() {
    return hasDflashLoadingCards()
      || hasStatusFeedLoadActivity()
      || bootingServerCount() > 0
      || [...serverActions.values()].some((action) => action === 'starting' || action === 'loading');
  }

  function hasVisibleLoadingCards() {
    return hasDflashLoadingCards()
      || externalGpuLoads.some((row) => row?.card_state === 'loading');
  }

  function pendingLoadRow(serverId) {
    const meta = pendingLoads.get(serverId);
    if (!meta) return null;
    const server = servers.find((s) => s.id === serverId)
      || allServers.find((s) => s.id === serverId);
    const progress = normalizeLoadProgress(server?.load_progress);
    const model = meta.model || {};
    const runtimeId = String(model.runtime_id || server?.runtime_id || serverId || '').trim();
    return {
      card_state: 'loading',
      title: meta.label,
      label: meta.label,
      id: model.id || model.model_id || meta.label,
      model_id: model.model_id || model.id || meta.label,
      server_id: serverId,
      runtime_id: runtimeId,
      path: model.path || model.model_path || '',
      role: 'alias',
      ejectable: true,
      progress: (progress.pct != null || progress.detail) ? progress : (server?.load_progress ?? null),
      progress_detail: progress.detail || model.load_progress?.detail || '',
      plain_llm: !!meta.plain_gguf,
      size_gb: model.size_gb,
      stack_details: model.stack_details,
      model_kind: model.modality || model.model_kind,
    };
  }

  function resolveLoadServerId(model) {
    return String(model?.server_id || activeServer()?.id || '').trim();
  }

  function beginPendingLoadCard(serverId, model) {
    if (!serverId || !model) return;
    const label = model.label || model.filename || model.id || 'Model';
    setServerAction(serverId, 'loading');
    pendingLoads.set(serverId, {
      label,
      plain_gguf: !!model.plain_gguf,
      model,
      started_at: Date.now(),
    });
    syncPendingLoadsFeed();
    renderCards();
    renderToolbar(activeServer());
    updateEnginePageNotice();
    reschedulePoll();
    void refreshStatus(true, { includeExternal: false, fresh: false });
  }

  function pendingLoadSettled(serverId, server) {
    if (!server) return true;
    if (server.booting || server.status === 'booting') return false;
    if (server.status === 'stopped' || server.status === 'error') return true;
    const meta = pendingLoads.get(serverId);
    const model = meta?.model || {};
    const needles = [model.path, model.model_path, model.model_id, model.id, model.filename, meta?.label]
      .map((value) => String(value || '').replace(/\\/g, '/').split('/').pop().toLowerCase())
      .filter((value) => value && value.length > 2);
    const haystacks = [
      ...(Array.isArray(server.visible_cards) ? server.visible_cards : []),
      ...(Array.isArray(server.loaded_models) ? server.loaded_models.map((id) => ({ model_id: id, card_state: 'ready' })) : []),
    ];
    const ready = haystacks.some((row) => {
      if (row?.card_state === 'loading') return false;
      const hay = [row?.path, row?.model_path, row?.model_id, row?.id, row?.label, row?.title, row?.filename]
        .map((value) => String(value || '').replace(/\\/g, '/').toLowerCase())
        .join(' ');
      if (!hay) return false;
      if (!needles.length) return server.status === 'loaded';
      return needles.some((needle) => hay.includes(needle));
    });
    if (ready) return true;
    // A failed or interrupted load leaves an idle server with no loading card.
    // Do not leave the optimistic card spinning forever.
    const hasLoadingCard = haystacks.some((row) => row?.card_state === 'loading');
    const startedAt = Number(meta?.started_at || 0);
    return !hasLoadingCard && startedAt > 0 && (Date.now() - startedAt) > 8000;
  }

  function releaseSettledPendingLoads() {
    let changed = false;
    for (const serverId of [...pendingLoads.keys()]) {
      const server = servers.find((row) => row.id === serverId);
      if (!pendingLoadSettled(serverId, server)) continue;
      pendingLoads.delete(serverId);
      if (getServerAction(serverId) === 'loading') setServerAction(serverId, null);
      changed = true;
    }
    if (changed) syncPendingLoadsFeed();
  }

  function clearPendingLoadCard(serverId) {
    if (!serverId || !pendingLoads.has(serverId)) return;
    pendingLoads.delete(serverId);
    syncPendingLoadsFeed();
    if (getServerAction(serverId) === 'loading') {
      setServerAction(serverId, null);
    }
    renderCards();
    renderToolbar(activeServer());
    updateEnginePageNotice();
  }

  function syncPendingLoadsFeed() {
    const map = {};
    for (const [serverId, meta] of pendingLoads.entries()) {
      map[serverId] = { label: meta.label || meta };
    }
    window.DFlashStatusFeed?.setPendingLoads?.(map);
  }

  function activeServer() {
    return servers.find((s) => s.id === activeId)
      || allServers.find((s) => s.id === activeId)
      || externalGpuLoads
        .filter((row) => (
          row?.console_engine === true
          && String(row?.launcher_id || '') === String(activeId || '')
          && (row?.card_state !== 'stopped' || launcherRestartJobs.has(String(row?.launcher_id || '')))
        ))
        .map((row) => consoleLauncherServer(row))[0]
      || servers[0]
      || null;
  }

  function serverIsLive(server) {
    if (!server) return false;
    const action = getServerAction(server.id);
    if (action === 'stopping') return false;
    if (action === 'ejecting') {
      return server.running || server.status === 'booting' || server.status === 'loaded';
    }
    if (action === 'starting') return true;
    // The live status payload is authoritative while a router is starting or
    // already listening. Do not let a stale persisted engine_on flag make the
    // toggle disagree with the "Engine: Running" label.
    return server.running || server.status === 'booting' || server.status === 'loaded';
  }

  function engineStartupPending() {
    const active = activeServer();
    const activeKey = String(active?.id || '');
    if (activeKey !== engineStartupActiveId) {
      engineStartupActiveId = activeKey;
      engineStartupGraceUntil = 0;
    }
    const list = allServers.length ? allServers : servers;
    const canStart = (server) => (
      server?.enabled !== false
      && server?.engine_on === true
      && Number(server?.port || 0) > 0
    );
    const configured = active ? canStart(active) : list.some(canStart);
    const live = active
      ? serverIsLive(active)
      : [...servers, ...allServers].some((server) => serverIsLive(server));
    if (!configured) {
      engineStartupGraceUntil = 0;
      engineStartupSeenLiveId = '';
      return false;
    }
    if (live) {
      // Once this engine has been up, "starting" is over for this boot. A
      // later stopped/stale snapshot must not put the page back into Starting.
      engineStartupSeenLiveId = activeKey;
      engineStartupGraceUntil = 0;
      return false;
    }
    if (engineStartupSeenLiveId && engineStartupSeenLiveId === activeKey) return false;
    if (!engineStartupGraceUntil) {
      engineStartupGraceUntil = Date.now() + ENGINE_STARTUP_GRACE_MS;
    }
    return Date.now() < engineStartupGraceUntil;
  }

  /** Follow backend when another profile was started via API while the UI had a stopped selection. */
  function syncActiveIdFromLiveState() {
    if (isServerBusy(activeId)) return;
    if (getServerAction(activeId) === 'stopping') return;
    if (serverIsLive(activeServer())) return;
    const live = servers.find((s) => serverIsLive(s))
      || allServers.find((s) => serverIsLive(s));
    if (live && live.id !== activeId) {
      activeId = live.id;
      localStorage.setItem('dflashConsole.activeServerId', activeId);
    }
  }

  function anyServerGenerating() {
    for (const server of servers) {
      const stats = server?.inference_stats || {};
      if (stats.generating) return true;
      if (Array.isArray(stats.slots) && stats.slots.some((slot) => slot?.generating)) return true;
    }
    for (const row of externalGpuLoads) {
      const stats = row?.inference_stats || {};
      if (stats.generating) return true;
      if (Array.isArray(stats.slots) && stats.slots.some((slot) => slot?.generating)) return true;
    }
    return false;
  }

  function pollIntervalMs() {
    if (enginesViewActive()) return 1000;
    if (anyServerGenerating() || anyExternalGpuBusy()) return 500;
    const ejecting = [...serverActions.values()].some((value) => value === 'ejecting');
    if (ejecting) return 400;
    if (pendingLoads.size > 0 || bootingServerCount() > 0 || anyExternalLoading()) return 500;
    if (enginesNeedFastRefresh() || loadedServerCount() > 0) return 800;
    return 2500;
  }

  function loadProgressDisplay(loading, rawProgress, { warming = false } = {}) {
    const norm = normalizeLoadProgress(rawProgress);
    const pct = norm.pct != null ? Math.min(100, Math.max(0, Number(norm.pct))) : null;
    const known = pct != null && pct > 0;
    let etaSeconds = Number(norm.eta_seconds);
    if (
      !Number.isFinite(etaSeconds)
      && Number(norm.expert_present) > 0
      && Number(norm.expert_total) > Number(norm.expert_present)
      && Number(norm.elapsed_seconds) > 0
    ) {
      etaSeconds = (
        (Number(norm.expert_total) - Number(norm.expert_present))
        * Number(norm.elapsed_seconds)
        / Number(norm.expert_present)
      );
    }
    const etaLabel = Number.isFinite(etaSeconds) && etaSeconds > 0
      ? `~${formatLoadEta(etaSeconds)} remaining`
      : '';
    if (!loading) {
      if (!known) return { pct: null, known: false, label: '', etaLabel, detail: norm.detail, phase: norm.phase };
      return { pct, known: true, label: `${Math.round(pct)}%`, etaLabel, detail: norm.detail, phase: norm.phase };
    }
    if (known) {
      const prefix = warming ? 'Warming' : 'Loading';
      return {
        pct,
        known: true,
        label: `${prefix} ${Math.round(pct)}%`,
        etaLabel,
        detail: norm.detail,
        phase: norm.phase,
      };
    }
    const fallback = warming ? 'Warming' : (norm.detail || 'Loading');
    return {
      pct: null,
      known: false,
      label: fallback,
      etaLabel,
      detail: norm.detail,
      phase: norm.phase,
    };
  }

  function formatLoadEta(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    if (total < 60) return `${total}s`;
    const minutes = Math.floor(total / 60);
    if (minutes < 60) return `${minutes}m`;
    const hours = Math.floor(minutes / 60);
    return `${hours}h ${minutes % 60}m`;
  }

  function reschedulePoll() {
    if (pollTimer) window.clearInterval(pollTimer);
    pollTimer = window.setInterval(() => void pollTick(), pollIntervalMs());
  }

  function serversStatusUrl(includeExternal = false, fresh = false) {
    const params = new URLSearchParams();
    if (!includeExternal) params.set('include_external', '0');
    if (fresh) params.set('fresh', '1');
    const query = params.toString();
    return query ? `/api/servers?${query}` : '/api/servers';
  }

  function hasVisibleGpuCards() {
    return filterLoadedEntries(collectLoadedEntries()).length > 0;
  }

  function gpuCardsSectionReady() {
    // Show DFlash cards as soon as /api/servers returns. Do not block the page
    // on the slower external GPU scan — that continues in the background.
    if (pendingLoads.size > 0) return true;
    return initialStatusSettled;
  }

  function updateEnginePageNotice() {
    const banner = document.getElementById('enginePageNotice');
    const titleEl = document.getElementById('enginePageNoticeTitle');
    const detailEl = document.getElementById('enginePageNoticeDetail');
    if (!banner || !titleEl || !detailEl) return;

    const server = activeServer();
    const action = server ? getServerAction(server.id) : '';
    const startingCount = [...serverActions.values()].filter((value) => value === 'starting').length;

    let title = '';
    let detail = '';
    let mode = 'loading';

    if (action === 'starting' || startingCount > 0) {
      title = startingCount > 1 ? `Starting ${startingCount} engines…` : 'Starting engine…';
      detail = 'The llama-server process is launching. Cards and chat stay disabled until the listener is up.';
      mode = 'starting';
    } else if (!serverIsLive(server) && engineStartupPending()) {
      title = 'Starting engines…';
      detail = 'Configured engines are coming online after the Console restart.';
      mode = 'starting';
    } else if (!initialStatusSettled) {
      title = 'Starting engines…';
      detail = 'Connecting to the Console API and checking engine listeners…';
      mode = 'starting';
    } else if (showExternalScanFailure()) {
      title = 'Could not scan external GPU models';
      detail = `${externalScanError} Restart the Console API (server.ps1 -ApiRestart), then refresh this page.`;
      mode = 'loading';
    }

    if (!title) {
      banner.classList.add('hidden');
      banner.classList.remove('is-starting');
      return;
    }

    banner.classList.remove('hidden');
    banner.classList.toggle('is-starting', mode === 'starting');
    titleEl.textContent = title;
    detailEl.textContent = detail;
  }

  function gpuOtherProcessCount() {
    return gpuOtherUsage?.processes?.length || 0;
  }

  function gpuListAlreadyVisible() {
    return externalGpuLoads.length > 0
      || gpuOtherProcessCount() > 0
      || !!gpuOtherUsage?.unattributed_gb;
  }

  function showExternalScanFailure() {
    // A background scan can fail and recover a few seconds later. Do not
    // cover the page with "could not scan" while that list is already shown
    // or while another search is still running.
    if (!externalScanError || gpuListAlreadyVisible()) return false;
    if (!gpuScansSettled() || externalFetchPending) return false;
    return true;
  }

  function noteExternalScanError(data) {
    const next = String(data?.external_scan_error || '').trim();
    if (!next || gpuListAlreadyVisible() || !gpuScansSettled() || externalFetchPending) {
      externalScanError = '';
      return;
    }
    externalScanError = next;
  }

  function gpuOtherProcessSuffix() {
    const count = gpuOtherProcessCount();
    if (!count) return '';
    return count === 1 ? ' · 1 process on GPU' : ` · ${count} processes on GPU`;
  }

  function gpuScansSettled() {
    return gpuModelsScan !== 'pending' && gpuOtherScan !== 'pending';
  }

  function noteGpuScanState(data) {
    if (!data || typeof data !== 'object') return;
    const revision = Number(data.snapshot_revision || 0);
    if (revision > 0 && gpuScanRevision > 0 && revision < gpuScanRevision) return;
    const known = (value) => value === 'pending' || value === 'done' || value === 'skipped';
    const models = String(data.gpu_models_scan || '');
    const other = String(data.gpu_other_scan || '');
    // A local engine snapshot did not run these searches. Do not let its
    // empty "pending" flag wipe a result that already arrived.
    const finishedReply = data.external_scan_skipped !== true && data.quick !== true;
    if (known(models)) {
      const downgrade = (gpuModelsScan === 'done' || gpuModelsScan === 'skipped') && models === 'pending';
      if (finishedReply || !downgrade) gpuModelsScan = models;
    }
    if (known(other)) {
      const downgrade = (gpuOtherScan === 'done' || gpuOtherScan === 'skipped') && other === 'pending';
      if (finishedReply || !downgrade) gpuOtherScan = other;
    }
    if (revision > gpuScanRevision) gpuScanRevision = revision;
  }

  function searchingGpuModels() {
    return gpuModelsScan === 'pending' && consolePipelineActive() && !collectLoadedEntries().length;
  }

  function searchingOtherGpuProcesses() {
    if (gpuOtherScan !== 'pending' || !consolePipelineActive()) return false;
    if (gpuOtherProcessCount() > 0 || gpuOtherUsage?.unattributed_gb) return false;
    return true;
  }

  function gpuOtherScanNoteHtml() {
    if (!searchingOtherGpuProcesses()) return '';
    return `<div class="lm-gpu-scan-note" role="status"><span class="lm-gpu-scan-note-spinner" aria-hidden="true"></span><span>Searching for other GPU processes…</span></div>`;
  }

  function mergeGpuOtherUsage(block) {
    if (!block || !Array.isArray(block.processes)) return;
    const incoming = block.processes;
    const prev = gpuOtherUsage?.processes || [];
    if (!incoming.length && prev.length) {
      gpuOtherMissingPolls += 1;
      if (gpuOtherMissingPolls <= 12) {
        gpuOtherUsage = { ...block, processes: prev };
        return;
      }
    } else {
      gpuOtherMissingPolls = 0;
    }
    if (incoming.length || block.unattributed_gb) {
      gpuOtherUsage = block;
      if (window.DFlashStatusFeed?.setGpuOtherUsage) {
        window.DFlashStatusFeed.setGpuOtherUsage(block);
      }
      return;
    }
    if (!prev.length) {
      gpuOtherUsage = block;
    }
  }

  function noteStatusSnapshot(data) {
    if (data?.quick && latestStatusRevision > 0) return true;
    const revision = Number(data?.snapshot_revision || 0);
    const boot = String(data?.boot_id || '');
    if (boot && boot !== latchedStatusBootId) {
      latchedStatusBootId = boot;
      latestStatusRevision = revision > 0 ? revision : 0;
      return false;
    }
    if (revision > 0 && latestStatusRevision > 0 && revision < latestStatusRevision) {
      return true;
    }
    if (revision > 0) latestStatusRevision = revision;
    return false;
  }

  function serverShowsLoaded(server) {
    return server?.status === 'loaded'
      || server?.booting
      || server?.status === 'booting'
      || (Array.isArray(server?.loaded_models) && server.loaded_models.length > 0);
  }

  function withoutMassLoadedFlash(incoming) {
    // A status reply can briefly mark every listening profile as loaded.
    // That paints the whole model list, then snaps back. Keep the previous
    // cards unless only one or two engines actually changed.
    if (!Array.isArray(incoming) || !servers.length) return incoming || [];
    const newlyLoaded = incoming.filter((server) => {
      if (!serverShowsLoaded(server)) return false;
      if (pendingLoads.has(server.id)) return false;
      const prev = servers.find((row) => row.id === server.id);
      return !serverShowsLoaded(prev);
    });
    if (newlyLoaded.length < 3) return incoming;
    const blocked = new Set(newlyLoaded.map((server) => server.id));
    return incoming.map((server) => {
      if (!blocked.has(server.id)) return server;
      return servers.find((row) => row.id === server.id) || server;
    });
  }

  function applyServersPayload(data, { mergeExternal = true } = {}) {
    const staleRevision = noteStatusSnapshot(data);
    syncPipelineStandbyFromPayload(data);
    if (staleRevision) {
      applyExternalPayload(data, { mergeExternal });
      return false;
    }
    servers = keepEjectingCardContent(withoutMassLoadedFlash(data.servers || []));
    allServers = data.all_servers || servers;
    releaseSettledPendingLoads();
    window.DFlashModelsLive?.noteRuntimeServers?.(servers);
    syncPipelineStandbyFromPayload(data);
    applyExternalPayload(data, { mergeExternal });
    gpus = data.gpus || gpus;
    lastStatusTrace = Array.isArray(data?.status_trace) ? data.status_trace : lastStatusTrace;
    lastStatusBuildMs = Number(data?.status_build_ms || 0);
    return true;
  }

  let suppressExternalEmptyDebounce = false;

  function mergeExternalGpuLoads(rows) {
    const next = Array.isArray(rows) ? rows : [];
    const hadLoading = externalGpuLoads.some((row) => row?.card_state === 'loading');
    if (next.length) {
      externalGpuLoads = next;
      externalMissingPolls = 0;
      const hasLoading = next.some((row) => row?.card_state === 'loading');
      if (hasLoading && (!hadLoading || enginesViewActive())) {
        reschedulePoll();
      }
      return;
    }
    if (suppressExternalEmptyDebounce || !externalGpuLoads.length) {
      externalGpuLoads = [];
      externalMissingPolls = 0;
      return;
    }
    const gracePolls = enginesNeedFastRefresh() ? 12 : (hadLoading ? 6 : 8);
    externalMissingPolls += 1;
    if (externalMissingPolls > gracePolls) {
      externalGpuLoads = [];
      externalMissingPolls = 0;
    }
  }

  let externalFetchPromise = null;
  let externalPollEarliestMs = 0;

  function externalScanIsComplete(data) {
    if (!data) return false;
    // A non-fresh response is still a usable snapshot. External discovery is
    // deliberately built in the background, so it must not keep the Engines
    // page in its startup state while the API serves that snapshot.
    if (data.stale === true) return true;
    const trace = Array.isArray(data.status_trace) ? data.status_trace : [];
    const step = trace.find((row) => String(row?.step || '') === 'external_scan');
    const detail = String(step?.detail || '');
    const skipped = data.external_scan_skipped === true || /skipped/i.test(detail);
    if (skipped) return /standby/i.test(detail) || !consolePipelineActive();
    return true;
  }

  async function refreshExternalGpuLoads(shouldRender = true, { force = false, fresh = false } = {}) {
    const now = Date.now();
    if (!force && now < externalPollEarliestMs) return externalFetchPromise;
    if (externalFetchPromise && !force) return externalFetchPromise;
    if (externalFetchPromise && force) {
      try { await externalFetchPromise; } catch { /* start a new scan */ }
    }
    externalPollEarliestMs = now + (enginesNeedFastRefresh() ? 500 : (enginesViewActive() ? 1200 : 4000));
    const showScanNotice = !externalInitialFetchDone && !hasVisibleGpuCards();
    if (showScanNotice) {
      externalFetchPending = true;
      updateEnginePageNotice();
    }
    const useFresh = Boolean(fresh);
    externalFetchPromise = (async () => {
      let scanComplete = false;
      try {
        const data = await api(`/api/servers?include_external=1${useFresh ? '&fresh=1' : ''}`, {
          timeoutMs: 20000,
        });
        const staleRevision = noteStatusSnapshot(data);
        applyExternalPayload(data, { mergeExternal: true });
        if (!staleRevision) {
          servers = keepEjectingCardContent(data.servers || servers);
          allServers = data.all_servers || servers;
          gpus = data.gpus || gpus;
        }
        lastStatusTrace = Array.isArray(data?.status_trace) ? data.status_trace : lastStatusTrace;
        lastStatusBuildMs = Number(data?.status_build_ms || 0);
        noteExternalScanError(data);
        scanComplete = gpuScansSettled() && externalScanIsComplete(data);
        if (scanComplete) {
          externalInitialFetchDone = true;
        }
        if (shouldRender) renderCards();
        return data;
      } catch {
        /* keep previous external cards; a timeout is not an empty GPU */
        return null;
      } finally {
        externalFetchPending = false;
        updateEnginePageNotice();
        externalFetchPromise = null;
      }
    })();
    return externalFetchPromise;
  }

  async function captureConsoleBoot() {
    try {
      await api('/api/health');
    } catch {
      /* ignore */
    }
  }

  function modelKeyFor(model) {
    return model?.server_id || model?.path || model?.id || '';
  }

  function loadBrowsePrefs() {
    // Per-model load settings for models without a server profile: shared so
    // the Electron window and the browser see the same numbers.
    const shared = window.DFlashUiState?.getPref?.('modelPrefs');
    if (shared && typeof shared === 'object' && !Array.isArray(shared)) return shared;
    try {
      return JSON.parse(localStorage.getItem(PREFS_KEY) || '{}');
    } catch {
      return {};
    }
  }

  function saveBrowsePrefs(prefs) {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
    } catch {
      /* local mirror only */
    }
    if (window.DFlashUiState?.setPref) void window.DFlashUiState.setPref('modelPrefs', prefs);
  }

  function syncServerFromPatch(serverId, patch) {
    for (const list of [allServers, servers]) {
      const idx = list.findIndex((s) => s.id === serverId);
      if (idx < 0) continue;
      list[idx] = {
        ...list[idx],
        ...patch,
        load_settings: { ...(list[idx].load_settings || {}), ...(patch.load_settings || {}) },
        inference_settings: { ...(list[idx].inference_settings || {}), ...(patch.inference_settings || {}) },
      };
    }
  }

  function getMergedLoadSettings(model) {
    const profile = model?.profile || '';
    const ctxMax = modelContextCap(model);
    const gpuMax = model?.gpu_layers_max || 128;
    const base = {
      profile,
      context_max: ctxMax,
      gpu_layers_max: gpuMax,
      context_size: model?.context_size || 65536,
      load_settings: { ...(model?.load_settings || {}) },
      inference_settings: { ...(model?.inference_settings || {}) },
    };
    if (model?.server_id) {
      const server = allServers.find((s) => s.id === model.server_id) || servers.find((s) => s.id === model.server_id);
      if (server) {
        return {
          ...base,
          ...server,
          context_max: ctxMax,
          gpu_layers_max: gpuMax,
          load_settings: { ...(server.load_settings || {}) },
          inference_settings: { ...(server.inference_settings || {}) },
        };
      }
    }
    const prefs = loadBrowsePrefs()[modelKeyFor(model)];
    if (prefs) {
      return {
        ...base,
        context_size: prefs.context_size ?? base.context_size,
        load_settings: { ...base.load_settings, ...(prefs.load_settings || {}) },
        inference_settings: { ...base.inference_settings, ...(prefs.inference_settings || {}) },
      };
    }
    return base;
  }

  async function persistInspectorSettings() {
    if (!inspectorBound || inspectorFilling) return;
    const patch = readInspectorLoadSettings();
    const launcherRow = inspectorBound.serverId ? launcherRowForServer(inspectorBound.serverId) : null;
    if (launcherRow) {
      const slots = Math.max(1, Math.min(8, parseInt(patch.load_settings?.parallel_slots || '1', 10) || 1));
      await restartLauncherWithSlots(launcherRow.launcher_id, slots);
      inspectorDirty = false;
      inspectorPendingReload = false;
      updateInspectorReloadNotice();
      return;
    }
    if (inspectorBound.serverId) {
      await api(`/api/servers/${encodeURIComponent(inspectorBound.serverId)}`, {
        method: 'PATCH',
        body: JSON.stringify(patch),
      });
      syncServerFromPatch(inspectorBound.serverId, patch);
    } else if (inspectorBound.modelKey) {
      const prefs = loadBrowsePrefs();
      prefs[inspectorBound.modelKey] = patch;
      saveBrowsePrefs(prefs);
    }
    inspectorDirty = false;
    if (inspectorLoadedOnGpu) inspectorPendingReload = true;
    updateInspectorReloadNotice();
    const selected = selectedCatalogModel();
    if (selected) void refreshLoadPlan(selected);
    window.DFlashStatusFeed?.note('Runtime settings saved', 'Reload the model to apply changes');
  }

  function isModelLoadedOnGpu(model) {
    if (!model) return false;
    if (model.external || model.loaded_on_gpu) return true;
    const serverId = model.server_id || '';
    if (!serverId) return false;
    const server = servers.find((s) => s.id === serverId);
    return server?.status === 'loaded';
  }

  function syncInspectorLoadedState(model) {
    inspectorLoadedOnGpu = isModelLoadedOnGpu(model);
    if (!inspectorLoadedOnGpu) inspectorPendingReload = false;
    updateInspectorReloadNotice();
    syncInspectorRuntimeAvailability(model);
  }

  function updateInspectorReloadNotice() {
    const el = document.getElementById('inspectorReloadNotice');
    const button = document.getElementById('inspectorReloadBtn');
    if (!el) return;
    el.classList.toggle('hidden', !(inspectorLoadedOnGpu && inspectorPendingReload));
    if (button) {
      button.disabled = !inspectorLoadedOnGpu
        || !inspectorPendingReload
        || isServerBusy(inspectorBound?.serverId);
    }
  }

  function syncInspectorRuntimeAvailability(model) {
    const external = !!model?.external;
    document.getElementById('inspectorExternalRuntimeNote')?.classList.toggle('hidden', !external);
    document.querySelector('[data-inspector-panel="load"]')?.classList.toggle('read-only-external', external);
  }

  function modelHasReasoning(model) {
    if (model?.reasoning === true) return true;
    const caps = Array.isArray(model?.capabilities) ? model.capabilities : [];
    return caps.includes('reasoning');
  }

  function syncInspectorReasoningVisibility(model) {
    const group = document.getElementById('inspectorReasoningGroup');
    if (!group) return;
    const reasoning = !!model && modelHasReasoning(model);
    group.classList.toggle('hidden', !reasoning);
  }

  function clearInspectorPendingReload() {
    inspectorPendingReload = false;
    updateInspectorReloadNotice();
  }

  async function reloadInspectorModel() {
    const serverId = inspectorBound?.serverId || '';
    if (!serverId || !inspectorLoadedOnGpu || !inspectorPendingReload) return;
    const server = servers.find((item) => item.id === serverId)
      || allServers.find((item) => item.id === serverId);
    if (!server || isServerBusy(serverId)) return;
    const selected = selectedCatalogModel();
    const selectedEntry = selectedLoadedEntry();
    const selectedCardModel = selectedEntry?.server?.id === serverId
      ? modelFromLoadedEntry(selectedEntry.server, selectedEntry.row)
      : null;
    const model = selectedCardModel || (selected?.server_id === serverId ? selected : null);
    if (!model) {
      toast('The loaded model could not be identified', false);
      return;
    }
    const button = document.getElementById('inspectorReloadBtn');
    if (button) button.disabled = true;
    try {
      await flushInspectorSave();
      // Router-level flags (context, GPU layers, flash attention, reasoning
      // effort) only take effect when the engine process restarts. Stop the
      // router, then the load below boots it fresh with the saved settings.
      await stopServer(serverId);
      await loadModelOnServer(serverId, { ...model, server_id: serverId });
    } finally {
      updateInspectorReloadNotice();
    }
  }

  async function flushInspectorSave() {
    if (autoSaveTimer) {
      clearTimeout(autoSaveTimer);
      autoSaveTimer = null;
    }
    if (saveInFlight) await saveInFlight;
    if (!inspectorBound || inspectorFilling) return;
    saveInFlight = persistInspectorSettings().finally(() => {
      saveInFlight = null;
    });
    await saveInFlight;
  }

  function scheduleInspectorAutoSave() {
    if (inspectorFilling || !inspectorBound) return;
    inspectorDirty = true;
    if (inspectorLoadedOnGpu) inspectorPendingReload = true;
    updateInspectorReloadNotice();
    if (autoSaveTimer) clearTimeout(autoSaveTimer);
    autoSaveTimer = window.setTimeout(() => {
      autoSaveTimer = null;
      saveInFlight = persistInspectorSettings()
        .catch((err) => toast(err.message, false))
        .finally(() => {
          saveInFlight = null;
        });
    }, 400);
  }

  let cardContextTarget = null;

  function catalogModelForServer(serverId) {
    if (!serverId) return null;
    return catalogModels.find((m) => m.server_id === serverId)
      || catalogModels.find((m) => modelCatalogKey(m) === serverId)
      || null;
  }

  function catalogModelForLoadedRow(server, row) {
    const byServer = catalogModelForServer(server?.id);
    if (byServer) return byServer;
    const catalog = server?.model_catalog;
    if (catalog && (catalog.target_path || catalog.size_gb != null)) {
      return {
        path: catalog.target_path || server?.adhoc_model_path || server?.target_path || '',
        size_gb: catalog.size_gb,
        id: catalog.api_model_id || catalog.target_model_id || '',
        server_id: server?.id,
      };
    }
    const serverPath = String(server?.adhoc_model_path || server?.target_path || '').trim();
    if (serverPath.toLowerCase().endsWith('.gguf')) {
      const byServer = catalogModelForServer(server?.id);
      return {
        path: serverPath,
        size_gb: byServer?.size_gb ?? null,
        id: byServer?.id || server?.model_id || '',
        server_id: server?.id,
      };
    }
    const tokens = new Set(
      [row?.id, row?.model_id, row?.path, row?.title, server?.active_model_id, server?.model_id]
        .map((value) => String(value || '').trim().toLowerCase())
        .filter(Boolean),
    );
    if (!tokens.size) return null;
    return catalogModels.find((model) => {
      const keys = [model.server_id, model.id, model.model_id, model.api_model_id, model.catalog_id, model.filename]
        .map((value) => String(value || '').trim().toLowerCase())
        .filter(Boolean);
      return keys.some((key) => tokens.has(key) || tokens.has(key.replace(/\.gguf$/i, '')));
    }) || null;
  }

  function resolveCardSizeGb(row, server) {
    const fromRow = cardSizeGb(row);
    if (fromRow != null) return fromRow;
    const catalog = catalogModelForLoadedRow(server, row);
    if (catalog?.size_gb != null && Number.isFinite(Number(catalog.size_gb))) {
      return Number(catalog.size_gb);
    }
    if (catalog?.size_bytes != null && Number.isFinite(Number(catalog.size_bytes))) {
      return Number(catalog.size_bytes) / (1024 ** 3);
    }
    return null;
  }

  function normalizeModelPath(path) {
    return String(path || '').replace(/\\/g, '/').trim().toLowerCase();
  }

  /** True when the picked file is not this engine profile's configured checkpoint. */
  function normalizeTargetPath(value) {
    return String(value || '').replace(/\\/g, '/').trim().toLowerCase();
  }

  function entryTargetPath(server, row) {
    const stackPath = Array.isArray(row?.stack_details)
      ? row.stack_details.find((part) => String(part?.role || '').toLowerCase() === 'target')?.path
      : '';
    const candidates = [
      stackPath,
      row?.path,
      row?.model_path,
      server?.target_path,
      server?.model_catalog?.target_path,
    ];
    for (const value of candidates) {
      const norm = normalizeTargetPath(value);
      if (norm && norm.endsWith('.gguf')) return norm;
    }
    return normalizeTargetPath(candidates.find(Boolean) || '');
  }

  function modelTargetPath(model) {
    return normalizeTargetPath(model?.path || model?.model_path || '');
  }

  function loadedEntryRank(entry) {
    const { server, row } = entry || {};
    let rank = 0;
    if (row?.dflash_stack) rank += 30;
    if (String(server?.profile || '').toLowerCase().includes('dflash')) rank += 20;
    if (String(server?.id || '').toLowerCase().includes('dflash')) rank += 10;
    const stats = row?.inference_stats || server?.inference_stats || {};
    if (Array.isArray(stats.recent_completions) && stats.recent_completions.length) rank += 5;
    if (server?.status === 'loaded') rank += 2;
    return rank;
  }

  function dedupeLoadedEntriesByTarget(entries) {
    const externals = [];
    const byKey = new Map();
    for (const entry of entries) {
      if (isExternalEntry(entry)) {
        externals.push(entry);
        continue;
      }
      const target = entryTargetPath(entry.server, entry.row);
      const key = target && target.endsWith('.gguf') ? `target:${target}` : `server:${entry.server?.id || ''}`;
      const prev = byKey.get(key);
      if (!prev || loadedEntryRank(entry) > loadedEntryRank(prev)) {
        byKey.set(key, entry);
      }
    }
    return [...byKey.values(), ...externals];
  }

  function serversSharingTarget(targetPath, excludeServerId = '') {
    const target = normalizeTargetPath(targetPath);
    if (!target) return [];
    return (allServers || servers)
      .filter((server) => server?.id && server.id !== excludeServerId && server.status === 'loaded')
      .filter((server) => {
        const cards = loadedRowsForServer(server);
        if (cards.some((row) => entryTargetPath(server, row) === target)) return true;
        if (normalizeTargetPath(server.target_path) === target) return true;
        return normalizeTargetPath(server.model_catalog?.target_path) === target;
      })
      .map((server) => server.id);
  }

  function findLiveServerForModel(model) {
    if (!model) return null;
    const modelPath = modelTargetPath(model);
    for (const server of allServers || servers) {
      if (modelAlreadyLiveOnServer(model, server)) return server;
      if (!modelPath || server.status !== 'loaded') continue;
      const cards = Array.isArray(server.visible_cards) ? server.visible_cards : [];
      if (cards.some((card) => entryTargetPath(server, card) === modelPath)) return server;
      if (normalizeTargetPath(server.target_path) === modelPath) return server;
      if (normalizeTargetPath(server.model_catalog?.target_path) === modelPath) return server;
    }
    return null;
  }

  function catalogLoadModelId(model) {
    const raw = String(model?.model_id || model?.id || '').trim();
    if (raw.toLowerCase().startsWith('library-file:')) {
      const stripped = raw.slice('library-file:'.length).trim();
      if (stripped) return stripped;
    }
    if (raw && !raw.includes(':')) return raw;
    const file = String(model?.filename || model?.path || '').replace(/\\/g, '/').split('/').pop() || '';
    return file.replace(/\.gguf$/i, '');
  }

  function shouldSendModelPath(model, serverId) {
    if (!model?.path) return false;
    if (model.plain_gguf && !model.library_file) return true;
    const profile = catalogModelForServer(serverId);
    const server = (allServers || servers).find((row) => row.id === serverId);
    const configuredPath = profile?.path
      || server?.target_path
      || server?.model_catalog?.target_path
      || '';
    if (!configuredPath) return true;
    if (normalizeModelPath(configuredPath) !== normalizeModelPath(model.path)) return true;
    return !(model.server_id && model.server_id === serverId);
  }

  function modelAlreadyLiveOnServer(model, server) {
    if (!model || !server) return false;
    const modelPath = modelTargetPath(model);
    if (modelPath && server.status === 'loaded') {
      const cards = Array.isArray(server.visible_cards) ? server.visible_cards : [];
      if (cards.some((card) => entryTargetPath(server, card) === modelPath)) return true;
      if (normalizeTargetPath(server.target_path) === modelPath) return true;
      if (normalizeTargetPath(server.model_catalog?.target_path) === modelPath) return true;
    }
    const loaded = [
      ...(Array.isArray(server.loaded_models) ? server.loaded_models : []),
      server.active_model_id,
    ].map((value) => String(value || '').replace(/\\/g, '/').trim().toLowerCase().replace(/^library-file:/, ''))
      .filter(Boolean);
    if (!loaded.length && server.status !== 'loaded') return false;
    const tokens = [catalogLoadModelId(model), model.id, model.model_id, model.filename, model.path]
      .map((value) => String(value || '').replace(/\\/g, '/').trim().toLowerCase().replace(/^library-file:/, ''))
      .filter(Boolean);
    const all = new Set(tokens.flatMap((token) => [token, token.split('/').pop()].filter(Boolean)));
    return loaded.some((row) => all.has(row) || all.has(row.split('/').pop()));
  }

  function inspectorModelTitle(model) {
    if (!model) return 'Model';
    return model.display_name_full
      || model.display_name
      || model.label
      || model.id
      || 'Model';
  }

  function modelFromLoadedEntry(server, row) {
    const title = cardDisplayName(row, server);
    const displayFields = {
      label: title || server?.label || server?.id || 'Model',
      display_name: row?.display_name || server?.display_name || null,
      display_name_full: row?.display_name_full || server?.display_name_full || null,
    };
    if (row?.external || server?.external) {
      return {
        id: `external-${row.pid}`,
        ...displayFields,
        path: row.model_path || '',
        size_gb: cardSizeGb(row),
        vram_gb: row.vram_gb,
        vram_by_gpu: row.vram_by_gpu || {},
        vram_total_gb: row.vram_total_gb,
        vram_source: row.vram_source || '',
        pids: row.pids || [],
        component_key: row.component_key || server.component_key || '',
        component_label: row.component_label || server.component_label || '',
        component_role: row.component_role || server.component_role || '',
        gpu_display: row.gpu_display || server.gpu_display || '',
        app_label: row.app_label || 'External app',
        listen_port: row.listen_port || null,
        external: true,
        loaded_on_gpu: true,
        loadable: false,
        arch: '—',
        params: '—',
        quant: row.quant || '—',
        context_max: null,
        capabilities: [],
      };
    }
    const catalog = catalogModelForServer(server.id);
    if (catalog) {
      const cap = modelContextCap({ ...catalog, ...server });
      return {
        ...catalog,
        ...displayFields,
        model_context_max: server.model_context_max || catalog.context_max || cap,
        context_max: cap,
        label: title || catalog.display_name_full || catalog.display_name || catalog.label || catalog.id,
        display_name_full: displayFields.display_name_full || catalog.display_name_full || null,
        display_name: displayFields.display_name || catalog.display_name || null,
        loaded_on_gpu: server.status === 'loaded',
        vram_gb: row.vram_gb ?? catalog.vram_gb,
        vram_by_gpu: row.vram_by_gpu || server.vram_by_gpu || {},
        vram_total_gb: row.vram_total_gb ?? server.vram_total_gb,
        vram_source: row.vram_source || server.vram_source || '',
        pids: row.pids || server.pids || [],
        component_key: row.component_key || server.component_key || '',
        component_label: row.component_label || server.component_label || '',
        component_role: row.component_role || server.component_role || '',
        gpu_display: row.gpu_display || server.gpu_display,
      };
    }
    return {
      id: server.id,
      server_id: server.id,
      launcher_id: server.launcher_id || row.launcher_id || '',
      console_engine: server.console_engine === true || row.console_engine === true,
      engine_mode: server.engine_mode || '',
      ...displayFields,
      profile: server.profile || '',
      path: row.path || row.model_path || server.model_path || '',
      size_gb: cardSizeGb(row),
      vram_gb: row.vram_gb,
      vram_by_gpu: row.vram_by_gpu || server.vram_by_gpu || {},
      vram_total_gb: row.vram_total_gb ?? server.vram_total_gb,
      vram_source: row.vram_source || server.vram_source || '',
      pids: row.pids || server.pids || [],
      component_key: row.component_key || server.component_key || '',
      component_label: row.component_label || server.component_label || '',
      component_role: row.component_role || server.component_role || '',
      gpu_display: server.gpu_display || row.gpu_display || '',
      listen_port: server.port,
      loaded_on_gpu: server.status === 'loaded',
      loadable: true,
      arch: row.arch || '—',
      params: row.params || '—',
      quant: row.quant || '—',
      model_context_max: server.model_context_max || modelContextCap(server),
      context_max: modelContextCap(server),
      context_size: server.context_size,
      load_settings: { ...(server.load_settings || {}) },
      inference_settings: { ...(server.inference_settings || {}) },
      gpu_layers_max: server.gpu_layers_max || 128,
      capabilities: row.capabilities || [],
    };
  }

  function ensureInspectorVisible() {
    try {
      if (localStorage.getItem('dflashConsole.inspectorCollapsed') === '1') return;
    } catch {
      /* ignore */
    }
    if (window.DFlashUiLayout?.getBool?.('inspector_collapsed', false)) return;
    const bodyEl = document.querySelector('.lm-body');
    const inspectorToggleBtn = document.querySelector('[data-action="toggle-inspector"]');
    if (!bodyEl?.classList.contains('inspector-collapsed')) return;
    bodyEl.classList.remove('inspector-collapsed');
    inspectorToggleBtn?.classList.add('active');
  }

  function currentInspectorTab() {
    const active = document.querySelector('.lm-inspector-tab.active');
    const tabId = active?.dataset?.inspectorTab;
    if (tabId === 'info' || tabId === 'load') return tabId;
    return inspectorActiveTab === 'load' ? 'load' : 'info';
  }

  function rememberInspectorTab(tabId) {
    if (tabId !== 'info' && tabId !== 'load') return;
    inspectorActiveTab = tabId;
    window.DFlashUiLayout?.setString?.('inspector_tab', tabId);
  }

  function focusInspectorTab(tabId) {
    if (tabId !== 'info' && tabId !== 'load') return;
    rememberInspectorTab(tabId);
    const tab = document.querySelector(`.lm-inspector-tab[data-inspector-tab="${tabId}"]`);
    if (!tab) return;
    document.querySelectorAll('.lm-inspector-tab').forEach((t) => t.classList.toggle('active', t === tab));
    document.querySelectorAll('.lm-inspector-panel').forEach((p) => {
      p.classList.toggle('active', p.dataset.inspectorPanel === tabId);
    });
  }

  async function selectLoadedCard(server, row, { tab = null } = {}) {
    if (!server || !row) return;
    selectedLoadedKey = loadedCardKey(server, row);
    localStorage.setItem('dflashConsole.selectedLoadedKey', selectedLoadedKey);
    if (!row.external && !server.external) {
      activeId = server.id;
      localStorage.setItem('dflashConsole.activeServerId', activeId);
    }
    const model = modelFromLoadedEntry(server, row);
    if (row.external || server.external) {
      resetEngineModelPicker();
    }
    await applyModelSelection(model);
    renderInspectorSelectionState(true);
    ensureInspectorVisible();
    focusInspectorTab(tab ?? currentInspectorTab());
    renderCards();
    if (!row.external && !server.external) renderToolbar(activeServer());
  }

  function hideCardContextMenu() {
    const menu = document.getElementById('serverCardContextMenu');
    if (!menu) return;
    menu.classList.add('hidden');
    menu.setAttribute('aria-hidden', 'true');
    menu.innerHTML = '';
    cardContextTarget = null;
  }

  function engineHuggingFaceProbe(server, row) {
    return {
      hf_repo: row?.hf_repo || server?.hf_repo || '',
      repo_id: row?.repo_id || server?.repo_id || '',
      path: row?.model_path || row?.path || server?.model_path || server?.target_path || '',
      model_path: row?.model_path || server?.model_path || '',
      target_path: server?.target_path || row?.target_path || '',
      publisher: row?.publisher || server?.publisher || '',
      label: row?.label || server?.label || '',
      arch: row?.arch || server?.arch || '',
      kind: row?.kind || server?.kind || '',
    };
  }

  function engineHuggingFaceName(server, row) {
    return window.DFlashModelsLive?.huggingFaceName?.(engineHuggingFaceProbe(server, row)) || '';
  }

  function engineModelPath(server, row) {
    return row?.model_path || row?.path || server?.model_path || server?.target_path || '';
  }

  function engineModelPageUrl(server, row) {
    return window.DFlashModelsLive?.huggingFaceUrl?.(engineHuggingFaceProbe(server, row)) || '';
  }

  function engineCatalogRow(server, row) {
    return {
      ...row,
      server_id: server?.id || row?.server_id,
      model_id: server?.model_id || row?.model_id || row?.model_name,
      api_model_id: row?.api_model_id || server?.model_id,
      label: row?.label || server?.label || row?.title,
      source: row?.source || 'dflash-profile',
      loadable: row?.card_state === 'ready' || row?.card_state === 'loading',
      path: engineModelPath(server, row),
      filename: row?.filename,
      port: server?.port,
    };
  }

  function openCardContextMenu(event, server, row) {
    const menu = document.getElementById('serverCardContextMenu');
    if (!menu) return;
    cardContextTarget = { server, row };
    const ready = row.card_state === 'ready';
    const loading = row.card_state === 'loading';
    const url = gatewayUrl || server.reachable_url || '';
    const path = engineModelPath(server, row);
    const catalogRow = engineCatalogRow(server, row);
    const apiId = window.DFlashModelsLive?.apiModelIdentifier?.(catalogRow) || '';
    const displayName = cardDisplayName(row, server);
    const hfName = engineHuggingFaceName(server, row);
    const hfResolvable = !!path;
    const modelPage = engineModelPageUrl(server, row);
    const updateReady = catalogRow?.hf_update_available === true;
    const isEmbedding = server.engine_mode === 'embedding'
      || server.model_kind === 'embedding'
      || row.model_kind === 'embedding'
      || EMBEDDING_PROFILES.has(server.profile);

    const needsDraft = cardNeedsMatchingDraft(server, row);
    const draftMenu = needsDraft
      ? `<button type="button" data-cmd="get-matching-draft" class="is-primary" title="Finds and downloads the right speed-up draft for this model">Get matching draft…</button><hr>`
      : '';
    menu.innerHTML = `
      ${draftMenu}
      <button type="button" data-cmd="details">Show details</button>
      <button type="button" data-cmd="pin-top" title="Keep this model's card at the top of the Engines page while it is loaded">${isEnginePinned(server, row) ? 'Unpin from top' : 'Pin to top'}</button>
      <button type="button" data-cmd="runtime">Show runtime settings</button>
      <button type="button" data-cmd="copy-url"${url ? '' : ' disabled'}>Copy API URL</button>
      <button type="button" data-cmd="copy-path"${path ? '' : ' disabled'}>Copy model path</button>
      <button type="button" data-cmd="copy-identifier"${apiId ? '' : ' disabled'} title="Name you send as the model in an API request">Copy API name</button>
      <button type="button" data-cmd="copy-display-name"${displayName ? '' : ' disabled'} title="The name shown on this card">Copy display name</button>
      <button type="button" data-cmd="copy-hf-name"${(hfName || hfResolvable) ? '' : ' disabled'} title="Full Hugging Face repo, such as org/model">Copy Hugging Face name</button>
      <button type="button" data-cmd="open-hf"${(modelPage || hfResolvable) ? '' : ' disabled'} title="Open this model's page on Hugging Face">Open Hugging Face</button>
      ${updateReady ? '<button type="button" data-cmd="update-model" class="lm-context-update-action">Download and replace…</button>' : ''}
      <button type="button" data-cmd="metadata">Show metadata</button>
      <hr>
      <button type="button" data-cmd="goto-library" title="Open the same model in the Model library to load it, set it up or delete it">Go to model in Model library</button>
      <hr>
      <button type="button" data-cmd="unload"${ready && row.ejectable ? '' : ' disabled'} title="${isEmbedding ? 'Unload the embedding model; the router stays ready for the next request' : 'Unload model'}">Unload</button>
      <button type="button" data-cmd="cancel"${loading && row.ejectable ? '' : ' disabled'}>Cancel load</button>`;

    menu.classList.remove('hidden');
    menu.setAttribute('aria-hidden', 'false');
    // Keep the menu fully inside the viewport: flip it upward when the click
    // is near the bottom of the page, and shift left when it would overflow
    // the right edge, so the dropdown is never trimmed.
    const MARGIN = 8;
    const menuRect = menu.getBoundingClientRect();
    let menuLeft = event.clientX;
    let menuTop = event.clientY;
    if (menuLeft + menuRect.width + MARGIN > window.innerWidth) {
      menuLeft = Math.max(MARGIN, window.innerWidth - menuRect.width - MARGIN);
    }
    if (menuTop + menuRect.height + MARGIN > window.innerHeight) {
      menuTop = Math.max(MARGIN, event.clientY - menuRect.height - MARGIN);
    }
    menu.style.left = `${menuLeft}px`;
    menu.style.top = `${menuTop}px`;

    menu.querySelectorAll('button[data-cmd]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        void runCardContextCommand(btn.dataset.cmd, server, row);
        hideCardContextMenu();
      });
    });
  }

  async function runCardContextCommand(cmd, server, row) {
    if (cmd === 'pin-top') {
      const pinned = toggleEnginePin(server, row);
      toast(pinned ? 'Pinned to top of Engines' : 'Unpinned from Engines top');
      renderCards();
      return;
    }
    if (cmd === 'get-matching-draft') {
      await getMatchingDraftForCard(server, row);
      return;
    }
    if (cmd === 'details') {
      await selectLoadedCard(server, row, { tab: 'info' });
      return;
    }
    if (cmd === 'runtime') {
      await selectLoadedCard(server, row, { tab: 'load' });
      return;
    }
    if (cmd === 'copy-url') {
      const url = gatewayUrl || server.reachable_url;
      if (!url) return;
      await navigator.clipboard.writeText(url);
      toast('API URL copied');
      return;
    }
    if (cmd === 'copy-path') {
      const path = engineModelPath(server, row);
      if (!path) return;
      await navigator.clipboard.writeText(path);
      toast('Model path copied');
      return;
    }
    if (cmd === 'copy-identifier') {
      const apiId = window.DFlashModelsLive?.apiModelIdentifier?.(engineCatalogRow(server, row)) || '';
      if (!apiId) return;
      await navigator.clipboard.writeText(apiId);
      toast('API name copied');
      return;
    }
    if (cmd === 'copy-display-name') {
      const name = cardDisplayName(row, server);
      if (!name) return;
      await navigator.clipboard.writeText(name);
      toast('Display name copied');
      return;
    }
    if (cmd === 'copy-hf-name') {
      const name = await window.DFlashModelsLive?.resolveHuggingFaceName?.(engineHuggingFaceProbe(server, row)) || '';
      if (!name) {
        toast('Could not verify a Hugging Face repository for this file', false);
        return;
      }
      await navigator.clipboard.writeText(name);
      toast('Hugging Face name copied');
      return;
    }
    if (cmd === 'open-hf') {
      const url = await window.DFlashModelsLive?.resolveHuggingFaceUrl?.(engineHuggingFaceProbe(server, row)) || '';
      if (url) window.open(url, '_blank', 'noopener,noreferrer');
      else toast('Could not verify a Hugging Face page for this file', false);
      return;
    }
    if (cmd === 'update-model') {
      const model = engineCatalogRow(server, row);
      if (model?.hf_update_available === true) {
        window.DFlashModelUpdates?.open?.(model);
      } else {
        toast('No verified newer Hugging Face revision is available.', false);
      }
      return;
    }
    if (cmd === 'goto-library') {
      if (window.DFlashShell?.setView) window.DFlashShell.setView('models');
      const found = await window.DFlashModelsLive?.revealModelFromEngineCard?.({
        path: engineModelPath(server, row),
        serverId: server?.id || row?.server_id || '',
        modelId: server?.model_id || row?.model_id || row?.model_name || row?.id || '',
        label: server?.label || row?.label || '',
      });
      if (!found) toast('This model is not in the Model library', false);
      return;
    }
    if (cmd === 'metadata') {
      const modal = document.getElementById('modelMetadataModal');
      const pre = document.getElementById('modelMetadataBody');
      if (pre) {
        pre.textContent = JSON.stringify({ server: { id: server.id, label: server.label, port: server.port, status: server.status, reachable_url: server.reachable_url }, row }, null, 2);
      }
      modal?.classList.add('open');
      modal?.setAttribute('aria-hidden', 'false');
      document.body.classList.add('modal-open');
      return;
    }
    if (cmd === 'unload') {
      await ejectServer(server.id);
      return;
    }
    if (cmd === 'cancel') {
      await stopServer(server.id);
    }
  }

  function dflashLoadedCount() {
    return servers.filter((s) => s.status === 'loaded').length;
  }

  function loadedServerCount() {
    return dflashLoadedCount() + externalGpuLoads.filter((row) => row?.card_state !== 'stopped').length;
  }

  function fallbackLoadedRow(server, modelId) {
    const token = String(modelId || '').trim();
    const normalized = token.replace(/\\/g, '/');
    const basename = normalized.split('/').pop() || token;
    const warming = serverIsWarming(server);
    const progress = normalizeLoadProgress(server?.load_progress);
    return {
      role: 'loaded-model',
      id: token,
      model_id: token,
      label: basename || server?.label || 'Loaded model',
      title: basename || token.replace(/-/g, ' ') || server?.label || 'Loaded model',
      subtitle: token ? `API: ${token}` : '',
      path: /\.gguf$/i.test(basename) || normalized.includes('/') ? token : '',
      card_state: warming ? 'loading' : 'ready',
      progress: progress.pct ?? server?.load_progress ?? null,
      progress_detail: progress.detail || '',
      warming: Boolean(server?.warming || server?.runtime_id === 'freetoken'),
      ejectable: true,
      plain_llm: true,
      is_adhoc: true,
      inference_stats: server?.inference_stats || {},
      loaded_by: server?.loaded_by || '',
      active_clients: Array.isArray(server?.active_clients) ? server.active_clients : [],
    };
  }

  function bootingRowForServer(server) {
    if (!serverIsWarming(server)) return null;
    const modelToken = String(server.model_id || server.active_model_id || '').trim();
    const modelPath = String(server.model_path || '').trim();
    const normalized = modelPath.replace(/\\/g, '/');
    const basename = normalized.split('/').pop() || modelToken.replace(/-/g, ' ');
    const progress = normalizeLoadProgress(server.load_progress);
    return {
      role: 'loaded-model',
      id: modelToken || modelPath || server.id,
      model_id: modelToken,
      label: basename || server.label || 'Model',
      title: basename || server.label || 'Model',
      subtitle: modelPath || modelToken,
      path: modelPath,
      card_state: 'loading',
      progress: progress.pct ?? server.load_progress ?? null,
      progress_detail: progress.detail || '',
      warming: Boolean(server.warming || server.runtime_id === 'freetoken'),
      ejectable: true,
      plain_llm: true,
      is_adhoc: true,
      inference_stats: server?.inference_stats || {},
      loaded_by: server?.loaded_by || '',
      active_clients: Array.isArray(server?.active_clients) ? server.active_clients : [],
    };
  }

  function loadedRowsForServer(server) {
    const cards = Array.isArray(server?.visible_cards) ? server.visible_cards.slice() : [];
    const loaded = Array.isArray(server?.loaded_models) ? server.loaded_models : [];
    const serverProgress = normalizeLoadProgress(server?.load_progress);
    const enrichLoadingRow = (row) => {
      if (row?.card_state !== 'loading') return row;
      const rowProgress = normalizeLoadProgress(row?.progress ?? row?.load_progress);
      const pct = rowProgress.pct ?? serverProgress.pct ?? null;
      return {
        ...row,
        progress: pct ?? row?.progress ?? null,
        progress_detail: rowProgress.detail || serverProgress.detail || row?.progress_detail || '',
        warming: Boolean(row?.warming || server?.warming || server?.runtime_id === 'freetoken'),
      };
    };
    const enrichServerRow = (row) => {
      const enriched = enrichLoadingRow({
        ...row,
        vram_gb: row?.vram_gb ?? server?.listener_vram_gb ?? null,
        gpu_index: row?.gpu_index ?? server?.active_gpu_index ?? server?.launch?.main_gpu ?? null,
      });
      const catalog = catalogModelForLoadedRow(server, enriched);
      const path = enriched.path
        || catalog?.path
        || server?.adhoc_model_path
        || server?.model_catalog?.target_path
        || server?.target_path
        || '';
      const sizeGb = resolveCardSizeGb(enriched, server);
      return {
        ...enriched,
        path: path || enriched.path,
        size_gb: sizeGb ?? enriched.size_gb ?? catalog?.size_gb ?? null,
      };
    };
    if (!loaded.length) {
      if (cards.some((row) => row?.card_state === 'loading')) {
        return cards.map(enrichServerRow);
      }
      const bootingRow = bootingRowForServer(server);
      return bootingRow ? [enrichServerRow(bootingRow)] : cards.map(enrichServerRow);
    }
    const represented = new Set(
      cards
        .flatMap((row) => [row?.id, row?.model_id, row?.path, row?.model_path])
        .map((value) => String(value || '').replace(/\\/g, '/').trim().toLowerCase())
        .filter(Boolean),
    );
    for (const modelId of loaded) {
      const key = String(modelId || '').replace(/\\/g, '/').trim().toLowerCase();
      if (key && !represented.has(key)) {
        cards.push(fallbackLoadedRow(server, modelId));
        represented.add(key);
      }
    }
    return cards.map(enrichServerRow);
  }

  function entryForCard(card) {
    const serverId = card?.dataset?.serverId;
    const role = card?.dataset?.role;
    const externalPid = card?.getAttribute('data-external-pid');

    if (externalPid) {
      const pid = Number(externalPid);
      const row = externalGpuLoads.find((entry) => Number(entry.pid) === pid);
      if (!row) return null;
      return { server: serverForExternalRow(row), row };
    }

    const launcherRow = externalGpuLoads.find((entry) => (
      entry?.console_engine === true
      && String(entry?.launcher_id || '') === String(serverId || '')
    ));
    if (launcherRow) return { server: serverForExternalRow(launcherRow), row: launcherRow };

    const server = servers.find((s) => s.id === serverId);
    if (!server) return null;
    let row = loadedRowsForServer(server).find((entry) => entry.role === role);
    if (!row) row = pendingLoadRow(serverId);
    return row ? { server, row } : null;
  }

  function loadedCardKey(server, row) {
    if (row?.console_engine === true) return server?.id || `external-${row.pid}`;
    if (row?.external || server?.external) return `external-${row.pid}`;
    if (row?.role === 'loaded-model') return `${server?.id || ''}::${row.id || row.model_id || ''}`;
    return server?.id || '';
  }

  function bootingServerCount() {
    return servers.filter((s) => s.status === 'booting' || s.booting || s.warming).length;
  }

  function launcherRuntimeName(launcherId, row) {
    const runtime = String(row?.runtime_id || '').trim().toLowerCase();
    const id = String(launcherId || '').trim().toLowerCase();
    if (runtime === 'colibri' || id.startsWith('colibri')) return 'Colibri';
    if (runtime === 'strata' || id === 'strata') return 'Strata';
    return String(launcherId || '');
  }

  function consoleLauncherServer(row) {
    const launcherId = String(row?.launcher_id || '').trim();
    const stats = row?.inference_stats || {};
    const stopped = row?.card_state === 'stopped';
    const contextSize = Number(row?.context_size || stats.context_tokens) || null;
    const parallelSlots = Math.max(1, Number(row?.parallel_slots || stats.parallel_slots) || 1);
    const perSlot = Number(row?.per_slot_context || contextSize) || null;
    return {
      id: launcherId || `external-${row?.pid || ''}`,
      label: row?.title || row?.app_label || 'DFlash Console',
      display_name: row?.display_name || row?.title || '',
      display_name_full: row?.display_name_full || row?.title || '',
      port: row?.listen_port || '',
      external: false,
      console_engine: true,
      launcher_id: launcherId,
      status: stopped ? 'stopped' : 'loaded',
      engine_mode: launcherRuntimeName(launcherId, row) === 'Colibri' ? 'colibri' : 'strata',
      runtime_id: launcherRuntimeName(launcherId, row) === 'Colibri' ? 'colibri' : 'strata',
      model_id: row?.model_id || '',
      active_model_id: stopped ? '' : (row?.model_id || ''),
      target_path: row?.model_path || row?.path || '',
      context_size: contextSize,
      per_slot_context: perSlot,
      parallel_slots: parallelSlots,
      model_context_max: row?.model_context_max || perSlot || contextSize,
      load_settings: { parallel_slots: parallelSlots },
      gpu_display: row?.gpu_display || '',
      loaded_by: row?.loaded_by || 'DFlash Console',
      active_clients: [],
      visible_cards: [],
      loaded_models: !stopped && row?.model_id ? [row.model_id] : [],
      inference_stats: stats,
    };
  }

  function launcherRowForServer(serverId) {
    return externalGpuLoads.find((row) => (
      row?.console_engine === true
      && String(row?.launcher_id || '') === String(serverId || '')
    )) || null;
  }

  function serverForExternalRow(row) {
    if (row?.console_engine === true && row?.launcher_id) {
      return consoleLauncherServer(row);
    }
    return {
      id: `external-${row.pid}`,
      label: row.app_label || 'External app',
      port: row.listen_port || '',
      external: true,
      status: 'loaded',
      gpu_display: row.gpu_display || '',
      inference_stats: row.inference_stats || {},
    };
  }

  function collectLoadedEntries() {
    const entries = [];
    for (const server of servers) {
      const cards = loadedRowsForServer(server);
      for (const row of cards) {
        entries.push({ server, row });
      }
    }
    for (const row of externalGpuLoads) {
      const launcherId = String(row?.launcher_id || '').trim();
      // An unloaded launcher should disappear from Engines like any other
      // unloaded engine. Keep a stopped card only while its restart job is
      // running, so the progress panel has something to sit on.
      if (row?.card_state === 'stopped' && !(launcherId && launcherRestartJobs.has(launcherId))) continue;
      entries.push({ server: serverForExternalRow(row), row });
    }
    let result = entries;
    for (const serverId of pendingLoads.keys()) {
      const row = pendingLoadRow(serverId);
      if (!row) continue;
      const server = servers.find((s) => s.id === serverId)
        || allServers.find((s) => s.id === serverId)
        || {
          id: serverId,
          label: row.label,
          status: 'booting',
          running: true,
          booting: true,
        };
      result = result.filter(({ server: entryServer }) => entryServer.id !== serverId);
      result.push({ server, row });
    }
    return dedupeLoadedEntriesByTarget(result);
  }

  function selectedLoadedEntry(entries = collectLoadedEntries()) {
    if (!selectedLoadedKey) return null;
    return entries.find(({ server, row }) => loadedCardKey(server, row) === selectedLoadedKey) || null;
  }

  function clearLoadedCardSelection() {
    selectedLoadedKey = '';
    localStorage.removeItem('dflashConsole.selectedLoadedKey');
  }

  function isExternalEntry({ server, row }) {
    // A Console-owned leftover engine is a Console card, not an external app.
    if (row?.console_engine === true) return false;
    return !!(row?.external || server?.external);
  }

  function filterLoadedEntries(entries) {
    return entries.filter((entry) => (
      isExternalEntry(entry) ? showExternalEngines : showDflashEngines
    ));
  }

  function applyEngineCardsFilter(mode) {
    engineCardsFilter = ENGINE_FILTER_CYCLE.includes(mode) ? mode : 'both';
    showDflashEngines = engineCardsFilter === 'both' || engineCardsFilter === 'dflash';
    showExternalEngines = engineCardsFilter === 'both' || engineCardsFilter === 'external';
  }

  function engineCardsPending() {
    // External GPU discovery is asynchronous. The configured engine snapshot
    // is enough to render the page; external cards fill in when that scan
    // completes.
    return !initialStatusSettled;
  }

  function syncEngineCardsSectionLabel() {
    const el = document.getElementById('engineCardsSectionLabel');
    if (!el) return;
    const entries = collectLoadedEntries();
    if (hasEngineLoadActivity() && !entries.length) {
      el.textContent = 'Loading models…';
      return;
    }
    if (
      (engineCardsPending() || (!serverIsLive(activeServer()) && engineStartupPending()))
      && !entries.length
    ) {
      el.textContent = 'Starting engines…';
      return;
    }
    if (searchingGpuModels()) {
      el.textContent = 'Searching for GPU models…';
      return;
    }
    const count = entries.length;
    const loadingCount = entries.filter(({ row }) => row?.card_state === 'loading').length;
    const readyCount = Math.max(0, count - loadingCount);
    const procSuffix = gpuOtherProcessSuffix();
    if (count === 0) {
      el.textContent = procSuffix ? `No models loaded on GPU${procSuffix}` : 'No models loaded on GPU';
    } else if (loadingCount > 0 && readyCount > 0) {
      el.textContent = `${readyCount} loaded · ${loadingCount} loading on GPU${procSuffix}`;
    } else if (loadingCount > 0 && loadingCount === count) {
      el.textContent = loadingCount === 1
        ? `1 model loading on GPU${procSuffix}`
        : `${loadingCount} models loading on GPU${procSuffix}`;
    } else if (count === 1) el.textContent = `1 model loaded on GPU${procSuffix}`;
    else el.textContent = `${count} models loaded on GPU${procSuffix}`;
  }

  function syncEngineFilterButton() {
    const btn = document.getElementById('engineCardsFilterBtn');
    if (!btn) return;
    const label = ENGINE_FILTER_LABELS[engineCardsFilter] || ENGINE_FILTER_LABELS.both;
    btn.textContent = label;
    btn.classList.toggle('active', engineCardsFilter !== 'both');
    btn.title = `Showing: ${label}. Click to cycle.`;
  }

  async function initEngineFilters() {
    if (engineFiltersReady) return;
    engineFiltersReady = true;
    applyEngineCardsFilter('both');
    syncEngineFilterButton();
  }

  function cycleEngineCardsFilter() {
    const idx = ENGINE_FILTER_CYCLE.indexOf(engineCardsFilter);
    const next = ENGINE_FILTER_CYCLE[(idx + 1) % ENGINE_FILTER_CYCLE.length];
    applyEngineCardsFilter(next);
    syncEngineFilterButton();
    renderCards();
  }

  let engineCardsManualRefreshInFlight = false;

  async function rescanEngineCardsAfterPipelineWake() {
    pipelineStandby = false;
    externalPollEarliestMs = 0;
    const quiet = hasVisibleGpuCards();
    if (!quiet) {
      externalInitialFetchDone = false;
      gpuModelsScan = 'pending';
      gpuRescanPending = true;
      updateEnginePageNotice();
    }
    if (!gpuOtherProcessCount()) gpuOtherScan = 'pending';
    try {
      // Fast scan paints external cards immediately. A fresh scan blocks the
      // page for a long time on GPU and app probes.
      await refreshExternalGpuLoads(true, { force: false, fresh: false });
    } finally {
      gpuRescanPending = false;
      updateEnginePageNotice();
      renderCards();
    }
  }

  async function manualRefreshEngineCards() {
    if (engineCardsManualRefreshInFlight) return;
    const btn = document.getElementById('engineCardsRefreshBtn');
    const meta = document.getElementById('engineCardsRefreshMeta');
    engineCardsManualRefreshInFlight = true;
    btn?.classList.add('is-spinning');
    btn?.setAttribute('disabled', 'true');
    if (meta) meta.textContent = '…';
    const started = performance.now();
    try {
      externalPollEarliestMs = 0;
      await refresh(true, { includeExternal: true, fresh: true });
      const ms = Math.round(performance.now() - started);
      if (meta) meta.textContent = `${ms} ms`;
      btn?.setAttribute('title', `Last manual refresh: ${ms} ms`);
    } catch (err) {
      if (meta) meta.textContent = '';
      toast(err?.message || 'Refresh failed', false);
    } finally {
      engineCardsManualRefreshInFlight = false;
      btn?.classList.remove('is-spinning');
      btn?.removeAttribute('disabled');
      updateEnginePageNotice();
      renderCards();
    }
  }

  /** Manual "Refresh" in the page header: re-fetch everything the UI shows. */
  async function manualRefreshInterface(btn) {
    if (!btn || btn.disabled) return;
    btn.disabled = true;
    btn.classList.add('is-spinning');
    const started = performance.now();
    try {
      externalPollEarliestMs = 0;
      await refresh(true, { includeExternal: true, fresh: true });
      await refreshInferenceStats(true);
      reschedulePoll();
      renderCards();
      const ms = Math.round(performance.now() - started);
      toast(`Interface refreshed · ${ms} ms`);
    } catch (err) {
      toast(err?.message || 'Refresh failed', false);
    } finally {
      btn.disabled = false;
      btn.classList.remove('is-spinning');
    }
  }

  function serverStatusLabel(server) {
    if (!server) return 'Stopped';
    if (server.status === 'error') return server.boot_error || 'Error';
    if (serverIsWarming(server)) {
      const progress = normalizeLoadProgress(server.load_progress);
      if (server.warming || server.runtime_id === 'freetoken') {
        return progress.pct != null ? `Warming ${Math.round(progress.pct)}%` : 'Warming…';
      }
      return progress.pct != null ? `Loading ${Math.round(progress.pct)}%` : 'Loading…';
    }
    if (server.status === 'loaded') return 'Loaded';
    if (server.running) return 'Idle';
    return 'Stopped';
  }

  function savedEngineOn(server = activeServer()) {
    if (server?.engine_on === true) return true;
    return servers.some((row) => row?.enabled !== false && row?.engine_on === true)
      || allServers.some((row) => row?.enabled !== false && row?.engine_on === true);
  }

  function aggregateStatusLabel() {
    if (launcherRestartJobs.size) {
      const job = [...launcherRestartJobs.values()][0];
      return job?.label ? `${job.label}…` : 'Restarting engine…';
    }
    if (!initialStatusSettled || (!serverIsLive(activeServer()) && engineStartupPending())) {
      return hasEngineLoadActivity() ? 'Loading models…' : 'Starting engines…';
    }
    const dflashLoaded = dflashLoadedCount();
    const booting = bootingServerCount();
    const starting = [...serverActions.values()].filter((a) => a === 'starting').length;
    const loading = pendingLoads.size;
    const stopping = [...serverActions.values()].filter((a) => a === 'stopping').length;
    const ejecting = [...serverActions.values()].filter((a) => a === 'ejecting').length;
    const active = activeServer();
    const engineLive = serverIsLive(active);
    if (stopping === 1 && dflashLoaded === 0 && booting === 0) return 'Stopping…';
    if (stopping > 1) return `${stopping} engines stopping`;
    if (ejecting === 1 && dflashLoaded <= 1) return 'Unloading…';
    if (ejecting > 0) return `${ejecting} unloading · ${dflashLoaded} loaded`;
    if (starting === 1 && dflashLoaded === 0 && booting === 0) return 'Starting engine…';
    if (starting > 0) return `${starting} starting · ${dflashLoaded} loaded`;
    if (hasEngineLoadActivity()) {
      if (dflashLoaded > 1) return `${dflashLoaded} models loaded`;
      if (dflashLoaded === 1) return '1 model loaded';
      return 'Running';
    }
    if (loading > 0 && booting > 0 && dflashLoaded > 0) return `${dflashLoaded} loaded · ${Math.max(loading, booting)} loading`;
    if (loading > 1 || booting > 1) return `${Math.max(loading, booting)} models loading`;
    if (loading === 1) {
      const [serverId] = pendingLoads.keys();
      const meta = pendingLoads.get(serverId);
      const server = servers.find((s) => s.id === serverId);
      const progress = normalizeLoadProgress(server?.load_progress);
      if (progress.pct != null) {
        const label = meta?.label || server?.model_id || 'Model';
        return `${label} ${Math.round(progress.pct)}%`;
      }
      return meta?.label ? `${meta.label}` : 'Running';
    }
    if (booting === 1) {
      const warmingServer = servers.find((s) => s.warming || s.booting || s.status === 'booting');
      if (warmingServer) {
        const progress = normalizeLoadProgress(warmingServer.load_progress);
        const label = String(
          warmingServer.model_id
          || warmingServer.active_model_id
          || warmingServer.model_path
          || 'Model',
        ).split(/[\\/]/).pop().replace(/-/g, ' ');
        if (warmingServer.warming || warmingServer.runtime_id === 'freetoken') {
          return progress.pct != null ? `Warming ${label} ${Math.round(progress.pct)}%` : `Warming ${label}`;
        }
        if (progress.pct != null) return `${label} ${Math.round(progress.pct)}%`;
        return label;
      }
      return 'Running';
    }
    if (dflashLoaded >= 1 && engineLive) return 'Running';
    if (dflashLoaded >= 1) return 'Loaded';
    if (engineLive) return 'Running (idle)';
    if (active?.status === 'booting') return 'Loading…';
    return 'Stopped';
  }

  function detailBadge(source, role) {
    if (role === 'draft-dflash') return 'DFlash 1 draft';
    if (role === 'draft-dspark') return 'dspark draft';
    if (source === 'lmstudio') return 'weights file';
    return 'component';
  }

  function formatCardGb(value, { vram = false } = {}) {
    if (value == null || value === '') return '';
    const num = Number(value);
    if (!Number.isFinite(num) || num <= 0) return '';
    const text = num % 1 === 0 ? String(num) : num.toFixed(2).replace(/\.?0+$/, '');
    return vram ? `${text} GB VRAM` : `${text} GB`;
  }

  function formatCardVramGb(value) {
    const gb = Number(value);
    if (!Number.isFinite(gb) || gb <= 0) return '';
    if (gb < 0.01) return `${gb.toFixed(3)} GB`;
    if (gb < 10) return `${gb.toFixed(2)} GB`;
    const text = gb.toFixed(1).replace(/\.0$/, '');
    return `${text} GB`;
  }

  function cardVramGpuName(row, server) {
    const direct = String(row?.vram_gpu_name || '').trim();
    if (direct) return direct;
    const raw = String(row?.gpu_display || server?.gpu_display || '').trim();
    if (!raw) return '';
    const parts = raw.split(/→|->/);
    return String(parts[parts.length - 1] || '').trim();
  }

  function cardComponent(row, server) {
    return String(
      row?.component_label
      || server?.component_label
      || row?.app_label
      || server?.app_label
      || '',
    ).trim();
  }

  function cardVramTotal(row, server) {
    const total = Number(row?.vram_total_gb ?? server?.vram_total_gb);
    if (Number.isFinite(total) && total > 0) return total;
    const direct = Number(row?.vram_gb ?? server?.listener_vram_gb);
    return Number.isFinite(direct) && direct > 0 ? direct : null;
  }

  function cardVramSource(row, server) {
    const raw = String(row?.vram_source || server?.vram_source || '').trim().toLowerCase();
    if (!raw || raw === 'unavailable' || raw === 'unknown') return '';
    if (raw.includes('nvidia') || raw.includes('measur') || raw.includes('process')) return 'measured';
    if (raw.includes('estim') || raw.includes('model-size') || raw.includes('fallback')) return 'estimated';
    return raw;
  }

  function cardComponentAttributionText(row, server) {
    const component = cardComponent(row, server);
    if (!component) return '';
    const vram = formatCardVramGb(cardVramTotal(row, server));
    const vramSource = cardVramSource(row, server);
    const pids = Array.isArray(row?.pids) && row.pids.length
      ? `PID ${row.pids.join(', ')}`
      : '';
    return [
      component,
      vram ? `${vram} VRAM${vramSource ? ` (${vramSource})` : ''}` : '',
      pids,
    ].filter(Boolean).join(' · ');
  }

  function cardAgentLabels(row, server) {
    const list = Array.isArray(row?.active_components) && row.active_components.length
      ? row.active_components
      : (Array.isArray(server?.active_components) ? server.active_components : []);
    const labels = [];
    const seen = new Set();
    for (const item of list) {
      const label = String(item?.component_label || '').trim();
      const key = label.toLowerCase();
      if (!label || seen.has(key)) continue;
      seen.add(key);
      labels.push(label);
    }
    if (labels.length) return labels;
    const single = cardComponent(row, server);
    return single ? [single] : [];
  }

  function cardProcessIdText(row, server) {
    const fromList = Array.isArray(row?.pids) && row.pids.length
      ? row.pids
      : (Array.isArray(server?.pids) ? server.pids : []);
    const ids = fromList.map((pid) => Number(pid)).filter((pid) => Number.isFinite(pid) && pid > 0);
    if (ids.length) return `PID ${ids.join(', ')}`;
    const single = Number(row?.pid || server?.pid);
    return Number.isFinite(single) && single > 0 ? `PID ${single}` : '';
  }

  function cardSizeGb(row) {
    const breakdown = stackDiskBreakdown(row);
    if (breakdown?.totalGb) return breakdown.totalGb;
    if (row.size_gb != null) return row.size_gb;
    const details = Array.isArray(row.stack_details) ? row.stack_details : [];
    let total = 0;
    let found = false;
    for (const part of details) {
      if (part.size_gb == null) continue;
      total += Number(part.size_gb);
      found = true;
    }
    return found ? Math.round(total * 100) / 100 : null;
  }

  function stackDiskBreakdown(row) {
    const details = Array.isArray(row?.stack_details) ? row.stack_details : [];
    if (!details.length || !cardUsesDflashStack(row)) return null;
    let targetGb = 0;
    let draftGb = 0;
    let hasTarget = false;
    let hasDraft = false;
    for (const part of details) {
      const size = Number(part?.size_gb);
      if (!Number.isFinite(size) || size <= 0) continue;
      const role = String(part?.role || '').toLowerCase();
      if (role.startsWith('draft')) {
        draftGb += size;
        hasDraft = true;
      } else if (role === 'target') {
        targetGb += size;
        hasTarget = true;
      }
    }
    if (!hasDraft) return null;
    const totalGb = Math.round((targetGb + draftGb) * 100) / 100;
    return {
      targetGb: hasTarget ? Math.round(targetGb * 100) / 100 : null,
      draftGb: Math.round(draftGb * 100) / 100,
      totalGb,
      hasTarget,
      hasDraft,
    };
  }

  function cardDiskMetricsHtml(row) {
    const breakdown = stackDiskBreakdown(row);
    if (breakdown?.hasDraft) {
      const target = formatCardGb(breakdown.targetGb);
      const draft = formatCardGb(breakdown.draftGb);
      const total = formatCardGb(breakdown.totalGb);
      const title = breakdown.hasTarget
        ? `Stack on disk: ${target} model + ${draft} DFlash draft = ${total} total`
        : `Stack on disk: ${draft} DFlash draft (${total} total)`;
      const modelPart = breakdown.hasTarget
        ? `<span class="lm-stack-disk-part"><span class="lbl">Model</span>${escapeHtml(target)}</span>`
        : '';
      return `<span class="lm-model-card-metric lm-model-card-tag-metric lm-stack-disk" title="${escapeHtml(title)}"><span class="lm-stack-disk-parts">${modelPart}<span class="lm-stack-disk-part"><span class="lbl">Draft</span>${escapeHtml(draft)}</span><span class="lm-stack-disk-part lm-stack-disk-total"><span class="lbl">Total</span>${escapeHtml(total)}</span></span></span>`;
    }
    return '';
  }

  function cardMetaLine({ server, row }) {
    const parts = [];
    const port = row.external ? row.listen_port : server.port;
    if (port) parts.push(`:${port}`);
    const gpu = row.gpu_display || server.gpu_display;
    if (gpu) parts.push(gpu);
    const size = formatCardGb(cardSizeGb(row));
    if (size) parts.push(size);
    const vram = formatCardVramGb(cardVramTotal(row, server)) || formatCardGb(cardVramTotal(row, server), { vram: true });
    if (vram) parts.push(vram);
    const component = cardComponent(row, server);
    if (component) parts.push(component);
    return parts.join(' · ');
  }

  function cardDisplayName(row, server) {
    const genericName = (value) => !value || /^default$/i.test(String(value).trim());
    const basename = (path) => {
      if (!path) return '';
      const text = String(path).trim();
      if (!text) return '';
      // "OneVoice App/API" is a name, not a path — only split real paths.
      const looksLikePath = /^[a-zA-Z]:[\\/]/.test(text) || (/[\\/]/.test(text) && !/\s/.test(text));
      const base = looksLikePath ? text.split(/[/\\]/).pop() : text;
      return genericName(base) ? '' : base;
    };
    if (row?.external) {
      const externalName = row.model_name
        || row.title
        || row.display_name
        || row.display_name_full
        || basename(row.model_path)
        || row.app_label
        || 'External model';
      return basename(externalName) || String(externalName);
    }
    if (row?.is_adhoc || row?.plain_llm) {
      if (row?.title && !genericName(row.title)) return row.title;
      const fromPath = basename(row?.path);
      if (fromPath) return fromPath;
      if (row?.id && !genericName(row.id)) return String(row.id).replace(/-/g, ' ');
    }
    if (row?.display_name_full && !genericName(row.display_name_full)) return row.display_name_full;
    if (server?.display_name_full && !genericName(server.display_name_full)) return server.display_name_full;
    if (row?.display_name && !genericName(row.display_name)) return row.display_name;
    if (server?.display_name && !genericName(server.display_name)) return server.display_name;
    const fromPath = basename(row?.path);
    if (fromPath) return fromPath;
    if (row?.title && !genericName(row.title)) return row.title;
    if (row.role === 'alias' && row.id && !genericName(row.id)) return row.id;
    if (row.role === 'draft-dflash' || row.role === 'draft-dspark') {
      return basename(row?.path) || row.label || row.id || 'draft';
    }
    return row.label || row.id || 'model';
  }

  function cardHoverTitle({ server, row }) {
    const lines = [cardDisplayName(row, server)];
    const meta = cardMetaLine({ server, row });
    if (meta) lines.push(meta);
    const loadedBy = activeClientLabels(row).join(', ') || formatLoadedByLabel(row?.loaded_by || row?.app_label);
    if (loadedBy) lines.push(`Active client${activeClientLabels(row).length > 1 ? 's' : ''}: ${loadedBy}`);
    const component = cardComponentAttributionText(row, server);
    if (component) lines.push(`GPU consumer: ${component}`);
    if (row?.model_path) lines.push(`Path: ${row.model_path}`);
    else if (row?.path) lines.push(`Path: ${row.path}`);
    if (row.external) {
      if (row.command_line) lines.push(row.command_line);
      if (row.pid) lines.push(`PID ${row.pid}`);
      return lines.filter(Boolean).join('\n');
    }
    lines.push(`Engine: ${server.label || server.id}`);
    const apiShown = gatewayUrl || server.reachable_url;
    if (apiShown) lines.push(`API: ${apiShown}`);
    const details = Array.isArray(row.stack_details) ? row.stack_details : [];
    for (const part of details) {
      const size = part.size_gb != null ? ` · ${part.size_gb} GB` : '';
      lines.push(`${detailBadge(part.source, part.role)}: ${part.name || '—'}${size}`);
    }
    return lines.filter(Boolean).join('\n');
  }

  function cardAppLabel(row) {
    if (row?.external) return row.component_label || row.app_label || 'External app';
    return formatLoadedByLabel(row?.loaded_by || row?.app_label);
  }

  function formatLoadedByLabel(raw) {
    const text = String(raw || '').trim();
    return text || 'Unknown API client';
  }

  function activeClientLabels(row) {
    const list = Array.isArray(row?.active_clients)
      ? row.active_clients.map((item) => formatLoadedByLabel(item)).filter(Boolean)
      : [];
    if (list.length) return list;
    const single = formatLoadedByLabel(row?.loaded_by || row?.app_label);
    return single ? [single] : [];
  }

  function desktopEngineCardLayout() {
    return !isMobileEngineCards();
  }

  function engineHeadStackChip(row) {
    if (!desktopEngineCardLayout() || !cardUsesDflashStack(row)) return '';
    const gen = row?.dflash_generation_label || window.DFlashModelGroups?.acceleratorGenerationLabel?.(row) || 'DFlash 1';
    const label = gen ? `${gen} stack` : 'DFlash stack';
    return `<span class="lm-engine-head-stack-chip">${dflashLogoLabel(label)}</span>`;
  }

  function shortGpuLabel(name) {
    return String(name || '')
      .replace(/^NVIDIA\s+/i, '')
      .replace(/^GeForce\s+/i, '')
      .trim();
  }

  function loadedGpuNowHtml(row, server) {
    const name = cardVramGpuName(row, server);
    if (!name) return '';
    const short = shortGpuLabel(name) || name;
    return `<span class="lm-engine-head-gpu-now" title="This model is loaded on ${escapeHtml(name)}">${escapeHtml(short)}</span>`;
  }

  function engineSlotsPickerHtml(server, row) {
    if (!server || row?.external || server.external || !server.id) return '';
    const current = Math.max(1, Math.min(16, Number((server.load_settings || {}).parallel_slots) || 4));
    const choices = [1, 2, 3, 4, 6, 8, 12, 16];
    if (!choices.includes(current)) choices.push(current);
    choices.sort((a, b) => a - b);
    const options = choices
      .map((count) => `<option value="${count}"${count === current ? ' selected' : ''}>${count}</option>`)
      .join('');
    return `<span class="lm-engine-slots-label" aria-hidden="true">Slots</span><select class="lm-select small lm-engine-slots-pick" data-action="slots-pick" data-slots-server-id="${escapeHtml(server.id)}" aria-label="Parallel slots for ${escapeHtml(row?.label || server.label || 'model')}" title="Parallel slots used when this engine loads the model. Changing it offers a reload.">${options}</select>`;
  }

  function launcherSlotsPickerHtml(row, { disabled = false } = {}) {
    const current = Math.max(1, Math.min(8, Number(row?.parallel_slots) || 1));
    const choices = [1, 2, 3, 4, 6, 8];
    if (!choices.includes(current)) choices.push(current);
    choices.sort((a, b) => a - b);
    const options = choices
      .map((count) => `<option value="${count}"${count === current ? ' selected' : ''}>${count}</option>`)
      .join('');
    return `<span class="lm-engine-slots-label" aria-hidden="true">Slots</span><select class="lm-select small lm-engine-slots-pick" data-action="launcher-slots-pick" data-launcher-id="${escapeHtml(row?.launcher_id || '')}" aria-label="Parallel slots for ${escapeHtml(row?.title || launcherRuntimeName(row?.launcher_id, row))}" title="Parallel requests ${escapeHtml(launcherRuntimeName(row?.launcher_id, row))} should serve at once. Changing it restarts the ${escapeHtml(launcherRuntimeName(row?.launcher_id, row))} engine."${disabled ? ' disabled aria-disabled="true"' : ''}>${options}</select>`;
  }

  function launcherRestartShellHtml(job) {
    if (!job) return '';
    const elapsedSeconds = Math.max(0, Math.floor((Date.now() - Number(job.started_at || Date.now())) / 1000));
    const elapsed = `${Math.floor(elapsedSeconds / 60)}:${String(elapsedSeconds % 60).padStart(2, '0')}`;
    const target = job.target_slots ? `${job.target_slots} slot${Number(job.target_slots) === 1 ? '' : 's'}` : '';
    const right = [target, elapsed].filter(Boolean).join(' · ');
    const label = String(job.label || 'Restarting engine');
    const detail = String(job.detail || 'Waiting for the engine to restart…');
    return `<div class="lm-model-card-load-shell is-indeterminate" role="status" aria-live="polite">
      <div class="lm-model-card-load-head">
        <span class="lm-model-card-load-label">${escapeHtml(label)}<span class="lm-loading-dots"><span>.</span><span>.</span><span>.</span></span></span>
        <span class="lm-model-card-load-percent">${escapeHtml(right)}</span>
      </div>
      <div class="lm-model-card-load-detail">${escapeHtml(detail)}</div>
      <div class="lm-model-card-load-track" role="progressbar" aria-label="${escapeHtml(label)}" aria-valuemin="0" aria-valuemax="100"><div class="lm-model-card-load-fill"></div></div>
    </div>`;
  }

  function engineHeadControlsHtml(gpuPick, gpuNow, action, slotsPick = '') {
    if (!gpuPick && !gpuNow && !action && !slotsPick) return '';
    const gpuPicker = gpuPick
      ? `<span class="lm-engine-gpu-label" aria-hidden="true">GPU</span>${gpuPick}`
      : '';
    const gpu = (gpuPicker || gpuNow)
      ? `<span class="lm-engine-head-gpu">${gpuPicker}${gpuNow || ''}</span>`
      : '';
    const slots = slotsPick
      ? `<span class="lm-engine-head-slots">${slotsPick}</span>`
      : '';
    const actions = action ? `<span class="lm-engine-head-actions">${action}</span>` : '';
    return `<span class="lm-engine-head-controls">${gpu}${slots}${actions}</span>`;
  }

  function engineClientBadges(row, server) {
    const list = Array.isArray(row?.client_badges)
      ? row.client_badges
      : (Array.isArray(server?.client_badges) ? server.client_badges : null);
    if (!list) return null;
    const now = Date.now() / 1000;
    const seen = new Set();
    const out = [];
    for (const item of list) {
      let label = String(item?.label || '').trim();
      if (!label) continue;
      const unknown = /^unknown api client$/i.test(label);
      // An unnamed app is shown only while it is using the engine or just did.
      if (unknown && !item.active && !(item.last_used && now - item.last_used < 120)) continue;
      if (unknown) label = 'Unknown app';
      if (seen.has(label.toLowerCase())) continue;
      seen.add(label.toLowerCase());
      out.push({ ...item, label, recent: !item.active && !!item.last_used && now - item.last_used < 120 });
    }
    // The engine is busy but no request came through the Console with a name
    // (for example a call straight to the engine port): say so, live.
    if (!out.some((b) => b.active) && cardIsGenerating(row, server)) {
      out.unshift({ label: 'Unknown app', active: true, direct: true });
    }
    return out;
  }

  function clientBadgeTitle(info) {
    if (info.direct) return 'The model is generating, but the request did not name its app (no X-DFlash-Client header, or it went straight to the engine port)';
    if (info.active) return `${info.label} is using this model now`;
    if (!info.last_used) return `${info.label} loaded this model`;
    const ago = Math.max(0, Math.round(Date.now() / 1000 - info.last_used));
    const when = ago < 60 ? `${ago} s ago` : ago < 3600 ? `${Math.round(ago / 60)} min ago` : `${Math.round(ago / 3600)} h ago`;
    return `${info.label} last used this model ${when}`;
  }

  function engineMidBadgesHtml(row) {
    if (row?.external) return '';
    const installed = row?.launcher_id ? '' : '<span class="lm-badge installed">Installed</span>';
    const kind = modelKindBadge(row);
    const role = roleBadge(row, { omitStackLogo: true });
    if (!installed && !kind && !role) return '';
    return `<span class="lm-engine-mid-badges">${installed}${kind}${role}</span>`;
  }

  function loadedByPrompt({ row, server, ready, gpuPick = '', action = '', slotsPick = '' }) {
    if (row?.external) return '';
    const gpuNow = loadedGpuNowHtml(row, server);
    const controls = engineHeadControlsHtml(gpuPick, gpuNow, action, slotsPick);
    const agents = cardAgentLabels(row, server);
    const clientBadges = engineClientBadges(row, server);
    const clients = clientBadges
      ? clientBadges.map((b) => b.label)
      : activeClientLabels(row).filter((label) => !/^unknown api client$/i.test(label));
    const titles = clients.length ? clients : agents;
    if (!titles.length && !controls) return '';
    const multi = titles.length > 1;
    const launcherLabel = String(row?.launcher_id || '').trim().toUpperCase();
    const launcherBadge = launcherLabel
      ? `<span class="lm-loaded-by-engine-badge" title="${escapeHtml(launcherLabel)} launcher engine">${escapeHtml(launcherLabel)}</span>`
      : '';
    const usage = new Map((clientBadges || []).map((b) => [b.label, b]));
    const badges = launcherBadge + titles.map((label) => {
      const isConsole = /^dflash console$/i.test(label);
      const info = usage.get(label);
      const state = info ? (info.active ? ' is-live' : (clientBadges.length > 1 || info.recent ? ' is-recent' : ' is-last')) : '';
      const tip = info ? clientBadgeTitle(info) : label;
      return `<span class="lm-loaded-by-app-badge${isConsole ? ' is-console' : ''}${state}" title="${escapeHtml(tip)}">${escapeHtml(label)}</span>`;
    }).join('');
    const titleSet = new Set(titles.map((label) => label.toLowerCase()));
    const extraAgents = agents.filter((label) => !titleSet.has(label.toLowerCase()));
    const detail = [extraAgents.join(', '), cardProcessIdText(row, server)].filter(Boolean).join(' · ');
    const detailHtml = detail
      ? `<span class="lm-loaded-by-detail">${escapeHtml(detail)}</span>`
      : '';
    const soloConsole = !multi && titles.length && /^dflash console$/i.test(titles[0]);
    const desktop = desktopEngineCardLayout();
    // Desktop: always emit the same chips (stack logo, VRAM/DISK/CTX) while
    // loading as when loaded, so the card layout never changes.
    const stackChip = (titles.length || desktop) ? engineHeadStackChip(row) : '';
    const vramCell = (titles.length || desktop) ? engineHeadVramCtxCell(row, server, { includeDisk: true }) : '';
    const badgesHtml = titles.length
      ? `<span class="lm-loaded-by-badges">${badges}</span>`
      : '';
    // Desktop: Installed and the model kind sit on the middle line, so the
    // top line has room for every app using the engine.
    const midBadges = desktop ? engineMidBadgesHtml(row) : '';
    const identityBody = `${desktop ? '' : badgesHtml}${midBadges}${detailHtml}`.trim();
    const identity = identityBody
      ? `<span class="lm-loaded-by-identity">${desktop ? '' : badgesHtml}${midBadges}${detailHtml}</span>`
      : '';
    const hint = titles.length
      ? (detail
        ? `${titles.join(', ')} · ${detail}`
        : (multi ? 'Clients using this model' : `Active client: ${titles[0]}`))
      : 'Engine GPU';
    const cluster = (identity || controls)
      ? `<span class="lm-engine-head-cluster">${identity}${controls}</span>`
      : '';
    return `<div class="lm-model-card-loaded-by-prompt${multi ? ' has-multi-clients' : ''}${soloConsole ? ' is-console' : ''}${stackChip ? ' has-stack-chip' : ''}${controls ? ' has-head-controls' : ''}${titles.length || desktop ? '' : ' is-controls-only'}" title="${escapeHtml(hint)}">
            ${desktop ? '' : stackChip}
            ${vramCell}
            <span class="lm-engine-head-right">${desktop ? badgesHtml : ''}</span>
            ${cluster}
          </div>`;
  }

  function inferModelKind(row) {
    if (row?.model_kind && row?.model_kind_label) {
      return { kind: row.model_kind, label: row.model_kind_label };
    }
    const hay = `${row?.title || ''} ${row?.model_name || ''} ${row?.model_path || ''} ${row?.command_line || ''} ${row?.role || ''}`.toLowerCase();
    if (hay.includes('speak_stt') || hay.includes('whisper') || hay.includes('small.en')) {
      return { kind: 'stt', label: 'Speech-to-text' };
    }
    if (hay.includes('nomic-embed') || hay.includes('embed-text') || hay.includes('--embedding')) {
      return { kind: 'embedding', label: 'Embedding' };
    }
    if (hay.includes('onevoice ui server')) {
      return { kind: 'app', label: 'App server' };
    }
    if (hay.includes('.gguf') || row?.role === 'alias' || row?.role === 'target') {
      return { kind: 'llm', label: 'LLM' };
    }
    return null;
  }

  function dflashLogoLabel(label = 'DFlash 1') {
    const safeLabel = escapeHtml(label);
    return `<span class="lm-tag gold dflash-logo-label" role="img" aria-label="${safeLabel}" title="${safeLabel}"></span>`;
  }

  function acceleratorBadge(title = 'Draft accelerator; not a target model') {
    return `<span class="lm-tag orange" title="${escapeHtml(title)}">Accelerator</span>`;
  }

  function modelKindBadge(row) {
    const inferred = inferModelKind(row);
    if (!inferred) return '';
    if (inferred.kind === 'llm' && !row?.external) {
      return '';
    }
    if (inferred.kind === 'embedding' && !row?.external) {
      return '';
    }
    const tone = {
      stt: 'purple',
      embedding: 'teal',
      llm: 'cyan',
      tts: 'pink',
      ocr: 'yellow',
      app: 'gray',
      other: 'gray',
    }[inferred.kind] || 'gray';
    return `<span class="lm-tag ${tone} lm-tag-kind" title="Model type">${escapeHtml(inferred.label)}</span>`;
  }

  function accelerationBadge(row) {
    if (!row?.acceleration_expected) return '';
    const active = row.acceleration_mode === 'dflash' && row.draft_loaded === true;
    const unknown = row.draft_status === 'unknown' || row.acceleration_mode === 'unknown';
    const needsRepair = row.draft_status === 'repair_required';
    const label = active
      ? 'DFlash active'
      : (unknown ? 'DFlash status unknown' : (needsRepair ? 'Draft required · repair' : 'DFlash stack ready'));
    const title = active
      ? 'A compatible draft model is part of this loaded stack.'
      : (unknown
        ? 'This external llama-server did not expose its draft argument; the live draft state cannot be verified.'
        : (needsRepair
          ? 'Click to find and download the matching speed-up draft for this model.'
          : 'This DFlash profile has a matching draft accelerator ready for its next load.'));
    const tone = active ? 'green' : (needsRepair ? 'orange' : 'yellow');
    if (needsRepair) {
      return `<span class="lm-tag ${tone} lm-engine-get-draft-badge" role="button" tabindex="0" data-action="get-matching-draft" title="${escapeHtml(title)}" style="cursor:pointer">${label}</span>`;
    }
    return `<span class="lm-tag ${tone}" title="${escapeHtml(title)}">${label}</span>`;
  }

  function cardNeedsMatchingDraft(server, row) {
    if (row?.draft_status === 'repair_required' || server?.draft_status === 'repair_required') return true;
    const accelExpected = !!(row?.acceleration_expected || server?.acceleration_expected);
    if (!accelExpected) return false;
    const draftLoaded = row?.draft_loaded === true || server?.draft_loaded === true;
    if (draftLoaded) return false;
    const status = String(row?.draft_status || server?.draft_status || '').toLowerCase();
    if (status === 'missing' || status === 'repair_required') return true;
    const draftPath = String(row?.draft_path || server?.draft_path || '').trim();
    return !draftPath;
  }

  function draftTargetPathForCard(server, row) {
    const presentation = cardModelPresentation(row || {});
    return String(
      presentation?.path
      || row?.path
      || row?.model_path
      || row?.target_path
      || server?.target_path
      || server?.model_path
      || '',
    ).trim();
  }

  async function getMatchingDraftForCard(server, row) {
    const targetPath = draftTargetPathForCard(server, row);
    const serverId = server?.id || row?.server_id || '';
    const currentDraft = String(row?.draft_path || server?.draft_path || '').trim() || null;
    const targetLabel = row?.label || row?.title || server?.label || targetPath.split(/[/\\]/).pop() || 'model';
    const openWizard = async () => {
      if (serverId && targetPath && window.DFlashStackWizard?.openReplaceDraft) {
        await window.DFlashStackWizard.openReplaceDraft({
          serverId,
          targetPath,
          targetLabel,
          currentDraftPath: currentDraft || '',
          currentDraftLabel: (currentDraft || '').split(/[/\\]/).pop() || '',
          label: targetLabel,
          allowHfAccelerator: true,
        });
        return;
      }
      if (targetPath && window.DFlashStackWizard?.open) {
        await window.DFlashStackWizard.open({
          targetPath,
          targetLabel,
          allowHfAccelerator: true,
        });
        return;
      }
      toast('Could not open the draft picker for this model.', false);
    };

    if (!targetPath) {
      toast('Could not tell which model needs a draft.', false);
      await openWizard();
      return;
    }

    const helper = window.DFlashModelsLive?.findAndAttachDraftForTarget;
    if (typeof helper === 'function') {
      try {
        await helper({
          targetPath,
          serverId: serverId || null,
          currentDraft,
          model: {
            path: targetPath,
            server_id: serverId || null,
            draft_path: currentDraft,
            label: targetLabel,
          },
        });
        return;
      } catch (err) {
        const detail = err?.apiDetail || err?.detail || err?.data?.detail || null;
        const code = detail?.reason_code || detail?.error || '';
        const msg = String(err?.message || detail?.error || detail || '').toLowerCase();
        const needsWizard = code === 'no-match'
          || code === 'no-downloadable-candidate'
          || msg.includes('no compatible')
          || msg.includes('could not find')
          || msg.includes('no matching');
        if (needsWizard) {
          toast('Opening the draft picker…');
          await openWizard();
          return;
        }
        toast(err?.message || 'Could not get the matching draft.', false);
        return;
      }
    }

    toast('Opening the draft picker…');
    await openWizard();
  }

  function cardUsesDflashStack(row) {
    if (row?.external) return false;
    if (row?.dflash_stack === true) return true;
    const details = Array.isArray(row.stack_details) ? row.stack_details : [];
    if (details.some((part) => String(part?.role || '').startsWith('draft'))) return true;
    if (row?.draft_path) return true;
    const hay = `${row?.title || ''} ${row?.id || ''} ${row?.label || ''} ${row?.display_name || ''}`.toLowerCase();
    if (/dflash|dspark/.test(hay) && !isAcceleratorOnlyModel(row)) {
      return true;
    }
    if (row?.is_adhoc || row?.plain_llm || row?.dflash_stack === false) return false;
    return false;
  }

  function cardModelPresentation(row) {
    const details = Array.isArray(row?.stack_details) ? row.stack_details : [];
    const draft = details.find((part) => String(part?.role || '').startsWith('draft'));
    const target = details.find((part) => String(part?.role || '') === 'target');
    return {
      ...row,
      label: row?.title || row?.model_name || row?.label || row?.id || '',
      filename: row?.filename || target?.name || row?.model_name || '',
      path: row?.path || row?.model_path || target?.path || '',
      draft_path: row?.draft_path || draft?.path || '',
      draft_filename: row?.draft_filename || draft?.name || '',
      draft_size_gb: row?.draft_size_gb ?? draft?.size_gb,
      dflash_stack: cardUsesDflashStack(row),
    };
  }

  function roleBadge(row, { omitStackLogo = false } = {}) {
    if (row.external) {
      // The external app name is shown as a centered banner at the top of the
      // card (see externalPrompt), not as a tag in the labels row.
      return '';
    }
    const shared = window.DFlashModelCard?.classificationTags?.(cardModelPresentation(row), {
      includeLogo: !omitStackLogo,
    });
    if (shared) return shared;
    if (row.role === 'draft-dflash') {
      const gen = row?.dflash_generation_label || window.DFlashModelGroups?.acceleratorGenerationLabel?.(row) || 'DFlash 1';
      return `${dflashLogoLabel(`${gen} accelerator`)}${acceleratorBadge(`${gen} draft accelerator; not a target model`)}`;
    }
    if (row.role === 'draft-dspark') {
      return `<span class="lm-tag yellow" title="dspark draft accelerator">dspark draft</span>${acceleratorBadge('DSpark draft accelerator; not a target model')}`;
    }
    const kind = inferModelKind(row);
    if (kind?.kind === 'embedding') {
      return `<span class="lm-tag teal" title="Embedding model">Embedding</span>`;
    }
    if (kind?.kind === 'stt') {
      return `<span class="lm-tag purple" title="Speech-to-text">${escapeHtml(kind.label)}</span>`;
    }
    if (cardUsesDflashStack(row)) {
      if (omitStackLogo) return '';
      const gen = row?.dflash_generation_label || window.DFlashModelGroups?.acceleratorGenerationLabel?.(row) || 'DFlash 1';
      return `${dflashLogoLabel(gen ? `${gen} stack` : 'DFlash stack')}`;
    }
    if (row.card_state === 'ready' || row.card_state === 'loading' || row.role === 'alias' || kind?.kind === 'llm') {
      return `<span class="lm-tag cyan" title="Standard LLM checkpoint">LLM</span>`;
    }
    if (row.source === 'lmstudio') return '<span class="lm-tag blue">LM Studio</span>';
    return '<span class="lm-tag blue" title="Managed by DFlash Console">LLM</span>';
  }

  function inferCardDetail(row) {
    if (row?.external) {
      const raw = String(row.card_detail || row.subtitle || '').trim();
      if (raw) return raw;
      const kind = inferModelKind(row);
      const parts = [];
      if (kind?.kind === 'llm') {
        parts.push('GGUF');
        const name = cardDisplayName(row);
        const quant = (name.match(/Q\d[_A-Z0-9]*/i) || [])[0];
        if (quant) parts.push(quant.toUpperCase());
      }
      if (row.listen_port && kind?.kind === 'llm') parts.push(`port ${row.listen_port}`);
      return parts.join(' · ');
    }
    if (row?.card_detail) return row.card_detail;
    if (row?.subtitle && row.subtitle !== 'Loading…' && !/^API:/i.test(String(row.subtitle))) {
      return row.subtitle;
    }
    const kind = inferModelKind(row);
    const name = row?.model_name || row?.title || '';
    const hay = `${name} ${row?.model_path || ''} ${row?.command_line || ''}`.toLowerCase();
    if (kind?.kind === 'stt') {
      const engine = hay.includes('speak_stt') || hay.includes('faster-whisper') ? 'faster-whisper' : 'Whisper';
      return ['Whisper', engine, name].filter(Boolean).join(' · ');
    }
    if (kind?.kind === 'embedding') {
      const embed = row?.embedding_settings || {};
      const parts = ['Embedding model'];
      if (embed.model_family || hay.includes('nomic-embed')) {
        parts.push(`${embed.model_family || 'nomic-embed-text'} ${embed.model_version || 'v1.5'}`.trim());
      }
      if (embed.parameters) parts.push(embed.parameters);
      if (embed.embedding_dimensions || embed.dimensions) {
        parts.push(`${embed.embedding_dimensions || embed.dimensions} dims`);
      }
      const quant = embed.quantization || (name.match(/Q\d[_A-Z0-9]*/i) || [])[0];
      if (quant) parts.push(String(quant).toUpperCase());
      parts.push(`${embed.pooling || row?.pooling || 'mean'} pooling`);
      if (embed.api_path) parts.push(embed.api_path);
      return parts.join(' · ');
    }
    if (kind?.kind === 'llm') {
      const parts = ['GGUF'];
      const quant = (name.match(/Q\d[_A-Z0-9]*/i) || [])[0];
      if (quant) parts.push(quant.toUpperCase());
      return parts.join(' · ');
    }
    return '';
  }

  function cardDetailHtml(row) {
    const detail = inferCardDetail(row);
    if (!detail) return '';
    return `<span class="lm-model-card-detail" title="${escapeHtml(detail)}">${escapeHtml(detail)}</span>`;
  }

  function formatContextTokens(value) {
    const tokens = Number(value);
    if (!Number.isFinite(tokens) || tokens <= 0) return '';
    if (tokens >= 1024) {
      const k = tokens / 1024;
      return Number.isInteger(k) ? `${k}K` : `${k.toFixed(1).replace(/\.0$/, '')}K`;
    }
    return String(Math.round(tokens));
  }

  function cardContextSize(row, server) {
    const stats = row?.inference_stats || server?.inference_stats || {};
    const candidates = [row?.context_size, server?.context_size, stats.context_tokens];
    for (const value of candidates) {
      const tokens = Number(value);
      if (Number.isFinite(tokens) && tokens > 0) return Math.round(tokens);
    }
    return null;
  }

  // What a single request can use, and how many slots share the total.
  function cardContextShape(row, server) {
    const total = cardContextSize(row, server);
    if (!total) return null;
    const rawSlots = Number(row?.parallel_slots ?? server?.parallel_slots);
    const slots = Number.isFinite(rawSlots) && rawSlots >= 1 ? Math.round(rawSlots) : 1;
    const rawPerSlot = Number(row?.per_slot_context ?? server?.per_slot_context);
    const perSlot = Number.isFinite(rawPerSlot) && rawPerSlot > 0
      ? Math.round(rawPerSlot)
      : Math.max(1, Math.round(total / slots));
    return { total, slots, perSlot };
  }

  function cardContextMetric(row, server) {
    const shape = cardContextShape(row, server);
    if (!shape) return '';
    const title = shape.slots > 1
      ? `Each of ${shape.slots} slots holds ${shape.perSlot.toLocaleString()} tokens (${shape.total.toLocaleString()} total)`
      : `Loaded with ${shape.total.toLocaleString()} token context window`;
    const suffix = shape.slots > 1 ? `<span class="lm-ctx-slots">\u00d7${shape.slots}</span>` : '';
    return `<span class="lm-model-card-metric lm-model-card-tag-metric lm-ctx-metric" title="${escapeHtml(title)}"><span class="lbl">CTX</span>${escapeHtml(formatContextTokens(shape.perSlot))}${suffix}</span>`;
  }

  function cardTagMetricsHtml(row, server) {
    if (row?.external) return '';
    const ctx = cardContextMetric(row, server);
    const diskSpan = cardDiskMetricsHtml(row);
    if (!ctx && !diskSpan) return '';
    return `${ctx}${diskSpan}`;
  }

  function cardFootMetricsHtml(row, server, { omitDisk = false, omitVram = false } = {}) {
    const lines = [];
    const diskGb = resolveCardSizeGb(row, server);
    const disk = diskGb != null ? formatCardGb(diskGb) : '';
    const vram = formatCardVramGb(row?.vram_gb);
    if (disk && !omitDisk) {
      lines.push(`<span class="lm-external-foot-line lm-external-foot-disk" title="Model size on disk"><span class="lm-external-foot-lbl">Disk</span><span class="lm-external-foot-val">${escapeHtml(disk)}</span></span>`);
    }
    if (vram && !omitVram) {
      lines.push(`<span class="lm-external-foot-line lm-external-foot-vram" title="GPU memory in use"><span class="lm-external-foot-lbl">VRAM</span><span class="lm-external-foot-val">${escapeHtml(vram)}</span></span>`);
    }
    if (!lines.length) return '';
    return `<div class="lm-external-foot-metrics">${lines.join('')}</div>`;
  }

  function desktopAcceleratorFootLine(row) {
    const pres = window.DFlashModelCard?.presentation?.(cardModelPresentation(row));
    if (!pres?.stack && !pres?.acceleratorPath) return '';
    const name = String(pres?.acceleratorName || '').trim();
    const size = formatCardGb(pres?.acceleratorSizeGb);
    const title = pres?.acceleratorPath
      ? `Accelerator: ${pres.acceleratorPath}${size ? ` · ${size}` : ''}`
      : 'Accelerator';
    const body = name
      ? (size ? `Accelerator · ${name} · ${size}` : `Accelerator · ${name}`)
      : (size ? `Accelerator · ${size}` : 'Accelerator');
    return `<span class="lm-desktop-accel-line" title="${escapeHtml(title)}">${escapeHtml(body)}</span>`;
  }

  function desktopEngineMetricsFootHtml({
    row,
    server,
    ready,
    loading,
    isGenerating,
    includeAccelerator = false,
  }) {
    const accel = includeAccelerator ? desktopAcceleratorFootLine(row) : '';
    const metricsShell = engineCardMetricsShellHtml({
      ready,
      loading: loading && !ready && !isGenerating,
      isGenerating,
    });
    if (!accel && !metricsShell) return '';
    return `<div class="lm-desktop-engine-foot"><div class="lm-desktop-engine-foot-metrics">${accel}${metricsShell}</div></div>`;
  }

  function dflashCardStatsHtml(row, server, action, {
    desktopLayout = false,
    ready = false,
    loading = false,
    isGenerating = false,
  } = {}) {
    const diskSpan = cardDiskMetricsHtml(row);
    if (!desktopLayout) {
      const ctx = cardContextMetric(row, server);
      const pair = ctx ? [`<div class="lm-external-foot-pair">${ctx}</div>`] : [];
      const top = diskSpan ? `<div class="lm-stats-top">${diskSpan}</div>` : '';
      if (!diskSpan && !pair.length) return '';
      return `<div class="lm-external-stats-col">${top}${pair.join('')}</div>`;
    }
    const foot = desktopEngineMetricsFootHtml({
      row,
      server,
      ready,
      loading,
      isGenerating,
      includeAccelerator: false,
    });
    if (!diskSpan && !foot) return '';
    return `<div class="lm-external-stats-col lm-desktop-engine-stats">
      ${diskSpan ? `<div class="lm-desktop-engine-sizes">${diskSpan}</div>` : ''}
      ${foot}
    </div>`;
  }

  function externalCardStatsHtml(row, server, action, {
    desktopLayout = false,
    ready = false,
    loading = false,
    isGenerating = false,
  } = {}) {
    // Desktop cards already list Disk/VRAM (plus RAM, GPU, PID, port and the
    // model path) in the subline; only the narrow layout needs the pills.
    const footHtml = cardFootMetricsHtml(row, server, {
      omitDisk: desktopLayout,
      omitVram: desktopLayout,
    });
    if (!desktopLayout) {
      if (!action && !footHtml) return '';
      return `<div class="lm-external-stats-col">${action || ''}${footHtml}</div>`;
    }
    const foot = desktopEngineMetricsFootHtml({
      row,
      server,
      ready,
      loading,
      isGenerating,
      includeAccelerator: false,
    });
    if (!action && !footHtml && !foot) return '';
    return `<div class="lm-external-stats-col lm-desktop-engine-stats">
      ${action ? `<div class="lm-desktop-engine-actions">${action}</div>` : ''}
      ${footHtml}
      ${foot}
    </div>`;
  }

  function formatRamMb(value) {
    const mb = Number(value);
    if (!Number.isFinite(mb) || mb <= 0) return '';
    if (mb >= 1024) {
      const gb = mb / 1024;
      return `${gb >= 10 ? Math.round(gb) : gb.toFixed(1).replace(/\.0$/, '')} GB`;
    }
    return `${Math.round(mb)} MB`;
  }

  // One line under the title: everything the GPU scan knows about the process
  // (GPU, PID, RAM, VRAM, disk size, API, executable/model path).
  function externalCardSublineHtml(row, server) {
    const parts = [];
    const kind = inferModelKind(row);
    if (kind?.label) parts.push(kind.label);
    const gpu = String(row?.gpu_display || '').trim();
    if (gpu) parts.push(gpu);
    const pids = (Array.isArray(row?.pids) && row.pids.length ? row.pids : [row?.pid])
      .filter((pid) => pid != null && String(pid).trim() !== '');
    if (pids.length) parts.push(`PID ${pids.join(', ')}`);
    const ram = formatRamMb(row?.ram_mb);
    if (ram) parts.push(`RAM ${ram}`);
    // Show how much of the card the app holds, not just its own VRAM.
    const vramGb = Number(row?.vram_total_gb ?? row?.vram_gb);
    const gpuTotalGb = gpuTotalVramGb(row?.gpu_index);
    if (Number.isFinite(vramGb) && vramGb > 0) {
      const mine = formatCardVramGb(vramGb);
      const total = formatCardVramGb(gpuTotalGb);
      parts.push(mine && total && gpuTotalGb > vramGb ? `VRAM ${mine} / ${total}` : `VRAM ${mine || `${vramGb} GB`}`);
    }
    const disk = formatCardGb(resolveCardSizeGb(row, server));
    if (disk) parts.push(`Disk ${disk}`);
    const port = Number(row?.listen_port);
    if (Number.isFinite(port) && port > 0) parts.push(`:${port}`);
    const apiUrl = String(row?.api_url || '').trim();
    if (apiUrl) parts.push(apiUrl);
    const modelPath = String(row?.model_path || '').trim();
    const processName = String(row?.process_name || '').trim();
    if (modelPath) parts.push(modelPath);
    else if (processName) parts.push(processName);
    else {
      const detail = inferCardDetail(row);
      if (detail) parts.push(detail);
    }
    if (!parts.length) return '';
    const text = parts.join(' · ');
    return `<span class="lm-external-subline" title="${escapeHtml(text)}">${escapeHtml(text)}</span>`;
  }

  /** Strip credentials from a process command line before it is shown in the UI. */
  function externalCommandText(row) {
    const raw = String(row?.command_line || '').trim();
    if (!raw) return '';
    return raw
      .replace(/(--?(?:api[-_]?key|auth[-_]?token|token|password|passwd|secret|access[-_]?key|key|hf[-_]?token|huggingface[-_]?token)\s*[= ]\s*)("[^"]*"|'[^']*'|\S+)/gi, '$1***')
      .replace(/([?&](?:token|api_key|apikey|access_token)=)[^&\s"']+/gi, '$1***')
      .replace(/(Bearer\s+)[A-Za-z0-9._~+\/=-]+/gi, '$1***')
      .replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, 'sk-***');
  }

  function externalDetailItem(label, value, { wide = false, gpu = false, className = '' } = {}) {
    const text = String(value ?? '').trim();
    if (!text) return '';
    return `<span class="lm-external-detail${wide ? ' is-wide' : ''}${gpu ? ' is-gpu' : ''}${className ? ` ${className}` : ''}" title="${escapeHtml(text)}"><span class="lbl">${escapeHtml(label)}</span><span class="val">${escapeHtml(text)}</span></span>`;
  }

  function externalListenAddress(row) {
    const port = Number(row?.listen_port);
    if (Number.isFinite(port) && port > 0) return `:${port}`;
    const cmd = String(row?.command_line || '');
    const listen = cmd.match(/--(?:listen|host)(?:=|\s+)["']?([^\s"']+)/i);
    if (listen) return listen[1];
    const portFlag = cmd.match(/--port(?:=|\s+)["']?(\d+)/i);
    if (portFlag) return `:${portFlag[1]}`;
    const apiUrl = String(row?.api_url || '').trim();
    if (apiUrl) {
      try {
        return new URL(apiUrl).host;
      } catch {
        return apiUrl;
      }
    }
    return '';
  }

  function externalQuantLabel(row) {
    const direct = String(row?.quantization || row?.quant || '').trim();
    if (direct) return direct;
    const hay = `${row?.model_name || ''} ${row?.model_path || ''}`;
    const match = hay.match(/\b(?:IQ\d[_A-Z0-9]*|Q\d[_A-Z0-9]*|F16|BF16|FP16|F32|FP32)\b/i);
    return match ? String(match[0]).toUpperCase() : '';
  }

  /** Read a value from the external process command line (launch flags the app chose). */
  function externalFlagValue(row, names) {
    const cmd = String(row?.command_line || '');
    if (!cmd) return '';
    for (const name of names) {
      const re = new RegExp(`(?:^|\\s)--?${name}(?:=|\\s+)(?:"([^"]*)"|'([^']*)'|(\\S+))`, 'i');
      const match = cmd.match(re);
      if (match) return String(match[1] ?? match[2] ?? match[3] ?? '').trim();
    }
    return '';
  }

  function externalFlagPresent(row, names) {
    const cmd = String(row?.command_line || '');
    if (!cmd) return false;
    return names.some((name) => new RegExp(`(?:^|\\s)--?${name}(?:\\s|$)`, 'i').test(cmd));
  }

  /** The app that owns this external process (e.g. OneVoice, LM Studio). */
  function externalAppLabel(row) {
    const app = String(row?.app_label || '').trim();
    return app || cardAppLabel(row);
  }

  /** The owning app is always a header chip; never spend a body line on it. */
  function externalAppInHeader() {
    return true;
  }

  function externalDetailLineHtml(kind, items) {
    const body = items.filter(Boolean).join('');
    return `<div class="lm-external-detail-line is-${kind}${body ? '' : ' is-empty'}"${body ? '' : ' aria-hidden="true"'}>${body}</div>`;
  }

  /**
   * Everything the GPU scan knows about an external app, in a fixed
   * three-line body: facts | command | model path.  The app name lives in the
   * card header and the live token counters are a header chip, so neither
   * takes a body line.  Only stable values go in here; continuously changing
   * counters are patched into [data-external-token-val] by
   * syncEngineCardLiveMetrics so the card markup (and therefore its height)
   * stays put.
   */
  function externalCardDetailsHtml(row, server, { includeDiskCtx = false } = {}) {
    if (!row?.external && !server?.external && !row?.console_engine && !row?.launcher_id) return '';
    const consoleEngine = row?.console_engine === true;
    const appLabel = externalAppLabel(row);
    const component = String(row?.component_label || '').trim();
    const vramByGpu = row?.vram_by_gpu && typeof row.vram_by_gpu === 'object'
      ? Object.entries(row.vram_by_gpu)
      : [];
    const vramByGpuText = vramByGpu.length > 1
      ? vramByGpu
        .map(([index, gb]) => {
          const label = formatCardVramGb(gb);
          return label ? `#${index} ${label}` : '';
        })
        .filter(Boolean)
        .join(' · ')
      : '';
    const deviceText = externalFlagValue(row, ['device']);
    const layersText = externalFlagValue(row, ['n-gpu-layers', 'ngl', 'gpu-layers']);
    const slotsText = externalFlagValue(row, ['parallel', 'np']);
    const flashText = externalFlagValue(row, ['flash-attn', 'fa'])
      || (externalFlagPresent(row, ['flash-attn', 'fa']) ? 'on' : '');
    const pids = (Array.isArray(row?.pids) && row.pids.length ? row.pids : [row?.pid])
      .filter((pid) => pid != null && String(pid).trim() !== '');
    // ADDR and API describe the same endpoint when the app reports api_url.
    const apiUrlText = String(row?.api_url || '').trim();
    const addrText = apiUrlText ? '' : externalListenAddress(row);
    // Line 1: compact stable facts.  The app name is a header chip on desktop
    // and stays here only when the card has no header prompt row (narrow
    // mobile card).  GPU / VRAM / DISK / CTX live in the card header now, so
    // they are not repeated here.
    const facts = [
      externalAppInHeader() ? '' : externalDetailItem('App', appLabel),
      externalDetailItem('Component', consoleEngine
        ? ''
        : (component && component.toLowerCase() !== appLabel.toLowerCase() ? component : '')),
      externalDetailItem('Quant', externalQuantLabel(row)),
      externalDetailItem('Publisher', String(row?.publisher || '').trim()),
      externalDetailItem('VRAM/GPU', vramByGpuText, { wide: true }),
      externalDetailItem('RAM', formatRamMb(row?.ram_mb)),
      externalDetailItem('Disk', includeDiskCtx ? formatCardGb(resolveCardSizeGb(row, server)) : ''),
      externalDetailItem('Device', deviceText),
      externalDetailItem('Layers', layersText),
      externalDetailItem('Slots', slotsText),
      externalDetailItem('Flash', flashText),
      externalDetailItem('CTX', includeDiskCtx
        ? formatContextTokens(cardContextSize(row, server) || externalFlagValue(row, ['ctx-size', 'c']))
        : ''),
      externalDetailItem('ADDR', addrText),
      externalDetailItem('API', apiUrlText, { wide: true }),
      externalDetailItem('PID', pids.length ? pids.join(', ') : ''),
      externalDetailItem('Process', String(row?.process_name || '').trim()),
    ];
    // Line 2: launch command line (credentials already redacted).
    const command = [externalDetailItem('Command', externalCommandText(row), { wide: true })];
    // Line 3: model path / identifiers.
    const model = [
      externalDetailItem('Model', String(row?.model_path || '').trim(), { wide: true }),
      externalDetailItem('Model ID', String(row?.model_id || '').trim(), { wide: true }),
      externalDetailItem('Draft', String(row?.draft_filename || '').trim(), { wide: true }),
    ];
    return `<div class="lm-external-details" aria-label="External engine details">${externalDetailLineHtml('facts', facts)}${externalDetailLineHtml('command', command)}${externalDetailLineHtml('path', model)}</div>`;
  }

  function externalTokenSummary(stats) {
    if (!stats) return '—';
    const slots = Array.isArray(stats.slots) ? stats.slots : [];
    const active = slots.filter((slot) => (
      slot?.generating
      || slot?.generation_tokens != null
      || slot?.prompt_tokens != null
    ));
    const slot = active.find((entry) => entry?.generating) || active[0] || null;
    const src = slot || stats;
    const generating = inferenceIsGenerating(stats);
    const inTok = src?.prompt_tokens;
    const outTok = src?.generating_tokens ?? src?.generation_tokens;
    const tps = src?.generating_tokens_per_second ?? src?.tokens_per_second;
    if (inTok == null && outTok == null && tps == null) {
      return generating ? 'LIVE · waiting for tokens…' : '—';
    }
    const inPrefill = generating && !(Number(outTok) > 0);
    const parts = [generating ? (inPrefill ? 'PREFILL' : 'LIVE') : 'LAST'];
    if (inTok != null) parts.push(`IN ${formatTokenCount(inTok)}`);
    if (outTok != null) parts.push(`OUT ${formatTokenCount(outTok)}`);
    if (tps != null) parts.push(`${formatTokenCount(tps)} t/s`);
    return parts.join(' · ');
  }

  function gpuTotalVramGb(gpuIndex) {
    const idx = Number(gpuIndex);
    if (Number.isFinite(idx) && idx >= 0) {
      const gpu = gpus.find((g) => Number(g.index) === idx);
      const total = Number(gpu?.vram_total_gb ?? gpu?.vram_gb);
      if (Number.isFinite(total) && total > 0) return total;
    }
    return totalVramGb;
  }

  function formatVramGb(value) {
    const gb = Number(value);
    if (!Number.isFinite(gb) || gb <= 0) return '';
    if (gb < 10) return `${gb.toFixed(1).replace(/\.0$/, '')} GB`;
    return `${Math.round(gb)} GB`;
  }

  function formatVramGbOrDash(value, { estimated = false } = {}) {
    const label = formatVramGb(value);
    if (!label) return '—';
    return estimated ? `~${label}` : label;
  }

  function formatProcessVram(proc) {
    const gb = Number(proc?.vram_gb);
    if (!Number.isFinite(gb) || gb <= 0) return '—';
    const prefix = proc?.vram_estimated ? '~' : '';
    if (gb < 10) {
      const text = gb < 0.01 ? gb.toFixed(3) : gb.toFixed(2);
      return `${prefix}${text} GB`;
    }
    return `${prefix}${Math.round(gb)} GB`;
  }

  function gpuOverheadFootnote(block) {
    if (block?.vram_process_source === 'windows') {
      return 'Per-process VRAM from Windows GPU counters (same source as Task Manager)';
    }
    if (block?.unattributed_gb) {
      return 'Windows did not report per-process VRAM; unattributed GPU memory is shown as a total';
    }
    if (!block?.vram_per_process_limited) return '';
    return 'Per-process VRAM unavailable on this system';
  }

  function formatGpuOtherTotalGb(value) {
    const gb = Number(value);
    if (!Number.isFinite(gb) || gb <= 0) return '';
    if (gb < 0.01) return gb.toFixed(3);
    if (gb < 10) return gb.toFixed(2);
    return String(Math.round(gb));
  }

  function gpuOtherProcessVramTotal(block) {
    const rows = block?.processes || [];
    const backendTotal = Number(block?.total_other_vram_gb);
    if (Number.isFinite(backendTotal) && backendTotal > 0) {
      return {
        gb: backendTotal,
        partial: !!block?.total_other_vram_partial,
      };
    }
    let sum = 0;
    let known = 0;
    for (const proc of rows) {
      const gb = Number(proc?.vram_gb);
      if (Number.isFinite(gb) && gb > 0) {
        sum += gb;
        known += 1;
      }
    }
    if (known === 0) return null;
    return { gb: sum, partial: known < rows.length };
  }

  function formatGpuOtherTotalLabel(block) {
    const total = gpuOtherProcessVramTotal(block);
    const unnamed = Number(block?.unattributed_gb);
    const extra = Number.isFinite(unnamed) && unnamed > 0 ? unnamed : 0;
    if (!total && extra <= 0) return '';
    const gb = (total?.gb || 0) + extra;
    const text = formatGpuOtherTotalGb(gb);
    if (!text) return '';
    const prefix = total?.partial ? '~' : '';
    return `${prefix}${text} GB total`;
  }

  const GPU_OTHER_GROUP_CHIP_LIMIT = 18;

  // Group non-model GPU processes under the card they run on, so the card name
  // appears once per group instead of on every chip. Cards with no other
  // processes still get a group, which keeps the section split by card.
  function gpuOtherProcessGroups(rows, block) {
    const groups = new Map();
    const ensureGroup = (index, display, fullName = '') => {
      const numeric = Number(index);
      const hasIndex = index != null && index !== '' && Number.isFinite(numeric) && numeric >= 0;
      const key = hasIndex ? `gpu:${numeric}` : `display:${String(display || '').trim() || 'unknown'}`;
      let group = groups.get(key);
      if (!group) {
        group = {
          key,
          index: hasIndex ? numeric : null,
          display: String(display || '').trim() || 'GPU',
          fullName: String(fullName || '').trim(),
          rows: [],
        };
        groups.set(key, group);
      } else if (!group.fullName && fullName) {
        group.fullName = String(fullName).trim();
      }
      return group;
    };

    for (const summary of Array.isArray(block?.by_gpu) ? block.by_gpu : []) {
      const index = summary?.gpu_index;
      if (index == null) continue;
      const gpu = gpus.find((row) => Number(row.index) === Number(index));
      ensureGroup(index, summary?.gpu_display || gpu?.display_name || gpu?.name, gpu?.name || '');
    }

    for (const proc of rows || []) {
      const rawIndex = proc?.gpu_index;
      const hasIndex = rawIndex != null && rawIndex !== ''
        && Number.isFinite(Number(rawIndex)) && Number(rawIndex) >= 0;
      const index = hasIndex ? Number(rawIndex) : null;
      const gpu = hasIndex ? gpus.find((row) => Number(row.index) === index) : null;
      const group = ensureGroup(
        index,
        proc?.gpu_display || gpu?.display_name || gpu?.name || (hasIndex ? `GPU ${index}` : 'GPU'),
        gpu?.name || '',
      );
      group.rows.push(proc);
    }

    const result = [...groups.values()];
    for (const group of result) {
      group.rows.sort((a, b) => (
        Number(b?.vram_gb || 0) - Number(a?.vram_gb || 0)
        || String(a?.label || a?.process_name || '').localeCompare(String(b?.label || b?.process_name || ''))
      ));
    }
    result.sort((a, b) => {
      if (a.index != null && b.index != null) return a.index - b.index;
      if (a.index != null) return -1;
      if (b.index != null) return 1;
      return a.display.localeCompare(b.display);
    });
    return result;
  }

  function gpuOtherGroupVramTotal(rows) {
    let sum = 0;
    let known = 0;
    for (const proc of rows || []) {
      const gb = Number(proc?.vram_gb);
      if (Number.isFinite(gb) && gb > 0) {
        sum += gb;
        known += 1;
      }
    }
    if (!known) return null;
    return { gb: sum, partial: known < (rows || []).length };
  }

  function gpuOtherGroupMeta(group) {
    const count = group.rows.length;
    const parts = [count === 1 ? '1 app' : `${count} apps`];
    const total = gpuOtherGroupVramTotal(group.rows);
    const gb = total ? formatGpuOtherTotalGb(total.gb) : '';
    if (gb) parts.push(`${total.partial ? '~' : ''}${gb} GB`);
    return parts.join(' · ');
  }

  let gpuOtherTooltipEl = null;
  let gpuOtherTooltipChip = null;

  function gpuOtherExecutablePath(proc) {
    const direct = String(proc?.executable_path || '').trim();
    if (direct) return direct;
    const command = String(proc?.command_line || '').trim();
    if (!command) return '';
    const quoted = command.match(/^"([^"]+)"/);
    if (quoted) return quoted[1];
    const exe = command.match(/^(.+?\.exe)(?:\s|$)/i);
    return exe ? exe[1] : command.split(/\s+/, 1)[0];
  }

  function gpuOtherVramSourceLabel(value) {
    const raw = String(value || '').trim().toLowerCase();
    if (!raw) return '';
    if (raw === 'windows' || raw === 'tm') return 'Windows Task Manager per-process';
    if (raw === 'nvidia') return 'nvidia-smi per-process';
    return String(value).trim();
  }

  function gpuOtherTooltipHtml(proc) {
    const title = String(
      proc?.label || proc?.component_label || proc?.app_label || proc?.process_name || `PID ${proc?.pid || '?'}`,
    ).trim();
    const executablePath = gpuOtherExecutablePath(proc);
    const vram = formatProcessVram(proc);
    const rows = [
      ['Application', proc?.app_label || '—'],
      ['Process', proc?.process_name || proc?.label || '—'],
      ['Process ID', proc?.pid != null ? `PID ${proc.pid}` : '—'],
      ['Executable', executablePath || 'Not reported by Windows'],
      ['Command line', proc?.command_line || 'Not reported by Windows', 'code'],
      ['GPU', [proc?.gpu_display, proc?.gpu_index != null ? `#${proc.gpu_index}` : ''].filter(Boolean).join(' · ') || '—'],
      ['VRAM', vram && vram !== '—' ? vram : 'Not reported'],
      ['VRAM measured by', gpuOtherVramSourceLabel(proc?.vram_source) || 'Windows Task Manager per-process'],
      ['Component', proc?.component_label || proc?.component_role || ''],
      ['Parent process', [proc?.parent_process_name, proc?.parent_pid ? `PID ${proc.parent_pid}` : ''].filter(Boolean).join(' · ')],
    ].filter(([, value]) => String(value || '').trim());
    return `<div class="lm-gpu-other-tooltip-title">${escapeHtml(title)}</div>
      <div class="lm-gpu-other-tooltip-subtitle">Other GPU process</div>
      <div class="lm-gpu-other-tooltip-rows">${rows.map(([label, value, kind]) => (
        `<div class="lm-gpu-other-tooltip-row"><span class="lm-gpu-other-tooltip-label">${escapeHtml(label)}</span><span class="lm-gpu-other-tooltip-value${kind === 'code' ? ' is-code' : ''}">${escapeHtml(value)}</span></div>`
      )).join('')}</div>`;
  }

  function ensureGpuOtherTooltip() {
    if (gpuOtherTooltipEl?.isConnected) return gpuOtherTooltipEl;
    const tip = document.createElement('div');
    tip.id = 'gpuOtherProcessTooltip';
    tip.className = 'lm-gpu-other-tooltip hidden';
    tip.setAttribute('role', 'tooltip');
    document.body.appendChild(tip);
    gpuOtherTooltipEl = tip;
    return tip;
  }

  function positionGpuOtherTooltip(chip, tip) {
    const rect = chip.getBoundingClientRect();
    tip.style.visibility = 'hidden';
    tip.classList.remove('hidden');
    const width = tip.offsetWidth;
    const height = tip.offsetHeight;
    let left = rect.left;
    if (left + width > window.innerWidth - 8) left = window.innerWidth - width - 8;
    if (left < 8) left = 8;
    let top = rect.top - height - 8;
    if (top < 8) top = rect.bottom + 8;
    if (top + height > window.innerHeight - 8) top = window.innerHeight - height - 8;
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
    tip.style.visibility = 'visible';
  }

  function hideGpuOtherTooltip() {
    if (gpuOtherTooltipChip) {
      gpuOtherTooltipChip.removeAttribute('aria-describedby');
      gpuOtherTooltipChip = null;
    }
    if (gpuOtherTooltipEl) {
      gpuOtherTooltipEl.classList.add('hidden');
      gpuOtherTooltipEl.innerHTML = '';
    }
  }

  function showGpuOtherTooltip(chip) {
    const pid = Number(chip?.dataset?.gpuOtherPid);
    if (!Number.isFinite(pid)) return;
    const proc = (gpuOtherUsage?.processes || []).find((row) => Number(row?.pid) === pid);
    if (!proc) return;
    const tip = ensureGpuOtherTooltip();
    tip.innerHTML = gpuOtherTooltipHtml(proc);
    if (gpuOtherTooltipChip && gpuOtherTooltipChip !== chip) {
      gpuOtherTooltipChip.removeAttribute('aria-describedby');
    }
    gpuOtherTooltipChip = chip;
    chip.setAttribute('aria-describedby', tip.id);
    positionGpuOtherTooltip(chip, tip);
  }

  function bindGpuOtherTooltips(wrap) {
    if (!wrap || wrap.dataset.gpuOtherTooltipBound === '1') return;
    wrap.dataset.gpuOtherTooltipBound = '1';
    const chipFor = (event) => event.target?.closest?.('.lm-gpu-overhead-chip[data-gpu-other-pid]') || null;
    const enter = (event) => {
      const chip = chipFor(event);
      if (chip) showGpuOtherTooltip(chip);
    };
    const leave = (event) => {
      const chip = chipFor(event);
      if (!chip || (event.relatedTarget && chip.contains(event.relatedTarget))) return;
      hideGpuOtherTooltip();
    };
    wrap.addEventListener('mouseover', enter);
    wrap.addEventListener('mouseout', leave);
    wrap.addEventListener('focusin', enter);
    wrap.addEventListener('focusout', leave);
    window.addEventListener('scroll', hideGpuOtherTooltip, { capture: true, passive: true });
    window.addEventListener('resize', hideGpuOtherTooltip);
  }

  function gpuOtherChipHtml(proc) {
    const vram = formatProcessVram(proc);
    const parts = [proc.label || proc.process_name || `PID ${proc.pid}`];
    if (vram && vram !== '—') parts.push(vram);
    const aria = [proc.app_label, proc.process_name, proc.pid != null ? `PID ${proc.pid}` : '', proc.command_line]
      .filter(Boolean).join(' · ');
    return `<span class="lm-gpu-overhead-chip" data-gpu-other-pid="${Number(proc.pid) || ''}" tabindex="0" aria-label="${escapeHtml(aria || parts.join(' · '))}">${escapeHtml(parts.join(' · '))}</span>`;
  }

  function renderGpuOverheadCardHtml() {
    const block = gpuOtherUsage;
    if (!block?.processes?.length && !block?.unattributed_gb) return '';
    const rows = block.processes || [];
    const groups = rows.length ? gpuOtherProcessGroups(rows, block) : [];
    const groupsHtml = groups.map((group) => {
      const visible = group.rows.slice(0, GPU_OTHER_GROUP_CHIP_LIMIT);
      const overflow = group.rows.length - visible.length;
      const chips = visible.map(gpuOtherChipHtml).join('');
      const overflowChip = overflow > 0
        ? `<span class="lm-gpu-overhead-chip lm-gpu-overhead-chip-more" title="${overflow} more ${escapeHtml(group.display)} GPU apps not shown">+${overflow} more</span>`
        : '';
      const emptyChip = group.rows.length
        ? ''
        : `<span class="lm-gpu-overhead-empty">${gpuOtherScan === 'pending' ? 'Scanning…' : 'No other processes'}</span>`;
      const meta = gpuOtherGroupMeta(group);
      const title = [group.fullName || group.display, meta].filter(Boolean).join(' · ');
      return `<div class="lm-gpu-overhead-group">
        <span class="lm-gpu-overhead-gpu" title="${escapeHtml(title)}"><span class="lm-gpu-overhead-gpu-name">${escapeHtml(group.display)}</span><span class="lm-gpu-overhead-gpu-meta">${escapeHtml(meta)}</span></span>
        <div class="lm-gpu-overhead-chips">${chips}${overflowChip}${emptyChip}</div>
      </div>`;
    }).join('');
    const unattributed = formatVramGb(block.unattributed_gb);
    let label = 'Other GPU';
    if (rows.length) {
      label = rows.length === 1 ? 'Other GPU · 1 app' : `Other GPU · ${rows.length} apps`;
    } else if (unattributed) {
      label = `Other GPU · ~${unattributed} unattributed`;
    }
    const note = unattributed && rows.length
      ? `~${unattributed} GPU memory not attributed to a model card`
      : gpuOverheadFootnote(block);
    const totalLabel = formatGpuOtherTotalLabel(block);
    const noteHtml = note
      ? `<span class="lm-gpu-overhead-note" title="${escapeHtml(note)}">${block.vram_process_source === 'windows' ? 'TM' : (rows.length && unattributed ? `~${unattributed}` : '')}</span>`
      : '';
    const totalHtml = totalLabel
      ? `<span class="lm-gpu-overhead-total" title="Combined VRAM for listed GPU apps">${escapeHtml(totalLabel)}</span>`
      : '';
    const groupsBlock = groupsHtml
      ? `<div class="lm-gpu-overhead-groups">${groupsHtml}</div>`
      : '';
    return `
      <div class="lm-model-card-group-sep lm-gpu-overhead-sep" aria-hidden="true"></div>
      <article class="lm-model-card lm-model-card-compact lm-gpu-overhead-card" aria-label="Other GPU processes">
        <div class="lm-gpu-overhead-inline">
          <span class="lm-gpu-overhead-label">${escapeHtml(label)}</span>
          ${groupsBlock}
        </div>
        ${totalHtml || noteHtml ? `<div class="lm-gpu-overhead-footer">${noteHtml}${totalHtml}</div>` : ''}
      </article>`;
  }

  function cardVramPctMetric(row) {
    const isExternal = !!row?.external;
    const used = Number(row?.vram_total_gb ?? row?.vram_gb);
    if (!Number.isFinite(used) || used <= 0) return '';
    const gpuTotal = gpuTotalVramGb(row?.gpu_index);
    if (!gpuTotal) return '';
    const pct = (used / gpuTotal) * 100;
    const usedLabel = formatCardVramGb(used) || formatVramGb(used);
    const title = `Uses ${usedLabel} on GPU ${row?.gpu_index ?? '?'} (~${pct.toFixed(1)}% of ${gpuTotal} GB)`;
    const body = isExternal ? usedLabel : `${Math.round(pct)}%`;
    return `<span class="lm-model-card-metric lm-model-card-tag-metric lm-vram-pct" title="${escapeHtml(title)}"><span class="lbl">VRAM</span>${escapeHtml(body)}</span>`;
  }

  function externalPromptActionsHtml(row) {
    const externalPath = row?.model_path || row?.path || '';
    const importablePath = externalPath && (/\.gguf$/i.test(externalPath) || isImportableSttDir(externalPath, row)) ? externalPath : '';
    const inConsoleLibrary = !!importablePath && window.DFlashModelsLive?.isModelAlreadyImported?.(importablePath) === true;
    if (inConsoleLibrary) {
      return `<span class="lm-tag teal" title="Same model is registered in DFlash Console. Load it from Models or the engine dropdown above instead of ${escapeHtml(cardAppLabel(row))}.">In Console library</span>`;
    }
    if (importablePath) {
      return `<button type="button" class="lm-btn ghost tiny" data-action="copy-to-console" data-path="${escapeHtml(importablePath)}" title="Import this model into the DFlash Console library to manage, load and run it here">Import model to DFlash Console</button>`;
    }
    return '';
  }

  function externalHeaderKindCell(row) {
    const badge = modelKindBadge(row);
    return `<span class="lm-external-kind${badge ? '' : ' is-empty'}"${badge ? '' : ' aria-hidden="true"'}">${badge}</span>`;
  }

  function engineHeadVramHtml(row, server) {
    const vramVal = formatCardVramGb(cardVramTotal(row, server));
    if (!vramVal) return '';
    const gpu = cardVramGpuName(row, server);
    const shown = vramVal;
    const title = gpu ? `GPU memory in use on ${gpu}` : 'GPU memory in use';
    return `<span class="lm-engine-head-vram" title="${escapeHtml(title)}"><span class="lbl">VRAM</span><span class="val">${escapeHtml(shown)}</span></span>`;
  }

  function engineHeadVramCell(row, server) {
    const html = engineHeadVramHtml(row, server);
    if (html) return html;
    return '<span class="lm-engine-head-vram is-empty" aria-hidden="true"></span>';
  }

  function engineHeadCtxMetric(row, server) {
    const shape = cardContextShape(row, server);
    if (!shape) return '';
    const title = shape.slots > 1
      ? `Each of ${shape.slots} slots holds ${shape.perSlot.toLocaleString()} tokens (${shape.total.toLocaleString()} total)`
      : `Loaded with ${shape.total.toLocaleString()} token context window`;
    const suffix = shape.slots > 1 ? `<span class="lm-ctx-slots">\u00d7${shape.slots}</span>` : '';
    return `<span class="lm-engine-head-ctx" title="${escapeHtml(title)}"><span class="lbl">CTX</span><span class="val">${escapeHtml(formatContextTokens(shape.perSlot))}${suffix}</span></span>`;
  }

  function engineHeadDiskHtml(row, server) {
    const sizeGb = resolveCardSizeGb(row, server);
    const label = formatCardGb(sizeGb);
    if (!label) return '';
    const root = String(catalogModelForLoadedRow(server, row)?.path || row?.path || row?.model_path || '').trim();
    const title = root
      ? `Size on disk: ${label} (${root})`
      : `Size on disk: ${label}`;
    return `<span class="lm-engine-head-disk" title="${escapeHtml(title)}"><span class="lbl">Disk</span><span class="val">${escapeHtml(label)}</span></span>`;
  }

  function engineHeadVramCtxCell(row, server, { includeDisk = false } = {}) {
    const vramPart = engineHeadVramHtml(row, server);
    const diskPart = includeDisk ? engineHeadDiskHtml(row, server) : '';
    const ctxPart = engineHeadCtxMetric(row, server);
    if (!vramPart && !diskPart && !ctxPart) {
      return '<span class="lm-engine-head-vram-ctx is-empty" aria-hidden="true"></span>';
    }
    return `<span class="lm-engine-head-vram-ctx">${vramPart}${diskPart}${ctxPart}</span>`;
  }

  function externalTokenChipHtml() {
    return `<span class="lm-external-token-chip" data-external-token-summary title="Token counters reported by this app's llama-server /slots endpoint when it exposes one"><span class="lbl">Tokens</span><span class="val" data-external-token-val>—</span></span>`;
  }

  // External cards show the same header facts as Console (DFlash) cards: a GPU
  // label with the GPU this app runs on, plus VRAM / DISK / CTX.  Keeping them
  // in the header is what lets the detail block below drop its duplicates.
  function externalHeadGpuHtml(row) {
    const raw = String(row?.gpu_display || row?.vram_gpu_name || '').trim();
    const index = Number(row?.gpu_index);
    const name = raw || (Number.isFinite(index) ? `GPU ${index}` : '');
    if (!name) return '';
    const short = shortGpuLabel(name) || name;
    const title = Number.isFinite(index)
      ? `Running on ${name} · GPU #${index}`
      : `Running on ${name}`;
    return `<span class="lm-engine-head-gpu"><span class="lm-engine-gpu-label" aria-hidden="true">GPU</span><span class="lm-engine-head-gpu-now" title="${escapeHtml(title)}">${escapeHtml(short)}</span></span>`;
  }

  function externalHeadFactsCell(row, server) {
    const parts = [
      externalHeadGpuHtml(row),
      engineHeadVramHtml(row, server),
      engineHeadDiskHtml(row, server),
      engineHeadCtxMetric(row, server),
    ].filter(Boolean);
    if (!parts.length) return '<span class="lm-engine-head-vram-ctx is-empty" aria-hidden="true"></span>';
    return `<span class="lm-engine-head-vram-ctx">${parts.join('')}</span>`;
  }

  function externalCardPromptHtml(row, server) {
    const actions = externalPromptActionsHtml(row);
    const kindCell = externalHeaderKindCell(row);
    const vramCell = externalHeadFactsCell(row, server);
    // A leftover Console engine keeps its card (it holds real VRAM) but must
    // not claim to be an external app.
    const consoleEngine = row?.console_engine === true;
    // The badge names the app that loaded the model (client label from the
    // engine state), falling back to the Console name when none is recorded.
    const appName = escapeHtml(externalAppLabel(row));
    // Console cards are identified by their colour - they carry no origin tag.
    // Only real external apps get the small "External" label.
    const originTag = consoleEngine
      ? ''
      : '<span class="lm-external-origin">External</span>';
    const runtimeLabel = String(row?.source_label || row?.runtime_label || '').trim();
    const runtimeTag = runtimeLabel && runtimeLabel.toLowerCase() !== 'external'
      ? `<span class="lm-external-origin lm-external-runtime-tag" title="Runtime and ownership">${escapeHtml(runtimeLabel)}</span>`
      : '';
    const engineLabel = String(row?.engine_label || '').trim();
    const engineTag = engineLabel
      ? `<span class="lm-external-app-badge lm-external-engine-tag" title="Engine">${escapeHtml(engineLabel)}</span>`
      : '';
    const appBadge = externalAppInHeader()
      ? `<span class="lm-external-app-badge" title="Loaded outside DFlash Console by ${appName}">${appName}</span>`
      : '';
    return `<div class="lm-model-card-external-prompt${consoleEngine ? ' is-console-engine' : ''}">
            ${originTag}
            ${runtimeTag}
            ${appBadge ? '<span class="lm-engine-head-stack-chip is-empty" aria-hidden="true"></span>' : ''}
            ${kindCell}
            ${vramCell}
            <span class="lm-external-head-right">
              ${externalTokenChipHtml()}
              ${engineTag}
              ${appBadge}
              ${actions ? `<span class="lm-external-prompt-actions">${actions}</span>` : ''}
            </span>
          </div>`;
  }

  function slotInferenceStats(stats) {
    if (Array.isArray(stats?.slots) && stats.slots.length) {
      return stats.slots.filter((slot) => (
        slot?.generating
        || slot?.generation_tokens != null
        || slot?.prompt_tokens != null
      ));
    }
    if (stats?.prompt_tokens != null || stats?.generation_tokens != null || stats?.generating) {
      return [{ slot_id: 0, ...stats }];
    }
    return [];
  }

  function formatTokenCount(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return 0;
    return Math.max(0, Math.round(num));
  }

  function formatLiveTokenSpeed(speed) {
    return `${formatTokenCount(speed)} t/s`;
  }

  function formatInTokenDisplay(inputTok) {
    if (inputTok == null || inputTok === '') return '0';
    if (typeof inputTok === 'string' && inputTok.includes('/')) {
      return inputTok.split('/').map((part) => String(formatTokenCount(part))).join('/');
    }
    return String(formatTokenCount(inputTok));
  }

  function tokenSpeedSummary(speed, peakSpeed, { last = false } = {}) {
    const num = formatTokenCount(speed);
    const peak = formatTokenCount(peakSpeed);
    const base = `${num} t/s`;
    if (last ? peak >= num : peak > num) return `${base} (peak ${peak} t/s)`;
    return base;
  }

  function liveTokenMetricsRowHtml() {
    return `<div class="lm-model-card-center-row lm-model-card-token-row lm-token-metrics-live">
      <span class="lm-model-card-token-metric is-live lm-model-card-token-generating">
        <span class="lm-token-metric-io">
          <span class="lm-token-part lm-token-part-in"><span class="lbl">IN</span><span class="val" data-live-metric="in">0</span></span>
          <span class="lm-model-card-token-separator">·</span>
          <span class="lm-token-part lm-token-part-out"><span class="lbl">OUT</span><span class="val" data-live-metric="out">0</span></span>
        </span>
        <span class="lm-token-metric-speed">
          <span class="lm-token-part lm-token-part-speed"><span class="lbl" data-live-metric="speed-label">DECODE</span><span class="val" data-live-metric="decode">0 t/s</span></span>
          <span class="lm-model-card-token-separator">·</span>
          <span class="lm-token-part lm-token-part-peak"><span class="lbl peak">PEAK</span><span class="val" data-live-metric="peak">0 t/s</span></span>
        </span>
      </span>
    </div>`;
  }

  function liveMetricsSlotForEntry(server, row) {
    const stats = row?.inference_stats || server?.inference_stats || {};
    const slots = slotInferenceStats(stats);
    let visibleSlots = slots.length
      ? slots.map((slot) => ({ ...slot }))
      : [{ slot_id: 0, ...stats, generating: !!stats.generating }];
    if (inferenceIsGenerating(stats) && !visibleSlots.some((slot) => slot?.generating)) {
      visibleSlots[0] = { ...visibleSlots[0], generating: true };
    }
    const generatingSlots = visibleSlots.filter((slot) => slot?.generating);
    if (generatingSlots.length > 1) {
      return generatingSlots[0];
    }
    return visibleSlots.find((slot) => slot?.generating) || null;
  }

  function isPureLiveTokenMetricsShell(host) {
    if (!host) return false;
    return host.children.length === 1
      && !!host.firstElementChild?.classList?.contains('lm-token-metrics-live')
      && !host.querySelector('.lm-model-card-token-last');
  }

  function ensureLiveTokenMetricsDom(host) {
    if (!host) return;
    // Pure single-child live shell only. Any LAST remnant, mixed siblings, or missing live -> wipe.
    if (isPureLiveTokenMetricsShell(host)) return;
    host.innerHTML = liveTokenMetricsRowHtml();
  }

  function patchLiveTokenMetricsHost(host, server, row, opts = {}) {
    const forceLiveShell = !!(opts && opts.forceLiveShell);
    const stats = row?.inference_stats || server?.inference_stats || {};
    let slot = liveMetricsSlotForEntry(server, row);
    if (!slot?.generating && inferenceIsGenerating(stats)) {
      slot = { slot_id: 0, ...stats, generating: true, ...(slot || {}) };
    }
    // When the card is known generating, install/clear to a live shell even if slot detection fails,
    // so LAST metrics never remain visible under .generating.
    if (!slot?.generating) {
      if (forceLiveShell) {
        ensureLiveTokenMetricsDom(host);
      }
      return false;
    }
    ensureLiveTokenMetricsDom(host);
    const root = host.querySelector('.lm-token-metrics-live');
    if (!root) return false;
    const metricKey = loadedCardKey(server, row);
    const cacheKey = slotMetricCacheKey(metricKey, slot);
    const outTok = formatTokenCount(slot.generating_tokens);
    const inPrefill = outTok <= 0;
    const promptTok = slot.prompt_tokens;
    const prefillTok = slot.prefill_tokens;
    let inputTok = prefillTok ?? promptTok ?? 0;
    if (inPrefill && promptTok != null && prefillTok != null && Number(prefillTok) < Number(promptTok)) {
      inputTok = `${prefillTok}/${promptTok}`;
    }
    const liveSpeed = inPrefill
      ? slot.prefill_tokens_per_second
      : slot.generating_tokens_per_second;
    const peakSpeed = updatePeakSpeed(cacheKey, inPrefill, liveSpeed);
    const stickyKey = peakSpeedCacheKey(cacheKey, inPrefill);
    const speedLabel = inPrefill ? 'PREFILL' : 'DECODE';
    const speedTitle = inPrefill
      ? 'Reading the prompt into context. This is not generation speed.'
      : 'Live generation speed';
    const prev = lastLiveSpeeds.get(stickyKey) || {};
    const inText = (promptTok == null && prefillTok == null && prev.in != null)
      ? prev.in
      : formatInTokenDisplay(inputTok);
    const outText = (slot.generating_tokens == null && prev.out != null)
      ? prev.out
      : String(outTok);
    const decodeText = (liveSpeed == null && prev.decode != null)
      ? prev.decode
      : formatLiveTokenSpeed(liveSpeed);
    const peakText = (peakSpeed == null && prev.peak != null)
      ? prev.peak
      : formatLiveTokenSpeed(peakSpeed);
    lastLiveSpeeds.set(stickyKey, { in: inText, out: outText, decode: decodeText, peak: peakText });
    const setMetric = (name, value) => {
      const el = root.querySelector(`[data-live-metric="${name}"]`);
      if (!el) return;
      const text = String(value);
      if (el.textContent !== text) el.textContent = text;
    };
    setMetric('in', inText);
    setMetric('out', outText);
    setMetric('speed-label', speedLabel);
    setMetric('decode', decodeText);
    setMetric('peak', peakText);
    const metric = root.querySelector('.lm-model-card-token-generating');
    if (metric) metric.title = speedTitle;
    if (outTok > 0 && cacheKey) {
      lastTokenMetrics.set(cacheKey, mergePeakMetric({
        prompt_tokens: slot.prompt_tokens,
        generation_tokens: outTok,
        tokens_per_second: slot.generating_tokens_per_second,
      }, peakSpeed));
    }
    return true;
  }

  function tokenSummary(entry) {
    if (!entry) return '';
    return [
      `IN ${formatTokenCount(entry.prompt_tokens)}`,
      `OUT ${formatTokenCount(entry.generation_tokens)}`,
      `DECODE ${tokenSpeedSummary(entry.tokens_per_second, entry.peak_tokens_per_second, { last: true })}`,
    ].join(' · ');
  }

  function recentCompletionsTitle(history) {
    const rows = Array.isArray(history) ? history.slice(0, 3) : [];
    if (!rows.length) return 'Last completion';
    return `Recent completions\n${rows.map((entry, index) => `${index + 1}. ${tokenSummary(entry)}`).join('\n')}`;
  }

  const lastTokenMetrics = new Map();
  const peakTokenSpeeds = new Map();
  const lastLiveSpeeds = new Map();

  function peakSpeedCacheKey(cacheKey, inPrefill) {
    return `${cacheKey}:${inPrefill ? 'prefill' : 'decode'}`;
  }

  function updatePeakSpeed(cacheKey, inPrefill, speed) {
    if (!cacheKey || speed == null || !Number.isFinite(Number(speed))) return null;
    const key = peakSpeedCacheKey(cacheKey, inPrefill);
    const num = Number(speed);
    const prev = peakTokenSpeeds.get(key);
    const peak = prev == null ? num : Math.max(prev, num);
    peakTokenSpeeds.set(key, peak);
    return peak;
  }

  function clearPeakSpeeds(cacheKey) {
    if (!cacheKey) return;
    peakTokenSpeeds.delete(peakSpeedCacheKey(cacheKey, true));
    peakTokenSpeeds.delete(peakSpeedCacheKey(cacheKey, false));
    lastLiveSpeeds.delete(peakSpeedCacheKey(cacheKey, true));
    lastLiveSpeeds.delete(peakSpeedCacheKey(cacheKey, false));
  }

  function tokenMetricSnapshot(entry) {
    if (!entry) return null;
    const snapshot = {};
    for (const key of ['prompt_tokens', 'generation_tokens', 'tokens_per_second', 'peak_tokens_per_second']) {
      if (entry[key] != null) snapshot[key] = entry[key];
    }
    return Object.keys(snapshot).length ? snapshot : null;
  }

  function mergedTokenMetric(...entries) {
    const merged = {};
    for (const entry of entries) {
      const snapshot = tokenMetricSnapshot(entry);
      if (!snapshot) continue;
      for (const key of ['prompt_tokens', 'generation_tokens', 'tokens_per_second', 'peak_tokens_per_second']) {
        if (merged[key] == null && snapshot[key] != null) merged[key] = snapshot[key];
      }
    }
    return Object.keys(merged).length ? merged : null;
  }

  function mergePeakMetric(target, peakSpeed) {
    if (!target || peakSpeed == null || !Number.isFinite(Number(peakSpeed))) return target;
    const peak = Number(peakSpeed);
    const existing = Number(target.peak_tokens_per_second);
    target.peak_tokens_per_second = Number.isFinite(existing) ? Math.max(existing, peak) : peak;
    return target;
  }

  function isMobileEngineCards() {
    // Mobile card markup is only safe when the mobile CSS breakpoint is active.
    // The df-narrow class can stay on after a webview grows, and the desktop
    // grid then stacks the mobile header into a tall brown slab.
    return window.matchMedia('(max-width: 900px)').matches;
  }

  function cardTokenMetricGroup(slot, { live = false, recent = [], peakSpeed = null } = {}) {
    if (live) {
      const outTok = formatTokenCount(slot.generating_tokens);
      const inPrefill = !!slot.generating && outTok <= 0;
      const promptTok = slot.prompt_tokens;
      const prefillTok = slot.prefill_tokens;
      let inputTok = prefillTok ?? promptTok ?? 0;
      if (inPrefill && promptTok != null && prefillTok != null && Number(prefillTok) < Number(promptTok)) {
        inputTok = `${prefillTok}/${promptTok}`;
      }
      const speed = inPrefill
        ? slot.prefill_tokens_per_second
        : slot.generating_tokens_per_second;
      const title = inPrefill
        ? 'Reading the prompt into context. This is not generation speed.'
        : 'Live generation speed';
      const speedLabel = inPrefill ? 'PREFILL' : 'DECODE';
      return `
        <span class="lm-model-card-token-metric is-live lm-model-card-token-generating" title="${escapeHtml(title)}">
          <span class="lm-token-part lm-token-part-in"><span class="lbl">IN</span>${escapeHtml(formatInTokenDisplay(inputTok))}</span>
          <span class="lm-model-card-token-separator">·</span>
          <span class="lm-token-part lm-token-part-out"><span class="lbl">OUT</span>${escapeHtml(String(outTok))}</span>
          <span class="lm-model-card-token-separator">·</span>
          <span class="lm-token-part lm-token-part-speed"><span class="lbl" data-live-metric="speed-label">${speedLabel}</span>${escapeHtml(formatLiveTokenSpeed(speed))}</span>
          <span class="lm-model-card-token-separator">·</span>
          <span class="lm-token-part lm-token-part-peak"><span class="lbl peak">PEAK</span>${escapeHtml(formatLiveTokenSpeed(peakSpeed))}</span>
        </span>`;
    }
    const inTok = formatTokenCount(slot?.prompt_tokens);
    const outTok = formatTokenCount(slot?.generation_tokens);
    const decode = formatLiveTokenSpeed(slot?.tokens_per_second);
    const peak = formatLiveTokenSpeed(slot?.peak_tokens_per_second);
    const body = [
      `<span class="lm-token-part lm-token-part-in"><span class="lbl">IN</span>${escapeHtml(String(inTok))}</span>`,
      `<span class="lm-token-part lm-token-part-out"><span class="lbl">OUT</span>${escapeHtml(String(outTok))}</span>`,
      `<span class="lm-token-part lm-token-part-speed"><span class="lbl">DECODE</span>${escapeHtml(decode)}</span>`,
      `<span class="lm-token-part lm-token-part-peak"><span class="lbl peak">PEAK</span>${escapeHtml(peak)}</span>`,
    ].join('<span class="lm-model-card-token-separator">·</span>');
    return `<span class="lm-model-card-token-metric lm-model-card-token-last" title="${escapeHtml(recentCompletionsTitle(recent))}"><span class="lm-token-part lm-token-part-extra"><span class="lbl">LAST</span></span>${body}</span>`;
  }

  function mobileEngineVramHtml(row, server) {
    const vramVal = formatCardVramGb(row?.vram_gb);
    const gpu = cardVramGpuName(row, server);
    if (!vramVal && !gpu) {
      return '<span class="lm-mobile-engine-vram is-empty" aria-hidden="true"></span>';
    }
    const title = gpu ? `GPU memory in use on ${gpu}` : 'GPU memory in use';
    const gb = vramVal ? `<span class="lm-mobile-engine-gb">${escapeHtml(vramVal)}</span>` : '';
    const gpuHtml = gpu ? `<span class="lm-mobile-engine-gpu">${escapeHtml(gpu)}</span>` : '';
    return `<span class="lm-mobile-engine-vram" title="${escapeHtml(title)}">${gb}${gpuHtml}</span>`;
  }

  function mobileEngineHeadHtml({ row, server, action }) {
    const title = escapeHtml(cardDisplayName(row, server));
    const unload = action ? `<div class="lm-mobile-engine-unload">${action}</div>` : '<div class="lm-mobile-engine-unload" aria-hidden="true"></div>';
    const external = row?.external || server?.external;
    const appLabel = external ? externalAppLabel(row) : '';
    const appBadge = appLabel
      ? `<span class="lm-external-app-badge lm-mobile-engine-app" title="Loaded outside DFlash Console by ${escapeHtml(appLabel)}">${escapeHtml(appLabel)}</span>`
      : '';
    return `<div class="lm-mobile-engine-head">
      ${mobileEngineVramHtml(row, server)}
      <span class="lm-mobile-engine-meta-title lm-model-path">${title}</span>
      ${appBadge}
      ${unload}
    </div>`;
  }

  function mobileEngineMetaHtml(row, server) {
    if (row?.external || server?.external) return '';
    const metrics = [
      ['CTX', formatContextTokens(cardContextSize(row, server)), 'Context window'],
      ['DISK', formatCardGb(resolveCardSizeGb(row, server)), 'Model size on disk'],
      ['VRAM', formatCardVramGb(cardVramTotal(row, server)), 'GPU memory used by this model'],
      ['GPU', shortGpuLabel(cardVramGpuName(row, server)), 'GPU this model is loaded on'],
    ].filter(([, value]) => value);
    const body = metrics.map(([label, value, title]) => (
      `<span class="lm-mobile-engine-meta-item" title="${escapeHtml(title)}"><span class="lbl">${label}</span><span class="val">${escapeHtml(value)}</span></span>`
    )).join('');
    return `<div class="lm-mobile-engine-meta-row" aria-label="Model hardware and size">${body}</div>`;
  }

  function buildMobileEngineCardArticle({
    cardClass,
    cardStyle,
    server,
    row,
    actionKey,
    hoverTitle,
    isGenerating,
    ejecting,
    loadChrome,
    ejectChrome,
    ready,
    action,
  }) {
    const isSelected = actionKey === selectedLoadedKey;
    const head = mobileEngineHeadHtml({ row, server, ready, action });
    const meta = mobileEngineMetaHtml(row, server, { ready });
    // No header facts cell on the narrow card: keep Disk/CTX in the body.
    const details = externalCardDetailsHtml(row, server, { includeDiskCtx: true });
    const metricsShell = engineCardMetricsShellHtml({ ready, loading: false, isGenerating });
    const tokens = metricsShell
      ? `<div class="lm-mobile-engine-tokens"${metricsShell.includes('data-engine-live-metrics') ? '' : ' aria-hidden="true"'}">${metricsShell}</div>`
      : '<div class="lm-mobile-engine-tokens" aria-hidden="true"></div>';
    return `
        <article class="${cardClass} lm-mobile-engine-card" data-server-id="${escapeHtml(server.id)}" data-role="${escapeHtml(row.role || 'external-gpu')}"${row.external ? ` data-external-pid="${row.pid}"` : ''} role="button" tabindex="0" title="${escapeHtml(hoverTitle)}"${isGenerating ? ' aria-label="Model generating"' : ''}${ejecting ? ' aria-busy="true"' : ''}${cardStyle}>
          ${loadChrome}
          ${ejectChrome}
          ${head}
          ${details}
          ${meta}
          ${tokens}
        </article>`;
  }

  function inferenceIsGenerating(stats) {
    return !!stats?.generating
      || (Array.isArray(stats?.slots) && stats.slots.some((slot) => slot?.generating));
  }

  function cardIsGenerating(row, server) {
    const stats = row?.inference_stats || server?.inference_stats || {};
    return inferenceIsGenerating(stats);
  }

  function engineLiveMetricsHostHtml() {
    return '<div class="lm-engine-live-metrics-host" data-engine-live-metrics></div>';
  }

  function engineCardMetricsShellHtml({ ready, loading, isGenerating }) {
    // Same live-metrics host in every state (loading / warming / prefill /
    // ready) so the card never switches templates mid-load.
    return engineLiveMetricsHostHtml();
  }

  function findEngineCardElement(wrap, server, row) {
    if (!wrap) return null;
    if (row?.external || server?.external) {
      const pid = row?.pid;
      if (pid == null) return null;
      return wrap.querySelector(`.lm-model-card.external-gpu[data-external-pid="${pid}"]`);
    }
    const serverId = server?.id;
    if (!serverId) return null;
    const escaped = typeof CSS !== 'undefined' && CSS.escape
      ? CSS.escape(String(serverId))
      : String(serverId).replace(/"/g, '\\"');
    return wrap.querySelector(`.lm-model-card.dflash-model[data-server-id="${escaped}"]`)
      || wrap.querySelector(`.lm-model-card[data-server-id="${escaped}"]`);
  }

  const slotRowLast = new Map();

  function multiSlotRows(row, server) {
    const stats = row?.inference_stats || server?.inference_stats || {};
    const rows = Array.isArray(stats.slot_rows) ? stats.slot_rows : [];
    return rows.length > 1 ? rows : null;
  }

  function multiSlotMetricsHtml(server, row, rows) {
    const metricKey = loadedCardKey(server, row);
    const stateLabel = { idle: 'Idle', prefill: 'Prefill', generating: 'Generating', waiting: 'Waiting' };
    const parts = rows.map((slot) => {
      const key = `${metricKey}:multislot:${slot.slot_id}`;
      let state = slot.state || (slot.generating ? 'generating' : 'idle');
      const busy = state !== 'idle';
      const prefill = state === 'prefill';
      let inText; let outText; let speedText; let peakText;
      if (busy) {
        const promptTok = slot.prompt_tokens;
        const prefillTok = slot.prefill_tokens;
        let inputTok = prefillTok ?? promptTok ?? 0;
        if (prefill && promptTok != null && prefillTok != null && Number(prefillTok) < Number(promptTok)) {
          inputTok = `${prefillTok}/${promptTok}`;
        }
        const liveSpeed = prefill ? slot.prefill_tokens_per_second : slot.generating_tokens_per_second;
        const peak = updatePeakSpeed(key, prefill, liveSpeed);
        inText = formatInTokenDisplay(inputTok);
        outText = String(formatTokenCount(slot.generating_tokens));
        speedText = formatLiveTokenSpeed(liveSpeed);
        peakText = formatLiveTokenSpeed(peak);
        slotRowLast.set(key, { in: inText, out: outText, speed: speedText, peak: peakText, prefill });
      } else {
        const last = slotRowLast.get(key) || {};
        inText = slot.prompt_tokens != null ? formatInTokenDisplay(slot.prompt_tokens) : (last.in ?? '0');
        outText = slot.generation_tokens != null ? String(formatTokenCount(slot.generation_tokens)) : (last.out ?? '0');
        speedText = slot.tokens_per_second != null ? formatLiveTokenSpeed(slot.tokens_per_second) : (last.speed ?? '0 t/s');
        peakText = last.peak ?? '0 t/s';
      }
      if (state === 'idle' && slot.queued_requests) state = 'waiting';
      const label = prefill ? 'PREFILL' : 'DECODE';
      return `<div class="lm-model-card-center-row lm-model-card-token-row lm-token-metrics-live lm-slot-row is-${state}">
        <span class="lm-slot-head"><span class="lm-slot-name">Slot ${Number(slot.index || 1)}</span><span class="lm-slot-badge is-${state}">${stateLabel[state] || state}</span></span>
        <span class="lm-model-card-token-metric is-live lm-model-card-token-generating">
          <span class="lm-token-metric-io">
            <span class="lm-token-part"><span class="lbl">IN</span><span class="val">${escapeHtml(inText)}</span></span>
            <span class="lm-model-card-token-separator">&middot;</span>
            <span class="lm-token-part"><span class="lbl">OUT</span><span class="val">${escapeHtml(outText)}</span></span>
          </span>
          <span class="lm-token-metric-speed">
            <span class="lm-token-part"><span class="lbl">${label}</span><span class="val">${escapeHtml(speedText)}</span></span>
            <span class="lm-model-card-token-separator">&middot;</span>
            <span class="lm-token-part"><span class="lbl peak">PEAK</span><span class="val">${escapeHtml(peakText)}</span></span>
          </span>
        </span>
      </div>`;
    });
    const queued = Number(rows[0]?.queued_requests || 0);
    const summary = `${rows.filter((s) => s.generating).length}/${rows.length} slots busy${queued ? ` - ${queued} queued` : ''}`;
    return `<div class="lm-token-metrics-live lm-token-metrics-slots" title="${escapeHtml(summary)}" data-slot-count="${rows.length}" style="--slot-count:${rows.length}">${parts.join('')}</div>`;
  }
  function syncEngineCardLiveMetrics(wrap) {
    if (!wrap) return;
    const entries = filterLoadedEntries(collectLoadedEntries());
    for (const { server, row } of entries) {
      const card = findEngineCardElement(wrap, server, row);
      if (!card) continue;
      const host = card.querySelector('[data-engine-live-metrics]');
      const generating = cardIsGenerating(row, server);
      card.classList.toggle('generating', generating);

      // External cards: keep the labeled token chip current without touching
      // the card markup (which would re-render and risk layout movement).
      const externalTokenVal = card.querySelector('[data-external-token-val]');
      if (externalTokenVal) {
        const summary = externalTokenSummary(row?.inference_stats || server?.inference_stats || {});
        if (externalTokenVal.textContent !== summary) externalTokenVal.textContent = summary;
      }

      if (!host) continue;

      let hasMetrics = false;
      const multiRows = multiSlotRows(row, server);
      if (multiRows) {
        const html = multiSlotMetricsHtml(server, row, multiRows);
        if (host.dataset.slotHtml !== html) {
          host.innerHTML = html;
          host.dataset.slotHtml = html;
        }
        hasMetrics = true;
      } else if (generating) {
        delete host.dataset.slotHtml;
        // Nuclear: every generating sync must be a pure single-child live shell.
        // Never leave LAST HTML as siblings of live (desktop foot overlap).
        const needsLiveWipe = !isPureLiveTokenMetricsShell(host)
          || !!host.querySelector('.lm-model-card-token-last')
          || !host.querySelector('.lm-token-metrics-live')
          || host.children.length !== 1
          || (host.textContent || '').includes('LAST');
        if (needsLiveWipe) {
          host.innerHTML = liveTokenMetricsRowHtml();
        }
        hasMetrics = patchLiveTokenMetricsHost(host, server, row, { forceLiveShell: true });
        if (!hasMetrics && host.querySelector('.lm-token-metrics-live')) {
          hasMetrics = true;
        }
      } else {
        // Idle: clear live-only shell and show last-only completion metrics.
        delete host.dataset.slotHtml;
        const tokenHtml = cardTokenMetricsRow({ server, row }) || '';
        hasMetrics = !!tokenHtml;
        if (host.innerHTML !== tokenHtml) {
          host.innerHTML = tokenHtml;
        }
      }

      const mobileTokens = host.closest('.lm-mobile-engine-tokens');
      if (mobileTokens) {
        mobileTokens.toggleAttribute('aria-hidden', !hasMetrics);
      }
      host.toggleAttribute('aria-hidden', !hasMetrics);
      const center = host.closest('.lm-model-card-center, .lm-external-center, .lm-desktop-engine-foot-metrics');
      if (center) {
        center.classList.toggle('has-token-row', hasMetrics);
      }
    }
  }

  function slotMetricCacheKey(metricKey, slot) {
    const slotId = slot?.slot_id;
    return slotId == null ? metricKey : `${metricKey}:slot:${slotId}`;
  }

  function cardTokenMetricsRow({ server, row }) {
    const isExternal = !!(row?.external || server?.external);
    const stats = row?.inference_stats || server?.inference_stats || {};
    if (inferenceIsGenerating(stats)) return '';
    const slots = slotInferenceStats(stats);
    if (!slots.length && isExternal) return '';
    const visibleSlots = slots.length
      ? slots
      : [{ slot_id: 0, ...stats, generating: !!stats.generating }];
    const generatingSlots = visibleSlots.filter((slot) => slot?.generating);
    const slotsToRender = generatingSlots.length > 1
      ? generatingSlots
      : [visibleSlots.find((slot) => slot?.generating) || visibleSlots[0]];
    const metricKey = loadedCardKey(server, row);
    const recent = Array.isArray(stats.recent_completions) ? stats.recent_completions : [];

    const groups = [];
    for (const slot of slotsToRender) {
      if (!slot) continue;
      const cacheKey = slotMetricCacheKey(metricKey, slot);
      const metrics = [];
      if (slot.generating) {
        continue;
      } else {
        const peakDecode = peakTokenSpeeds.get(peakSpeedCacheKey(cacheKey, false));
        clearPeakSpeeds(cacheKey);
        const last = mergePeakMetric(mergedTokenMetric(
          slot,
          lastTokenMetrics.get(cacheKey),
          recent[0],
          { prompt_tokens: 0, generation_tokens: 0 },
        ), peakDecode);
        if (last && cacheKey) lastTokenMetrics.set(cacheKey, last);
        metrics.push(cardTokenMetricGroup(last, {
          live: false,
          recent,
        }));
      }
      if (!metrics.length) continue;
      const slotTag = slotsToRender.length > 1
        ? `<span class="lm-model-card-slot-label" title="Parallel slot ${Number(slot.slot_id ?? 0) + 1}">#${Number(slot.slot_id ?? 0) + 1}</span>`
        : '';
      groups.push(`<span class="lm-model-card-slot-metric-group">${slotTag}${metrics.join('')}</span>`);
    }

    if (!groups.length && stats.tokens_loaded != null) {
      groups.push(
        `<span class="lm-model-card-slot-metric-group"><span class="lm-model-card-token-metric dim"><span class="lbl">KV</span>${escapeHtml(String(stats.tokens_loaded))} tok</span></span>`,
      );
    }

    if (!groups.length) return '';
    const multi = groups.length > 1 ? ' has-multi-slots' : '';
    const dual = groups.length === 1 && groups[0].includes('lm-model-card-token-last') && groups[0].includes('lm-model-card-token-generating')
      ? ' has-dual-metrics'
      : '';
    return `<div class="lm-model-card-center-row lm-model-card-token-row${multi}${dual}">${groups.join('')}</div>`;
  }

  function cardLoadingPlaceholderRow(loading) {
    if (!loading) return '';
    return '<div class="lm-model-card-center-row lm-model-card-token-row lm-model-card-loading-spacer" aria-hidden="true"></div>';
  }

  function engineGpuPickerHtml(server, row) {
    if (!server || row?.external || server.external || !server.id) return '';
    const selected = String(server.gpu_device || 'auto').trim().toLowerCase() || 'auto';
    const options = [
      `<option value="auto"${selected === 'auto' ? ' selected' : ''}>Auto</option>`,
      ...gpus.filter((gpu) => /^\d+$/.test(String(gpu.index))).map((gpu) => {
        const index = String(gpu.index);
        const name = gpu.display_name || gpu.name || `GPU ${index}`;
        return `<option value="${escapeHtml(index)}"${selected === index ? ' selected' : ''}>${escapeHtml(name)}</option>`;
      }),
    ].join('');
    return `<select class="lm-select small lm-engine-gpu-pick" data-action="gpu-device-pick" data-gpu-server-id="${escapeHtml(server.id)}" aria-label="GPU for ${escapeHtml(row?.label || server.label || 'model')}" title="Default GPU for this engine card. Auto keeps the existing smart GPU selection.">${options}</select>`;
  }

  function cardCenterBlock({
    server,
    row,
    ready,
    loading,
    isGenerating,
    installedBadge,
    statusBadge,
    desktopLayout = false,
  }) {
    const metricsInCenter = !desktopLayout;
    const metricsShell = metricsInCenter
      ? engineCardMetricsShellHtml({ ready, loading, isGenerating })
      : '';
    const hasTokenRow = !!metricsShell;
    const isExternal = !!(row?.external || server?.external);
    const sharedDetails = isExternal
      ? ''
      : (window.DFlashModelCard?.detailsHtml?.(cardModelPresentation(row), {
        includeTarget: true,
        includeAccelerator: true,
        includeSize: !stackDiskBreakdown(row)?.hasDraft,
        // A launcher-managed model is not a DFlash stack, but its target path
        // is still useful on the card.
        alwaysForStack: !row?.launcher_id,
      }) || '');
    const kindBadge = modelKindBadge(row);
    const stopped = String(row?.card_state || '').toLowerCase() === 'stopped';
    const statusInCard = desktopLayout && !stopped ? '' : statusBadge;
    const pinMark = isEnginePinned(server, row)
      ? '<span class="lm-engine-pin" title="Pinned to top of the Engines page">📌</span>'
      : '';
    // Desktop: reserve the DFlash stack-chip cell even for plain checkpoints so
    // every engine card header is the same height (stack logo vs no logo).
    const stackChip = desktopLayout && !isExternal
      ? (engineHeadStackChip(row) || '<span class="lm-engine-head-stack-chip is-empty" aria-hidden="true"></span>')
      : '';
    if (isExternal) {
      // Console-owned leftovers are DFlash Console models: keep the DFlash
      // wordmark logo right after the name (the external branch used to drop
      // it). The name itself is never trimmed by it.
      const consoleLogo = row?.console_engine === true
        ? `<span class="lm-engine-card-logo">${dflashLogoLabel('DFlash Console')}</span>`
        : '';
      return `
      <div class="lm-model-card-center lm-external-center${hasTokenRow ? ' has-token-row' : ''}">
        <div class="lm-model-card-center-row lm-model-card-title-row lm-external-title-row">
          <span class="lm-model-card-identity">
            <span class="lm-model-card-name-line">
              ${pinMark}
              <span class="lm-model-path">${escapeHtml(cardDisplayName(row, server))}</span>
              ${consoleLogo}
              ${statusInCard ? `<span class="lm-external-status-badges">${statusInCard}</span>` : ''}
            </span>
          </span>
        </div>
        ${externalCardDetailsHtml(row, server)}
        ${metricsShell}
      </div>`;
    }
    return `
      <div class="lm-model-card-center${hasTokenRow ? ' has-token-row' : ''}">
        <div class="lm-model-card-center-row lm-model-card-title-row">
          <span class="lm-engine-head-left">
            ${stackChip}
            <span class="lm-model-card-identity">
              <span class="lm-model-card-name-line">
                ${pinMark}
                <span class="lm-model-path">${escapeHtml(cardDisplayName(row, server))}</span>
                ${isExternal ? kindBadge : ''}
              </span>
            </span>
            <span class="lm-model-card-labels">
              ${desktopLayout ? '' : installedBadge}
              ${statusInCard}
              ${isExternal || desktopLayout ? '' : kindBadge}
              ${accelerationBadge(row)}
              ${desktopLayout ? '' : roleBadge(row, { omitStackLogo: desktopLayout })}
              ${cardDetailHtml(row)}
            </span>
          </span>
        </div>
        ${sharedDetails}
        ${metricsShell}
      </div>`;
  }

  function emptyMessage(server) {
    const action = getServerAction(server?.id);
    if (action === 'stopping') return 'Stopping server…';
    if (action === 'ejecting') return 'Unloading model…';
    if (action === 'launcher-restarting') {
      const job = [...launcherRestartJobs.values()][0];
      return job?.detail || 'Restarting engine…';
    }
    if (action === 'starting') return 'Starting engine…';
    if (action === 'loading' || hasEngineLoadActivity()) return 'Loading models…';
    if (!serverIsLive(activeServer()) && engineStartupPending()) return 'Starting engines…';
    if (serverIsWarming(server)) {
      const progress = normalizeLoadProgress(server?.load_progress);
      if (server?.warming || server?.runtime_id === 'freetoken') {
        return progress.pct != null
          ? `Warming expert banks… ${Math.round(progress.pct)}%`
          : (progress.detail || 'Warming expert banks in WSL…');
      }
      return 'Loading model…';
    }
    if (server?.acceleration_expected && server?.draft_status === 'repair_required') {
      return 'Draft required. Click Load to choose or download the matching accelerator.';
    }
    if (server?.status === 'error') return server.boot_error || 'Engine failed to start. Check logs or try Load again.';
    if (server?.status === 'running') return 'Engine is listening but no model is loaded. Click Load.';
    if (!consolePipelineActive()) {
      return 'Engine in standby. Turn the engine on to load models and monitor GPU apps.';
    }
    return 'Engine stopped. Turn it on or load a model.';
  }

  let lastEngineCardsMarkup = '';
  let lastGpuOverheadMarkup = '';

  function syncGpuOverheadTail(wrap, overheadHtml) {
    if (!wrap) return;
    wrap.querySelectorAll('.lm-gpu-overhead-sep, .lm-gpu-overhead-card, .lm-gpu-scan-note').forEach((node) => node.remove());
    if (gpuOtherTooltipChip && !gpuOtherTooltipChip.isConnected) hideGpuOtherTooltip();
    if (overheadHtml) {
      wrap.insertAdjacentHTML('beforeend', overheadHtml);
    }
  }

  function paintEngineEmptyState(empty, message) {
    const note = gpuOtherScanNoteHtml();
    if (!note) {
      empty.textContent = message;
      return;
    }
    empty.innerHTML = `<div class="lm-server-empty-copy">${escapeHtml(message)}</div>${note}`;
  }

  function renderCards() {
    const wrap = document.getElementById('serverModelCards');
    const empty = document.getElementById('serverEmptyState');
    if (!wrap || !empty) return;

    if (!gpuCardsSectionReady()) {
      wrap.innerHTML = '';
      lastEngineCardsMarkup = '';
      lastGpuOverheadMarkup = '';
      paintEngineEmptyState(empty, hasEngineLoadActivity() ? 'Loading models…' : 'Starting engines…');
      empty.classList.remove('hidden');
      syncEngineCardsSectionLabel();
      updateEnginePageNotice();
      return;
    }

    const allEntries = collectLoadedEntries();
    if (selectedLoadedKey && !selectedLoadedEntry(allEntries)) {
      clearLoadedCardSelection();
    }
    const entries = filterLoadedEntries(allEntries);
    const overheadHtml = renderGpuOverheadCardHtml() + (entries.length ? gpuOtherScanNoteHtml() : '');
    if (!entries.length) {
      if (overheadHtml !== lastEngineCardsMarkup) {
        wrap.innerHTML = overheadHtml;
      }
      lastEngineCardsMarkup = overheadHtml;
      lastGpuOverheadMarkup = overheadHtml;
      if (!overheadHtml) {
        let emptyCopy = emptyMessage(activeServer());
        if (searchingGpuModels()) emptyCopy = 'Searching for GPU models…';
        else if (hasEngineLoadActivity()) emptyCopy = 'Loading models…';
        else if (engineCardsPending()) emptyCopy = 'Starting engines…';
        else if (allEntries.length) emptyCopy = 'No models match the current filters.';
        paintEngineEmptyState(empty, emptyCopy);
        empty.classList.remove('hidden');
      } else {
        empty.classList.add('hidden');
      }
      updateEnginePageNotice();
      return;
    }
    empty.classList.add('hidden');

    // DFlash models always first (loading ones at the very top), then external
    // GPU models below, so Console models stay at the top of the list.  Inside
    // each group the heaviest models come first and lighter ones below; the
    // two groups are sorted independently.
    const entrySizeGb = ({ server, row }) => {
      const size = Number(resolveCardSizeGb(row, server));
      return Number.isFinite(size) && size > 0 ? size : -1;
    };
    const pinnedEngines = loadEnginePinnedSet();
    const orderedEntries = entries.slice().sort((a, b) => {
      // Pinned models lead the page; they disappear from it when unloaded.
      const aPin = pinnedEngines.has(enginePinKey(a.server, a.row)) ? 0 : 1;
      const bPin = pinnedEngines.has(enginePinKey(b.server, b.row)) ? 0 : 1;
      if (aPin !== bPin) return aPin - bPin;
      const aExt = isExternalEntry(a) ? 1 : 0;
      const bExt = isExternalEntry(b) ? 1 : 0;
      if (aExt !== bExt) return aExt - bExt;
      const aLoad = a.row?.card_state === 'loading' ? 0 : 1;
      const bLoad = b.row?.card_state === 'loading' ? 0 : 1;
      if (aLoad !== bLoad) return aLoad - bLoad;
      return entrySizeGb(b) - entrySizeGb(a);
    });

    const cardsMarkup = orderedEntries.map(({ server, row }, index) => {
      const isExternal = isExternalEntry({ server, row });
      const prevEntry = orderedEntries[index - 1];
      const prevIsExternal = prevEntry ? isExternalEntry(prevEntry) : null;
      // Horizontal separator between the DFlash models and the external group.
      const groupSep = prevIsExternal === false && isExternal
        ? '<div class="lm-model-card-group-sep" aria-hidden="true"></div>'
        : '';
      const ready = row.card_state === 'ready';
      const loading = row.card_state === 'loading';
      const stopped = row.card_state === 'stopped';
      const actionKey = loadedCardKey(server, row);
      const restartJob = launcherRestartJobFor(server, row);
      const restarting = !!restartJob;
      const ejecting = cardActionBusy(server, row, actionKey);
      const warming = Boolean(row.warming || server.warming || (server.runtime_id === 'freetoken' && loading));
      const rawProgress = row.progress ?? (loading ? server.load_progress : null);
      const progress = loadProgressDisplay(loading, rawProgress, { warming });
      const progressPct = progress.pct;
      const progressKnown = loading && progress.known;
      const loadLabel = warming ? 'Warming' : 'Loading';
      const isEmbedding = server.engine_mode === 'embedding'
        || server.model_kind === 'embedding'
        || row.model_kind === 'embedding'
        || EMBEDDING_PROFILES.has(server.profile);
      let action = '';
      if (restarting) {
        action = `<button class="lm-btn ghost small" type="button" disabled title="${escapeHtml(restartJob.detail || 'Waiting for the engine')}">${escapeHtml(restartJob.action_label || 'Restarting…')}</button>`;
      } else if (stopped && row.loadable) {
        action = '<button class="lm-btn ghost small" data-action="launcher-load" title="Start this engine through the Console launcher">Load</button>';
      } else if (row.ejectable && !ejecting) {
        action = ready
          ? `<button class="lm-btn ghost small" data-action="eject" title="${isEmbedding ? 'Unload the embedding model; the router stays ready for the next request' : 'Unload model'}">Unload</button>`
          : '<button class="lm-btn ghost small" data-action="cancel-load">Cancel</button>';
      }
      const isSelected = actionKey === selectedLoadedKey;
      const inferenceStats = row?.inference_stats || server?.inference_stats || {};
      const isGenerating = cardIsGenerating(row, server);
      const cardClass = `lm-model-card lm-model-card-compact ${restarting ? 'restarting loading' : ejecting ? 'ejecting' : stopped ? 'stopped' : ready ? 'ready' : 'loading'}${isGenerating ? ' generating' : ''}${isSelected ? ' selected' : ''}${row.external && row?.console_engine !== true ? ' external-gpu' : ' dflash-model'}`;
      const cardStyle = loading && progressKnown && progressPct != null
        ? ` style="--card-progress:${progressPct}%"`
        : '';
      const installedBadge = row.external || row.launcher_id ? '' : '<span class="lm-badge installed">Installed</span>';
      const loadChrome = loading && !isGenerating
        ? `<div class="lm-model-card-load-shell${progressKnown ? '' : ' is-indeterminate'}"${cardStyle} role="status" aria-live="polite">
            <div class="lm-model-card-load-head">
              <span class="lm-model-card-load-label">${loadLabel}<span class="lm-loading-dots"><span>.</span><span>.</span><span>.</span></span></span>
              <span class="lm-model-card-load-percent">${progressKnown && progressPct != null ? `${Math.round(progressPct)}%` : 'Preparing…'}${progress.etaLabel ? ` · ${escapeHtml(progress.etaLabel)}` : ''}</span>
            </div>
            <div class="lm-model-card-load-detail">${escapeHtml(progress.detail || row.progress_detail || (warming ? 'Building expert banks…' : (progressKnown ? 'Preparing the GPU…' : 'Reading model weights…')))}</div>
            <div class="lm-model-card-load-track" role="progressbar" aria-label="${escapeHtml(`${loadLabel} ${cardDisplayName(row, server)}`)}"${progressKnown && progressPct != null ? ` aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(progressPct)}"` : ' aria-valuemin="0" aria-valuemax="100"'}><div class="lm-model-card-load-fill"></div></div>
          </div>`
        : '';
      const ejectChrome = ejecting
        ? `<div class="lm-model-card-eject-shell" aria-hidden="true">
            <span class="lm-model-card-eject-label">Unloading<span class="lm-loading-dots"><span>.</span><span>.</span><span>.</span></span></span>
          </div>`
        : '';
      const restartChrome = restarting ? launcherRestartShellHtml(restartJob) : '';
      const desktopLayout = desktopEngineCardLayout();
      const badge = restarting
        ? '<span class="lm-badge loading">RESTARTING</span>'
        : ejecting
          ? ''
          : stopped
            ? '<span class="lm-badge stopped">STOPPED</span>'
            : ready
              ? (desktopLayout ? '' : '<span class="lm-badge ready">READY</span>')
              : `<span class="lm-badge loading">${progress.label || 'Loading'}</span>`;
      const missing = row.path_missing ? '<span class="lm-tag yellow">missing</span>' : '';
      const hoverTitle = cardHoverTitle({ server, row });
      const centerBlock = cardCenterBlock({
        server,
        row,
        ready,
        loading: loading && !isGenerating,
        isGenerating,
        installedBadge,
        statusBadge: badge,
        desktopLayout,
      });
      // External GPU models are loaded from outside the Console. Always label
      // them clearly as OUTSIDE DFlash (even API-only entries without a local
      // file path, e.g. LM Studio models) so it is obvious which models are
      // inside vs outside the Console. The Copy-to-Console action only applies
      // when there is an actual file to copy.
      const externalPrompt = row.external ? externalCardPromptHtml(row, server) : '';

      const useMobileCard = isMobileEngineCards() && !loading && !ejecting && !restarting;
      if (useMobileCard) {
        return `
        ${groupSep}
        ${buildMobileEngineCardArticle({
          cardClass,
          cardStyle,
          server,
          row,
          actionKey,
          hoverTitle,
          isGenerating,
          ejecting,
          loadChrome,
          ejectChrome,
          ready,
          action,
        })}`;
      }
      const gpuPick = row.external || row.launcher_id ? '' : engineGpuPickerHtml(server, row);
      const slotsPick = row.launcher_id
        ? launcherSlotsPickerHtml(
          restartJob?.target_slots ? { ...row, parallel_slots: restartJob.target_slots } : row,
          { disabled: restarting },
        )
        : (row.external ? '' : engineSlotsPickerHtml(server, row));
      const loadedByBanner = loadedByPrompt({
        row,
        server,
        ready,
        gpuPick,
        slotsPick,
        action: row.external ? '' : action,
      });
      const statsOpts = {
        desktopLayout,
        ready,
        loading: loading && !isGenerating,
        isGenerating,
      };
      const statsHtml = row.external
        ? externalCardStatsHtml(row, server, action, statsOpts)
        : dflashCardStatsHtml(row, server, '', statsOpts);
      const desktopCls = desktopLayout ? ' lm-engine-card-desktop' : '';
      return `
        ${groupSep}
        <article class="${cardClass}${desktopCls}" data-server-id="${escapeHtml(server.id)}" data-role="${escapeHtml(row.role || 'external-gpu')}"${row.external ? ` data-external-pid="${row.pid}"` : ''} role="button" tabindex="0" title="${escapeHtml(hoverTitle)}"${isGenerating ? ' aria-label="Model generating"' : ''}${ejecting || restarting ? ' aria-busy="true"' : ''}${cardStyle}>
          ${loadChrome}
          ${restartChrome}
          ${ejectChrome}
          ${loadedByBanner}
          ${externalPrompt}
          <div class="lm-model-card-top">
            ${centerBlock}
            <span class="lm-model-card-tags">${missing}</span>
            <div class="lm-model-stats${row.external ? ' lm-external-stats' : ''}">
              ${statsHtml}
            </div>
          </div>
        </article>`;
    }).join('');

    if (cardsMarkup === lastEngineCardsMarkup) {
      if (overheadHtml !== lastGpuOverheadMarkup) {
        syncGpuOverheadTail(wrap, overheadHtml);
        lastGpuOverheadMarkup = overheadHtml;
      }
      bindGpuOtherTooltips(wrap);
      syncEngineCardLiveMetrics(wrap);
      syncEngineCardsSectionLabel();
      return;
    }

    lastEngineCardsMarkup = cardsMarkup;
    lastGpuOverheadMarkup = overheadHtml;
    wrap.innerHTML = cardsMarkup + overheadHtml;
    if (gpuOtherTooltipChip && !gpuOtherTooltipChip.isConnected) hideGpuOtherTooltip();
    bindEngineGpuPickers(wrap);
    bindEngineSlotsPickers(wrap);
    bindLauncherSlotsPickers(wrap);
    bindGpuOtherTooltips(wrap);
    syncEngineCardLiveMetrics(wrap);

    wrap.querySelectorAll('.lm-model-card').forEach((card) => {
      const activate = (event) => {
        if (event.type === 'keydown' && event.key !== 'Enter' && event.key !== ' ') return;
        if (event.type === 'keydown') event.preventDefault();
        if (event.target.closest('[data-action]')) return;
        const entry = entryForCard(card);
        if (entry) void selectLoadedCard(entry.server, entry.row);
      };
      card.addEventListener('click', activate);
      card.addEventListener('keydown', activate);
      card.addEventListener('contextmenu', (event) => {
        event.preventDefault();
        const entry = entryForCard(card);
        if (entry) openCardContextMenu(event, entry.server, entry.row);
      });
    });
    syncEngineCardsSectionLabel();
  }

  function modelCatalogKey(model) {
    return model?.server_id || model?.path || model?.id || '';
  }

  function modelGroupId(model) {
    return window.DFlashModelGroups?.groupIdFor?.(model) || 'llm';
  }

  function groupedCatalogModels(list) {
    if (window.DFlashModelGroups?.groupCatalogModels) {
      return window.DFlashModelGroups.groupCatalogModels(list, { catalogKey: modelCatalogKey }).buckets;
    }
    return { llm: list };
  }

  function modelOptionLabel(model) {
    if (window.DFlashModelGroups?.defaultOptionLabel) {
      return window.DFlashModelGroups.defaultOptionLabel(model);
    }
    const parts = [model.label || model.filename || model.id || 'Model'];
    if (model.quant && model.quant !== '—') parts.push(model.quant);
    return parts.join(' · ');
  }

  function loadPlanKeyFor(model) {
    if (!model) return '';
    const serverId = model.server_id || activeServer()?.id || '';
    if (!serverId) return '';
    return [
      serverId,
      model.path || model.model_path || model.id || '',
      model.context_size || activeServer()?.context_size || '',
      model.gpu_device || 'auto',
    ].join('|');
  }

  function renderLoadPlanNotice(model) {
    const notice = document.getElementById('serverLoadMemoryNotice');
    const loadBtn = document.getElementById('serverModelLoadBtn');
    if (!notice) return;
    const key = loadPlanKeyFor(model);
    const checking = !!key && loadPlanRequestKey === key;
    const plan = key && currentLoadPlanKey === key ? currentLoadPlan : null;
    notice.classList.add('hidden');
    notice.classList.remove('is-block', 'is-checking');
    if (loadBtn && model) {
      loadBtn.disabled = !canLoadModel(model) || checking || (plan?.level === 'block');
    }
    if (!model || !key) return;
    if (plan?.level === 'already_loaded') {
      notice.textContent = plan.message || 'This model is already loaded on this engine.';
      notice.classList.remove('hidden', 'is-block', 'is-checking');
      return;
    }
    if (checking || !plan) {
      notice.textContent = 'Checking whether this model fits the selected GPU…';
      notice.classList.remove('hidden');
      notice.classList.add('is-checking');
      return;
    }
    // Only surface the VRAM warning box when the model cannot be loaded
    // (block).  Fits (ok) and tight (warn) proceed without the box.
    if (plan.level !== 'block') return;
    notice.textContent = plan.message || 'GPU memory may be insufficient for this model.';
    notice.classList.remove('hidden');
    notice.classList.add('is-block');
  }

  async function fetchLoadPlan(model, serverId, gpuDevice = null) {
    const sid = serverId || model?.server_id || activeServer()?.id || '';
    if (!sid || !model) return null;
    const params = new URLSearchParams();
    if (model.path || model.model_path) params.set('model_path', model.path || model.model_path);
    if (model.id) params.set('model_id', model.id);
    const selectedGpu = gpuDevice ?? model.gpu_device;
    if (selectedGpu != null && String(selectedGpu).trim()) params.set('gpu_device', String(selectedGpu));
    try {
      return await api(
        `/api/servers/${encodeURIComponent(sid)}/load-plan?${params.toString()}`,
        { timeoutMs: 30000 },
      );
    } catch (err) {
      const detail = dflashRepairDetail(err);
      if (detail?.repair) {
        return { level: 'repair_required', ...detail };
      }
      return {
        level: 'warn',
        message: 'GPU fit could not be checked. Loading may fail if the model exceeds available VRAM.',
      };
    }
  }

  async function refreshLoadPlan(model) {
    const key = loadPlanKeyFor(model);
    if (!key) {
      currentLoadPlan = null;
      currentLoadPlanKey = '';
      loadPlanRequestKey = '';
      renderLoadPlanNotice(null);
      return;
    }
    if (currentLoadPlanKey === key && (currentLoadPlan || loadPlanRequestKey === key)) {
      renderLoadPlanNotice(model);
      return;
    }
    currentLoadPlan = null;
    currentLoadPlanKey = key;
    loadPlanRequestKey = key;
    renderLoadPlanNotice(model);
    const serverId = model.server_id || activeServer()?.id || '';
    try {
      const result = await fetchLoadPlan(model, serverId, model.gpu_device);
      if (currentLoadPlanKey !== key) return;
      currentLoadPlan = result;
    } finally {
      if (loadPlanRequestKey === key) loadPlanRequestKey = '';
      if (currentLoadPlanKey === key) renderLoadPlanNotice(model);
    }
  }

  // Select options only change when the catalog or source filter changes.
  // Rebuilding them on every 1s status poll made the Engines toolbar visibly
  // re-render ("page refresh") even though nothing changed.
  const selectOptionsCache = new WeakMap();

  function setSelectOptions(el, html) {
    if (!el) return;
    // The loading placeholder is written by setSelectLoading() outside this
    // cache, so compare the live DOM when the cached string matches.
    if (selectOptionsCache.get(el) === html && el.innerHTML === html) return;
    const previous = el.value;
    el.innerHTML = html;
    selectOptionsCache.set(el, html);
    if (previous) el.value = previous;
  }

  function renderEngineModelPicker() {
    const pick = document.getElementById('serverModelPick');
    const sourcePick = document.getElementById('serverSourcePick');
    const loadBtn = document.getElementById('serverModelLoadBtn');
    if (!pick) return;

    const source = sourcePick?.value || '';
    const sourceKey = String(source).trim().toLowerCase();
    // Ollama models run through the Ollama API — the Console engine cannot
    // load them, so keep them out of the engine model picker.
    const loadEngine = currentLoadEngine();
    const hfFilter = window.DFlashModelsLive?.isHfEngineModel;
    const loadableModels = catalogModels.filter((model) => (
      window.DFlashModelGroups?.isPickerVisibleModel?.(model, catalogModels)
      ?? !isAcceleratorOnlyModel(model)
    ));
    const engineModels = window.DFlashModelGroups?.modelsForLoadPicker?.(
      loadableModels,
      loadEngine,
      hfFilter,
    ) || loadableModels;
    const visibleModels = source
      ? engineModels.filter((m) => String(window.DFlashModelGroups?.sourceIdFor?.(m) || '').trim().toLowerCase() === sourceKey)
      : engineModels;
    if (sourcePick && window.DFlashModelGroups?.sourceOptions && !modelPickerRefreshPaused()) {
      const loadableCatalogModels = window.DFlashModelGroups?.modelsForLoadPicker?.(
        catalogModels.filter((model) => (
          window.DFlashModelGroups?.isPickerVisibleModel?.(model, catalogModels)
          ?? !isAcceleratorOnlyModel(model)
        )),
        loadEngine,
        hfFilter,
      ) || catalogModels;
      setSelectOptions(sourcePick, ['<option value="">All sources</option>',
        ...window.DFlashModelGroups.sourceOptions(loadableCatalogModels).map(([id, label]) =>
          `<option value="${escapeHtml(id)}">${escapeHtml(label)}</option>`)].join(''));
      sourcePick.value = source;
      sourcePick.disabled = false;
      sourcePick.classList.remove('is-loading');
    }
    const placeholder = ENGINE_MODEL_PLACEHOLDER;
    if (!modelPickerRefreshPaused()) {
      if (window.DFlashModelGroups?.renderGroupedSelectOptions) {
        setSelectOptions(pick, window.DFlashModelGroups.renderGroupedSelectOptions(visibleModels, {
          catalogKey: modelCatalogKey,
          optionLabel: modelOptionLabel,
          placeholder,
          selectedKey: selectedModelKey,
          consoleFirst: true,
        }));
      } else {
        const buckets = groupedCatalogModels(visibleModels);
        const parts = [`<option value="">${escapeHtml(placeholder)}</option>`];
        for (const group of MODEL_GROUPS) {
          const rows = buckets[group.id] || [];
          if (!rows.length) continue;
          parts.push(`<optgroup label="${escapeHtml(group.label)}">`);
          for (const model of rows) {
            const key = modelCatalogKey(model);
            const selected = key === selectedModelKey ? ' selected' : '';
            parts.push(`<option value="${escapeHtml(key)}"${selected}>${escapeHtml(modelOptionLabel(model))}</option>`);
          }
          parts.push('</optgroup>');
        }
        setSelectOptions(pick, parts.join(''));
      }
    }
    pick.disabled = false;
    pick.classList.remove('is-loading');
    window.DFlashSelectTheme?.syncSelect?.(pick);

    const selected = catalogModels.find((m) => modelCatalogKey(m) === pick.value);
    if (loadBtn) loadBtn.disabled = !canLoadModel(selected);
    // The VRAM/load-plan warning only appears when the user actually presses
    // Load — never automatically on page load or dropdown selection.
  }

  function resetEngineModelPicker() {
    selectedModelKey = '';
    localStorage.removeItem('dflashConsole.selectedModelKey');
    renderEngineModelPicker();
  }

  function syncModelPicker(key) {
    selectedModelKey = key || '';
    renderEngineModelPicker();
  }

  function selectedCatalogModel() {
    const pick = document.getElementById('serverModelPick');
    if (!pick?.value) return null;
    return catalogModels.find((m) => modelCatalogKey(m) === pick.value) || null;
  }

  async function onEngineModelPickChange() {
    const pick = document.getElementById('serverModelPick');
    const loadBtn = document.getElementById('serverModelLoadBtn');
    const model = selectedCatalogModel();
    clearLoadedCardSelection();
    selectedModelKey = pick?.value || '';
    if (loadBtn) loadBtn.disabled = !canLoadModel(model);
    if (model?.server_id) {
      activeId = model.server_id;
      localStorage.setItem('dflashConsole.activeServerId', activeId);
    }
    if (model) {
      await applyModelSelection(model);
      await window.DFlashModelsLive?.selectModel?.(selectedModelKey, { applyInspector: false });
    } else {
      renderInspectorEmptyState();
    }
  }

  function setRunningToggle(checked) {
    const toggle = document.getElementById('serverRunningToggle');
    if (!toggle || toggle.checked === checked) return;
    suppressRunningToggle = true;
    toggle.checked = checked;
    suppressRunningToggle = false;
  }

  async function loadPickedModel() {
    const model = selectedCatalogModel();
    if (!model) {
      toast('Choose a model from the dropdown first', false);
      return;
    }
    const loadEngine = currentLoadEngine();
    if ((loadEngine === 'vllm' || loadEngine === 'transformers' || loadEngine === 'freetoken') && model) {
      if (!window.DFlashModelsLive?.isHfEngineModel?.(model)) {
        toast('This engine needs a Hugging Face model folder, not a GGUF file.', false);
        return;
      }
      if (window.DFlashModelsLive?.loadModel) {
        await window.DFlashModelsLive.loadModel({ ...model, runtime_id: loadEngine });
        return;
      }
    }
    if (!canLoadModel(model)) {
      if (isServerBusy(model.server_id || activeServer()?.id)) {
        toast('This engine is already busy', false);
      } else if (model?.path) {
        toast('Pick an engine profile first (use the toolbar toggle), then Load.', false);
      } else {
        toast('This model is browse-only — wire it to an engine profile in Settings.', false);
      }
      return;
    }
    const serverId = resolveLoadServerId(model);
    if (!findLiveServerForModel(model)) {
      beginPendingLoadCard(serverId, model);
    }
    // Only now, on Load press, check GPU fit and surface the VRAM warning.
    await refreshLoadPlan(model).catch(() => {});
    if (currentLoadPlan?.level === 'repair_required') {
      clearPendingLoadCard(serverId);
      await openDflashRepair(
        { apiDetail: currentLoadPlan },
        model,
        serverId,
      );
      return;
    }
    if (currentLoadPlan?.level === 'block') {
      clearPendingLoadCard(serverId);
      renderLoadPlanNotice(model); // shows the warning box; the model is not loaded
      toast(currentLoadPlan.message || 'This model does not fit the current GPU memory.', false);
      return;
    }
    if (window.DFlashModelsLive?.loadModel) {
      await window.DFlashModelsLive.loadModel(model);
      return;
    }
    await loadSelectedModel(model);
  }

  function renderToolbar(server) {
    const statusText = document.getElementById('serverStatusText');
    const toggle = document.getElementById('serverRunningToggle');
    const urlEl = document.getElementById('serverReachableUrl');
    const loadBtn = document.getElementById('serverModelLoadBtn');

    renderEngineModelPicker();

    if (!server) {
      if (!initialStatusSettled) {
        if (statusText) {
          statusText.textContent = hasEngineLoadActivity() ? 'Loading models…' : 'Starting engines…';
          statusText.className = 'lm-status-running';
        }
        if (toggle) setRunningToggle(true);
        return;
      }
      if (statusText) { statusText.textContent = 'No server'; statusText.className = 'lm-status-stopped'; }
      if (toggle) setRunningToggle(false);
      if (urlEl) urlEl.textContent = '—';
      if (loadBtn) loadBtn.disabled = true;
      return;
    }

    const label = aggregateStatusLabel();

    if (statusText) {
      statusText.textContent = label;
      const anyStarting = [...serverActions.values()].some((a) => a === 'starting');
      const anyActive = !initialStatusSettled
        || anyStarting
        || launcherRestartJobs.size > 0
        || hasEngineLoadActivity()
        || engineStartupPending()
        || dflashLoadedCount() > 0
        || bootingServerCount() > 0
        || serverIsLive(server);
      statusText.className = anyActive ? 'lm-status-running' : 'lm-status-stopped';
    }
    if (toggle) {
      const stopping = getServerAction(server.id) === 'stopping';
      const on = stopping
        ? false
        : (
          !initialStatusSettled
          || serverIsLive(server)
          || launcherRestartJobs.size > 0
          || hasEngineLoadActivity()
          || engineStartupPending()
          || (!initialStatusSettled && server.engine_on === true)
          || (!initialStatusSettled && savedEngineOn())
        );
      setRunningToggle(on);
    }
    if (urlEl) {
      urlEl.textContent = gatewayUrl || server.reachable_url || '—';
      if (!gatewayUrl) void loadGatewayUrl({ rerender: true });
    }
    const picked = selectedCatalogModel();
    syncEngineCardsSectionLabel();
  }

  function visibleLogLines() {
    const format = window.DFlashLogFormat;
    if (format?.getDisplayLines) return format.getDisplayLines(logLinesRaw, logFilterId);
    return logLinesRaw.slice();
  }

  function updateLogsCount(visibleCount) {
    const countEl = document.getElementById('serverLogsCount');
    if (!countEl) return;
    const total = logLinesRaw.length;
    const visible = typeof visibleCount === 'number' ? visibleCount : visibleLogLines().length;
    if (!total) {
      countEl.textContent = '';
      return;
    }
    if (logFilterId === 'all') {
      countEl.textContent = `${total} lines`;
      return;
    }
    countEl.textContent = `${visible} / ${total}`;
  }

  function renderLogs(lines) {
    logLinesRaw = Array.isArray(lines) ? lines : [];
    const box = document.getElementById('serverLogsBody');
    if (!box) return;
    bindLogsAutoScroll();
    const format = window.DFlashLogFormat?.highlightLogLine;
    const filterLabel = window.DFlashLogFormat?.filterLabel?.(logFilterId) || 'All lines';
    const displayLines = visibleLogLines();
    const stickToBottom = logsFollowTail;
    const savedScroll = stickToBottom
      ? null
      : { top: box.scrollTop, ratio: box.scrollHeight > 0 ? box.scrollTop / box.scrollHeight : 0 };
    if (!logLinesRaw.length) {
      box.innerHTML = '<div class="log-line log-empty"><span class="log-datetime">—</span> <span class="log-dim">No log output yet. Start the engine to capture logs.</span></div>';
      updateLogsCount(0);
      if (stickToBottom) box.scrollTop = box.scrollHeight;
      ensureLogsJumpSentinel();
      window.requestAnimationFrame(updateLogsJumpButton);
      return;
    }
    if (!displayLines.length) {
      box.innerHTML = `<div class="log-line log-empty"><span class="log-dim">No lines match filter “${escapeHtml(filterLabel)}”.</span></div>`;
      updateLogsCount(0);
      if (stickToBottom) box.scrollTop = box.scrollHeight;
      else if (savedScroll) box.scrollTop = Math.max(0, savedScroll.ratio * box.scrollHeight);
      ensureLogsJumpSentinel();
      window.requestAnimationFrame(updateLogsJumpButton);
      return;
    }
    box.innerHTML = displayLines.map((line) => (
      format ? format(line) : `<div class="log-line">${escapeHtml(line)}</div>`
    )).join('');
    updateLogsCount(displayLines.length);
    if (stickToBottom) box.scrollTop = box.scrollHeight;
    else if (savedScroll) box.scrollTop = Math.max(0, savedScroll.ratio * box.scrollHeight);
    ensureLogsJumpSentinel();
    window.requestAnimationFrame(updateLogsJumpButton);
  }

  async function copyVisibleLogs() {
    const lines = visibleLogLines();
    if (!lines.length) {
      toast('Nothing to copy for this filter', false);
      return;
    }
    const text = lines.join('\n');
    try {
      await navigator.clipboard.writeText(text);
      const filterLabel = window.DFlashLogFormat?.filterLabel?.(logFilterId) || 'All lines';
      const suffix = logFilterId === 'all'
        ? `${lines.length} lines`
        : `${lines.length} lines (${filterLabel.toLowerCase()})`;
      toast(`Copied ${suffix}`);
    } catch (error) {
      toast(error.message || 'Copy failed', false);
    }
  }

  function refreshInspectorRecommendations(server) {
    if (!server || inspectorDirty) return;
    const model = {
      server_id: server.id || inspectorBound?.serverId || '',
      profile: server.profile || inspectorBound?.profile,
      size_gb: server.size_gb,
      context_max: modelContextCap(server),
      gpu_layers_max: server.gpu_layers_max || 128,
    };
    window.DFlashRuntimeRecommendations?.scheduleRefresh?.(model);
  }

  function readInspectorLoadSettings() {
    return {
      context_size: parseInt(document.getElementById('inspectorContext')?.value || '65536', 10),
      context_max: parseInt(document.getElementById('inspectorContextMax')?.value || '131072', 10),
      load_settings: {
        gpu_layers: parseInt(document.getElementById('inspectorGpuLayers')?.value || '99', 10),
        cpu_threads: parseInt(document.getElementById('inspectorCpuThreads')?.value || '9', 10),
        eval_batch_size: parseInt(document.getElementById('inspectorEvalBatch')?.value || '2048', 10),
        physical_batch_size: parseInt(document.getElementById('inspectorPhysicalBatch')?.value || '512', 10),
        flash_attention: !!document.getElementById('inspectorFlashAttention')?.checked,
        parallel_slots: parseInt(document.getElementById('inspectorParallelSlots')?.value || '4', 10),
      },
      inference_settings: {
        temperature: parseFloat(document.getElementById('inspectorTemperature')?.value || '0.7'),
        top_p: parseFloat(document.getElementById('inspectorTopP')?.value || '0.9'),
        top_k: parseInt(document.getElementById('inspectorTopK')?.value || '40', 10),
        repeat_penalty: parseFloat(document.getElementById('inspectorRepeatPenalty')?.value || '1.1'),
        max_tokens: parseInt(document.getElementById('inspectorMaxTokens')?.value || '4096', 10),
        reasoning_effort: document.getElementById('inspectorReasoningEffort')?.value || 'auto',
      },
    };
  }

  function syncInspectorContextCaps() {
    const ctxEl = document.getElementById('inspectorContext');
    const ctxMaxEl = document.getElementById('inspectorContextMax');
    if (!ctxEl || !ctxMaxEl) return;
    const modelCap = Number(ctxMaxEl.dataset.modelCap || ctxEl.dataset.modelCap || 131072);
    const cap = Number.isFinite(modelCap) && modelCap >= 2048 ? modelCap : 131072;
    ctxMaxEl.max = String(cap);
    const limit = Number(ctxMaxEl.value);
    if (Number.isFinite(limit) && limit > cap) {
      ctxMaxEl.value = String(cap);
    }
    const effectiveLimit = Number(ctxMaxEl.value);
    const apiMax = Number.isFinite(effectiveLimit) ? Math.min(cap, effectiveLimit) : cap;
    ctxEl.max = String(apiMax);
    const apiVal = Number(ctxEl.value);
    if (Number.isFinite(apiVal) && apiVal > apiMax) {
      ctxEl.value = String(apiMax);
    }
  }

  function fillInspectorLoadSettings(server) {
    if (!server || inspectorDirty) return;
    inspectorFilling = true;
    try {
    const launcherEngine = !!server.launcher_id;
    const recBar = document.querySelector('.lm-runtime-rec-bar');
    recBar?.classList.toggle('hidden', launcherEngine);
    if (launcherEngine) window.DFlashRuntimeRecommendations?.clear?.();
    const launcherLockedIds = [
      'inspectorContext', 'inspectorContextMax', 'inspectorGpuLayers', 'inspectorCpuThreads',
      'inspectorEvalBatch', 'inspectorPhysicalBatch', 'inspectorFlashAttention',
      'inspectorTemperature', 'inspectorTopP', 'inspectorTopK', 'inspectorRepeatPenalty',
      'inspectorMaxTokens', 'inspectorReasoningEffort',
    ];
    for (const id of launcherLockedIds) {
      const el = document.getElementById(id);
      if (!el) continue;
      if (launcherEngine) {
        el.disabled = true;
        el.dataset.launcherLocked = '1';
      } else if (el.dataset.launcherLocked === '1') {
        el.disabled = false;
        delete el.dataset.launcherLocked;
      }
    }
    const contextHint = document.getElementById('inspectorContextHint');
    if (contextHint) {
      // Recommendations rewrite this hint after they load. Do not put the
      // generic text back on every status refresh: that made the line flicker
      // and reflow every field below it.
      const hintKey = `${server.id || ''}|${server.model_id || ''}|${launcherEngine ? 'launcher' : 'engine'}|${server.context_size || ''}`;
      if (contextHint.dataset.fillKey !== hintKey) {
        contextHint.textContent = launcherEngine
          ? `Context length is reported by the ${server.engine_mode === 'colibri' ? 'Colibri' : 'Strata'} engine and cannot be changed here.`
          : 'Starting context — API requests may grow it up to the limit below.';
        contextHint.dataset.fillKey = hintKey;
      }
    }
    const slotsHint = document.getElementById('inspectorParallelSlotsHint');
    if (slotsHint) {
      slotsHint.textContent = launcherEngine
        ? (server.engine_mode === 'colibri'
          ? 'Parallel requests (KV slots) the Colibri engine serves at once. Changing it restarts Colibri.'
          : 'Parallel requests the Strata engine serves at once. Changing it restarts Strata.')
        : 'Concurrent request slots per model (-np).';
    }
    const launcherSlotsEl = document.getElementById('inspectorParallelSlots');
    if (launcherSlotsEl) launcherSlotsEl.max = launcherEngine ? '8' : '16';
    const load = server.load_settings || {};
    const modelCap = modelContextCap(server);
    const gpuMax = server.gpu_layers_max || 128;
    const ctxEl = document.getElementById('inspectorContext');
    const ctxMaxEl = document.getElementById('inspectorContextMax');
    if (ctxMaxEl) {
      ctxMaxEl.dataset.modelCap = String(modelCap);
      const limitVal = Math.min(modelCap, server.context_max || modelCap);
      ctxMaxEl.value = limitVal;
    }
    if (ctxEl) {
      ctxEl.dataset.modelCap = String(modelCap);
      ctxEl.value = Math.min(modelCap, server.context_size || 65536);
    }
    syncInspectorContextCaps();

    const gpuEl = document.getElementById('inspectorGpuLayers');
    const gpuLayers = load.gpu_layers ?? 99;
    if (gpuEl) {
      gpuEl.max = String(gpuMax);
      gpuEl.value = gpuLayers;
    }

    document.getElementById('inspectorCpuThreads').value = load.cpu_threads ?? 9;
    document.getElementById('inspectorEvalBatch').value = load.eval_batch_size ?? 2048;
    document.getElementById('inspectorPhysicalBatch').value = load.physical_batch_size ?? 512;
    document.getElementById('inspectorFlashAttention').checked = load.flash_attention !== false;
    const parallelEl = document.getElementById('inspectorParallelSlots');
    if (parallelEl) parallelEl.value = load.parallel_slots ?? 4;

    const infer = server.inference_settings || {};
    const temperature = infer.temperature ?? 0.7;
    const topP = infer.top_p ?? 0.9;
    const topK = infer.top_k ?? 40;
    const repeatPenalty = infer.repeat_penalty ?? 1.1;
    const tempEl = document.getElementById('inspectorTemperature');
    if (tempEl) tempEl.value = Number(temperature).toFixed(2);
    const topPEl = document.getElementById('inspectorTopP');
    if (topPEl) topPEl.value = Number(topP).toFixed(2);
    const topKEl = document.getElementById('inspectorTopK');
    if (topKEl) topKEl.value = topK;
    const repeatEl = document.getElementById('inspectorRepeatPenalty');
    if (repeatEl) repeatEl.value = Number(repeatPenalty).toFixed(2);
    const maxTokensEl = document.getElementById('inspectorMaxTokens');
    if (maxTokensEl) maxTokensEl.value = infer.max_tokens ?? 4096;
    const reasoningEl = document.getElementById('inspectorReasoningEffort');
    if (reasoningEl) reasoningEl.value = ['auto', 'none', 'low', 'medium', 'high', 'max'].includes(infer.reasoning_effort)
      ? infer.reasoning_effort
      : 'auto';

    const specGroup = document.getElementById('inspectorSpeculativeGroup');
    const specHint = document.getElementById('inspectorSpeculativeHint');
    const isEmbedding = EMBEDDING_PROFILES.has(server.profile) || server.engine_mode === 'embedding' || server.model_kind === 'embedding';
    const samplingBlock = document.getElementById('inspectorSamplingGroup');
    if (samplingBlock) samplingBlock.classList.toggle('hidden', isEmbedding);
    if (specGroup) specGroup.classList.toggle('hidden', isEmbedding || !SPEC_PROFILES.has(server.profile));
    if (specHint) {
      if (isEmbedding) {
        const embed = server.embedding_settings || {};
        specHint.textContent = `Embedding engine · ${embed.parameters || '137M'} · ${embed.embedding_dimensions || embed.dimensions || 768} dims · ${server.pooling || embed.pooling || 'mean'} pooling · GPU layers ${gpuLayers}`;
      } else if (server.profile === 'gemma-chat' || server.profile === 'qwen-dflash' || server.profile === 'gemma-12-dflash') {
        specHint.textContent = 'Fixed by profile: draft-dflash speculative decoding (DFlash 1 or DFlash 2, depending on accelerator).';
      } else if (server.profile === 'gemma-12-ar') {
        specHint.textContent = 'Autoregressive only (no draft).';
      } else if (server.profile === 'bonsai-spec') {
        specHint.textContent = 'Fixed by profile: draft-dspark speculative decoding.';
      } else if (server.profile) {
        specHint.textContent = 'No speculative draft for this profile.';
      }
    }
    if (!launcherEngine) {
      refreshInspectorRecommendations({ ...server, id: server.id || inspectorBound?.serverId });
    }
    } finally {
      inspectorFilling = false;
    }
  }

  function fillInspectorInfo(model) {
    if (!model) return;
    document.getElementById('inspectorInfoArch').textContent = model.arch || '—';
    document.getElementById('inspectorInfoParams').textContent = model.params || '—';
    document.getElementById('inspectorInfoQuant').textContent = model.quant || '—';
    document.getElementById('inspectorInfoSize').textContent = model.size_gb != null ? `${model.size_gb} GB` : '—';
    const infoCap = modelContextCap(model);
    document.getElementById('inspectorInfoContext').textContent = infoCap ? `${infoCap} tokens` : '—';
    document.getElementById('inspectorInfoPath').textContent = model.path || model.id || '—';
    document.getElementById('inspectorInfoProfile').textContent = model.profile || (model.external ? 'External' : '—');

    const modalityEl = document.getElementById('inspectorInfoModality');
    if (modalityEl) {
      const MODALITY_LABEL = {
        'llm': 'LLM', 'embedding': 'Embedding', 'speech-to-text': 'Speech-to-text',
        'text-to-speech': 'Text-to-speech', 'vision': 'Vision', 'ocr': 'OCR',
      };
      const modality = String(model.modality || model.model_kind || '').toLowerCase();
      modalityEl.textContent = MODALITY_LABEL[modality] || (model.external ? 'External' : 'LLM');
    }

    const deviceRuleEl = document.getElementById('inspectorInfoDeviceRule');
    if (deviceRuleEl) {
      const runtimeId = String(model.runtime_id || '');
      if (runtimeId && runtimeId !== 'llama-server') {
        deviceRuleEl.textContent = `Per-runtime (${runtimeId})`;
        deviceRuleEl.title = 'Non-llama runtime: device comes from its per-runtime device_policy.';
      } else {
        deviceRuleEl.textContent = 'Global (hardware settings)';
        deviceRuleEl.title = 'llama-server stack: device comes from global hardware_settings.gpu_strategy.';
      }
    }

    const visionRow = document.getElementById('inspectorInfoVisionRow');
    const visionEl = document.getElementById('inspectorInfoVision');
    if (visionRow && visionEl) {
      const caps = Array.isArray(model.capabilities) ? model.capabilities : [];
      const mmproj = String(model.mmproj_path || '').trim();
      const visionCapable = caps.includes('vision') || !!mmproj;
      visionRow.classList.toggle('hidden', false);
      if (visionCapable) {
        visionEl.textContent = mmproj ? 'Yes — mmproj wired' : 'Yes (projector required)';
        visionEl.title = mmproj ? mmproj : 'Vision-capable; add a mmproj projector to enable images.';
      } else {
        visionEl.textContent = 'No';
        visionEl.title = 'Model is not vision-capable; image attachments will be hidden in the Playground.';
      }
    }

    const embedRow = document.getElementById('inspectorInfoEmbeddingRow');
    const embedEl = document.getElementById('inspectorInfoEmbedding');
    const embed = model.embedding_settings || {};
    const embedText = (model.model_kind === 'embedding' || EMBEDDING_PROFILES.has(model.profile))
      ? [
          embed.model_family || 'nomic-embed-text',
          embed.model_version || 'v1.5',
          embed.parameters || '137M',
          `${embed.embedding_dimensions || embed.dimensions || 768} dims`,
          `${model.pooling || embed.pooling || 'mean'} pooling`,
          embed.api_path || '/v1/embeddings',
        ].filter(Boolean).join(' · ')
      : '';
    if (embedRow && embedEl) {
      embedRow.classList.toggle('hidden', !embedText);
      embedEl.textContent = embedText || '—';
    }

    const vramRow = document.getElementById('inspectorInfoVramRow');
    const vramEl = document.getElementById('inspectorInfoVram');
    const vramText = formatCardGb(model.vram_gb, { vram: true });
    if (vramRow && vramEl) {
      vramRow.classList.toggle('hidden', !vramText);
      vramEl.textContent = vramText || '—';
    }

    const gpuRow = document.getElementById('inspectorInfoGpuRow');
    const gpuEl = document.getElementById('inspectorInfoGpu');
    if (gpuRow && gpuEl) {
      gpuRow.classList.toggle('hidden', !model.gpu_display);
      gpuEl.textContent = model.gpu_display || '—';
    }

    const portRow = document.getElementById('inspectorInfoPortRow');
    const portEl = document.getElementById('inspectorInfoPort');
    const port = model.listen_port || model.port;
    if (portRow && portEl) {
      portRow.classList.toggle('hidden', !port);
      portEl.textContent = port ? `:${port}` : '—';
    }

    const appRow = document.getElementById('inspectorInfoAppRow');
    const appEl = document.getElementById('inspectorInfoApp');
    if (appRow && appEl) {
      appRow.classList.toggle('hidden', !model.external);
      appEl.textContent = model.app_label || '—';
    }

    const caps = document.getElementById('inspectorInfoCaps');
    if (caps) {
      const tags = [];
      const list = model.capabilities || [];
      if (list.includes('tools')) tags.push('<span class="lm-tag green">tools</span>');
      if (list.includes('ar')) tags.push('<span class="lm-tag blue">AR</span>');
      if (list.includes('dflash')) tags.push(dflashLogoLabel());
      if (list.includes('reasoning')) tags.push('<span class="lm-tag yellow" title="This model exposes a thinking/reasoning mode">reasoning</span>');
      list.forEach((cap) => {
        if (cap === 'instruct' || cap === 'tools' || cap === 'ar' || cap === 'dflash' || cap === 'reasoning') return;
        tags.push(`<span class="lm-tag blue">${escapeHtml(cap)}</span>`);
      });
      caps.innerHTML = tags.join('') || '—';
    }
    const reasoningInfoEl = document.getElementById('inspectorInfoReasoning');
    if (reasoningInfoEl) {
      reasoningInfoEl.textContent = modelHasReasoning(model) ? 'Yes — thinking supported' : 'No';
      reasoningInfoEl.title = modelHasReasoning(model)
        ? 'This model exposes a thinking/reasoning mode. Set the reasoning effort in the Runtime tab.'
        : 'Plain chat model: the API returns regular completions without reasoning.';
    }
    const draftRow = document.getElementById('inspectorInfoDraftRow');
    const draftEl = document.getElementById('inspectorInfoDraft');
    if (draftRow && draftEl) {
      const hasDraft = !!model.draft_label;
      draftRow.classList.toggle('hidden', !hasDraft);
      draftEl.textContent = hasDraft ? model.draft_label : '—';
    }
    document.getElementById('inspectorHeadTitle')?.replaceChildren(document.createTextNode(inspectorModelTitle(model)));
  }

  function renderInspectorSelectionState(hasSelection) {
    const empty = document.getElementById('inspectorEmptyState');
    if (empty) empty.classList.toggle('hidden', hasSelection);
    document.querySelectorAll('.lm-inspector-panel').forEach((panel) => {
      panel.classList.toggle('hidden', !hasSelection);
    });
    document.querySelectorAll('.lm-inspector-tab').forEach((tab) => {
      tab.disabled = !hasSelection;
    });
    if (!hasSelection) {
      document.getElementById('inspectorHeadTitle')?.replaceChildren(document.createTextNode('No model selected'));
      document.getElementById('inspectorReloadNotice')?.classList.add('hidden');
      syncInspectorLoadedState(null);
      syncInspectorReasoningVisibility(null);
    }
  }

  function renderInspectorEmptyState() {
    renderInspectorSelectionState(false);
    const note = document.getElementById('inspectorExternalRuntimeNote');
    if (note) {
      note.textContent = 'This model runs outside DFlash Console. Runtime settings here apply only when you load through this app.';
      note.classList.add('hidden');
    }
  }

  function applyDownloadJobInspector(job, meta = {}) {
    if (!job) {
      renderInspectorEmptyState();
      return;
    }
    inspectorDirty = false;
    inspectorPendingReload = false;
    inspectorBound = null;
    const title = String(job.filename || job.repo_id || 'Download').trim();
    document.getElementById('inspectorHeadTitle')?.replaceChildren(document.createTextNode(title));
    fillInspectorInfo({
      label: title,
      filename: job.filename || '',
      path: job.path || '',
      repo_id: job.repo_id || '',
      modality: meta.modality || 'llm',
      quant: meta.quant || '',
      external: false,
    });
    const runtimeReady = job.status === 'done' && !!String(job.path || '').trim();
    const note = document.getElementById('inspectorExternalRuntimeNote');
    if (note) {
      if (runtimeReady) {
        note.classList.add('hidden');
      } else {
        note.textContent = job.status === 'downloading'
          ? 'Download in progress — runtime settings unlock when the file is complete. Click this card again after it finishes.'
          : 'Complete or resume this download before runtime settings are available.';
        note.classList.remove('hidden');
      }
    }
    document.querySelectorAll('.lm-inspector-tab').forEach((tab) => {
      const isLoad = tab.dataset.inspectorTab === 'load';
      tab.disabled = isLoad && !runtimeReady;
    });
    const empty = document.getElementById('inspectorEmptyState');
    if (empty) empty.classList.add('hidden');
    document.querySelectorAll('.lm-inspector-panel').forEach((panel) => {
      const isLoad = panel.dataset.inspectorPanel === 'load';
      const hide = isLoad && !runtimeReady;
      panel.classList.toggle('hidden', hide);
      panel.classList.toggle('active', !hide && panel.classList.contains('active'));
    });
    focusInspectorTab(runtimeReady ? 'load' : 'info');
    document.querySelectorAll('.lm-inspector-panel').forEach((panel) => {
      const panelId = panel.dataset.inspectorPanel;
      const isActive = runtimeReady ? panelId === 'load' : panelId === 'info';
      panel.classList.toggle('active', isActive);
    });
    syncInspectorLoadedState(null);
    syncInspectorReasoningVisibility(null);
  }

  async function applyModelSelection(model) {
    if (!model) return;
    await flushInspectorSave();
    inspectorDirty = false;
    inspectorPendingReload = false;
    inspectorBound = {
      serverId: model.server_id || '',
      modelKey: modelKeyFor(model),
      profile: model.profile,
      context_max: model.context_max,
      gpu_layers_max: model.gpu_layers_max,
      external: !!model.external,
    };
    fillInspectorInfo(model);
    renderInspectorSelectionState(true);
    syncInspectorReasoningVisibility(model);
    if (!model.external) {
      fillInspectorLoadSettings(getMergedLoadSettings(model));
    }
    syncInspectorLoadedState(model);
    if (model.server_id) {
      activeId = model.server_id;
      localStorage.setItem('dflashConsole.activeServerId', activeId);
    }
  }

  async function saveInspectorLoadSettings() {
    await flushInspectorSave();
  }

  function readLlamaSettingsFromForm() {
    return {
      load_settings: {
        gpu_layers: parseInt(document.getElementById('llamaSettingsGpuLayers')?.value || '99', 10),
        cpu_threads: parseInt(document.getElementById('llamaSettingsCpuThreads')?.value || '9', 10),
        eval_batch_size: parseInt(document.getElementById('llamaSettingsEvalBatch')?.value || '2048', 10),
        physical_batch_size: parseInt(document.getElementById('llamaSettingsPhysicalBatch')?.value || '512', 10),
        flash_attention: !!document.getElementById('llamaSettingsFlashAttention')?.checked,
        parallel_slots: parseInt(document.getElementById('llamaSettingsParallelSlots')?.value || '4', 10),
      },
      inference_settings: {
        temperature: parseFloat(document.getElementById('llamaSettingsTemperature')?.value || '0.7'),
        top_p: parseFloat(document.getElementById('llamaSettingsTopP')?.value || '0.9'),
        top_k: parseInt(document.getElementById('llamaSettingsTopK')?.value || '40', 10),
        repeat_penalty: parseFloat(document.getElementById('llamaSettingsRepeatPenalty')?.value || '1.1'),
        max_tokens: parseInt(document.getElementById('llamaSettingsMaxTokens')?.value || '4096', 10),
        reasoning_effort: document.getElementById('llamaSettingsReasoningEffort')?.value || 'auto',
      },
    };
  }

  function fillLlamaSettingsForm(server) {
    if (!server) return;
    const pick = document.getElementById('llamaSettingsPick');
    if (pick) {
      pick.innerHTML = allServers.map((s) =>
        `<option value="${escapeHtml(s.id)}"${s.id === (server.id || activeId) ? ' selected' : ''}>${escapeHtml(s.label || s.id)}</option>`,
      ).join('');
    }
    const load = server.load_settings || {};
    const infer = server.inference_settings || {};
    const gpuEl = document.getElementById('llamaSettingsGpuLayers');
    if (gpuEl) gpuEl.value = load.gpu_layers ?? 99;
    const cpuEl = document.getElementById('llamaSettingsCpuThreads');
    if (cpuEl) cpuEl.value = load.cpu_threads ?? 9;
    const evalEl = document.getElementById('llamaSettingsEvalBatch');
    if (evalEl) evalEl.value = load.eval_batch_size ?? 2048;
    const physEl = document.getElementById('llamaSettingsPhysicalBatch');
    if (physEl) physEl.value = load.physical_batch_size ?? 512;
    const flashEl = document.getElementById('llamaSettingsFlashAttention');
    if (flashEl) flashEl.checked = load.flash_attention !== false;
    const parallelEl = document.getElementById('llamaSettingsParallelSlots');
    if (parallelEl) parallelEl.value = load.parallel_slots ?? 4;
    const tempEl = document.getElementById('llamaSettingsTemperature');
    if (tempEl) tempEl.value = Number(infer.temperature ?? 0.7).toFixed(2);
    const topPEl = document.getElementById('llamaSettingsTopP');
    if (topPEl) topPEl.value = Number(infer.top_p ?? 0.9).toFixed(2);
    const topKEl = document.getElementById('llamaSettingsTopK');
    if (topKEl) topKEl.value = infer.top_k ?? 40;
    const repeatEl = document.getElementById('llamaSettingsRepeatPenalty');
    if (repeatEl) repeatEl.value = Number(infer.repeat_penalty ?? 1.1).toFixed(2);
    const maxTokensEl = document.getElementById('llamaSettingsMaxTokens');
    if (maxTokensEl) maxTokensEl.value = infer.max_tokens ?? 4096;
    const reasoningEl = document.getElementById('llamaSettingsReasoningEffort');
    if (reasoningEl) {
      reasoningEl.value = ['auto', 'none', 'low', 'medium', 'high', 'max'].includes(infer.reasoning_effort)
        ? infer.reasoning_effort
        : 'auto';
    }
  }

  function fillSettingsForm(server) {
    if (!server) return;
    const pick = document.getElementById('serverSettingsPick');
    if (pick) {
      pick.innerHTML = allServers.map((s) =>
        `<option value="${escapeHtml(s.id)}"${s.id === activeId ? ' selected' : ''}>${escapeHtml(s.label || s.id)}</option>`,
      ).join('');
    }
    document.getElementById('serverSettingsPort').value = server.port;
    document.getElementById('serverSettingsHost').value = server.host;
    document.getElementById('serverSettingsContext').value = server.context_size;
    const ctxMaxEl = document.getElementById('serverSettingsContextMax');
    if (ctxMaxEl) ctxMaxEl.value = server.context_max || server.context_size || 131072;
    document.getElementById('serverSettingsIdle').value = server.idle_unload_minutes;
    document.getElementById('serverSettingsProfile').value = server.profile;
    const gpuSel = document.getElementById('serverSettingsGpu');
    if (gpuSel) {
      gpuSel.innerHTML = '<option value="auto">Automatic</option>' + gpus
        .filter((g) => /^\d+$/.test(String(g.index)))
        .map((g) => (
          `<option value="${g.index}"${String(server.gpu_device) === String(g.index) ? ' selected' : ''}>${escapeHtml(g.display_name || g.name)}</option>`
        ))
        .join('');
    }
    fillInspectorLoadSettings(server);
    fillLlamaSettingsForm(server);
  }

  function renderAll() {
    syncPendingLoadsFeed();
    const server = activeServer();
    renderToolbar(server);
    renderCards();
    const selectedEntry = selectedLoadedEntry();
    if (!selectedEntry) {
      renderInspectorEmptyState();
      return;
    }

    const { server: selectedServer, row: selectedRow } = selectedEntry;
    const model = modelFromLoadedEntry(selectedServer, selectedRow);
    renderInspectorSelectionState(true);
    fillInspectorInfo(model);
    syncInspectorReasoningVisibility(model);
    if (!model.external && !inspectorDirty && !inspectorPendingReload && !inspectorFilling) {
      fillInspectorLoadSettings(selectedServer);
    }
    inspectorBound = {
      serverId: model.server_id || selectedServer.id || '',
      modelKey: modelKeyFor(model),
      profile: model.profile,
      context_max: model.context_max,
      gpu_layers_max: model.gpu_layers_max,
      external: !!model.external,
    };
    syncInspectorLoadedState(model);
  }

  async function clearLogs() {
    const server = activeServer();
    if (!server) return;
    try {
      await api(`/api/logs/${encodeURIComponent(server.id)}`, { method: 'DELETE' });
      renderLogs([]);
      logsFollowTail = true;
      toast('Engine log cleared');
    } catch (err) {
      toast(err.message, false);
    }
  }

  async function refreshLogs() {
    const server = activeServer();
    if (!server) return;
    if (server.id !== lastLogsServerId) {
      lastLogsServerId = server.id;
      logsFollowTail = true;
    }
    if (logsSourceId === 'engine') {
      const data = await api(`/api/logs/${encodeURIComponent(server.id)}?tail=${LOG_FETCH_TAIL}`);
      renderLogs(data.lines || []);
      return;
    }
    if (logsSourceId === 'journal') {
      const data = await api(`/api/diagnostics/bundle?tail=${LOG_FETCH_TAIL}`);
      renderLogs(data.journal_tail || []);
      return;
    }
    const data = await api(`/api/console/logs?tail=${LOG_FETCH_TAIL}&include_engines=${logsSourceId === 'all' ? 'true' : 'false'}`);
    if (logsSourceId === 'all') {
      const journal = await api(`/api/diagnostics/bundle?tail=120`).catch(() => ({}));
      renderLogs(flattenConsoleLogsPayload({ ...data, journal: journal.journal_tail || [] }, server.id));
      return;
    }
    renderLogs(flattenConsoleLogsPayload(data, server.id));
  }

  let catalogRefreshGen = 0;
  let catalogLoaded = false;
  let catalogRefreshInFlight = null;
  let catalogPartial = false;
  let catalogPartialRetryTimer = null;
  let catalogPartialRetryCount = 0;

  async function performCatalogRefresh({ force = false, shouldRender = true } = {}) {
    const gen = ++catalogRefreshGen;
    const modelPick = document.getElementById('serverModelPick');
    const settingsPick = document.getElementById('serverSettingsPick');
    const showLoading = force || !catalogLoaded;

    if (shouldRender && showLoading) {
      setSelectLoading(modelPick, true, 'Loading models…');
      if (settingsPick && !settingsPick.options.length) {
        setSelectLoading(settingsPick, true, 'Starting engines…');
      }
    }

    void captureConsoleBoot();

    try {
      const [profilesData, quickModelsData] = await Promise.all([
        api('/api/servers/profiles'),
        api('/api/models', { timeoutMs: 60000 }),
      ]);
      if (gen !== catalogRefreshGen) return;
      const profileAll = profilesData.all_servers || profilesData.servers || [];
      const profileEnabled = profilesData.servers || [];
      catalogModels = quickModelsData.models || [];
      catalogPartial = quickModelsData.partial === true;
      if (!catalogPartial) catalogPartialRetryCount = 0;
      catalogLoaded = true;
      if (!initialStatusSettled) {
        allServers = profileAll;
        servers = profileEnabled;
      } else {
        const known = new Set(allServers.map((row) => row.id));
        for (const row of profileAll) {
          if (row?.id && !known.has(row.id)) {
            allServers.push(row);
            known.add(row.id);
          }
        }
      }
      if (!activeId || !allServers.some((s) => s.id === activeId)) {
        activeId = profilesData.primary_server_id || servers[0]?.id || allServers[0]?.id || '';
        localStorage.setItem('dflashConsole.activeServerId', activeId);
      }
      if (shouldRender) {
        renderAll();
        if (showLoading) {
          setSelectLoading(modelPick, false);
          setSelectLoading(settingsPick, false);
        }
      }
    } catch (err) {
      if (gen !== catalogRefreshGen) return;
      if (shouldRender && showLoading) {
        setSelectLoading(modelPick, false);
        setSelectLoading(settingsPick, false);
        toast(err.message, false);
      }
    }

    schedulePartialCatalogRefresh();
  }

  async function refreshCatalog(options = {}) {
    if (catalogRefreshInFlight) return catalogRefreshInFlight;
    catalogRefreshInFlight = performCatalogRefresh(options).finally(() => {
      catalogRefreshInFlight = null;
    });
    return catalogRefreshInFlight;
  }

  function schedulePartialCatalogRefresh() {
    if (catalogPartialRetryTimer) {
      window.clearTimeout(catalogPartialRetryTimer);
      catalogPartialRetryTimer = null;
    }
    if (!catalogPartial) {
      catalogPartialRetryCount = 0;
      return;
    }
    catalogPartialRetryCount += 1;
    const delay = catalogPartialRetryCount > 10 ? 5000 : 900;
    catalogPartialRetryTimer = window.setTimeout(() => {
      catalogPartialRetryTimer = null;
      void refreshCatalog({ shouldRender: true });
    }, delay);
  }

  function mergeInferenceStats(serverId, stats) {
    if (!serverId || !stats || typeof stats !== 'object') return false;
    let changed = false;
    for (const list of [servers, allServers]) {
      const server = list.find((entry) => entry?.id === serverId);
      if (!server) continue;
      server.inference_stats = stats;
      if (Array.isArray(server.visible_cards)) {
        server.visible_cards = server.visible_cards.map((row) => ({
          ...row,
          inference_stats: stats,
        }));
      }
      changed = true;
    }
    return changed;
  }

  let inferenceStatsPollInFlight = false;

  async function refreshInferenceStats(shouldRender = true) {
    if (inferenceStatsPollInFlight) return;
    const targets = servers.filter((server) => (
      server?.id
      && server?.api_url
      && (
        server.status === 'loaded'
        || server?.loaded_models?.length
        || inferenceIsGenerating(server.inference_stats)
      )
    ));
    if (!targets.length) return;
    inferenceStatsPollInFlight = true;
    try {
      const results = await Promise.all(targets.map(async (server) => {
        try {
          const data = await api(`/api/servers/${encodeURIComponent(server.id)}/inference-stats`, {
            timeoutMs: 1500,
          });
          return { serverId: server.id, stats: data?.inference_stats };
        } catch {
          return null;
        }
      }));
      let changed = false;
      for (const result of results) {
        if (result?.stats) changed = mergeInferenceStats(result.serverId, result.stats) || changed;
      }
      if (changed && shouldRender) {
        renderCards();
        updateEnginePageNotice();
      }
    } finally {
      inferenceStatsPollInFlight = false;
    }
  }

  async function refreshStatus(
    shouldRender = true,
    { includeExternal, fresh = false } = {},
  ) {
    const onEngines = enginesViewActive();
    const includeExt = includeExternal ?? onEngines;
    const wantFresh = fresh === true;
    updateEnginePageNotice();
    try {
      const data = await api(serversStatusUrl(includeExt, wantFresh), {
        timeoutMs: wantFresh ? 0 : (includeExt ? 20000 : undefined),
      });
      if (!applyServersPayload(data, { mergeExternal: includeExt })) return;
      if (includeExt) {
        noteExternalScanError(data);
      }
      initialStatusSettled = true;
      syncActiveIdFromLiveState();
      if (shouldRender) {
        renderAll();
        updateEnginePageNotice();
        // Log retrieval can wait on a stopped or newly restarting listener.
        // Never hold the status poll (and first-paint startup state) behind it.
        if (!hasPendingEngineActions() && !anyServerGenerating()) {
          void refreshLogs().catch(() => {});
        }
      }
    } catch {
      /* keep last known state */
    }
  }

  async function refresh(shouldRender = true, options = {}) {
    void ensureTotalVram();
    const merged = {
      includeExternal: options.includeExternal ?? false,
      fresh: options.fresh === true,
      ...options,
    };
    if (!catalogLoaded) {
      void refreshCatalog({ shouldRender });
    }
    await refreshStatus(shouldRender, merged);
    reschedulePoll();
  }

  function sameExternalModel(entry, pid, modelName, appLabel) {
    if (Number(entry?.pid) === Number(pid)) return true;
    const name = String(modelName || '').trim().toLowerCase();
    const app = String(appLabel || '').trim().toLowerCase();
    if (!name || !app) return false;
    return String(entry?.model_name || entry?.title || '').trim().toLowerCase() === name
      && String(entry?.app_label || '').trim().toLowerCase() === app;
  }

  async function waitUntilExternalUnloaded(pid, { modelName = '', appLabel = '' } = {}) {
    const numericPid = Number(pid);
    for (let attempt = 0; attempt < 2; attempt += 1) {
      await refreshExternalGpuLoads(true, { force: true, fresh: true });
      if (!externalGpuLoads.some((entry) => sameExternalModel(entry, numericPid, modelName, appLabel))) {
        return true;
      }
      if (attempt === 0) {
        await new Promise((resolve) => window.setTimeout(resolve, 500));
      }
    }
    return false;
  }

  async function refreshAfterUnload() {
    await refreshExternalGpuLoads(true, { force: true, fresh: true });
    void refreshStatus(true, { includeExternal: true, fresh: true }).catch(() => {});
    reschedulePoll();
  }

  async function ensureTotalVram() {
    // Total VRAM across all GPUs, cached so the engine card VRAM% badge has a
    // denominator.  Refetch on each refresh is avoided; a null stays null.
    if (totalVramGb != null) return;
    try {
      const data = await api('/api/system-stats', { timeoutMs: 8000 });
      const gpusData = data?.gpus || [];
      const total = gpusData.reduce((sum, g) => sum + (Number(g.vram_total_gb ?? g.vram_gb) || 0), 0);
      if (total > 0) totalVramGb = total;
    } catch (_err) {
      /* keep null */
    }
  }

  async function pollTick() {
    if (pollInFlight) return;
    // A hidden or minimised window has nothing to repaint; skip the poll so an
    // idle Console does not keep the backend busy.
    if (document.hidden) return;
    pollInFlight = true;
    const view = document.body.dataset.activeView;
    const onEngines = view === 'server';
    externalPollCounter += 1;
    try {
      await refresh(onEngines, {
        // Keep the high-frequency status loop off the expensive external GPU
        // scan. External cards are refreshed independently below.
        includeExternal: false,
        fresh: false,
      });
      if (onEngines) {
        void refreshInferenceStats(true);
        if (consolePipelineActive()) {
          void refreshExternalGpuLoads(true);
        }
      }
    } finally {
      pollInFlight = false;
    }
    if (view === 'models' && window.DFlashModelsLive) {
      try {
        await window.DFlashModelsLive.refresh();
      } catch {
        /* ignore */
      }
    }
  }

  async function waitUntilModelLoaded(serverId, { maxAttempts = 180, onProgress } = {}) {
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      await refresh(true);
      const server = servers.find((s) => s.id === serverId);
      onProgress?.(server);
      if (server?.status === 'loaded') return server;
      if (server?.status === 'error') return server;
      if (server?.load_error || server?.boot_error) return server;
      if (
        server
        && !server.loaded_models?.length
        && !server.booting
        && server.status !== 'booting'
        && server.status !== 'running'
        && attempt > 2
      ) {
        return server;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 300));
    }
    return servers.find((s) => s.id === serverId) || null;
  }

  async function startActive() {
    const server = activeServer();
    if (!server || isServerBusy(server.id)) return;
    if (serverIsLive(server) && server.status !== 'stopped' && server.engine_on === true) {
      setRunningToggle(true);
      if (!consolePipelineActive()) {
        void rescanEngineCardsAfterPipelineWake();
      } else {
        externalPollEarliestMs = 0;
        void refreshExternalGpuLoads(true, { force: true, fresh: true });
      }
      void window.DFlashStatusFeed?.refresh?.();
      toast('Engine is already running');
      return;
    }
    setServerAction(server.id, 'starting');
    updateEnginePageNotice();
    window.DFlashStatusFeed?.setTransient(`Starting engine ${server.label || server.id}…`, {
      secondary: `Port :${server.port}`,
      ttlMs: 120000,
    });
    renderAll();
    try {
      await api(`/api/servers/${encodeURIComponent(server.id)}/listen`, { method: 'POST' });
      toast('Engine started');
      window.DFlashStatusFeed?.note('Engine listening', `Port :${server.port} · no model loaded yet`);
      void rescanEngineCardsAfterPipelineWake();
      void window.DFlashStatusFeed?.refresh?.();
    } catch (err) {
      toast(err.message, false);
    } finally {
      setServerAction(server.id, null);
      renderAll();
    }
  }

  function serverLooksIdle(server) {
    return !!(server && !server.loaded_models?.length && !server.booting && server.status !== 'booting' && server.status !== 'loaded');
  }

  function withoutLoadedCards(server) {
    if (!server) return server;
    return {
      ...server,
      status: server.status === 'loaded' ? 'running' : server.status,
      loaded_models: [],
      visible_cards: [],
      loaded: false,
      listener_vram_gb: null,
    };
  }

  const forcedIdleUntil = new Map();

  function dropUnloadedServer(serverId) {
    forcedIdleUntil.set(serverId, Date.now() + 12000);
    const apply = (list) => (list || []).map((server) => (
      server?.id === serverId ? withoutLoadedCards(server) : server
    ));
    servers = apply(servers);
    allServers = apply(allServers);
  }

  function keepEjectingCardContent(nextServers) {
    return (nextServers || []).map((server) => {
      if (!server?.id) return server;
      const idleUntil = forcedIdleUntil.get(server.id);
      if (idleUntil) {
        if (Date.now() > idleUntil || serverLooksIdle(server)) forcedIdleUntil.delete(server.id);
        else return withoutLoadedCards(server);
      }
      if (getServerAction(server.id) !== 'ejecting') return server;
      const prev = servers.find((entry) => entry.id === server.id) || server;
      return {
        ...server,
        label: server.label || prev.label,
        display_name: server.display_name || prev.display_name,
        display_name_full: server.display_name_full || prev.display_name_full,
        visible_cards: (Array.isArray(prev.visible_cards) && prev.visible_cards.length)
          ? prev.visible_cards
          : server.visible_cards,
      };
    });
  }

  async function waitUntilServerIdle(serverId, maxAttempts = 40) {
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      try {
        const data = await api('/api/servers?include_external=0', { timeoutMs: 15000 });
        if (!noteStatusSnapshot(data)) {
          servers = keepEjectingCardContent(data.servers || []);
          allServers = data.all_servers || servers;
        }
        const server = servers.find((s) => s.id === serverId);
        if (serverLooksIdle(server)) return server;
      } catch {
        /* A slow status poll must not cancel the unload or blank the card. */
      }
      await new Promise((resolve) => window.setTimeout(resolve, 400));
    }
    return null;
  }

  function dflashRepairDetail(error) {
    const detail = error?.apiDetail;
    if (detail?.repair) return detail;
    if (detail?.detail?.repair) return detail.detail;
    return null;
  }

  async function openDflashRepair(error, model, serverId) {
    const detail = dflashRepairDetail(error);
    if (!detail?.repair) return false;
    const repair = detail.repair;
    const action = String(repair.action || '').toLowerCase();
    if (action === 'update_engine') {
      const message = detail.message || detail.update?.engine?.message || 'Update the bundled llama-server before loading this DFlash2 stack.';
      toast(message, false);
      window.DFlashStatusFeed?.note('DFlash engine update required', message);
      return true;
    }
    const targetPath = repair.target_path || detail.target_path || model?.path || '';
    const targetLabel = model?.label || model?.filename || targetPath.split(/[/\\]/).pop() || 'DFlash target';
    const currentDraftPath = repair.current_draft_path || '';
    const retry = async (attached) => {
      await executeModelLoad(
        model,
        serverId || attached?.server_id || attached?.server?.id,
        { skipLoadPlanCheck: true },
      );
    };
    if (serverId && targetPath && window.DFlashStackWizard?.openReplaceDraft) {
      await window.DFlashStackWizard.openReplaceDraft({
        serverId,
        targetPath,
        targetLabel,
        currentDraftPath,
        currentDraftLabel: currentDraftPath.split(/[/\\]/).pop() || '',
        label: targetLabel,
        onAttached: retry,
      });
      window.DFlashStatusFeed?.note('DFlash draft required', 'Choose or download the matching accelerator');
      return true;
    }
    if (targetPath && window.DFlashStackWizard?.open) {
      await window.DFlashStackWizard.open({
        targetPath,
        targetLabel,
        allowHfAccelerator: true,
        onAttached: retry,
      });
      window.DFlashStatusFeed?.note('DFlash draft required', 'Choose or download the matching accelerator');
      return true;
    }
    toast(detail.message || 'Choose a target and matching DFlash accelerator in the stack wizard.', false);
    return true;
  }

  async function ensureServerArmed(serverId) {
    if (!serverId) return;
    const server = allServers.find((s) => s.id === serverId)
      || servers.find((s) => s.id === serverId);
    if (server?.engine_on === true && serverIsLive(server)) return;
    const label = server?.label || serverId;
    window.DFlashStatusFeed?.setTransient(`Starting ${label}…`, {
      secondary: 'Bringing the engine listener online',
      ttlMs: 180000,
    });
    await api(`/api/servers/${encodeURIComponent(serverId)}/listen`, { method: 'POST', timeoutMs: 0 });
    pipelineStandby = false;
    try {
      await refreshStatus(false, { includeExternal: false, fresh: false });
    } catch {
      /* keep going — load will surface errors */
    }
  }

  async function executeModelLoad(model, forceServerId, options = {}) {
    const onProgress = options.onProgress;
    const serverId = forceServerId || model.server_id || activeServer()?.id;
    if (!serverId) {
      toast('Select an engine first', false);
      return;
    }
    const label = model.label || model.id;
    const liveServer = findLiveServerForModel(model);
    if (liveServer) {
      clearPendingLoadCard(serverId);
      if (liveServer.acceleration_expected && liveServer.draft_loaded !== true) {
        await openDflashRepair({
          apiDetail: {
            message: 'This DFlash profile is loaded without a verifiable draft accelerator.',
            repair: {
              action: 'attach_draft',
              server_id: serverId,
              target_path: model.path || liveServer.target_path || '',
              current_draft_path: '',
            },
          },
        }, model, serverId);
        return false;
      }
      toast('Model already loaded');
      window.DFlashStatusFeed?.note(`${label} ready`, `Port :${liveServer.port || '—'}`);
      return true;
    }
    if (!pendingLoads.has(serverId)) {
      beginPendingLoadCard(serverId, model);
    }
    window.DFlashStatusFeed?.setTransient(`Loading ${label}…`, {
      secondary: 'Reading target and draft weights into GPU',
      ttlMs: 120000,
    });
    let completed = false;
    try {
      await ensureServerArmed(serverId);
      await saveInspectorLoadSettings();
      const body = {};
      const gpuDevice = String(options.gpuDevice ?? model.gpu_device ?? '').trim();
      if (gpuDevice) body.gpu_device = gpuDevice;
      if (shouldSendModelPath(model, serverId)) {
        body.model_path = model.path;
        const loadId = catalogLoadModelId(model);
        if (loadId) body.model_id = loadId;
      }
      const result = await api(`/api/servers/${encodeURIComponent(serverId)}/load`, {
        method: 'POST',
        body: Object.keys(body).length ? JSON.stringify(body) : undefined,
      });
      if (result?.memory_warning) {
        toast(result.memory_warning);
        window.DFlashStatusFeed?.note(result.memory_warning, label);
      }
      if (result?.already_loaded) {
        toast('Model already loaded');
        window.DFlashStatusFeed?.note(`${label} ready`, `Port :${result.port || '—'}`);
        completed = true;
      } else if (result?.loaded) {
        const loaded = await waitUntilModelLoaded(serverId, { onProgress });
        if (loaded?.status === 'loaded' || loaded?.loaded_models?.length) {
          toast('Model loaded');
          window.DFlashStatusFeed?.note(`${label} ready`, `Port :${loaded?.port || result.port || '—'}`);
          clearInspectorPendingReload();
          completed = true;
        } else if (loaded?.status === 'error') {
          const message = loaded.boot_error || loaded.load_error || 'Model load failed. Check the engine log.';
          toast(message, false);
          window.DFlashStatusFeed?.note('Load failed', message);
        } else if (loaded && !loaded.loaded_models?.length) {
          const message = loaded.load_error
            || 'Model load did not complete. Check the engine log and try again.';
          toast(message, false);
          window.DFlashStatusFeed?.note('Load did not complete', message);
        }
      } else {
        const message = result?.error
          || 'Model load did not complete. Check the engine log and try again.';
        toast(message, false);
        window.DFlashStatusFeed?.note('Load did not complete', message);
      }
    } catch (err) {
      if (await openDflashRepair(err, model, serverId)) {
        completed = false;
      } else {
        toast(err.message || 'Model load failed', false);
        window.DFlashStatusFeed?.note('Load failed', err.message || label);
      }
    } finally {
      if (!completed) clearPendingLoadCard(serverId);
      resetEngineModelPicker();
      renderAll();
      // Never await includeExternal here — that scan can take 60–90s and left
      // Models-tab LOADING... stuck long after weights were already live.
      void refreshExternalGpuLoads(true);
      void refreshStatus(true, { includeExternal: false, fresh: false }).catch(() => {});
      reschedulePoll();
    }
    return completed;
  }

  async function loadSelectedModel(model) {
    const serverId = model?.server_id || activeServer()?.id;
    if (!serverId) {
      toast('Select an engine first', false);
      return;
    }
    if (!canLoadModel(model)) {
      if (isServerBusy(serverId)) toast('This engine is already busy', false);
      else toast('This engine is not ready to load yet. Turn it on or pick another profile.', false);
      return;
    }
    await applyModelSelection(model);
    activeId = serverId;
    localStorage.setItem('dflashConsole.activeServerId', activeId);
    ensureInspectorVisible();
    focusInspectorTab('load');
    return executeModelLoad({ ...model, server_id: model.server_id || '' });
  }

  async function importExternalModelToConsole(btn) {
    const path = btn?.getAttribute?.('data-path');
    if (!path) return;
    const card = btn.closest('.lm-model-card');
    const pid = card ? Number(card.getAttribute('data-external-pid') || 0) : 0;
    const row = pid ? externalGpuLoads.find((entry) => Number(entry.pid) === pid) : null;
    const result = await window.DFlashModelsLive?.importModelWithWizard?.({
      path,
      name: String(path).split(/[\\/]/).pop() || '',
      unload: row
        ? { pid, api_url: row.api_url || '', model_id: row.model_id || '' }
        : null,
    });
    if (result && !result.canceled) {
      await refresh(true, { fresh: true });
    }
  }

  function handleEngineCardPointerAction(event) {
    const target = event.target?.closest?.('[data-action]');
    if (!target || !event.currentTarget?.contains?.(target)) return;
    if (target.matches('select[data-action="gpu-device-pick"]')) {
      event.stopPropagation();
      return;
    }
    const action = target.getAttribute('data-action');
    if (!['eject', 'stop', 'cancel-load', 'launcher-load', 'copy-to-console', 'get-matching-draft'].includes(action)) return;
    event.stopPropagation();
    event.preventDefault();

    const card = target.closest('[data-server-id]');
    if (action === 'launcher-load') {
      const serverId = card?.getAttribute('data-server-id');
      if (serverId) void loadLauncher(serverId);
      return;
    }
    if (action === 'get-matching-draft') {
      const entry = entryForCard(card);
      if (entry) void getMatchingDraftForCard(entry.server, entry.row);
      return;
    }
    if (action === 'eject') {
      const pid = card?.getAttribute('data-external-pid');
      if (pid) void ejectExternalLoad(Number(pid));
      else {
        const serverId = card?.getAttribute('data-server-id');
        if (serverId) void ejectServer(serverId);
      }
      return;
    }
    if (action === 'stop' || action === 'cancel-load') {
      const serverId = card?.getAttribute('data-server-id');
      if (serverId) void stopServer(serverId);
      return;
    }
    if (action === 'copy-to-console') {
      void importExternalModelToConsole(target);
    }
  }

  function bindEngineCardActions() {
    const wrap = document.getElementById('serverModelCards');
    if (!wrap || wrap.dataset.cardActionsBound === '1') return;
    wrap.dataset.cardActionsBound = '1';
    wrap.addEventListener('pointerdown', handleEngineCardPointerAction);
  }

  function bindEngineGpuPickers(wrap) {
    if (!wrap) return;
    wrap.querySelectorAll('select[data-action="gpu-device-pick"]').forEach((pick) => {
      if (pick.dataset.gpuBound === '1') return;
      pick.dataset.gpuBound = '1';
      pick.addEventListener('click', (event) => event.stopPropagation());
      pick.addEventListener('change', async (event) => {
        event.stopPropagation();
        const serverId = pick.dataset.gpuServerId || '';
        if (!serverId) return;
        try {
          await api(`/api/servers/${encodeURIComponent(serverId)}`, {
            method: 'PATCH',
            body: JSON.stringify({ gpu_device: pick.value || 'auto' }),
          });
          toast(pick.value === 'auto'
            ? 'Engine GPU set to Automatic'
            : `Engine GPU pinned to GPU ${pick.value}`);
          await refresh(true, { fresh: true, includeExternal: false });
        } catch (err) {
          toast(err.message || 'Could not save the GPU selection', false);
        }
      });
    });
  }

  function bindEngineSlotsPickers(wrap) {
    if (!wrap) return;
    wrap.querySelectorAll('select[data-action="slots-pick"]').forEach((pick) => {
      if (pick.dataset.slotsBound === '1') return;
      pick.dataset.slotsBound = '1';
      pick.addEventListener('click', (event) => event.stopPropagation());
      pick.addEventListener('change', async (event) => {
        event.stopPropagation();
        const serverId = pick.dataset.slotsServerId || '';
        if (!serverId) return;
        const slots = parseInt(pick.value || '4', 10);
        const card = pick.closest('.lm-model-card');
        const loaded = !!card?.classList.contains('ready');
        try {
          await api(`/api/servers/${encodeURIComponent(serverId)}`, {
            method: 'PATCH',
            body: JSON.stringify({ parallel_slots: slots }),
          });
          toast(`${slots} slot${slots === 1 ? '' : 's'} saved for this engine`);
          if (loaded) {
            const confirmFn = window.DFlashModelsLive?.openConfirmDialog;
            const reload = confirmFn
              ? await confirmFn({
                kicker: 'Slots changed',
                title: `Reload with ${slots} slot${slots === 1 ? '' : 's'}?`,
                message: 'The model is loaded with the previous slot count. Reload it now to apply the new number of parallel slots.',
                confirmLabel: 'Reload now',
              })
              : window.confirm(`Reload the model with ${slots} slot${slots === 1 ? '' : 's'}?`);
            if (reload) {
              window.DFlashStatusFeed?.setTransient(`Reloading with ${slots} slot${slots === 1 ? '' : 's'}…`, { ttlMs: 120000 });
              await api(`/api/servers/${encodeURIComponent(serverId)}/reload`, { method: 'POST' });
              toast('Reloading the model with the new slot count');
            }
          }
          await refresh(true, { fresh: true, includeExternal: false });
        } catch (err) {
          toast(err.message || 'Could not save the slot count', false);
        }
      });
    });
  }

  async function waitForLauncherLoaded(launcherId, targetSlots, onProgress) {
    const launcherName = launcherRuntimeName(launcherId, launcherRowForServer(launcherId));
    // Colibri streams a 100 GB MoE from disk and fills its expert tier first.
    const deadline = Date.now() + (launcherName === 'Colibri' ? 900000 : 240000);
    while (Date.now() < deadline) {
      let payload = null;
      try {
        payload = await api('/api/external/launchers', { timeoutMs: 10000 });
      } catch {
        payload = null;
      }
      const entry = (payload?.launchers || []).find(
        (row) => String(row?.id || '').toLowerCase() === String(launcherId).toLowerCase(),
      );
      if (entry) {
        const activeSlots = Math.max(1, Number(entry.parallel) || 1);
        if (entry.loaded && activeSlots === Number(targetSlots)) return entry;
        if (entry.loaded) {
          onProgress({
            phase: 'starting',
            label: `Starting ${launcherName}`,
            action_label: 'Starting…',
            detail: `The engine answers with ${activeSlots} slot${activeSlots === 1 ? '' : 's'}; waiting for ${targetSlots}.`,
          });
        } else if (entry.starting && !entry.running) {
          onProgress({
            phase: 'starting',
            label: `Starting ${launcherName}`,
            action_label: 'Starting…',
            detail: `The engine process is starting with ${targetSlots} slot${Number(targetSlots) === 1 ? '' : 's'}; waiting for it to answer…`,
          });
        } else if (entry.running) {
          onProgress({
            phase: 'loading',
            label: `Loading ${launcherName}`,
            action_label: 'Loading…',
            detail: `Engine is running; waiting for the model with ${targetSlots} slot${Number(targetSlots) === 1 ? '' : 's'} to become ready.`,
          });
        } else {
          onProgress({
            phase: 'restarting',
            label: `Restarting ${launcherName}`,
            action_label: 'Restarting…',
            detail: 'Waiting for the old engine to stop before starting the new one.',
          });
        }
      } else {
        // Keep the elapsed time moving even when the launcher endpoint is
        // briefly busy while the old process goes away.
        onProgress({});
      }
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
    }
    throw new Error(`${launcherName} did not finish loading in time; refresh the Engines page to check again.`);
  }

  async function restartLauncherWithSlots(launcherId, slots) {
    if (!launcherId || isServerBusy(launcherId)) return;
    const slotText = `${slots} slot${Number(slots) === 1 ? '' : 's'}`;
    const row = externalGpuLoads.find((entry) => String(entry?.launcher_id || '') === String(launcherId));
    const wasStopped = row?.card_state === 'stopped';
    const launcherName = launcherRuntimeName(launcherId, row);
    const label = wasStopped ? `Starting ${launcherName}` : `Restarting ${launcherName}`;
    const startedAt = Date.now();
    const applyJob = (patch) => {
      const current = launcherRestartJobs.get(launcherId);
      if (current) launcherRestartJobs.set(launcherId, { ...current, ...patch });
      renderAll();
    };
    launcherRestartJobs.set(launcherId, {
      target_slots: slots,
      started_at: startedAt,
      phase: 'restarting',
      label,
      action_label: wasStopped ? 'Starting…' : 'Restarting…',
      detail: wasStopped
        ? `Starting the engine with ${slotText}…`
        : `Stopping the old engine before applying ${slotText}…`,
    });
    setServerAction(launcherId, 'launcher-restarting');
    renderAll();
    try {
      const started = await api(`/api/external/launchers/${encodeURIComponent(launcherId)}/load?wait=false`, {
        method: 'POST',
        body: JSON.stringify({ parallel: slots }),
        // wait=false returns after the old process stops and the new one is
        // spawned; it must not turn into an unbounded request.
        timeoutMs: 60000,
      });
      if (!started?.success) throw new Error(started?.error || 'Could not start the launcher');
      applyJob({
        phase: 'starting',
        label: `Starting ${launcherName}`,
        action_label: 'Starting…',
        detail: `The new engine process is starting with ${slotText}; waiting for it to answer…`,
      });
      await waitForLauncherLoaded(launcherId, slots, applyJob);
      toast(`${slotText} active on ${launcherId}`);
    } catch (err) {
      toast(err.message || 'Could not change the slot count', false);
    } finally {
      clearLauncherRestartJob(launcherId);
      setServerAction(launcherId, null);
      renderAll();
      void refreshAfterUnload();
    }
  }

  async function loadLauncher(launcherId) {
    if (!launcherId || isServerBusy(launcherId)) return;
    const row = externalGpuLoads.find((entry) => String(entry?.launcher_id || '') === String(launcherId));
    await restartLauncherWithSlots(launcherId, Math.max(1, Number(row?.parallel_slots) || 1));
  }

  function bindLauncherSlotsPickers(wrap) {
    if (!wrap) return;
    wrap.querySelectorAll('select[data-action="launcher-slots-pick"]').forEach((pick) => {
      if (pick.dataset.launcherSlotsBound === '1') return;
      pick.dataset.launcherSlotsBound = '1';
      pick.addEventListener('click', (event) => event.stopPropagation());
      pick.addEventListener('change', async (event) => {
        event.stopPropagation();
        const launcherId = pick.dataset.launcherId || '';
        if (!launcherId || isServerBusy(launcherId)) return;
        const slots = parseInt(pick.value || '1', 10);
        await restartLauncherWithSlots(launcherId, slots);
      });
    });
  }

  async function ejectExternalLoad(pid) {
    if (!pid || Number.isNaN(pid)) return;
    const key = `external-${pid}`;
    if (isServerBusy(key)) {
      toast('Unload already in progress', true);
      return;
    }
    const row = externalGpuLoads.find((entry) => Number(entry.pid) === Number(pid));
    const label = row?.title || row?.app_label || `PID ${pid}`;
    const modelName = row?.model_name || row?.title || '';
    const appLabel = row?.app_label || '';
    setServerAction(key, 'ejecting');
    window.DFlashStatusFeed?.setTransient(`Stopping ${label}…`, {
      secondary: row?.app_label ? `External · ${row.app_label}` : 'External GPU process',
      ttlMs: 120000,
    });
    renderAll();
    let removed = false;
    try {
      const body = {};
      if (row?.api_url) body.api_url = row.api_url;
      if (row?.model_id) body.model_id = row.model_id;
      await api(`/api/gpu/processes/${encodeURIComponent(pid)}/unload`, {
        method: 'POST',
        body: Object.keys(body).length ? JSON.stringify(body) : undefined,
        timeoutMs: 0,
      });
      externalGpuLoads = externalGpuLoads.filter((entry) => Number(entry.pid) !== Number(pid));
      suppressExternalEmptyDebounce = true;
      removed = true;
      renderAll();
      const stayedGone = await waitUntilExternalUnloaded(pid, { modelName, appLabel });
      if (stayedGone || removed) {
        if (selectedLoadedKey === key) clearLoadedCardSelection();
        toast('External model unloaded');
      } else if (externalGpuLoads.some((entry) => sameExternalModel(entry, pid, modelName, appLabel))) {
        toast('Unload sent — the other app loaded it again', true);
      } else {
        toast('Unload sent — still releasing GPU memory', true);
      }
    } catch (err) {
      toast(err.message, false);
    } finally {
      suppressExternalEmptyDebounce = false;
      setServerAction(key, null);
      renderAll();
      void refreshAfterUnload();
    }
  }

  async function ejectServer(serverId) {
    if (!serverId) return;
    if (isServerBusy(serverId)) {
      toast('Unload already in progress', true);
      return;
    }
    window.DFlashSelectTheme?.closeAllMenus?.();
    const launcherRow = externalGpuLoads.find((row) => (
      row?.console_engine === true
      && String(row?.launcher_id || '') === String(serverId)
    ));
    if (launcherRow) {
      setServerAction(serverId, 'ejecting');
      renderAll();
      try {
        await api(`/api/external/launchers/${encodeURIComponent(serverId)}/unload`, {
          method: 'POST',
          timeoutMs: 0,
        });
        toast(`${launcherRow.title || launcherRow.app_label || 'Engine'} unloaded`);
      } catch (err) {
        toast(err.message, false);
      } finally {
        setServerAction(serverId, null);
        renderAll();
        void refreshAfterUnload();
      }
      return true;
    }
    const primary = servers.find((s) => s.id === serverId) || allServers.find((s) => s.id === serverId);
    const cards = primary ? loadedRowsForServer(primary) : [];
    const targetPath = entryTargetPath(primary, cards[0] || {});
    const duplicateIds = serversSharingTarget(targetPath).filter((id) => id !== serverId);
    const unloadIds = [serverId, ...duplicateIds];
    setServerAction(serverId, 'ejecting');
    const label = primary?.display_name_full || primary?.display_name || primary?.label || serverId;
    window.DFlashStatusFeed?.setTransient(`Unloading ${label}…`, { ttlMs: 30000 });
    renderAll();
    let unloaded = false;
    let stillReleasing = false;
    try {
      for (const id of unloadIds) {
        setServerAction(id, 'ejecting');
        renderAll();
        await api(`/api/servers/${encodeURIComponent(id)}/unload`, { method: 'POST', timeoutMs: 0 });
        const idle = await waitUntilServerIdle(id);
        if (!idle) {
          stillReleasing = true;
          continue;
        }
        dropUnloadedServer(id);
        setServerAction(id, null);
        renderAll();
        unloaded = true;
      }
      if (stillReleasing) toast('Unload sent — still releasing the model', true);
      else toast(duplicateIds.length ? 'Duplicate model copies unloaded' : 'Model unloaded');
      activeId = serverId;
      localStorage.setItem('dflashConsole.activeServerId', activeId);
      await refreshLogs();
    } catch (err) {
      toast(err.message, false);
    } finally {
      unloadIds.forEach((id) => setServerAction(id, null));
      if (inspectorBound?.serverId === serverId) clearInspectorPendingReload();
      renderAll();
      void refreshAfterUnload();
    }
    return unloaded;
  }

  async function ejectActive() {
    const server = activeServer();
    if (!server) return;
    await ejectServer(server.id);
  }

  async function stopServer(serverId) {
    if (!serverId || isServerBusy(serverId)) return;
    const launcherRow = externalGpuLoads.find((row) => (
      row?.console_engine === true
      && String(row?.launcher_id || '') === String(serverId)
    ));
    if (launcherRow) {
      await ejectServer(serverId);
      return;
    }
    setServerAction(serverId, 'stopping');
    const label = allServers.find((s) => s.id === serverId)?.label || serverId;
    window.DFlashStatusFeed?.setTransient(`Stopping ${label}…`, { ttlMs: 30000 });
    renderAll();
    try {
      await api(`/api/servers/${encodeURIComponent(serverId)}/stop`, { method: 'POST' });
      toast('Server stopped');
      pendingLoads.delete(serverId);
      clearStandbyGpuSnapshots();
      await refresh(true, { fresh: true });
    } catch (err) {
      toast(err.message, false);
    } finally {
      setServerAction(serverId, null);
      renderAll();
    }
  }

  async function stopActive() {
    const server = activeServer();
    if (!server) return;
    await stopServer(server.id);
  }

  async function saveGatewaySettings() {
    const server = activeServer();
    if (!server) return;
    const patch = {
      port: parseInt(document.getElementById('serverSettingsPort').value, 10),
      host: document.getElementById('serverSettingsHost').value.trim(),
      context_size: parseInt(document.getElementById('serverSettingsContext').value, 10),
      context_max: parseInt(document.getElementById('serverSettingsContextMax')?.value || '131072', 10),
      idle_unload_minutes: parseInt(document.getElementById('serverSettingsIdle').value, 10),
      gpu_device: document.getElementById('serverSettingsGpu').value,
      profile: document.getElementById('serverSettingsProfile').value,
      ...readLlamaSettingsFromForm(),
    };
    await api(`/api/servers/${encodeURIComponent(server.id)}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    });
    window.DFlashStatusFeed?.note('Engine settings saved');
    await refresh();
  }

  async function saveSettings() {
    await saveGatewaySettings();
    toast('Engine settings saved');
  }

  function startPolling() {
    reschedulePoll();
    if (!inferenceStatsTimer) {
      inferenceStatsTimer = window.setInterval(() => {
        if (document.hidden || !enginesViewActive()) return;
        void refreshInferenceStats(true);
      }, LIVE_STATS_INTERVAL_MS);
    }
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState !== 'visible') return;
      void window.DFlashSysbarLive?.refresh?.();
      void pollTick();
      if (!enginesViewActive()) return;
      // Wake up with the local snapshot first. A fresh external GPU scan here
      // can hold the shared status lock and make a newly opened window look
      // stuck for tens of seconds.
      void refresh(true, { includeExternal: false, fresh: false });
    });
  }

  function bind() {
    bindEngineCardActions();
    window.DFlashRuntimeSteppers?.bindInspectorSteppers?.();

    const autoSaveIds = [
      'inspectorContext', 'inspectorContextMax', 'inspectorGpuLayers', 'inspectorCpuThreads', 'inspectorEvalBatch',
      'inspectorPhysicalBatch', 'inspectorFlashAttention', 'inspectorParallelSlots', 'inspectorTemperature', 'inspectorTopP',
      'inspectorTopK', 'inspectorRepeatPenalty', 'inspectorMaxTokens', 'inspectorReasoningEffort',
    ];
    autoSaveIds.forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      const isSelect = el.tagName === 'SELECT';
      const eventName = (el.type === 'checkbox' || isSelect) ? 'change' : 'input';
      el.addEventListener(eventName, scheduleInspectorAutoSave);
      if (el.type === 'number') {
        el.addEventListener('change', scheduleInspectorAutoSave);
      }
    });
    document.getElementById('inspectorContextMax')?.addEventListener('input', () => {
      syncInspectorContextCaps();
    });

    document.getElementById('serverRunningToggle')?.addEventListener('change', (e) => {
      if (suppressRunningToggle) return;
      if (e.target.checked) void startActive();
      else void stopActive();
    });
    document.getElementById('serverModelLoadBtn')?.addEventListener('click', () => void loadPickedModel());
    document.getElementById('inspectorReloadBtn')?.addEventListener('click', () => void reloadInspectorModel());
    document.getElementById('serverModelPick')?.addEventListener('change', () => {
      void onEngineModelPickChange();
    });
    window.addEventListener('dflash-load-engine', () => {
      renderEngineModelPicker();
      if (!catalogLoaded || catalogModels.length < 8) {
        void refreshCatalog({ force: false, shouldRender: true });
      }
    });
    // A pin changed in the OTHER client (Electron window vs browser tab):
    // re-sort the cards so the shared order shows immediately.
    window.addEventListener('dflash:ui-state', (event) => {
      const scopes = event?.detail?.scopes || [];
      if (scopes.length && !scopes.includes('engines')) return;
      if (enginesViewActive()) renderCards();
    });
    document.getElementById('serverSourcePick')?.addEventListener('change', () => {
      clearLoadedCardSelection();
      renderInspectorEmptyState();
      selectedModelKey = '';
      localStorage.removeItem('dflashConsole.selectedModelKey');
      renderEngineModelPicker();
    });
    document.getElementById('serverCopyUrl')?.addEventListener('click', () => {
      const url = document.getElementById('serverReachableUrl')?.textContent;
      if (url && url !== '—') navigator.clipboard.writeText(url).then(() => toast('URL copied'));
    });
    document.getElementById('serverCopyWebAddress')?.addEventListener('click', () => {
      const url = `${window.location.protocol}//${window.location.host}/`;
      navigator.clipboard.writeText(url).then(() => toast('Web address copied'));
    });
    document.getElementById('serverLogsRefresh')?.addEventListener('click', () => void refreshLogs().catch((e) => toast(e.message, false)));
    document.getElementById('serverLogsCopy')?.addEventListener('click', () => void copyVisibleLogs());
    document.getElementById('serverLogsClear')?.addEventListener('click', () => void clearLogs());
    bindLogsFilterDropdown();
    bindLogsSourceDropdown();

    document.getElementById('engineCardsFilterBtn')?.addEventListener('click', () => {
      cycleEngineCardsFilter();
    });
    document.getElementById('engineCardsRefreshBtn')?.addEventListener('click', () => {
      void manualRefreshEngineCards();
    });
    document.getElementById('dfUiRefreshBtn')?.addEventListener('click', (event) => {
      void manualRefreshInterface(event.currentTarget);
    });

    document.getElementById('serverSettingsPick')?.addEventListener('change', (e) => {
      clearLoadedCardSelection();
      renderInspectorEmptyState();
      activeId = e.target.value;
      localStorage.setItem('dflashConsole.activeServerId', activeId);
      const server = allServers.find((s) => s.id === activeId) || activeServer();
      fillSettingsForm(server);
      const llamaPick = document.getElementById('llamaSettingsPick');
      if (llamaPick) llamaPick.value = activeId;
      void refresh();
    });

    document.getElementById('llamaSettingsPick')?.addEventListener('change', (e) => {
      activeId = e.target.value;
      localStorage.setItem('dflashConsole.activeServerId', activeId);
      const server = allServers.find((s) => s.id === activeId) || activeServer();
      fillSettingsForm(server);
      const enginePick = document.getElementById('serverSettingsPick');
      if (enginePick) enginePick.value = activeId;
      void refresh();
    });

    document.addEventListener('click', hideCardContextMenu);
    document.addEventListener('scroll', hideCardContextMenu, true);
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') hideCardContextMenu();
    });
  }

  async function loadModelOnServer(serverId, model, options = {}) {
    if (!serverId || !model) {
      toast('Select an engine and model', false);
      return false;
    }
    if (isServerBusy(serverId)) {
      toast('This engine is already busy', false);
      return false;
    }
    const server = allServers.find((s) => s.id === serverId) || servers.find((s) => s.id === serverId);
    if (server?.status === 'booting' || server?.booting) {
      toast('Engine is still booting', false);
      return false;
    }
    if (!findLiveServerForModel(model) && !pendingLoads.has(serverId)) {
      beginPendingLoadCard(serverId, model);
    }
    const gpuDevice = String(options.gpuDevice ?? model.gpu_device ?? '').trim() || 'auto';
    const payload = { ...model, gpu_device: gpuDevice };
    if (shouldSendModelPath(payload, serverId)) {
      payload.server_id = '';
    } else if (payload.server_id !== serverId) {
      payload.server_id = '';
    }
    if (!payload.server_id && !payload.path) {
      clearPendingLoadCard(serverId);
      toast('This model cannot be loaded', false);
      return false;
    }
    if (!options.skipLoadPlanCheck) {
      const plan = await fetchLoadPlan(payload, serverId, gpuDevice);
      if (plan?.level === 'already_loaded') {
        clearPendingLoadCard(serverId);
        toast(plan.message || 'Model already loaded');
        const label = payload.label || payload.id || 'Model';
        window.DFlashStatusFeed?.note(`${label} ready`, plan.port ? `Port :${plan.port}` : 'ready');
        return true;
      }
      if (plan?.level === 'repair_required') {
        clearPendingLoadCard(serverId);
        await openDflashRepair({ apiDetail: plan }, payload, serverId);
        return false;
      }
      if (plan?.level === 'block') {
        clearPendingLoadCard(serverId);
        toast(plan.message || 'This model does not fit the current GPU memory.', false);
        return false;
      }
    }
    return executeModelLoad(payload, serverId, { ...options, gpuDevice });
  }

  async function onEnginesViewEnter() {
    reschedulePoll();
    externalPollEarliestMs = 0;
    try {
      await refreshStatus(true, { includeExternal: false, fresh: false });
    } catch {
      /* keep last known state */
    }
    try {
      await window.DFlashStatusFeed?.refresh?.();
    } catch {
      /* status feed may not be ready yet */
    }
    renderCards();
    updateEnginePageNotice();
    if (!consolePipelineActive()) return;
    void rescanEngineCardsAfterPipelineWake();
  }

  async function paintEnginePowerFromProfiles() {
    try {
      const data = await api('/api/servers/profiles', { timeoutMs: 4000 });
      if (initialStatusSettled) return;
      allServers = data.all_servers || data.servers || [];
      servers = data.servers || allServers;
      if (!activeId || !allServers.some((row) => row.id === activeId)) {
        const preferred = servers.find((row) => row.engine_on === true) || servers[0];
        if (preferred?.id) activeId = preferred.id;
      }
      renderToolbar(activeServer());
    } catch {
      /* keep the switch on until live status arrives */
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    bind();
    syncServerWebAddress();
    updateEnginePageNotice();
    void loadGatewayUrl();
    void paintEnginePowerFromProfiles();
    void initEngineFilters()
      .then(() => refreshStatus(true, { includeExternal: false, fresh: false }))
      .then(() => {
        startPolling();
        void refreshExternalGpuLoads(true, { force: false, fresh: false });
        void refreshCatalog({ shouldRender: true });
      })
      .catch((err) => toast(err.message, false));
  });

  window.DFlashServerLive = {
    refresh,
    refreshEngineCardsLayout: renderCards,
    onEnginesViewEnter,
    manualRefreshEngineCards,
    reschedulePoll,
    startActive,
    ejectActive,
    stopActive,
    activeServer,
    applyModelSelection,
    renderInspectorEmptyState,
    applyDownloadJobInspector,
    loadSelectedModel,
    loadModelOnServer,
    checkLoadPlan: fetchLoadPlan,
    fillSettingsForm,
    fillLlamaSettingsForm,
    saveGatewaySettings,
    fillInspectorLoadSettings,
    flushInspectorSave,
    syncInspectorContextCaps,
    getMergedLoadSettings,
    modelKeyFor,
    syncModelPicker,
    resetEngineModelPicker,
    rememberInspectorTab,
    focusInspectorTab,
    ensureInspectorVisible,
    refreshCatalog,
    ingestExternalGpuLoads,
    ingestGpuOtherUsage,
    syncPipelineStandbyFromFeed,
    beginRuntimeLoadCard: beginPendingLoadCard,
    clearRuntimeLoadCard: clearPendingLoadCard,
  };
})();
