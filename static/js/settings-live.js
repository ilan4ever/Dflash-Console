/** Settings modal — nested nav, workspace / compute / engines */
(function () {
  const { api, toast } = window.ConsoleApi;

  let hardwareData = null;
  let hardwareDraft = null;
  let librariesDraft = null;
  let librariesSaveTimer = null;
  let downloadSettingsDraft = null;
  let downloadSettingsSaveTimer = null;
  let downloadBenchmarkInFlight = null;
  let saveTimer = null;
  let pollTimer = null;
  let filling = false;
  const DEFAULT_PANEL = 'app-settings';
  const PANEL_ALIASES = {
    'gw-network': 'gw-engines',
    'gw-behavior': 'gw-engines',
    'gw-preset': 'gw-engines',
    'ws-checkpoints': 'ws-checkpoints',
  };
  const HW_PANELS = new Set(['hw-system', 'hw-gpus', 'hw-strategy', 'hw-live']);
  const GW_PANELS = new Set(['gw-engines', 'gw-llama']);
  const HARDWARE_PANELS = new Set(['ws-checkpoints', 'ws-locations', ...HW_PANELS]);
  const HARDWARE_TIMEOUT_MS = 30000;
  let hardwareLoadInFlight = null;
  let hardwareLoadError = null;
  let settingsSearchIndex = [];
  let componentsRefreshInFlight = null;
  let componentsPollTimer = null;

  function normalizePanelId(id) {
    const panelId = String(id || '').trim() || DEFAULT_PANEL;
    return PANEL_ALIASES[panelId] || panelId;
  }

  function hardwareDirty() {
    return Boolean(saveTimer);
  }

  function applyHardwareSettingsFromServer(data) {
    const incoming = { ...(data?.hardware_settings || {}) };
    delete incoming.guardrails;
    delete incoming.guardrails_max_model_gb;
    if (!hardwareDirty() || !hardwareDraft) {
      hardwareDraft = incoming;
    }
  }

  function gpuStrategyInputs() {
    return [...document.querySelectorAll('input[name="settingsGpuStrategy"]')];
  }

  function gpuStrategyValue() {
    return gpuStrategyInputs().find((el) => el.checked)?.value || 'single_largest';
  }

  function setGpuStrategyValue(value) {
    const next = String(value || 'single_largest');
    gpuStrategyInputs().forEach((el) => {
      el.checked = el.value === next;
    });
  }

  function gpuPerformanceInputs() {
    return [...document.querySelectorAll('input[name="settingsGpuPerformance"]')];
  }

  function gpuPerformanceValue() {
    return gpuPerformanceInputs().find((el) => el.checked)?.value || 'balanced';
  }

  function setGpuPerformanceValue(value) {
    const next = String(value || 'balanced');
    gpuPerformanceInputs().forEach((el) => {
      el.checked = el.value === next;
    });
  }

  async function renderGpuBudgetLine() {
    const el = document.getElementById('settingsGpuBudgetLine');
    if (!el) return;
    try {
      const data = await api('/api/gpu/budget', { timeoutMs: 6000 });
      const used = data?.vram_used_gb ?? 0;
      const total = data?.vram_total_gb ?? 0;
      const loaded = data?.loaded_engine_count ?? 0;
      const reserve = data?.desktop_vram_reserve_gb ?? 2;
      el.textContent = `GPU budget: ${used} / ${total} GB VRAM — ${loaded} model(s) loaded — ${reserve} GB reserved for desktop`;
    } catch (_err) {
      el.textContent = '';
    }
  }

  function escapeHtml(value) {
    return String(value || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function activePanelId() {
    const panel = document.querySelector('.lm-settings-panel.active');
    return panel?.dataset.settingsPanel || DEFAULT_PANEL;
  }

  function showPanel(id, { persist = true } = {}) {
    const panelId = normalizePanelId(id || DEFAULT_PANEL);
    document.querySelectorAll('.lm-settings-nav-item[data-settings-panel]').forEach((item) => {
      item.classList.toggle('active', item.dataset.settingsPanel === panelId);
    });
    document.querySelectorAll('.lm-settings-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.dataset.settingsPanel === panelId);
    });
    if (persist) {
      window.DFlashUiLayout?.setString?.('settings_panel', panelId);
      window.DFlashShell?.syncHash?.();
    }
    if (HW_PANELS.has(panelId)) renderHardwareForPanel(panelId);
    if (GW_PANELS.has(panelId)) renderGatewayPanel();
    if (panelId === 'int-mcp') void renderMcpPanel();
    if (panelId === 'int-api-providers') void renderApiProvidersPanel();
    if (panelId === 'rt-runtimes') void refreshRuntimesPanel();
    if (panelId === 'dl-components') void refreshComponentsPanel();
    if (panelId === 'app-settings') void window.DFlashAppSettingsLive?.render?.();
    if (panelId === 'sec-access') void window.DFlashSecurityLive?.render?.();
    if (HARDWARE_PANELS.has(panelId)) {
      if (hardwareData) {
        if (panelId === 'ws-checkpoints' || panelId === 'ws-locations') renderWorkspacePaths();
      } else {
        showLoadingForPanel(panelId);
        void ensureSettingsData();
      }
    }
  }

  function openSettings(panelId = DEFAULT_PANEL) {
    showPanel(panelId);
    window.DFlashShell?.setView?.('settings');
  }

  function onViewEnter() {
    const panel = activePanelId();
    if (HW_PANELS.has(panel)) renderHardwareForPanel(panel);
    if (GW_PANELS.has(panel)) renderGatewayPanel();
    if (panel === 'int-mcp') void renderMcpPanel();
    if (panel === 'int-api-providers') void renderApiProvidersPanel();
    if (panel === 'rt-runtimes') void refreshRuntimesPanel();
    if (panel === 'dl-components') void refreshComponentsPanel();
    if (panel === 'app-settings') void window.DFlashAppSettingsLive?.render?.();
    void refreshComponentsPanel({ quiet: true });
    if (HARDWARE_PANELS.has(panel) && !hardwareData) showLoadingForPanel(panel);
    void ensureSettingsData().finally(() => startPolling());
  }

  function onViewLeave() {
    stopPolling();
    stopComponentsPolling();
  }

  function enabledIndicesFromDraft() {
    const list = hardwareDraft?.enabled_gpu_indices;
    if (Array.isArray(list) && list.length) return list.map((n) => Number(n));
    return (hardwareData?.gpus || []).map((g) => Number(g.index));
  }

  function isGpuEnabled(index) {
    const enabled = hardwareDraft?.enabled_gpu_indices;
    if (!Array.isArray(enabled) || !enabled.length) return true;
    return enabled.includes(Number(index));
  }

  function showLoadingForPanel(panelId) {
    if (panelId === 'hw-system') {
      const el = document.getElementById('settingsHwSummary');
      if (el && !hardwareData) {
        el.innerHTML = '<p class="lm-setting-desc">Loading system info…</p>';
      }
    }
    if (panelId === 'hw-live') {
      const el = document.getElementById('settingsHwMonitor');
      if (el && !hardwareData) el.innerHTML = '<p class="lm-setting-desc">Loading live stats…</p>';
    }
    if (panelId === 'ws-checkpoints') {
      const list = document.getElementById('settingsModelLibraries');
      const downloadPick = document.getElementById('settingsDownloadLibrary');
      if (list && !hardwareData && !librariesDraft?.length) {
        list.innerHTML = '<p class="lm-setting-desc">Loading library folders…</p>';
      }
      if (downloadPick && !hardwareData) {
        window.ConsoleApi?.setSelectLoading?.(downloadPick, true, 'Loading…');
      }
    }
    if (panelId === 'hw-gpus') {
      const detect = document.getElementById('settingsGpuDetectLine');
      if (detect && !hardwareData) detect.textContent = 'Detecting GPUs…';
    }
  }

  function showHardwareLoadError(message) {
    hardwareLoadError = message || 'Could not load hardware info';
    const panel = activePanelId();
    if (panel === 'hw-system') {
      const el = document.getElementById('settingsHwSummary');
      if (el) {
        el.innerHTML = `<p class="lm-setting-desc lm-settings-load-err">${escapeHtml(hardwareLoadError)}</p>`;
      }
    }
    if (panel === 'ws-checkpoints') {
      const list = document.getElementById('settingsModelLibraries');
      if (list && !librariesDraft?.length) {
        list.innerHTML = `<p class="lm-setting-desc lm-settings-load-err">${escapeHtml(hardwareLoadError)}</p>`;
      }
    }
  }

  async function ensureSettingsData({ force = false } = {}) {
    if (hardwareData && !force) return hardwareData;
    if (hardwareLoadInFlight) return hardwareLoadInFlight;
    hardwareLoadError = null;
    hardwareLoadInFlight = fetchHardware({ retries: force ? 1 : 3 })
      .catch((err) => {
        showHardwareLoadError(err?.message || 'Could not load settings data');
        throw err;
      })
      .finally(() => {
        hardwareLoadInFlight = null;
      });
    return hardwareLoadInFlight;
  }

  function renderWorkspacePaths() {
    if (!hardwareData) return;
    const configPath = document.getElementById('settingsConfigPath');
    const dflashRoot = document.getElementById('settingsDflashRoot');
    const modelsDir = document.getElementById('settingsModelsDir');
    const logsDir = document.getElementById('settingsLogsDir');
    const presetsDir = document.getElementById('settingsPresetsDir');
    const uiPort = document.getElementById('settingsUiPort');
    if (configPath) configPath.textContent = hardwareData.config_path || '—';
    if (dflashRoot) dflashRoot.textContent = hardwareData.dflash_root || '—';
    if (modelsDir) modelsDir.textContent = hardwareData.models_dir || '—';
    if (logsDir) logsDir.textContent = hardwareData.logs_dir || '—';
    if (presetsDir) presetsDir.textContent = hardwareData.presets_dir || '—';
    if (uiPort) uiPort.textContent = `${window.location.protocol}//${window.location.host}/`;
    const sharedUrl = document.getElementById('appSettingsConsoleUrl');
    if (sharedUrl) sharedUrl.textContent = `${window.location.protocol}//${window.location.host}/`;
    const sharedConfig = document.getElementById('appSettingsConfigPath');
    if (sharedConfig) sharedConfig.textContent = hardwareData.config_path || '—';
    renderModelLibraries();
  }

  function downloadJson(filename, payload) {
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  }

  function pickJsonFile() {
    return new Promise((resolve) => {
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = '.json,application/json';
      input.addEventListener('change', () => {
        resolve(input.files?.[0] || null);
      });
      input.click();
    });
  }

  async function exportConfigFile() {
    try {
      // Local-only route: another computer gets 403 (config export stays on this PC).
      const data = await api('/api/config/export');
      downloadJson('dflash-console-config.json', data.config || {});
      toast('Config exported');
    } catch (err) {
      // 403 = refused from another computer (expected, not a bug to report).
      toast(err.message, false, { report: err.status !== 403 });
    }
  }

  async function importConfigFile() {
    const file = await pickJsonFile();
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        toast('Invalid config file', false);
        return;
      }
      const ok = window.confirm('Replace your current console settings with this config file?');
      if (!ok) return;
      await api('/api/config', {
        method: 'PUT',
        body: JSON.stringify(parsed),
      });
      toast('Config imported');
      librariesDraft = null;
      hardwareDraft = null;
      await fetchHardware();
      if (window.DFlashServerLive?.refresh) void window.DFlashServerLive.refresh();
      if (window.DFlashModelsLive?.refresh) void window.DFlashModelsLive.refresh();
    } catch (err) {
      toast(err.message || 'Could not import config', false, { report: err.status !== 403 });
    }
  }

  async function exportPresetFiles() {
    try {
      const data = await api('/api/presets/export');
      downloadJson('dflash-console-presets.json', { files: data.files || {} });
      toast(`Exported ${data.count || 0} preset file${data.count === 1 ? '' : 's'}`);
    } catch (err) {
      toast(err.message, false);
    }
  }

  async function importPresetFiles() {
    const file = await pickJsonFile();
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      const files = parsed?.files && typeof parsed.files === 'object' ? parsed.files : parsed;
      if (!files || typeof files !== 'object' || Array.isArray(files)) {
        toast('Invalid presets file', false);
        return;
      }
      const names = Object.keys(files).filter((name) => String(name).toLowerCase().endsWith('.ini'));
      if (!names.length) {
        toast('No .ini preset files found in import', false);
        return;
      }
      const ok = window.confirm(`Import ${names.length} launch preset file${names.length === 1 ? '' : 's'}?`);
      if (!ok) return;
      const result = await api('/api/presets/import', {
        method: 'POST',
        body: JSON.stringify({ files }),
      });
      toast(`Imported ${result.written || 0} preset file${result.written === 1 ? '' : 's'}`);
    } catch (err) {
      toast(err.message || 'Could not import presets', false);
    }
  }

  function renderModelLibraries() {
    if (!librariesDraft) librariesDraft = [...(hardwareData?.model_libraries || [])];
    renderDownloadSettings();
    const list = document.getElementById('settingsModelLibraries');
    const downloadPick = document.getElementById('settingsDownloadLibrary');
    if (downloadPick) {
      downloadPick.innerHTML = librariesDraft
        .filter((row) => row.enabled !== false)
        .map((row) =>
          `<option value="${escapeHtml(row.id)}"${row.download_default ? ' selected' : ''}>${escapeHtml(row.label || row.id)}</option>`,
        ).join('');
    }
    if (!list) return;
    if (!librariesDraft.length) {
      list.innerHTML = '<p class="lm-setting-desc">No library folders configured yet.</p>';
      return;
    }
    list.innerHTML = librariesDraft.map((row, index) => {
      const removable = !(row.preset === 'dflash' && librariesDraft.filter((r) => r.preset === 'dflash').length <= 1);
      const count = row.model_count != null ? `${row.model_count} models` : '';
      const typeTag = row.model_type ? `<span class="lm-tag dim">${escapeHtml(String(row.model_type).toUpperCase())}</span>` : '';
      const presetTag = row.preset ? `<span class="lm-tag">${escapeHtml(row.preset)}</span>` : '';
      const samples = (row.sample_models || []).slice(0, 2).map((s) => `<span class="lm-tag dim">${escapeHtml(s)}</span>`).join('');
      return `
        <div class="lm-library-card" data-library-index="${index}">
          <div class="lm-library-card-main">
            <div class="lm-library-card-title">${escapeHtml(row.label || row.id)} ${presetTag} ${typeTag}</div>
            <code class="lm-settings-path">${escapeHtml(row.path || '—')}</code>
            <div class="lm-library-card-meta">${escapeHtml(count)}${samples ? ` · ${samples}` : ''}</div>
          </div>
          <div class="lm-library-card-actions">
            <label class="lm-toggle small" title="${row.enabled !== false ? 'Scan enabled' : 'Scan disabled'}">
              <input type="checkbox" data-library-enabled="${index}"${row.enabled !== false ? ' checked' : ''}>
              <span class="lm-toggle-track"></span>
            </label>
            ${removable ? `<button type="button" class="lm-icon-btn tiny" data-library-remove="${index}" title="Remove">✕</button>` : ''}
          </div>
        </div>`;
    }).join('');

    list.querySelectorAll('[data-library-enabled]').forEach((input) => {
      input.addEventListener('change', () => {
        const index = Number(input.dataset.libraryEnabled);
        if (!librariesDraft[index]) return;
        librariesDraft[index].enabled = input.checked;
        if (!input.checked && librariesDraft[index].download_default) {
          const fallback = librariesDraft.find((row, idx) => idx !== index && row.enabled !== false);
          librariesDraft.forEach((row) => { row.download_default = false; });
          if (fallback) fallback.download_default = true;
        }
        renderModelLibraries();
        scheduleLibrariesSave();
      });
    });
    list.querySelectorAll('[data-library-remove]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const index = Number(btn.dataset.libraryRemove);
        librariesDraft.splice(index, 1);
        if (!librariesDraft.some((row) => row.download_default)) {
          const fallback = librariesDraft.find((row) => row.enabled !== false) || librariesDraft[0];
          if (fallback) fallback.download_default = true;
        }
        renderModelLibraries();
        scheduleLibrariesSave();
      });
    });
  }

  function libraryPathExists(path) {
    const key = String(path || '').trim().toLowerCase();
    const list = librariesDraft || hardwareData?.model_libraries || [];
    return list.some((row) => String(row.path || '').trim().toLowerCase() === key);
  }

  function addLibraryFromBrowse(entry, options = {}) {
    if (!entry?.path) {
      toast('Could not resolve library path', false);
      return;
    }
    if (libraryPathExists(entry.path)) {
      toast('That folder is already in your library list', false);
      return;
    }
    librariesDraft = librariesDraft || [...(hardwareData?.model_libraries || [])];
    const presetId = entry.preset || 'custom';
    librariesDraft.push({
      id: `${presetId}-${Date.now()}`,
      label: entry.label || entry.path,
      preset: presetId,
      path: entry.path,
      enabled: true,
      download_default: librariesDraft.length === 0,
      model_count: entry.model_count,
      model_type: entry.model_type,
      sample_models: entry.sample_models,
    });
    renderModelLibraries();
    scheduleLibrariesSave();
    if (!options.quiet) toast('Folder added to library');
  }

  async function importLibraryAndAdd(entry, mode) {
    const importMode = mode || 'link';
    if (!entry?.path) {
      toast('Could not resolve library path', false);
      return false;
    }
    if (importMode === 'move') {
      const ok = window.confirm(
        'Move will transfer model files into your DFlash library folder and remove them from the original location. Continue?',
      );
      if (!ok) return false;
    }
    try {
      let resolved = { ...entry };
      if (importMode !== 'link') {
        const data = await api('/api/model-libraries/import', {
          method: 'POST',
          body: JSON.stringify({
            path: entry.path,
            preset: entry.preset || 'dflash',
            mode: importMode,
            overwrite: false,
          }),
        });
        if (data?.exists) {
          const existing = data.existing_path || data.filename || 'the Console library';
          const overwrite = window.confirm(
            `${data.error || 'This model is already in the DFlash Console library.'}\n\nExisting: ${existing}\n\nReplace the existing copy?`,
          );
          if (!overwrite) return false;
          const retry = await api('/api/model-libraries/import', {
            method: 'POST',
            body: JSON.stringify({
              path: entry.path,
              preset: entry.preset || 'dflash',
              mode: importMode,
              overwrite: true,
            }),
          });
          Object.assign(data, retry);
        }
        resolved = { ...entry, ...(data.library || {}), path: data.library_path || data.library?.path || entry.path };
        const verb = importMode === 'move' ? 'Moved' : 'Copied';
        toast(`${verb} models into DFlash library`);
      }
      if (libraryPathExists(resolved.path)) {
        toast('That folder is already in your library list', false);
        return true;
      }
      addLibraryFromBrowse(resolved, { quiet: importMode !== 'link' });
      return true;
    } catch (err) {
      toast(err.message, false);
      return false;
    }
  }

  async function importLibrariesAndAdd(rows, mode) {
    if (!Array.isArray(rows) || !rows.length) return;
    const importMode = mode || 'link';
    if (importMode === 'move') {
      const ok = window.confirm(
        `Move will transfer models from ${rows.length} folder${rows.length === 1 ? '' : 's'} into your DFlash library and remove them from the original locations. Continue?`,
      );
      if (!ok) return;
    }
    let added = 0;
    for (const row of rows) {
      if (!row?.path) continue;
      const done = await importLibraryAndAdd(row, importMode);
      if (done) added += 1;
    }
    if (!added) {
      toast('No folders were added', false);
    }
  }

  function addLibrariesFromScan(rows) {
    if (!Array.isArray(rows) || !rows.length) return;
    librariesDraft = librariesDraft || [...(hardwareData?.model_libraries || [])];
    let added = 0;
    for (const row of rows) {
      if (!row?.path || libraryPathExists(row.path)) continue;
      librariesDraft.push({
        id: `${row.preset || 'custom'}-${Date.now()}-${added}`,
        label: row.label,
        preset: row.preset || 'custom',
        path: row.path,
        enabled: true,
        download_default: false,
        model_count: row.model_count,
        model_type: row.model_type,
        sample_models: row.sample_models,
      });
      added += 1;
    }
    if (!added) {
      toast('Selected folders are already in your library list', false);
      return;
    }
    renderModelLibraries();
    scheduleLibrariesSave();
    toast(`Added ${added} library location${added === 1 ? '' : 's'}`);
  }

  function renderDownloadSettings() {
    const pick = document.getElementById('settingsDownloadConnections');
    if (!pick) return;
    if (!downloadSettingsDraft) {
      downloadSettingsDraft = { ...(hardwareData?.download_settings || { parallel_connections: 4 }) };
    }
    const value = String(Math.max(1, Math.min(8, Number(downloadSettingsDraft.parallel_connections) || 4)));
    if (pick.value !== value) pick.value = value;
    pick.disabled = false;
    pick.classList.remove('is-loading');
    window.DFlashSelectTheme?.syncSelect?.(pick);
  }

  function readDownloadSettingsDraftFromForm() {
    const pick = document.getElementById('settingsDownloadConnections');
    if (!pick || !downloadSettingsDraft) return;
    const next = Math.max(1, Math.min(8, Number(pick.value) || 4));
    downloadSettingsDraft.parallel_connections = next;
  }

  async function persistDownloadSettings() {
    readDownloadSettingsDraftFromForm();
    const result = await api('/api/download-settings', {
      method: 'PATCH',
      body: JSON.stringify(downloadSettingsDraft),
      timeoutMs: 15000,
    });
    downloadSettingsDraft = { ...(result.download_settings || downloadSettingsDraft) };
    renderDownloadSettings();
    toast('Download connection setting saved');
  }

  function scheduleDownloadSettingsSave() {
    if (filling) return;
    readDownloadSettingsDraftFromForm();
    if (downloadSettingsSaveTimer) clearTimeout(downloadSettingsSaveTimer);
    downloadSettingsSaveTimer = window.setTimeout(() => {
      downloadSettingsSaveTimer = null;
      persistDownloadSettings().catch((err) => toast(err.message || 'Could not save download settings', false));
    }, 450);
  }

  function renderDownloadBenchmarkResults(payload) {
    const el = document.getElementById('settingsDownloadBenchmarkResults');
    if (!el) return;
    if (!payload?.results?.length) {
      el.classList.add('hidden');
      el.innerHTML = '';
      return;
    }
    const rows = payload.results.map((row) => {
      if (!row.success) {
        return `<div class="lm-download-benchmark-row is-error">${escapeHtml(String(row.connections))} connections · failed · ${escapeHtml(row.error || 'error')}</div>`;
      }
      const best = Number(payload.best_connections) === Number(row.connections);
      return `<div class="lm-download-benchmark-row${best ? ' is-best' : ''}">${escapeHtml(String(row.connections))} connection${row.connections === 1 ? '' : 's'} · ${escapeHtml(String(row.mbps))} MiB/s${best ? ' · fastest' : ''}</div>`;
    }).join('');
    const summary = payload.gain_vs_single_pct != null
      ? `<p class="lm-setting-desc">Best: ${escapeHtml(String(payload.best_connections))} connections at ${escapeHtml(String(payload.best_mbps))} MiB/s (${escapeHtml(String(payload.gain_vs_single_pct))}% vs single stream). Sample: ${escapeHtml(String(payload.test_mib))} MiB.</p>`
      : `<p class="lm-setting-desc">Sample: ${escapeHtml(String(payload.test_mib))} MiB from Hugging Face.</p>`;
    el.innerHTML = `${summary}<div class="lm-download-benchmark-list">${rows}</div>`;
    el.classList.remove('hidden');
  }

  async function runDownloadBenchmark() {
    if (downloadBenchmarkInFlight) return downloadBenchmarkInFlight;
    const btn = document.getElementById('settingsDownloadBenchmarkBtn');
    const resultsEl = document.getElementById('settingsDownloadBenchmarkResults');
    if (btn) {
      btn.disabled = true;
      btn.textContent = 'Testing…';
    }
    if (resultsEl) {
      resultsEl.classList.remove('hidden');
      resultsEl.innerHTML = '<p class="lm-setting-desc">Running speed test — this may take up to a minute…</p>';
    }
    downloadBenchmarkInFlight = api('/api/download-settings/benchmark', {
      method: 'POST',
      body: JSON.stringify({ test_mib: 32 }),
      timeoutMs: 300000,
    }).then((data) => {
      renderDownloadBenchmarkResults(data);
      return data;
    }).catch((err) => {
      if (resultsEl) {
        resultsEl.classList.remove('hidden');
        resultsEl.innerHTML = `<p class="lm-setting-desc lm-settings-load-err">${escapeHtml(err.message || 'Benchmark failed')}</p>`;
      }
      toast(err.message || 'Download benchmark failed', false);
      throw err;
    }).finally(() => {
      downloadBenchmarkInFlight = null;
      if (btn) {
        btn.disabled = false;
        btn.textContent = 'Run test';
      }
    });
    return downloadBenchmarkInFlight;
  }

  function openLibraryScan() {
    window.DFlashLibraryScan?.openScan?.('dflash');
  }

  function openLibraryBrowse() {
    window.DFlashLibraryBrowse?.openBrowse?.('dflash');
  }

  async function persistLibraries() {
    const downloadId = document.getElementById('settingsDownloadLibrary')?.value || '';
    librariesDraft = (librariesDraft || []).map((row) => ({
      ...row,
      download_default: row.id === downloadId,
    }));
    const result = await api('/api/config', {
      method: 'PUT',
      body: JSON.stringify({ model_libraries: librariesDraft }),
    });
    librariesDraft = [...(result.config?.model_libraries || librariesDraft)];
    hardwareData.model_libraries = [...librariesDraft];
    hardwareData.download_library_id = downloadId;
    const primary = librariesDraft.find((row) => row.id === downloadId);
    if (primary?.path) hardwareData.models_dir = primary.path;
    toast('Library locations saved');
    if (window.DFlashModelsLive?.refresh) void window.DFlashModelsLive.refresh();
  }

  function scheduleLibrariesSave() {
    if (librariesSaveTimer) clearTimeout(librariesSaveTimer);
    librariesSaveTimer = window.setTimeout(() => {
      librariesSaveTimer = null;
      persistLibraries().catch((err) => toast(err.message, false));
    }, 450);
  }

  function renderHardwareSummary() {
    const el = document.getElementById('settingsHwSummary');
    if (!el) return;
    if (!hardwareData) {
      el.innerHTML = hardwareLoadError
        ? `<p class="lm-setting-desc lm-settings-load-err">${escapeHtml(hardwareLoadError)}</p>`
        : '<p class="lm-setting-desc">Loading system info…</p>';
      return;
    }
    const cpu = hardwareData.cpu || {};
    const ram = hardwareData.ram || {};
    const features = (cpu.features || []).map((f) => `<span class="lm-tag">${escapeHtml(f)}</span>`).join('');
    el.innerHTML = `
      <div class="lm-hw-card">
        <strong>${escapeHtml(cpu.name || 'CPU')}</strong>
        <span class="lm-tag">${escapeHtml(cpu.arch || '—')}</span>${features}
        <span class="lm-tag green">Compatible</span>
      </div>
      <div class="lm-hw-stats-row">
        <div class="lm-hw-stat"><span>RAM</span><strong>${escapeHtml(ram.total_gb != null ? `${ram.total_gb} GB` : '—')}</strong></div>
        <div class="lm-hw-stat"><span>VRAM (total)</span><strong>${escapeHtml(hardwareData.vram_total_gb != null ? `${hardwareData.vram_total_gb} GB` : '—')}</strong></div>
      </div>`;
  }

  function lockedEnginesLine(gpuIndex) {
    const names = (window.DFlashStatusFeed?.getServers?.() || [])
      .filter((s) => s.gpu_locked && String(s.gpu_device) === String(gpuIndex))
      .map((s) => s.label || s.id);
    return names.length
      ? `<p class="lm-setting-desc">🔒 Locked here: ${escapeHtml(names.join(', '))}</p>`
      : '';
  }

  function renderGpuList() {
    const list = document.getElementById('settingsGpuList');
    const detect = document.getElementById('settingsGpuDetectLine');
    if (!list || !hardwareData) return;
    const gpus = hardwareData.gpus || [];
    if (detect) {
      detect.textContent = gpus.length
        ? `${gpus.length} GPU${gpus.length === 1 ? '' : 's'} detected with CUDA`
        : 'No NVIDIA GPUs detected.';
    }
    if (!gpus.length) {
      list.innerHTML = '<p class="lm-setting-desc">Connect an NVIDIA GPU and ensure nvidia-smi is available.</p>';
      return;
    }
    list.innerHTML = gpus.map((gpu) => {
      const on = isGpuEnabled(gpu.index);
      const vram = gpu.vram_total_gb ?? gpu.vram_gb;
      return `
        <div class="lm-hw-card lm-hw-gpu-card">
          <div>
            <strong>${escapeHtml(gpu.name || gpu.display_name || `GPU ${gpu.index}`)}</strong>
            <p class="lm-setting-desc">${escapeHtml(vram != null ? `${vram} GB VRAM` : 'VRAM —')} · CUDA · device ${gpu.index}</p>
            ${gpu.reserved_for ? `<p class="lm-setting-desc lm-hw-gpu-reserved">🔒 Reserved for ${escapeHtml(gpu.reserved_for)}: no model over 1 GB is loaded here.</p>` : ''}
            ${lockedEnginesLine(gpu.index)}
          </div>
          <label class="lm-toggle small" title="${on ? 'GPU enabled' : 'GPU disabled'}">
            <input type="checkbox" data-gpu-toggle="${gpu.index}"${on ? ' checked' : ''}>
            <span class="lm-toggle-track"></span>
          </label>
        </div>`;
    }).join('');

    list.querySelectorAll('[data-gpu-toggle]').forEach((input) => {
      input.addEventListener('change', () => {
        const index = Number(input.dataset.gpuToggle);
        let enabled = enabledIndicesFromDraft();
        if (input.checked) {
          if (!enabled.includes(index)) enabled.push(index);
        } else {
          enabled = enabled.filter((n) => n !== index);
          if (!enabled.length) {
            input.checked = true;
            toast('At least one GPU must stay enabled', false);
            return;
          }
        }
        hardwareDraft.enabled_gpu_indices = enabled.sort((a, b) => a - b);
        scheduleHardwareSave();
      });
    });
  }

  function renderMonitor() {
    const el = document.getElementById('settingsHwMonitor');
    if (!el || !hardwareData) return;
    const ram = hardwareData.ram || {};
    const cpuPct = hardwareData.cpu_percent;
    const gpus = hardwareData.gpus || [];
    const gpuLines = gpus.map((gpu) => {
      const used = gpu.vram_used_gb != null ? `${gpu.vram_used_gb}` : '0';
      const total = gpu.vram_total_gb ?? gpu.vram_gb ?? '—';
      return `<div class="lm-hw-monitor-row"><span>${escapeHtml(gpu.display_name || gpu.name || `GPU ${gpu.index}`)}</span><strong>${escapeHtml(used)} / ${escapeHtml(total)} GB · ${gpu.load_percent ?? 0}%</strong></div>`;
    }).join('');
    el.innerHTML = `
      <div class="lm-hw-monitor-row"><span>RAM</span><strong>${escapeHtml(ram.used_gb ?? 0)} / ${escapeHtml(ram.total_gb ?? '—')} GB · ${ram.percent ?? 0}%</strong></div>
      <div class="lm-hw-monitor-row"><span>CPU</span><strong>${cpuPct != null ? `${cpuPct}%` : '—'}</strong></div>
      ${gpuLines || '<div class="lm-hw-monitor-row"><span>GPU</span><strong>—</strong></div>'}`;
  }

  function fillHardwareForm() {
    if (!hardwareDraft) return;
    filling = true;
    const dedicated = document.getElementById('settingsLimitDedicatedVram');
    const kv = document.getElementById('settingsOffloadKvGpu');
    const ownership = document.getElementById('settingsGpuOwnershipPolicy');
    setGpuStrategyValue(hardwareDraft.gpu_strategy || 'single_largest');
    setGpuPerformanceValue(hardwareDraft.gpu_performance_mode || 'balanced');
    if (dedicated) dedicated.checked = hardwareDraft.limit_offload_dedicated_vram !== false;
    if (kv) kv.checked = hardwareDraft.offload_kv_cache_to_gpu !== false;
    if (ownership) ownership.value = hardwareDraft.gpu_ownership_policy === 'auto_switch'
      ? 'auto_switch'
      : 'reject';
    renderGpuList();
    void renderModelPriorities();
    filling = false;
  }

  async function renderModelPriorities() {
    const host = document.getElementById('settingsModelPriorities');
    if (!host || !hardwareDraft) return;
    let servers = [];
    try {
      const data = await api('/api/servers');
      servers = (data.all_servers || data.servers || []).filter((row) => row.enabled !== false);
    } catch (_err) {
      servers = [];
    }
    const saved = new Map((hardwareDraft.model_priorities || []).map((row) => [row.server_id, row]));
    const rows = servers.map((server) => {
      const row = saved.get(server.id) || {};
      const prio = row.priority ?? 5;
      const options = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        .map((n) => `<option value="${n}"${n === prio ? ' selected' : ''}>${n === 0 ? '0 untouchable' : n}</option>`)
        .join('');
      return `<div class="lm-setting-row" data-priority-row="${escapeHtml(server.id)}">
        <div><strong>${escapeHtml(server.label || server.id)}</strong></div>
        <input class="lm-input" data-priority-role maxlength="40" placeholder="role (e.g. Researcher)" value="${escapeHtml(row.role || '')}">
        <select class="lm-select" data-priority-value aria-label="Priority">${options}</select>
      </div>`;
    }).join('');
    host.innerHTML = rows || '<p class="lm-setting-desc">No engines yet.</p>';
    host.querySelectorAll('input,select').forEach((el) => el.addEventListener('change', scheduleHardwareSave));
  }

  function readModelPriorities() {
    const host = document.getElementById('settingsModelPriorities');
    if (!host || !host.querySelector('[data-priority-row]')) return null;
    return [...host.querySelectorAll('[data-priority-row]')]
      .map((row) => ({
        server_id: row.dataset.priorityRow,
        role: row.querySelector('[data-priority-role]')?.value.trim() || '',
        priority: Number(row.querySelector('[data-priority-value]')?.value ?? 5),
      }))
      .filter((row) => row.priority !== 5 || row.role);
  }

  function readHardwareDraftFromForm() {
    if (!hardwareDraft) hardwareDraft = {};
    hardwareDraft.gpu_strategy = gpuStrategyValue();
    hardwareDraft.gpu_performance_mode = gpuPerformanceValue();
    hardwareDraft.limit_offload_dedicated_vram = !!document.getElementById('settingsLimitDedicatedVram')?.checked;
    hardwareDraft.offload_kv_cache_to_gpu = !!document.getElementById('settingsOffloadKvGpu')?.checked;
    hardwareDraft.gpu_ownership_policy = document.getElementById('settingsGpuOwnershipPolicy')?.value === 'auto_switch'
      ? 'auto_switch'
      : 'reject';
    const priorities = readModelPriorities();
    if (priorities) hardwareDraft.model_priorities = priorities;
    if (!Array.isArray(hardwareDraft.enabled_gpu_indices) || !hardwareDraft.enabled_gpu_indices.length) {
      hardwareDraft.enabled_gpu_indices = (hardwareData?.gpus || []).map((g) => Number(g.index));
    }
  }

  function renderHardwareForPanel(panelId) {
    if (panelId === 'hw-system') renderHardwareSummary();
    if (panelId === 'hw-gpus') {
      fillHardwareForm();
      renderGpuList();
    }
    if (panelId === 'hw-strategy') {
      fillHardwareForm();
      void renderGpuBudgetLine();
    }
    if (panelId === 'hw-live') {
      renderMonitor();
      void renderGpuBudgetLine();
    }
  }

  function renderGatewayPanel() {
    const live = window.DFlashServerLive;
    if (!live?.fillSettingsForm) return;
    void live.refresh?.().then(() => {
      live.fillSettingsForm(live.activeServer?.());
      updateGatewaySummary();
      updateGatewayApiUrl();
      void window.DFlashDocsLive?.renderSettingsList?.();
    }).catch(() => {
      live.fillSettingsForm(live.activeServer?.());
      updateGatewaySummary();
      updateGatewayApiUrl();
      void window.DFlashDocsLive?.renderSettingsList?.();
    });
    void renderGatewayConfig();
  }

  async function renderGatewayConfig() {
    const portEl = document.getElementById('settingsGatewayPort');
    const serverEl = document.getElementById('settingsGatewayServer');
    if (!portEl || !serverEl) return;
    try {
      const [cfgData, serversData, cloudModelsData] = await Promise.all([
        api('/api/config', { timeoutMs: 8000 }),
        api('/api/servers/profiles', { timeoutMs: 10000 }),
        api('/api/models?source=cloud&quick=1', { timeoutMs: 10000 }).catch(() => ({ models: [] })),
      ]);
      const cfg = cfgData?.config || {};
      const servers = (Array.isArray(serversData?.all_servers) ? serversData.all_servers : [])
        .filter((s) => s.enabled !== false);
      const cloudModels = (Array.isArray(cloudModelsData?.models) ? cloudModelsData.models : [])
        .filter((model) => model && model.cloud === true && model.id);
      portEl.value = cfg.gateway_port || 8001;
      const current = String(cfg.gateway_server_id || '');
      const localOptions = servers.map((s) => `<option value="${escapeHtml(s.id)}" ${current === s.id ? 'selected' : ''}>${escapeHtml(s.label || s.id)}</option>`).join('');
      const cloudOptions = cloudModels.map((model) => {
        const label = model.name || model.label || model.id;
        return `<option value="${escapeHtml(model.id)}" ${current === String(model.id) ? 'selected' : ''}>${escapeHtml(label)}</option>`;
      }).join('');
      serverEl.innerHTML = '<option value="">Auto (first enabled)</option>' +
        localOptions +
        (cloudOptions ? `<optgroup label="Cloud API">${cloudOptions}</optgroup>` : '');
      updateGatewayUrl();
    } catch (_err) { /* keep defaults */ }
  }

  function updateGatewayUrl() {
    const urlEl = document.getElementById('settingsGatewayUrl');
    const portEl = document.getElementById('settingsGatewayPort');
    if (urlEl) urlEl.textContent = `http://127.0.0.1:${portEl?.value || 8001}/v1`;
  }

  async function saveGatewayConfig() {
    const portEl = document.getElementById('settingsGatewayPort');
    const serverEl = document.getElementById('settingsGatewayServer');
    if (!portEl) return;
    const port = Math.max(1, Math.min(65535, Number(portEl.value) || 8001));
    const body = { gateway_port: port };
    if (serverEl) body.gateway_server_id = serverEl.value;
    try {
      const result = await api('/api/config', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        timeoutMs: 10000,
      });
      toast(result?.success ? 'Gateway settings saved — restart applies a new port.' : 'Could not save gateway settings.', !!result?.success);
      if (result?.success) updateGatewayUrl();
    } catch (err) {
      toast(err.message || 'Could not save gateway settings.', false);
    }
  }

  function buildMcpJson(servers, gatewayUrl) {
    const engines = (servers || []).map((server) => ({
      id: server.id,
      label: server.label || server.id,
      openai_base_url: gatewayUrl,
      model: server.id || '',
      enabled: server.enabled !== false,
    }));
    return {
      mcpServers: {},
      dflashConsole: {
        note: 'MCP host is not active in DFlash Console yet. For Cursor: Override OpenAI Base URL = openai_base_url below; model id from GET /v1/models (not engine id). dflash serve starts the Console only — no --model/--draft flags. Send X-DFlash-Client: YourApp when your client supports custom headers.',
        engines,
      },
    };
  }

  async function renderMcpPanel() {
    const listEl = document.getElementById('settingsMcpEngines');
    const jsonEl = document.getElementById('settingsMcpJson');
    if (!listEl || !jsonEl) return;
    listEl.innerHTML = '<p class="lm-setting-desc">Loading engine list…</p>';
    try {
      const [data, configData] = await Promise.all([
        api('/api/servers'),
        api('/api/config', { timeoutMs: 8000 }).catch(() => ({ config: {} })),
      ]);
      const gatewayUrl = `http://127.0.0.1:${Number(configData?.config?.gateway_port) || 8001}/v1`;
      const servers = (data.all_servers || data.servers || []).filter((row) => row.enabled !== false);
      if (!servers.length) {
        listEl.innerHTML = '<p class="lm-setting-desc">No engine profiles configured.</p>';
      } else {
        listEl.innerHTML = servers.map((server) => {
          const url = gatewayUrl;
          const status = server.status === 'loaded' ? 'Loaded' : server.running ? 'Running' : 'Stopped';
          const statusClass = server.status === 'loaded' || server.running ? 'green' : 'dim';
          return `
            <div class="lm-mcp-engine-card">
              <div><strong>${escapeHtml(server.label || server.id)}</strong> <span class="lm-tag ${statusClass}">${escapeHtml(status)}</span></div>
              <code>${escapeHtml(url)}</code> <span class="lm-mcp-model">model: ${escapeHtml(server.id || '')}</span>
            </div>`;
        }).join('');
      }
      jsonEl.textContent = JSON.stringify(buildMcpJson(servers, gatewayUrl), null, 2);
    } catch (err) {
      listEl.innerHTML = `<p class="lm-setting-desc">${escapeHtml(err.message)}</p>`;
      jsonEl.textContent = '{}';
    }
  }

  // --- Speech & runtimes panel -------------------------------------------

  let runtimeDraft = [];
  let runtimeRefreshInFlight = null;

  async function loadRuntimeVoices(runtimeId) {
    try {
      const data = await api(`/api/runtimes/${encodeURIComponent(runtimeId)}/voices`, { timeoutMs: 8000 });
      return Array.isArray(data?.voices) ? data.voices : [];
    } catch (_err) {
      return [];
    }
  }

  async function loadRuntimeSttModels() {
    try {
      const data = await api('/api/models', { timeoutMs: 20000 });
      return (Array.isArray(data?.models) ? data.models : []).filter((m) => {
        const name = String(m.filename || m.label || m.path || '').toLowerCase();
        return String(m.modality || '') === 'speech-to-text' || /whisper|faster-whisper/.test(name);
      });
    } catch (_err) {
      return [];
    }
  }

  async function refreshRuntimesPanel() {
    const listEl = document.getElementById('runtimeSettingsList');
    const summaryEl = document.getElementById('runtimeContentionSummary');
    if (!listEl) return;
    // Re-entrancy guard: the panel is refreshed from multiple hooks (nav,
    // showPanel, save), so coalesce concurrent calls into one run. Without
    // this, shared runtimeDraft gets interleaved pushes (duplicated cards).
    if (runtimeRefreshInFlight) return runtimeRefreshInFlight;
    const run = (async () => {
      listEl.innerHTML = '<p class="lm-setting-desc">Loading runtimes…</p>';
      try {
        const [runtimesData, manifestsData, contentionData, configData] = await Promise.all([
          api('/api/runtimes', { timeoutMs: 10000 }),
          api('/api/runtimes/manifests', { timeoutMs: 8000 }),
          api('/api/gpu/contention', { timeoutMs: 12000 }),
          api('/api/config', { timeoutMs: 8000 }),
        ]);
        const runtimes = (Array.isArray(runtimesData?.runtimes) ? runtimesData.runtimes : [])
          .filter((row) => row.kind === 'runtime');
        const manifests = {};
        for (const item of Array.isArray(manifestsData?.manifests) ? manifestsData.manifests : []) {
          manifests[item.runtime_id] = item.manifest;
        }
        const cfg = configData?.config || {};
        const stopToggle = document.getElementById('runtimeStopOthersToggle');
        const cpuToggle = document.getElementById('runtimeCpuWarnToggle');
        if (stopToggle) stopToggle.checked = cfg.runtime_stop_others_on_load === true;
        if (cpuToggle) cpuToggle.checked = cfg.cpu_slow_warn !== false;
        const draft = [];
        for (const row of runtimes) {
          const rt = {
            id: row.id,
            runtime_id: row.runtime_id,
            label: row.label || row.runtime_id,
            port: row.port || 0,
            gpu_device: row.gpu_device || 'auto',
            device_policy: row.device_policy || 'auto',
            default_voice: row.default_voice || '',
            default_model: row.default_model || '',
            allow_cpu_fallback: row.allow_cpu_fallback !== false,
            vram_budget_mb: Number(row.vram_budget_mb) || 0,
            adapter_installed: row.adapter_installed === true,
            manifest: manifests[row.runtime_id] || null,
            compute_type: row.compute_type || 'auto',
            language: row.language || '',
            task: row.task || 'transcribe',
            beam_size: Number(row.beam_size) || 5,
            vad_filter: row.vad_filter === true,
            temperature: Number(row.temperature ?? 0),
            cpu_threads: Number(row.cpu_threads) || 0,
            num_workers: Number(row.num_workers) || 0,
            running: row.running === true,
            active_model: row.active_model || '',
            active_device: row.active_device || '',
            active_compute_type: row.active_compute_type || '',
            cfg_scale: Number(row.cfg_scale ?? 1.5),
            ddpm_steps: Number(row.ddpm_steps) || 5,
            freetoken_settings: { ...(row.freetoken_settings || {}) },
          };
          rt._voices = (rt.runtime_id === 'piper' || rt.runtime_id === 'vibevoice') ? await loadRuntimeVoices(rt.runtime_id) : [];
          rt._models = (rt.runtime_id === 'stt' || rt.runtime_id === 'faster-whisper') ? await loadRuntimeSttModels() : [];
          draft.push(rt);
        }
        runtimeDraft = draft;
        if (!runtimeDraft.length) {
          listEl.innerHTML = '<p class="lm-setting-desc">No non-llama runtimes configured. Add a <code>runtimes[]</code> entry to config.json.</p>';
        } else {
          listEl.innerHTML = runtimeDraft.map((rt, index) => {
            const installedTag = rt.adapter_installed
              ? '<span class="lm-tag green">Installed</span>'
              : '<span class="lm-tag yellow">Not installed</span>';
            const voiceOptions = (rt._voices || []).map((v) => {
              const id = v.id || '';
              return `<option value="${escapeHtml(id)}" ${rt.default_voice === id ? 'selected' : ''}>${escapeHtml(v.label || id)}</option>`;
            }).join('');
            const modelOptions = (rt._models || []).map((m) => {
              const path = m.path || '';
              return `<option value="${escapeHtml(path)}" ${rt.default_model === path ? 'selected' : ''}>${escapeHtml(m.filename || m.label || path)}</option>`;
            }).join('');
            const defaultVoiceRow = (rt.runtime_id === 'piper' || rt.runtime_id === 'vibevoice')
              ? `<div class="lm-setting-row">
                <div><strong>Default voice</strong><p class="lm-setting-desc">${rt.runtime_id === 'vibevoice' ? 'VibeVoice voice preset (speaker)' : 'Piper voice used by the Playground Speak tab'}</p></div>
                <select class="lm-select" data-rt-field="default_voice" data-rt-index="${index}">
                  <option value="">Default (first)</option>
                  ${voiceOptions}
                </select>
              </div>`
              : '';
            const defaultModelRow = (rt.runtime_id === 'stt' || rt.runtime_id === 'faster-whisper')
              ? `<div class="lm-setting-row">
                <div><strong>Default STT model</strong><p class="lm-setting-desc">Whisper model used by the Playground Transcribe tab</p></div>
                <select class="lm-select" data-rt-field="default_model" data-df-model-filter="1" data-rt-index="${index}">
                  <option value="">Default (first)</option>
                  ${modelOptions}
                </select>
              </div>`
              : '';
            const sttSettingsRows = rt.runtime_id === 'faster-whisper'
              ? `<div class="lm-setting-row">
                <div><strong>Compute type</strong><p class="lm-setting-desc">Precision for the model (GPU: float16 / int8_float16; CPU: int8)</p></div>
                <select class="lm-select" data-rt-field="compute_type" data-rt-index="${index}">
                  <option value="auto" ${rt.compute_type === 'auto' ? 'selected' : ''}>Auto</option>
                  <option value="float16" ${rt.compute_type === 'float16' ? 'selected' : ''}>float16 (GPU)</option>
                  <option value="int8_float16" ${rt.compute_type === 'int8_float16' ? 'selected' : ''}>int8_float16 (GPU)</option>
                  <option value="int8" ${rt.compute_type === 'int8' ? 'selected' : ''}>int8 (CPU)</option>
                  <option value="float32" ${rt.compute_type === 'float32' ? 'selected' : ''}>float32</option>
                </select>
              </div>
              <div class="lm-setting-row">
                <div><strong>Language</strong><p class="lm-setting-desc">Leave empty for auto-detect (e.g. en, he, fr)</p></div>
                <input type="text" class="lm-input" data-rt-field="language" data-rt-index="${index}" value="${escapeHtml(rt.language)}" placeholder="auto">
              </div>
              <div class="lm-setting-row">
                <div><strong>Task</strong><p class="lm-setting-desc">Transcribe (as spoken) or translate to English</p></div>
                <select class="lm-select" data-rt-field="task" data-rt-index="${index}">
                  <option value="transcribe" ${rt.task === 'translate' ? '' : 'selected'}>Transcribe</option>
                  <option value="translate" ${rt.task === 'translate' ? 'selected' : ''}>Translate to English</option>
                </select>
              </div>
              <div class="lm-setting-row">
                <div><strong>Beam size</strong><p class="lm-setting-desc">Search width — higher is more accurate but slower (1–16)</p></div>
                <input type="number" class="lm-num" min="1" max="16" data-rt-field="beam_size" data-rt-index="${index}" value="${rt.beam_size}">
              </div>
              <div class="lm-setting-row">
                <div><strong>VAD filter</strong><p class="lm-setting-desc">Skip silent segments with a voice-activity detector</p></div>
                <label class="lm-toggle"><input type="checkbox" data-rt-field="vad_filter" data-rt-index="${index}" ${rt.vad_filter ? 'checked' : ''}><span class="lm-toggle-track"></span></label>
              </div>
              <div class="lm-setting-row">
                <div><strong>CPU threads</strong><p class="lm-setting-desc">0 = faster-whisper default</p></div>
                <input type="number" class="lm-num" min="0" data-rt-field="cpu_threads" data-rt-index="${index}" value="${rt.cpu_threads}">
              </div>`
              : '';
            const sttControls = (rt.runtime_id === 'stt' || rt.runtime_id === 'faster-whisper' || rt.runtime_id === 'vibevoice' || rt.runtime_id === 'transformers' || rt.runtime_id === 'vllm' || rt.runtime_id === 'freetoken')
              ? `<div class="lm-setting-row">
                  <div>
                    <strong>Status</strong>
                    <p class="lm-setting-desc">${rt.running
                      ? `Running · ${escapeHtml(String(rt.active_model).split(/[\\/]/).pop() || 'model')} · ${escapeHtml(rt.active_device || '')}${rt.active_compute_type ? ` ${escapeHtml(rt.active_compute_type)}` : ''}`
                      : (rt.runtime_id === 'freetoken'
                        ? 'Not running — requires WSL2/NVIDIA and a supported model'
                        : 'Not running — load a model to start it')}</p>
                  </div>
                  <div class="lm-setting-actions">
                    <button class="lm-btn ghost small" type="button" data-action="stt-unload" data-rt-index="${index}" ${rt.running ? '' : 'disabled'}>Unload</button>
                    <button class="lm-btn primary small" type="button" data-action="stt-load" data-rt-index="${index}" ${rt.adapter_installed ? '' : 'disabled'}>${rt.running ? 'Reload' : 'Load model'}</button>
                  </div>
                </div>`
              : '';
            const vibevoiceRows = rt.runtime_id === 'vibevoice'
              ? `<div class="lm-setting-row">
                <div><strong>CFG scale</strong><p class="lm-setting-desc">Classifier-free guidance for speech diffusion (higher = more expressive)</p></div>
                <input type="number" class="lm-num" min="0.5" max="10" step="0.5" data-rt-field="cfg_scale" data-rt-index="${index}" value="${rt.cfg_scale}">
              </div>
              <div class="lm-setting-row">
                <div><strong>DDPM steps</strong><p class="lm-setting-desc">Diffusion inference steps — higher is better quality, slower (1–20)</p></div>
                <input type="number" class="lm-num" min="1" max="20" data-rt-field="ddpm_steps" data-rt-index="${index}" value="${rt.ddpm_steps}">
              </div>`
              : '';
            const ft = rt.freetoken_settings || {};
            const freetokenRows = rt.runtime_id === 'freetoken'
              ? `<div class="lm-setting-desc lm-settings-inline-note">FreeToken runs in WSL2 Linux with NVIDIA/CUDA. Only models supported by FreeToken can load.</div>
              <div class="lm-setting-row">
                <div><strong>GPU index</strong><p class="lm-setting-desc">auto or a WSL-visible NVIDIA GPU number</p></div>
                <input type="text" class="lm-input" data-rt-field="gpu_device" data-rt-index="${index}" value="${escapeHtml(rt.gpu_device || 'auto')}" placeholder="auto">
              </div>
              <div class="lm-setting-row">
                <div><strong>MoE backend</strong><p class="lm-setting-desc">Select the FreeToken expert execution strategy</p></div>
                <select class="lm-select" data-rt-ft-field="moe_backend" data-rt-index="${index}">
                  ${['auto', 'fused', 'offload', 'cpu', 'hybrid'].map((v) => `<option value="${v}" ${String(ft.moe_backend || 'auto') === v ? 'selected' : ''}>${v}</option>`).join('')}
                </select>
              </div>
              <div class="lm-setting-row">
                <div><strong>Memory ratio</strong><p class="lm-setting-desc">Fraction of available GPU memory (0.1–0.99)</p></div>
                <input type="number" class="lm-num" min="0.1" max="0.99" step="0.05" data-rt-ft-field="memory_ratio" data-rt-index="${index}" value="${Number(ft.memory_ratio ?? 0.9)}">
              </div>
              <div class="lm-setting-row">
                <div><strong>Max running requests</strong><p class="lm-setting-desc">Concurrent requests allowed by the server</p></div>
                <input type="number" class="lm-num" min="1" max="64" data-rt-ft-field="max_running_requests" data-rt-index="${index}" value="${Number(ft.max_running_requests ?? 4)}">
              </div>
              <div class="lm-setting-row">
                <div><strong>Max prefill length</strong><p class="lm-setting-desc">Prompt tokens processed in one prefill step</p></div>
                <input type="number" class="lm-num" min="256" max="131072" step="256" data-rt-ft-field="max_prefill_length" data-rt-index="${index}" value="${Number(ft.max_prefill_length ?? 8192)}">
              </div>
              <div class="lm-setting-row">
                <div><strong>CPU threads</strong><p class="lm-setting-desc">0 lets FreeToken choose; used by CPU/hybrid MoE backends</p></div>
                <input type="number" class="lm-num" min="0" max="256" data-rt-ft-field="moe_cpu_threads" data-rt-index="${index}" value="${Number(ft.moe_cpu_threads ?? 0)}">
              </div>
              <div class="lm-setting-row">
                <div><strong>Automatic MoE cache</strong><p class="lm-setting-desc">Allow FreeToken to size its semantic expert cache</p></div>
                <label class="lm-toggle"><input type="checkbox" data-rt-ft-field="moe_cache_auto" data-rt-index="${index}" ${ft.moe_cache_auto !== false ? 'checked' : ''}><span class="lm-toggle-track"></span></label>
              </div>`
              : '';
            return `
            <div class="lm-runtime-settings-card">
              <div class="lm-runtime-settings-head">
                <strong>${escapeHtml(rt.label)}</strong>
                <code>${escapeHtml(rt.runtime_id)}</code>
                ${installedTag}
              </div>
              ${sttControls}
              <div class="lm-setting-row">
                <div><strong>Device policy</strong><p class="lm-setting-desc">auto · gpu · cpu</p></div>
                <select class="lm-select" data-rt-field="device_policy" data-rt-index="${index}">
                  <option value="auto" ${rt.device_policy === 'auto' ? 'selected' : ''}>Auto</option>
                  <option value="gpu" ${rt.device_policy === 'gpu' ? 'selected' : ''}>GPU</option>
                  <option value="cpu" ${rt.device_policy === 'cpu' ? 'selected' : ''}>CPU</option>
                </select>
              </div>
              ${freetokenRows}
              ${defaultVoiceRow}
              ${defaultModelRow}
              ${sttSettingsRows}
              ${vibevoiceRows}
              <div class="lm-setting-row">
                <div><strong>Allow CPU fallback</strong><p class="lm-setting-desc">Fall back to CPU when GPU memory is tight</p></div>
                <label class="lm-toggle"><input type="checkbox" data-rt-field="allow_cpu_fallback" data-rt-index="${index}" ${rt.allow_cpu_fallback ? 'checked' : ''}><span class="lm-toggle-track"></span></label>
              </div>
              <div class="lm-setting-row">
                <div><strong>VRAM budget (MB)</strong><p class="lm-setting-desc">0 = unlimited</p></div>
                <input type="number" class="lm-num" min="0" step="256" data-rt-field="vram_budget_mb" data-rt-index="${index}" value="${rt.vram_budget_mb}">
              </div>
              ${rt.manifest ? `<div class="lm-setting-desc">Manifest: ${escapeHtml(rt.manifest.binary || rt.runtime_id)} · version ${escapeHtml(rt.manifest.version)}</div>` : ''}
            </div>`;
          }).join('');
        }
        if (summaryEl) {
          const c = contentionData || {};
          const rec = c.recommendation || 'none';
          const recLabel = rec === 'stop-others'
            ? 'Console runtimes hold VRAM — stop others before loading'
            : rec === 'warn-external'
              ? 'External apps hold VRAM — warn by name'
              : 'No significant GPU contention';
          const running = (c.console_runtimes || []).filter((r) => r.running).map((r) => r.label).join(', ') || 'none';
          const external = (c.external || []).map((e) => e.title).slice(0, 4).join(', ') || 'none';
          summaryEl.innerHTML = `<span class="lm-tag ${rec === 'none' ? 'green' : 'yellow'}">${escapeHtml(recLabel)}</span>
            <div class="lm-setting-desc">Console: ${escapeHtml(running)} · External: ${escapeHtml(external)}</div>`;
        }
      } catch (err) {
        listEl.innerHTML = `<p class="lm-setting-desc">${escapeHtml(err.message || 'Could not load runtimes.')}</p>`;
      }
    })();
    runtimeRefreshInFlight = run;
    try {
      return await run;
    } finally {
      if (runtimeRefreshInFlight === run) runtimeRefreshInFlight = null;
    }
  }

  // Load or unload an STT runtime (whisper.cpp / faster-whisper) from the
  // Speech & runtimes panel. Uses the runtime's default_model when set.
  async function runSttAction(index, action) {
    const rt = runtimeDraft[index];
    if (!rt) return;
    const runtimeId = rt.runtime_id;
    try {
      if (action === 'unload') {
        await api(`/api/runtimes/${encodeURIComponent(runtimeId)}/unload`, { method: 'POST', timeoutMs: 20000 });
        toast(`${rt.label} unloaded`);
      } else {
        let path = rt.default_model || (Array.isArray(rt._models) && rt._models[0]?.path) || '';
        const body = path ? JSON.stringify({ path }) : undefined;
        await api(`/api/runtimes/${encodeURIComponent(runtimeId)}/load`, {
          method: 'POST',
          body,
          timeoutMs: 120000,
        });
        toast(`${rt.label} model loaded`);
      }
      void refreshRuntimesPanel();
    } catch (err) {
      toast(err.message || 'STT action failed', false);
    }
  }

  function componentStatusTag(row) {
    const status = String(row?.status || '');
    if (row?.install_mode === 'bundled') {
      if (row?.installed && row?.version_update_available) return '<span class="lm-tag gold">Newer llama.cpp</span>';
      if (row?.installed) return '<span class="lm-tag gray">Included</span>';
      return '<span class="lm-tag yellow">Missing</span>';
    }
    if (status === 'installed') return '<span class="lm-tag green">Installed</span>';
    if (status === 'installing') return '<span class="lm-tag blue">Installing…</span>';
    if (status === 'update_available') return '<span class="lm-tag gold">Update available</span>';
    if (status === 'error') return '<span class="lm-tag red">Install failed</span>';
    if (status === 'not_installed') return '<span class="lm-tag yellow">Not installed</span>';
    return '<span class="lm-tag">—</span>';
  }

  function formatInstallError(raw) {
    const text = String(raw || '').replace(/\s+/g, ' ').trim();
    if (!text) return 'Install failed — try again.';
    const noise = /CategoryInfo|FullyQualifiedErrorId|NativeCommandError|At C:\\|char:\d+/i;
    const errorLike = /error|failed|denied|no matching|cannot|exception|not found/i;
    const parts = String(raw || '').split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    const useful = parts.filter((line) => !noise.test(line));
    const pickedError = useful.find((line) => errorLike.test(line));
    const pick = pickedError || (useful.length ? useful[useful.length - 1] : text);
    const cleaned = pick.replace(/\s+/g, ' ').trim();
    if (cleaned.length <= 220) return cleaned;
    return `${cleaned.slice(0, 217)}…`;
  }

  function componentProgressHtml(row) {
    if (String(row?.status || '') !== 'installing') return '';
    const raw = Number(row?.install_progress);
    const pct = Number.isFinite(raw) ? Math.max(0, Math.min(100, raw)) : 0;
    const message = String(row?.install_message || row?.log_line || 'Downloading and installing…');
    return `<div class="lm-component-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(pct)}">
      <div class="lm-component-progress-track"><div class="lm-component-progress-fill" style="width:${pct.toFixed(1)}%"></div></div>
      <div class="lm-component-progress-meta"><span>${escapeHtml(message)}</span><strong>${Math.round(pct)}%</strong></div>
    </div>`;
  }

  function componentStatusLine(row) {
    const status = String(row?.status || '');
    if (row?.install_mode === 'bundled') {
      const windows = !row?.platform || row.platform === 'win32';
      if (row?.installed && row?.version_update_available) {
        return `llama.cpp ${row.latest_version} is out. This engine runs ${row.installed_version}.`;
      }
      if (row?.installed) {
        return windows
          ? 'Part of this DFlash Console install — update via app releases, not uninstall here.'
          : 'Installed on this machine.';
      }
      return windows
        ? 'Expected bundle missing — repair by reinstalling DFlash Console.'
        : 'Not installed — run scripts/install-speech-runtimes.sh, then restart the Console.';
    }
    if (status === 'update_available') {
      const installed = String(row?.installed_version || '').trim();
      const latest = String(row?.latest_version || '').trim();
      if (installed && latest) return `Update available: ${installed} → ${latest}. Click Update / repair.`;
      return 'A newer download is available — click Update / repair.';
    }
    if (status === 'installed') return 'Ready — pick this engine on Engines, Models, or Playground, then Load.';
    if (status === 'installing') {
      const pct = row?.install_progress != null ? ` (${Math.round(Number(row.install_progress))}%)` : '';
      return `Downloading and installing…${pct}`;
    }
    if (status === 'error') return formatInstallError(row?.install_error);
    if (status === 'not_installed') return 'Not on this PC yet — click Install to download.';
    return '—';
  }

  function componentVersionHtml(row) {
    if (row?.id === 'dflash-gguf') {
      const build = String(row?.installed_version || '').trim();
      if (!build) return '';
      if (row?.version_update_available) {
        return `<span class="lm-component-version is-new">llama.cpp ${escapeHtml(build)} → <strong>${escapeHtml(row.latest_version)}</strong></span>`;
      }
      return `<span class="lm-component-version">llama.cpp ${escapeHtml(build)}</span>`;
    }
    if (row?.install_mode !== 'on_demand') {
      const version = String(row?.installed_version || '').trim();
      return version ? `<span class="lm-component-version is-bundled">included · v${escapeHtml(version)}</span>` : '';
    }
    const installed = String(row?.installed_version || '').trim();
    const latest = String(row?.latest_version || '').trim();
    const pending = Boolean(row?.version_update_available);
    if (pending && latest) {
      const from = installed ? `v${escapeHtml(installed)} → ` : '';
      return `<span class="lm-component-version is-new">${from}<strong>v${escapeHtml(latest)}</strong></span>`;
    }
    if (installed) return `<span class="lm-component-version">v${escapeHtml(installed)}</span>`;
    if (latest) return `<span class="lm-component-version">latest v${escapeHtml(latest)}</span>`;
    return '';
  }

  function componentCardKindLabel(row) {
    const cat = String(row?.category || '');
    if (cat === 'speech') return 'Speech runtime';
    if (row?.id === 'dflash-gguf') return 'Core engine';
    return 'LLM engine';
  }

  function renderComponentCard(row) {
    const isExternal = row?.install_mode === 'on_demand';
    const kind = componentCardKindLabel(row);
    const actions = isExternal
      ? `<div class="lm-component-card-actions">
          <div class="lm-component-card-actions-row">
            ${componentInstallControls(row)}
          </div>
          ${componentUninstallRow(row)}
        </div>`
      : '';
    return `<article class="lm-component-card ${isExternal ? 'is-external' : 'is-bundled'}${row?.status === 'error' ? ' is-error' : ''}" data-component-id="${escapeHtml(row.id)}">
      <div class="lm-component-card-head">
        <div class="lm-component-card-identity">
          <span class="lm-component-card-kind">${escapeHtml(kind)}</span>
          <strong class="lm-component-card-title">${escapeHtml(row.label || row.id)}${componentVersionHtml(row)}</strong>
        </div>
        ${componentStatusTag(row)}
      </div>
      <p class="lm-setting-desc lm-component-card-desc">${escapeHtml(row.description || '')}</p>
      <p class="lm-component-card-status">${escapeHtml(componentStatusLine(row))}</p>
      ${componentProgressHtml(row)}
      ${actions}
    </article>`;
  }

  function renderComponentsSection(title, desc, rows, { bundled = false } = {}) {
    if (!rows.length) return '';
    const cards = rows.map((row) => renderComponentCard(row)).join('');
    return `<div class="lm-components-section${bundled ? ' is-bundled' : ' is-external'}">
      <div class="lm-components-section-head">
        <strong>${escapeHtml(title)}</strong>
        <p class="lm-setting-desc">${escapeHtml(desc)}</p>
      </div>
      <div class="lm-components-cards">${cards}</div>
    </div>`;
  }

  function renderComponentsList(components) {
    const listEl = document.getElementById('componentsHubList');
    if (!listEl) return;
    const rows = Array.isArray(components) ? components : [];
    if (!rows.length) {
      listEl.innerHTML = '<p class="lm-setting-desc">No components found.</p>';
      return;
    }
    const external = rows.filter((row) => row?.install_mode === 'on_demand');
    const bundled = rows.filter((row) => row?.install_mode !== 'on_demand');
    const bundledSorted = bundled.slice().sort((a, b) => {
      const order = { llm_engine: 0, speech: 1 };
      const ao = order[a?.category] ?? 9;
      const bo = order[b?.category] ?? 9;
      if (ao !== bo) return ao - bo;
      return String(a?.label || '').localeCompare(String(b?.label || ''));
    });
    const externalHtml = renderComponentsSection(
      'Extra downloads',
      'Large engines you download after install (vLLM, Transformers, FreeToken). Install and uninstall here.',
      external,
    );
    const bundledHtml = renderComponentsSection(
      'Included with DFlash Console',
      'GGUF engines and speech runtimes ship with the app installer. No separate uninstall — update via Desktop app releases.',
      bundledSorted,
      { bundled: true },
    );
    const divider = external.length && bundledSorted.length
      ? '<div class="lm-components-divider" role="separator"><span>Bundled with app</span></div>'
      : '';
    listEl.innerHTML = `${externalHtml}${divider}${bundledHtml}`;
  }

  function componentInstallControls(row) {
    if (row?.install_mode !== 'on_demand' || !row?.runtime_id) return '';
    const rid = row.runtime_id;
    const disabled = row?.status === 'installing';
    const label = row?.status === 'update_available' || row?.installed ? 'Update / repair' : 'Install';
    if (rid === 'vllm' && row?.platform && row.platform !== 'win32') {
      // Linux: vLLM is always native, so there is no install-path choice.
      return `<div class="lm-setting-actions">
        <button class="lm-btn primary small" type="button" data-action="component-install" data-component-id="${escapeHtml(rid)}" ${disabled ? 'disabled' : ''}>${escapeHtml(label)}</button>
      </div>`;
    }
    if (rid === 'vllm') {
      const backend = String(row?.manifest?.backend || 'auto').toLowerCase();
      const current = ['native', 'wsl'].includes(backend) ? backend : 'auto';
      return `<div class="lm-setting-actions">
        <select class="lm-select small" data-component-option="backend" data-component-id="${escapeHtml(rid)}" title="Install path">
          <option value="auto"${current === 'auto' ? ' selected' : ''}>Auto (Windows, then WSL)</option>
          <option value="native"${current === 'native' ? ' selected' : ''}>Windows only</option>
          <option value="wsl"${current === 'wsl' ? ' selected' : ''}>WSL only</option>
        </select>
        <button class="lm-btn primary small" type="button" data-action="component-install" data-component-id="${escapeHtml(rid)}" ${disabled ? 'disabled' : ''}>${escapeHtml(label)}</button>
      </div>`;
    }
    if (rid === 'transformers') {
      const variant = String(row?.manifest?.torch_variant || 'auto').toLowerCase();
      const current = ['cuda', 'cpu'].includes(variant) ? variant : 'auto';
      return `<div class="lm-setting-actions">
        <select class="lm-select small" data-component-option="torch_variant" data-component-id="${escapeHtml(rid)}" title="PyTorch build">
          <option value="auto"${current === 'auto' ? ' selected' : ''}>Auto (GPU if available)</option>
          <option value="cuda"${current === 'cuda' ? ' selected' : ''}>CUDA</option>
          <option value="cpu"${current === 'cpu' ? ' selected' : ''}>CPU only</option>
        </select>
        <button class="lm-btn primary small" type="button" data-action="component-install" data-component-id="${escapeHtml(rid)}" ${disabled ? 'disabled' : ''}>${escapeHtml(label)}</button>
      </div>`;
    }
    return `<div class="lm-setting-actions">
      <button class="lm-btn primary small" type="button" data-action="component-install" data-component-id="${escapeHtml(rid)}" ${disabled ? 'disabled' : ''}>${escapeHtml(label)}</button>
    </div>`;
  }

  function componentUninstallRow(row) {
    if (row?.install_mode !== 'on_demand' || !row?.runtime_id || !row?.installed) return '';
    if (row?.status === 'installing') return '';
    const rid = row.runtime_id;
    return `<div class="lm-component-uninstall-row">
      <button class="lm-btn ghost small lm-component-uninstall-btn" type="button" data-action="component-uninstall" data-component-id="${escapeHtml(rid)}">Uninstall download</button>
    </div>`;
  }

  function renderComponentsDownloads(jobs) {
    const el = document.getElementById('componentsDownloadsList');
    if (!el) return;
    const list = Array.isArray(jobs) ? jobs : [];
    if (!list.length) {
      el.innerHTML = '<p class="lm-setting-desc">No downloads in progress. Browse the Model catalog to download GGUF or SafeTensors models.</p>';
      return;
    }
    el.innerHTML = list.map((job) => {
      const label = escapeHtml(job.repo_id || job.filename || job.job_id || 'Download');
      const pct = job.progress != null ? `${Math.round(Number(job.progress))}%` : '';
      const detail = escapeHtml(job.status_detail || job.status || 'downloading');
      return `<div class="lm-components-download-row">
        <strong>${label}</strong>
        <span class="lm-setting-desc">${detail}${pct ? ` · ${pct}` : ''}</span>
      </div>`;
    }).join('');
  }

  function updateComponentsNavBadge(payload) {
    const badge = document.getElementById('componentsNavBadge');
    if (!badge) return;
    const count = Number(payload?.attention_count || 0);
    if (count > 0) {
      badge.textContent = String(count);
      badge.classList.remove('hidden');
    } else {
      badge.textContent = '';
      badge.classList.add('hidden');
    }
  }

  function renderComponentsAttentionBanner(payload) {
    const banner = document.getElementById('componentsAttentionBanner');
    if (!banner) return;
    const missing = Number(payload?.missing_count || 0);
    const updates = Number(payload?.update_count || 0);
    const parts = [];
    if (missing > 0) parts.push(`${missing} engine${missing === 1 ? '' : 's'} need installation`);
    if (updates > 0) parts.push(`${updates} update${updates === 1 ? '' : 's'} available`);
    if (!parts.length) {
      banner.classList.add('hidden');
      banner.textContent = '';
      return;
    }
    banner.classList.remove('hidden');
    banner.textContent = parts.join(' · ') + '. Install or update below.';
  }

  function stopComponentsPolling() {
    if (!componentsPollTimer) return;
    clearInterval(componentsPollTimer);
    componentsPollTimer = null;
  }

  function startComponentsPolling() {
    if (componentsPollTimer) return;
    componentsPollTimer = window.setInterval(() => {
      if (document.body.dataset.activeView !== 'settings') return;
      if (activePanelId() !== 'dl-components') return;
      void refreshComponentsPanel({ quiet: true });
    }, 4000);
  }

  async function refreshComponentsPanel({ quiet = false } = {}) {
    const listEl = document.getElementById('componentsHubList');
    if (!listEl) return;
    if (componentsRefreshInFlight) return componentsRefreshInFlight;
    if (!quiet) listEl.innerHTML = '<p class="lm-setting-desc">Loading components…</p>';
    const run = (async () => {
      try {
        const data = await api('/api/components', { timeoutMs: 12000 });
        renderComponentsList(data?.components);
        renderComponentsDownloads(data?.active_downloads);
        renderComponentsAttentionBanner(data);
        updateComponentsNavBadge(data);
        const autoToggle = document.getElementById('componentsAutoUpdate');
        if (autoToggle) autoToggle.checked = data?.auto_update_components === true;
        const meta = document.getElementById('componentsVersionMeta');
        if (meta) {
          const checkedAt = Number(data?.version_checked_at || 0);
          const when = checkedAt ? new Date(checkedAt * 1000).toLocaleTimeString() : 'not yet checked';
          const pending = data?.version_check_pending ? ' · checking in background…' : '';
          meta.textContent = `Installed and PyPI versions · ${when}${pending} · ${data?.auto_update_components ? 'automatic updates on' : 'automatic updates off'}.`;
        }
        const versionError = document.getElementById('componentsVersionError');
        if (versionError) versionError.textContent = String(data?.version_check_error || '');
        const installing = (data?.components || []).some((row) => row?.status === 'installing');
        const pending = Boolean(data?.version_check_pending);
        if (installing || pending || Number(data?.active_download_count || 0)) startComponentsPolling();
        else stopComponentsPolling();
      } catch (err) {
        if (!quiet) {
          listEl.innerHTML = `<p class="lm-setting-desc lm-settings-load-err">${escapeHtml(err.message || 'Could not load components')}</p>`;
        }
      }
    })();
    componentsRefreshInFlight = run.finally(() => {
      componentsRefreshInFlight = null;
    });
    return componentsRefreshInFlight;
  }

  async function saveComponentsAutoUpdate(enabled) {
    const toggle = document.getElementById('componentsAutoUpdate');
    if (toggle) toggle.disabled = true;
    try {
      await api('/api/config', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ auto_update_components: Boolean(enabled) }),
        timeoutMs: 10000,
      });
      toast(enabled ? 'Automatic engine updates enabled' : 'Automatic engine updates disabled');
      if (enabled) await checkComponentsNow();
      else await refreshComponentsPanel({ quiet: true });
    } catch (err) {
      toast(err.message || 'Could not save the engine update setting', false);
      if (toggle) toggle.checked = !enabled;
    } finally {
      if (toggle) toggle.disabled = false;
    }
  }

  async function checkComponentsNow() {
    const button = document.getElementById('componentsCheckUpdatesBtn');
    if (button) button.disabled = true;
    try {
      const data = await api('/api/components/check-updates', { method: 'POST', timeoutMs: 120000 });
      renderComponentsList(data?.components);
      renderComponentsDownloads(data?.active_downloads);
      renderComponentsAttentionBanner(data);
      updateComponentsNavBadge(data);
      const auto = data?.auto_update || {};
      if (auto?.started) toast(`Update started for ${auto.runtime_id}`);
      else toast('Engine versions checked');
      void refreshComponentsPanel({ quiet: true });
    } catch (err) {
      toast(err.message || 'Could not check engine updates', false);
    } finally {
      if (button) button.disabled = false;
    }
  }

  async function installComponent(runtimeId) {
    const rid = String(runtimeId || '').trim().toLowerCase();
    if (!rid) return;
    const btn = document.querySelector(`[data-action="component-install"][data-component-id="${rid}"]`);
    if (btn) btn.disabled = true;
    try {
      const body = { force: true };
      if (rid === 'vllm') {
        const pick = document.querySelector(`[data-component-option="backend"][data-component-id="${rid}"]`);
        body.backend = pick?.value || 'auto';
      }
      if (rid === 'transformers') {
        const pick = document.querySelector(`[data-component-option="torch_variant"][data-component-id="${rid}"]`);
        body.torch_variant = pick?.value || 'auto';
      }
      if (rid === 'freetoken') {
        body.backend = 'wsl';
      }
      await api(`/api/runtimes/${encodeURIComponent(rid)}/install`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        timeoutMs: 15000,
      });
      toast(`${rid} install started`);
      void refreshComponentsPanel({ quiet: true });
    } catch (err) {
      toast(err.message || 'Could not start install', false);
      if (btn) btn.disabled = false;
    }
  }

  function openComponentConfirm({ title, message, sub = '', confirmLabel = 'Confirm', kicker = 'Remove module' }) {
    const modal = document.getElementById('deleteModelConfirmModal');
    if (!modal) return Promise.resolve(false);
    const titleEl = document.getElementById('deleteModelConfirmTitle');
    const messageEl = document.getElementById('deleteModelConfirmMessage');
    const subEl = document.getElementById('deleteModelConfirmSub');
    const confirmBtn = document.getElementById('deleteModelConfirm');
    const cancelBtn = document.getElementById('deleteModelCancel');
    const kickerEl = modal.querySelector('.df-update-kicker');
    if (titleEl) titleEl.textContent = title || 'Confirm';
    if (messageEl) messageEl.textContent = message || '';
    if (subEl) subEl.textContent = sub || '';
    if (confirmBtn) {
      confirmBtn.textContent = confirmLabel;
      confirmBtn.classList.remove('danger');
      confirmBtn.classList.add('primary');
    }
    if (kickerEl) kickerEl.textContent = kicker;
    modal.classList.add('open');
    modal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');
    return new Promise((resolve) => {
      const backdrop = modal.querySelector('.lm-modal-backdrop');
      const closeBtn = document.getElementById('deleteModelConfirmClose')
        || modal.querySelector('[data-action="close-modal"]');
      const cleanup = (result) => {
        modal.classList.remove('open');
        modal.setAttribute('aria-hidden', 'true');
        if (!document.querySelector('.lm-modal.open')) document.body.classList.remove('modal-open');
        if (confirmBtn) {
          confirmBtn.classList.add('danger');
          confirmBtn.classList.remove('primary');
          confirmBtn.textContent = 'Delete';
        }
        if (kickerEl) kickerEl.textContent = 'Delete model';
        cancelBtn?.removeEventListener('click', onCancel);
        confirmBtn?.removeEventListener('click', onConfirm);
        closeBtn?.removeEventListener('click', onClose);
        backdrop?.removeEventListener('click', onBackdrop);
        resolve(result);
      };
      const onCancel = () => cleanup(false);
      const onConfirm = () => cleanup(true);
      const onClose = () => cleanup(false);
      const onBackdrop = (e) => {
        if (e.target === backdrop) onCancel();
      };
      cancelBtn?.addEventListener('click', onCancel);
      confirmBtn?.addEventListener('click', onConfirm);
      closeBtn?.addEventListener('click', onClose);
      backdrop?.addEventListener('click', onBackdrop);
    });
  }

  async function uninstallComponent(runtimeId) {
    const rid = String(runtimeId || '').trim().toLowerCase();
    if (!rid) return;
    const label = rid === 'vllm' ? 'vLLM' : rid === 'transformers' ? 'Transformers' : rid;
    const accepted = await openComponentConfirm({
      title: `Uninstall ${label}?`,
      message: `This removes the downloaded ${label} engine from your PC. Models on disk are not deleted.`,
      sub: 'You can install again later from here or when loading a model.',
      confirmLabel: 'Uninstall',
      kicker: 'Remove module',
    });
    if (!accepted) return;
    try {
      await api(`/api/runtimes/${encodeURIComponent(rid)}/uninstall`, {
        method: 'POST',
        timeoutMs: 120000,
      });
      toast(`${label} removed`);
      void refreshComponentsPanel();
    } catch (err) {
      toast(err.message || 'Could not uninstall', false);
    }
  }

  function buildSettingsSearchIndex() {
    const items = [];
    document.querySelectorAll('.lm-settings-nav-item[data-settings-panel]').forEach((btn) => {
      const panelId = btn.dataset.settingsPanel;
      const label = btn.textContent.replace(/\s+/g, ' ').trim();
      items.push({
        panelId,
        sectionId: null,
        label,
        text: label,
        kind: 'page',
      });
    });
    document.querySelectorAll('.lm-settings-panel[data-settings-panel]').forEach((panel) => {
      const panelId = panel.dataset.settingsPanel;
      const pageTitle = panel.querySelector('.lm-settings-header h2')?.textContent?.trim() || panelId;
      panel.querySelectorAll('.lm-settings-section, .lm-setting-desc[data-settings-search]').forEach((sec, index) => {
        const strong = sec.querySelector('strong');
        const desc = sec.querySelector('.lm-setting-desc');
        const extra = sec.getAttribute('data-settings-search') || '';
        const sectionId = sec.id || `settings-sec-${panelId}-${index}`;
        if (!sec.id) sec.id = sectionId;
        const label = strong?.textContent?.trim() || pageTitle;
        const text = [pageTitle, label, desc?.textContent, extra, sec.textContent].filter(Boolean).join(' ');
        items.push({
          panelId,
          sectionId,
          label: `${pageTitle} — ${label}`,
          text,
          kind: 'section',
        });
      });
    });
    settingsSearchIndex = items;
  }

  function settingsSearchMatches(query, text) {
    const q = String(query || '').trim().toLowerCase();
    if (!q) return true;
    const hay = String(text || '').toLowerCase();
    return q.split(/\s+/).every((token) => hay.includes(token));
  }

  function renderSettingsSearchResults(query) {
    const resultsEl = document.getElementById('settingsSearchResults');
    if (!resultsEl) return;
    const q = String(query || '').trim();
    if (!q) {
      resultsEl.classList.add('hidden');
      resultsEl.innerHTML = '';
      document.querySelectorAll('.lm-settings-nav-item[data-settings-panel]').forEach((item) => {
        item.classList.remove('hidden');
      });
      document.querySelectorAll('.lm-settings-nav-section').forEach((sec) => {
        sec.classList.remove('hidden');
      });
      return;
    }
    const matches = settingsSearchIndex.filter((row) => settingsSearchMatches(q, row.text));
    const panelIds = new Set(matches.map((row) => row.panelId));
    document.querySelectorAll('.lm-settings-nav-item[data-settings-panel]').forEach((item) => {
      item.classList.toggle('hidden', !panelIds.has(item.dataset.settingsPanel));
    });
    document.querySelectorAll('.lm-settings-nav-section').forEach((sec) => {
      const nextBtn = sec.nextElementSibling;
      if (!nextBtn?.classList?.contains('lm-settings-nav-item')) {
        sec.classList.remove('hidden');
        return;
      }
      let anyVisible = false;
      let el = sec.nextElementSibling;
      while (el && !el.classList.contains('lm-settings-nav-section')) {
        if (el.classList.contains('lm-settings-nav-item') && !el.classList.contains('hidden')) anyVisible = true;
        el = el.nextElementSibling;
      }
      sec.classList.toggle('hidden', !anyVisible);
    });
    if (!matches.length) {
      resultsEl.innerHTML = '<div class="lm-settings-search-empty">No settings match your search.</div>';
      resultsEl.classList.remove('hidden');
      return;
    }
    const seen = new Set();
    const deduped = matches.filter((row) => {
      const key = `${row.panelId}:${row.sectionId || ''}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    }).slice(0, 12);
    resultsEl.innerHTML = deduped.map((row, index) => `
      <button type="button" class="lm-settings-search-hit" role="option" data-search-index="${index}" data-panel-id="${escapeHtml(row.panelId)}" data-section-id="${escapeHtml(row.sectionId || '')}">
        <span class="lm-settings-search-hit-label">${escapeHtml(row.label)}</span>
        <span class="lm-settings-search-hit-kind">${escapeHtml(row.kind === 'page' ? 'Page' : 'Section')}</span>
      </button>
    `).join('');
    resultsEl.classList.remove('hidden');
    resultsEl._hits = deduped;
  }

  function jumpToSettingsSearchHit(panelId, sectionId) {
    showPanel(panelId);
    const resultsEl = document.getElementById('settingsSearchResults');
    const input = document.getElementById('settingsSearchInput');
    if (resultsEl) {
      resultsEl.classList.add('hidden');
      resultsEl.innerHTML = '';
    }
    if (input) input.blur();
    window.requestAnimationFrame(() => {
      if (sectionId) {
        const target = document.getElementById(sectionId);
        if (target) {
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          target.classList.add('lm-settings-search-flash');
          window.setTimeout(() => target.classList.remove('lm-settings-search-flash'), 1400);
        }
      }
    });
  }

  async function persistRuntimes() {
    document.querySelectorAll('[data-rt-field]').forEach((el) => {
      const index = Number(el.dataset.rtIndex);
      const field = el.dataset.rtField;
      const row = runtimeDraft[index];
      if (!row) return;
      if (field === 'gpu_device') row.gpu_device = el.value.trim() || 'auto';
      else if (field === 'device_policy') row.device_policy = el.value;
      else if (field === 'default_voice') row.default_voice = el.value;
      else if (field === 'default_model') row.default_model = el.value;
      else if (field === 'allow_cpu_fallback') row.allow_cpu_fallback = el.checked;
      else if (field === 'vram_budget_mb') row.vram_budget_mb = Math.max(0, Number(el.value) || 0);
      else if (field === 'compute_type') row.compute_type = el.value;
      else if (field === 'language') row.language = el.value;
      else if (field === 'task') row.task = el.value;
      else if (field === 'beam_size') row.beam_size = Math.max(1, Math.min(16, Number(el.value) || 5));
      else if (field === 'vad_filter') row.vad_filter = el.checked;
      else if (field === 'cpu_threads') row.cpu_threads = Math.max(0, Number(el.value) || 0);
      else if (field === 'cfg_scale') row.cfg_scale = Math.max(0.5, Math.min(10, Number(el.value) || 1.5));
      else if (field === 'ddpm_steps') row.ddpm_steps = Math.max(1, Math.min(20, Number(el.value) || 5));
    });
    document.querySelectorAll('[data-rt-ft-field]').forEach((el) => {
      const index = Number(el.dataset.rtIndex);
      const field = el.dataset.rtFtField;
      const row = runtimeDraft[index];
      if (!row || row.runtime_id !== 'freetoken') return;
      row.freetoken_settings = row.freetoken_settings || {};
      if (field === 'moe_backend') row.freetoken_settings.moe_backend = el.value;
      else if (field === 'moe_cache_auto') row.freetoken_settings.moe_cache_auto = el.checked;
      else if (field === 'memory_ratio') row.freetoken_settings.memory_ratio = Number(el.value) || 0.9;
      else if (field === 'max_running_requests') row.freetoken_settings.max_running_requests = Number(el.value) || 4;
      else if (field === 'max_prefill_length') row.freetoken_settings.max_prefill_length = Number(el.value) || 8192;
      else if (field === 'moe_cpu_threads') row.freetoken_settings.moe_cpu_threads = Math.max(0, Number(el.value) || 0);
    });
    const payload = runtimeDraft.map((row) => ({
      id: row.id,
      runtime_id: row.runtime_id,
      label: row.label,
      port: row.port,
      gpu_device: row.gpu_device,
      device_policy: row.device_policy,
      default_voice: row.default_voice,
      default_model: row.default_model,
      allow_cpu_fallback: row.allow_cpu_fallback,
      vram_budget_mb: row.vram_budget_mb,
      compute_type: row.compute_type,
      language: row.language,
      task: row.task,
      beam_size: row.beam_size,
      vad_filter: row.vad_filter,
      temperature: row.temperature,
      cpu_threads: row.cpu_threads,
      num_workers: row.num_workers,
      cfg_scale: row.cfg_scale,
      ddpm_steps: row.ddpm_steps,
      freetoken_settings: row.runtime_id === 'freetoken' ? row.freetoken_settings : undefined,
    }));
    const body = { runtimes: payload };
    const stopToggle = document.getElementById('runtimeStopOthersToggle');
    const cpuToggle = document.getElementById('runtimeCpuWarnToggle');
    if (stopToggle) body.runtime_stop_others_on_load = stopToggle.checked;
    if (cpuToggle) body.cpu_slow_warn = cpuToggle.checked;
    try {
      const result = await api('/api/config', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        timeoutMs: 10000,
      });
      toast(result?.success ? 'Runtime settings saved.' : 'Could not save runtime settings.', !!result?.success);
    } catch (err) {
      toast(err.message || 'Could not save runtime settings.', false);
    }
    void refreshRuntimesPanel();
  }

  function copyMcpJson() {
    const text = document.getElementById('settingsMcpJson')?.textContent;
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => toast('mcp.json copied'));
  }

  function updateGatewayApiUrl() {
    const host = document.getElementById('serverSettingsHost')?.value?.trim() || '127.0.0.1';
    const port = document.getElementById('serverSettingsPort')?.value || '';
    const urlEl = document.getElementById('settingsGatewayApiUrl');
    if (urlEl && port) urlEl.textContent = `http://${host}:${port}/v1`;
  }

  function updateGatewaySummary() {
    const el = document.getElementById('settingsGatewaySummary');
    const server = window.DFlashServerLive?.activeServer?.();
    if (!el || !server) {
      if (el) el.textContent = 'No engine profile selected.';
      return;
    }
    el.innerHTML = `
      <div><strong>${escapeHtml(server.label || server.id)}</strong></div>
      <div>Profile ID · ${escapeHtml(server.id)}</div>
      <div>Preset · ${escapeHtml(server.profile || '—')}</div>
      <div>Port · ${escapeHtml(server.port)} · Context · ${escapeHtml(server.context_size)}</div>`;
  }

  async function fetchHardware({ silent = false, retries = 1 } = {}) {
    let lastError = null;
    for (let attempt = 0; attempt < retries; attempt += 1) {
      try {
        const [stats, data] = await Promise.all([
          api('/api/system-stats', { timeoutMs: 15000 }).catch(() => ({})),
          api('/api/hardware', { timeoutMs: HARDWARE_TIMEOUT_MS }),
        ]);
        hardwareLoadError = null;
        hardwareData = {
          ...data,
          cpu_percent: stats.cpu_percent,
          ram: {
            ...(data.ram || {}),
            used_gb: stats.ram_used_gb ?? data.ram?.used_gb,
            total_gb: stats.ram_total_gb ?? data.ram?.total_gb,
            percent: stats.ram_percent ?? data.ram?.percent,
          },
          gpus: (data.gpus || []).map((gpu) => {
            const live = (stats.gpus || []).find((g) => Number(g.index) === Number(gpu.index)) || {};
            return { ...gpu, ...live, index: gpu.index };
          }),
        };
        applyHardwareSettingsFromServer(data);
        if (!downloadSettingsDraft) {
          downloadSettingsDraft = { ...(data.download_settings || { parallel_connections: 4 }) };
        }
        librariesDraft = [...(data.model_libraries || hardwareData?.model_libraries || [])];
        renderWorkspacePaths();
        const panel = activePanelId();
        if (HW_PANELS.has(panel)) renderHardwareForPanel(panel);
        if (panel === 'app-settings') renderWorkspacePaths();
        if (GW_PANELS.has(panel)) renderGatewayPanel();
        return data;
      } catch (err) {
        lastError = err;
        if (attempt < retries - 1) {
          await new Promise((resolve) => window.setTimeout(resolve, 800 * (attempt + 1)));
        }
      }
    }
    throw lastError || new Error('Could not load hardware info');
  }

  async function persistHardware() {
    readHardwareDraftFromForm();
    const result = await api('/api/hardware', {
      method: 'PATCH',
      body: JSON.stringify(hardwareDraft),
    });
    hardwareDraft = { ...(result.hardware_settings || hardwareDraft) };
    const targets = Array.isArray(result.reload_targets) ? result.reload_targets : [];
    if (!targets.length) {
      toast(result.reload_message || 'Compute settings saved');
      return;
    }
    await applyHardwareReloads(targets);
  }

  function closeHardwareApplyModal() {
    const modal = document.getElementById('hardwareApplyModal');
    if (!modal) return;
    modal.classList.remove('open');
    modal.setAttribute('aria-hidden', 'true');
    if (!document.querySelector('.lm-modal.open')) document.body.classList.remove('modal-open');
  }

  function renderHardwareApplyList(items) {
    const list = document.getElementById('hardwareApplyList');
    if (!list) return;
    list.innerHTML = items.map((item) => {
      const models = (item.models || []).join(', ') || item.label;
      return `<li><strong>${escapeHtml(item.label)}</strong> — ${escapeHtml(models)} · ${escapeHtml(item.state || 'Waiting')}</li>`;
    }).join('');
  }

  async function applyHardwareReloads(targets) {
    const modal = document.getElementById('hardwareApplyModal');
    const messageEl = document.getElementById('hardwareApplyMessage');
    const closeBtn = document.getElementById('hardwareApplyClose');
    const items = targets.map((row) => ({ ...row, state: 'Waiting' }));
    if (messageEl) {
      messageEl.textContent = 'Loaded models keep the old GPU layout until they are started again. Reloading them now. You do not restart DFlash Console.';
    }
    if (closeBtn) closeBtn.hidden = true;
    renderHardwareApplyList(items);
    if (modal) {
      modal.classList.add('open');
      modal.setAttribute('aria-hidden', 'false');
      document.body.classList.add('modal-open');
    }
    let failed = 0;
    for (const item of items) {
      item.state = 'Reloading…';
      renderHardwareApplyList(items);
      try {
        await api(`/api/servers/${encodeURIComponent(item.server_id)}/reload`, {
          method: 'POST',
          timeoutMs: 0,
        });
        item.state = 'Done';
      } catch (err) {
        failed += 1;
        item.state = err.message || 'Failed';
      }
      renderHardwareApplyList(items);
    }
    if (messageEl) {
      messageEl.textContent = failed
        ? 'Some models could not be reloaded. Check Engines and try Load again.'
        : 'GPU layout is now active on the reloaded models.';
    }
    if (closeBtn) closeBtn.hidden = false;
    toast(failed ? 'GPU layout saved, but a reload failed' : 'GPU layout applied', !failed);
    window.DFlashServerLive?.refresh?.();
  }

  function scheduleHardwareSave() {
    if (filling) return;
    readHardwareDraftFromForm();
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => {
      saveTimer = null;
      persistHardware().catch((err) => toast(err.message, false));
    }, 450);
  }

  function scheduleGatewaySave() {
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => {
      saveTimer = null;
      updateGatewayApiUrl();
      window.DFlashServerLive?.saveGatewaySettings?.()
        .then(() => {
          updateGatewaySummary();
          toast('Engine settings saved');
        })
        .catch((err) => toast(err.message, false));
    }, 450);
  }

  function copyHardwareInfo() {
    if (!hardwareData) return;
    const lines = [
      `CPU: ${hardwareData.cpu?.name || '—'}`,
      `RAM: ${hardwareData.ram?.total_gb || '—'} GB`,
      `VRAM total: ${hardwareData.vram_total_gb || '—'} GB`,
      ...(hardwareData.gpus || []).map((g) => `GPU ${g.index}: ${g.name} (${g.vram_total_gb ?? g.vram_gb ?? '?'} GB)`),
      `Strategy: ${hardwareDraft?.gpu_strategy || 'single_largest'}`,
    ];
    navigator.clipboard.writeText(lines.join('\n')).then(() => toast('Hardware info copied'));
  }

  const POLL_MS = 4000;
  const POLL_BACKGROUND_MS = 15000;

  function pollDelay(lastCallMs = 0) {
    // The desktop app turns background throttling off, so its window never
    // reports itself hidden; focus tells whether someone is working in it.
    const base = document.hidden || !document.hasFocus() ? POLL_BACKGROUND_MS : POLL_MS;
    // A slow backend gets a rest four times as long as its last answer took.
    return Math.max(base, lastCallMs * 4);
  }

  function startPolling() {
    if (pollTimer || document.body.dataset.activeView !== 'settings') return;
    scheduleNextPoll();
  }

  /** The next poll is set only when the last one has ended: never two at once. */
  function scheduleNextPoll(lastCallMs = 0) {
    const timer = window.setTimeout(async () => {
      let callMs = 0;
      if (!document.hidden && document.body.dataset.activeView === 'settings') {
        const started = Date.now();
        await fetchHardware({ retries: 1 }).catch(() => {});
        callMs = Date.now() - started;
      }
      if (pollTimer === timer) scheduleNextPoll(callMs);
    }, pollDelay(lastCallMs));
    pollTimer = timer;
  }

  function stopPolling() {
    if (!pollTimer) return;
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }

  let apiProvidersState = { providers: [], catalog: [], gatewayPort: 8001 };
  let apiProviderWizard = null;

  function providerStatusMeta(provider) {
    if (!provider) return { text: 'Not configured', cls: 'gray' };
    if (provider.ready) {
      return {
        text: provider.env_api_key_present ? 'Ready (env key)' : 'Ready',
        cls: 'green',
      };
    }
    if (provider.enabled && !provider.api_key_set && !provider.env_api_key_present) {
      return { text: 'Enabled — add API key', cls: 'yellow' };
    }
    if (provider.api_key_set || provider.env_api_key_present) {
      return { text: 'Key saved — enable to advertise', cls: 'yellow' };
    }
    return { text: 'Not configured', cls: 'gray' };
  }

  function shortBaseUrl(url) {
    const text = String(url || '').trim();
    if (text.length <= 48) return text;
    return `${text.slice(0, 45)}…`;
  }

  const DEEPSEEK_MODEL_LABELS = {
    'deepseek-flash': 'DeepSeek-V4.1-Flash',
    'deepseek-v4-pro': 'DeepSeek-V4-Pro',
  };

  function defaultModelLabel(modelId) {
    const token = String(modelId || '').trim();
    if (!token) return '';
    return DEEPSEEK_MODEL_LABELS[token.toLowerCase()] || token;
  }

  function resolveModelLabel(row) {
    if (row && typeof row === 'object') {
      const custom = String(row.label || '').trim();
      if (custom) return custom;
      return defaultModelLabel(row.id || '');
    }
    return defaultModelLabel(row);
  }

  function modelEntriesFromProvider(provider) {
    const models = Array.isArray(provider?.models) ? provider.models : [];
    if (!models.length && Array.isArray(provider?.available_models)) {
      const active = new Set((provider.active_models || []).map((id) => String(id).toLowerCase()));
      return provider.available_models.map((id) => ({
        id: String(id),
        active: active.has(String(id).toLowerCase()),
        label: defaultModelLabel(id),
      }));
    }
    return models.map((row) => {
      if (row && typeof row === 'object') {
        const entry = { id: String(row.id || ''), active: row.active === true };
        if (row.manual === true) entry.manual = true;
        const custom = String(row.label || '').trim();
        entry.label = custom || defaultModelLabel(entry.id);
        return entry;
      }
      const id = String(row || '');
      return { id, active: true, label: defaultModelLabel(id) };
    }).filter((row) => row.id);
  }

  function renderApiProviderCards() {
    const listEl = document.getElementById('settingsApiProvidersList');
    const gwEl = document.getElementById('settingsApiProvidersGatewayUrl');
    if (gwEl) gwEl.textContent = `http://127.0.0.1:${Number(apiProvidersState.gatewayPort) || 8001}/v1`;
    if (!listEl) return;
    const providers = apiProvidersState.providers || [];
    if (!providers.length) {
      listEl.innerHTML = `
        <div class="lm-api-providers-empty">
          <p class="lm-setting-desc">No API providers yet. Click <strong>Add provider</strong> to connect DeepSeek, OpenAI, Groq, OpenRouter, or a custom OpenAI-compatible endpoint.</p>
        </div>`;
      return;
    }
    listEl.innerHTML = providers.map((provider) => {
      const status = providerStatusMeta(provider);
      const activeCount = Number(provider.active_model_count ?? (provider.active_models || []).length) || 0;
      const totalKnown = (provider.available_models || modelEntriesFromProvider(provider).map((m) => m.id)).length;
      const docs = provider.docs_url
        ? `<a class="lm-settings-path" href="${escapeHtml(provider.docs_url)}" target="_blank" rel="noreferrer">Docs</a>`
        : '';
      return `
        <article class="lm-api-provider-card" data-provider-id="${escapeHtml(provider.id)}">
          <div class="lm-api-provider-card-main">
            <div class="lm-api-provider-card-title">
              <strong>${escapeHtml(provider.label || provider.id)}</strong>
              <span class="lm-tag ${status.cls}">${escapeHtml(status.text)}</span>
            </div>
            <code class="lm-settings-path" title="${escapeHtml(provider.base_url || '')}">${escapeHtml(shortBaseUrl(provider.base_url || ''))}</code>
            <div class="lm-api-provider-card-meta">
              ${activeCount} active model${activeCount === 1 ? '' : 's'}${totalKnown ? ` · ${totalKnown} fetched` : ''}
              ${provider.env_api_key ? ` · Env: ${escapeHtml(provider.env_api_key)}` : ''}
              ${docs ? ` · ${docs}` : ''}
            </div>
          </div>
          <div class="lm-api-provider-card-aside">
            <label class="lm-toggle small" title="Enable provider">
              <input type="checkbox" data-provider-action="toggle-enabled" data-provider-id="${escapeHtml(provider.id)}" ${provider.enabled ? 'checked' : ''}>
              <span class="lm-toggle-track"></span>
            </label>
            <div class="lm-api-provider-card-actions">
              <button class="lm-btn ghost small" type="button" data-provider-action="edit" data-provider-id="${escapeHtml(provider.id)}">Edit</button>
              <button class="lm-btn ghost small danger" type="button" data-provider-action="delete" data-provider-id="${escapeHtml(provider.id)}">Delete</button>
            </div>
          </div>
        </article>`;
    }).join('');
  }

  async function renderApiProvidersPanel() {
    try {
      const [providersData, cfgData] = await Promise.all([
        api('/api/api-providers', { timeoutMs: 8000 }),
        api('/api/config', { timeoutMs: 8000 }).catch(() => ({ config: {} })),
      ]);
      apiProvidersState = {
        providers: providersData?.providers || [],
        catalog: providersData?.catalog || [],
        gatewayPort: Number(cfgData?.config?.gateway_port) || 8001,
      };
      renderApiProviderCards();
    } catch (err) {
      toast(err.message || 'Could not load API providers', false);
      const listEl = document.getElementById('settingsApiProvidersList');
      if (listEl) {
        listEl.innerHTML = `<p class="lm-setting-desc lm-settings-load-err">${escapeHtml(err.message || 'Could not load API providers')}</p>`;
      }
    }
  }

  function closeApiProviderWizard() {
    const modal = document.getElementById('apiProviderWizardModal');
    if (!modal) return;
    modal.classList.remove('open');
    modal.setAttribute('aria-hidden', 'true');
    if (!document.querySelector('.lm-modal.open')) document.body.classList.remove('modal-open');
    apiProviderWizard = null;
  }

  function openApiProviderWizardShell() {
    const modal = document.getElementById('apiProviderWizardModal');
    if (!modal) return;
    modal.classList.add('open');
    modal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');
  }

  function wizardPresetOptionsHtml() {
    const configured = new Set((apiProvidersState.providers || []).map((p) => String(p.id || '').toLowerCase()));
    const catalog = (apiProvidersState.catalog || []).filter((row) => !configured.has(String(row.id || '').toLowerCase()) || apiProviderWizard?.mode === 'edit');
    const presets = catalog.length
      ? catalog
      : (apiProvidersState.catalog || []);
    const cards = presets.map((row) => {
      const already = configured.has(String(row.id || '').toLowerCase()) && apiProviderWizard?.mode !== 'edit';
      return `
        <button type="button" class="lm-api-provider-pick" data-provider-pick="${escapeHtml(row.id)}" ${already ? 'disabled' : ''}>
          <strong>${escapeHtml(row.label || row.id)}</strong>
          <span class="lm-setting-desc">${escapeHtml(row.default_base_url || '')}</span>
          ${already ? '<span class="lm-tag gray">Already added</span>' : ''}
        </button>`;
    }).join('');
    return `
      <div class="lm-api-provider-pick-grid">
        ${cards}
        <button type="button" class="lm-api-provider-pick" data-provider-pick="__custom__">
          <strong>Custom provider</strong>
          <span class="lm-setting-desc">Your own OpenAI-compatible base URL</span>
        </button>
      </div>`;
  }

  function modelSubtitleFromMeta(id, metaMap) {
    const meta = metaMap && typeof metaMap === 'object' ? metaMap[id] : null;
    if (!meta || typeof meta !== 'object') return '';
    const parts = [];
    const name = meta.name || meta.display_name;
    if (name && String(name) !== String(id)) parts.push(String(name));
    if (meta.owned_by) parts.push(`owned_by: ${meta.owned_by}`);
    if (meta.description) parts.push(String(meta.description));
    return parts.join(' · ');
  }

  function wizardModelsChecklistHtml(models, metaMap) {
    const rows = Array.isArray(models) ? models : [];
    if (!rows.length) {
      return `<p class="lm-setting-desc" id="apiProviderWizardModelsEmpty">No models yet. Enter an API key and click <strong>Test &amp; fetch models</strong>, or add a model id manually below.</p>`;
    }
    return `
      <div class="lm-api-provider-models" id="apiProviderWizardModels">
        ${rows.map((row) => {
          const id = String(row.id || row || '');
          const active = row && typeof row === 'object' ? row.active === true : false;
          const manual = row && typeof row === 'object' ? row.manual === true : false;
          const friendly = resolveModelLabel(row && typeof row === 'object' ? row : { id });
          const subtitle = modelSubtitleFromMeta(id, metaMap);
          const tags = [
            manual ? '<span class="lm-tag gray" title="Manually added / not in last fetch">manual</span>' : '',
            active ? '<span class="lm-tag dim">Active</span>' : '',
          ].filter(Boolean).join('');
          const removeBtn = manual
            ? `<button type="button" class="lm-icon-btn lm-api-provider-model-remove" data-model-remove="${escapeHtml(id)}" title="Remove custom model" aria-label="Remove ${escapeHtml(id)}">&times;</button>`
            : '';
          return `
            <div class="lm-api-provider-model-row">
              <label class="lm-api-provider-model-check" title="Active in library / gateway">
                <input type="checkbox" data-model-id="${escapeHtml(id)}" ${active ? 'checked' : ''}>
              </label>
              <input type="text" class="lm-input lm-api-provider-model-label" data-model-label="${escapeHtml(id)}" value="${escapeHtml(friendly)}" placeholder="${escapeHtml(defaultModelLabel(id) || id)}" autocomplete="off" spellcheck="false" title="Friendly display name">
              <code class="lm-api-provider-model-id" title="API model id (sent to provider)">${escapeHtml(id)}</code>
              <span class="lm-api-provider-model-aside">${tags}${removeBtn}</span>
              ${subtitle ? `<span class="lm-api-provider-model-sub">${escapeHtml(subtitle)}</span>` : ''}
            </div>`;
        }).join('')}
      </div>`;
  }

  function renderApiProviderWizard() {
    const body = document.getElementById('apiProviderWizardBody');
    const titleEl = document.getElementById('apiProviderWizardTitle');
    const subEl = document.getElementById('apiProviderWizardSubtitle');
    const backBtn = document.getElementById('apiProviderWizardBack');
    const testBtn = document.getElementById('apiProviderWizardTest');
    const saveBtn = document.getElementById('apiProviderWizardSave');
    const enableWrap = document.getElementById('apiProviderWizardEnableWrap');
    const enableEl = document.getElementById('apiProviderWizardEnabled');
    if (!body || !apiProviderWizard) return;

    const step = apiProviderWizard.step || 'pick';
    const isEdit = apiProviderWizard.mode === 'edit';
    if (titleEl) titleEl.textContent = isEdit ? `Edit ${apiProviderWizard.label || apiProviderWizard.id}` : (step === 'pick' ? 'Add provider' : `Configure ${apiProviderWizard.label || 'provider'}`);
    if (subEl) {
      subEl.textContent = step === 'pick'
        ? 'Choose a known OpenAI-compatible provider or add a custom endpoint.'
        : 'Set the API key, test the connection to pull live models, then mark which models are active.';
    }
    if (backBtn) backBtn.style.display = (!isEdit && step === 'configure') ? '' : 'none';
    if (testBtn) testBtn.style.display = step === 'configure' ? '' : 'none';
    if (saveBtn) {
      saveBtn.style.display = step === 'configure' ? '' : 'none';
      saveBtn.textContent = isEdit ? 'Save changes' : 'Save provider';
    }
    if (enableWrap) enableWrap.hidden = step !== 'configure';
    if (enableEl && step === 'configure') enableEl.checked = !!apiProviderWizard.enabled;

    if (step === 'pick') {
      body.innerHTML = wizardPresetOptionsHtml();
      return;
    }

    const keyHint = apiProviderWizard.env_api_key_present
      ? `Using ${apiProviderWizard.env_api_key} from the environment (overrides a saved key). Leave blank to keep the saved key.`
      : (apiProviderWizard.api_key_set
        ? `Saved key ${apiProviderWizard.api_key_preview || '••••'}. Leave blank to keep it, or paste a new key to replace.`
        : 'Paste your API key, then Test & fetch models.');

    let statusText = apiProviderWizard.fetchStatus || '';
    if (!statusText && !apiProviderWizard.models_fetched && (apiProviderWizard.models || []).length) {
      statusText = 'Run Test & fetch models to refresh from the provider.';
    }

    const metaMap = apiProviderWizard.available_models_meta || {};

    body.innerHTML = `
      <div class="lm-api-provider-fields-row">
        <div class="lm-field">
          <label for="apiProviderWizardLabel">Label</label>
          <input type="text" class="lm-input" id="apiProviderWizardLabel" value="${escapeHtml(apiProviderWizard.label || '')}" autocomplete="off" spellcheck="false">
        </div>
        <div class="lm-field">
          <label for="apiProviderWizardBaseUrl">Base URL</label>
          <input type="text" class="lm-input" id="apiProviderWizardBaseUrl" value="${escapeHtml(apiProviderWizard.base_url || '')}" autocomplete="off" spellcheck="false" placeholder="https://api.example.com/v1">
        </div>
        <div class="lm-field">
          <label for="apiProviderWizardApiKey">API key</label>
          <input type="password" class="lm-input" id="apiProviderWizardApiKey" value="${escapeHtml(apiProviderWizard.typedKey || '')}" placeholder="${escapeHtml(apiProviderWizard.api_key_set ? (apiProviderWizard.api_key_preview || '•••• saved') : 'sk-…')}" autocomplete="off" spellcheck="false">
        </div>
      </div>
      ${apiProviderWizard.isCustom ? `
      <div class="lm-field">
        <label for="apiProviderWizardId">Provider id</label>
        <input type="text" class="lm-input" id="apiProviderWizardId" value="${escapeHtml(apiProviderWizard.id || '')}" ${isEdit ? 'readonly' : ''} autocomplete="off" spellcheck="false" placeholder="my-provider">
      </div>` : ''}
      <p class="lm-setting-desc" id="apiProviderWizardKeyHint">${escapeHtml(keyHint)}</p>
      <div class="lm-field">
        <div class="lm-api-provider-models-head">
          <label>Models</label>
          <span class="lm-setting-desc">Friendly name is editable; the real API id stays visible and is what chat/gateway send. Only checked models appear in the Models library / gateway.${apiProviderWizard.id === 'deepseek' ? ' After a first successful fetch, official DeepSeek ids present in the response are pre-checked.' : ''}</span>
        </div>
        ${wizardModelsChecklistHtml(apiProviderWizard.models || [], metaMap)}
        <div class="lm-api-provider-manual-add">
          <input type="text" class="lm-input" id="apiProviderWizardManualModel" placeholder="Add model id" autocomplete="off" spellcheck="false">
          <button type="button" class="lm-btn ghost small" id="apiProviderWizardManualAdd">Add</button>
        </div>
      </div>
      <p class="lm-setting-desc ${apiProviderWizard.fetchError ? 'lm-settings-load-err' : ''}" id="apiProviderWizardStatus">${escapeHtml(statusText)}</p>
    `;
  }

  function readWizardFormIntoState() {
    if (!apiProviderWizard || apiProviderWizard.step !== 'configure') return;
    const labelEl = document.getElementById('apiProviderWizardLabel');
    const idEl = document.getElementById('apiProviderWizardId');
    const baseEl = document.getElementById('apiProviderWizardBaseUrl');
    const keyEl = document.getElementById('apiProviderWizardApiKey');
    const enabledEl = document.getElementById('apiProviderWizardEnabled');
    if (labelEl) apiProviderWizard.label = String(labelEl.value || '').trim();
    if (idEl && apiProviderWizard.isCustom && apiProviderWizard.mode !== 'edit') {
      apiProviderWizard.id = String(idEl.value || '').trim().toLowerCase().replace(/_/g, '-');
    }
    if (baseEl) apiProviderWizard.base_url = String(baseEl.value || '').trim();
    if (keyEl) {
      const typed = String(keyEl.value || '');
      // The wizard re-renders after Test & fetch models and the password input
      // is rebuilt. Keep a previously captured key so a following Save still
      // sends api_key instead of silently dropping it.
      if (typed) apiProviderWizard.typedKey = typed;
      apiProviderWizard.keyDirty = typed.length > 0 || apiProviderWizard.keyDirty;
    }
    if (enabledEl) apiProviderWizard.enabled = !!enabledEl.checked;
    const checks = document.querySelectorAll('#apiProviderWizardModels input[data-model-id]');
    if (checks.length) {
      const prevById = new Map((apiProviderWizard.models || []).map((row) => [String(row.id || '').toLowerCase(), row]));
      apiProviderWizard.models = Array.from(checks).map((input) => {
        const id = String(input.getAttribute('data-model-id') || '');
        const prev = prevById.get(id.toLowerCase()) || {};
        const rowEl = input.closest('.lm-api-provider-model-row');
        const labelEl = rowEl?.querySelector('input[data-model-label]');
        const typedLabel = labelEl ? String(labelEl.value || '').trim() : String(prev.label || '').trim();
        const entry = { id, active: !!input.checked };
        if (prev.manual === true) entry.manual = true;
        if (typedLabel) entry.label = typedLabel;
        return entry;
      }).filter((row) => row.id);
    }
  }

  function openAddApiProviderWizard() {
    apiProviderWizard = {
      mode: 'add',
      step: 'pick',
      id: '',
      label: '',
      base_url: '',
      enabled: true,
      models: [],
      available_models: [],
      available_models_meta: {},
      models_fetched: false,
      isCustom: false,
      api_key_set: false,
      keyDirty: false,
      typedKey: '',
      fetchStatus: '',
      fetchError: false,
    };
    openApiProviderWizardShell();
    renderApiProviderWizard();
  }

  function openEditApiProviderWizard(providerId) {
    const provider = (apiProvidersState.providers || []).find((row) => row.id === providerId);
    if (!provider) {
      toast('Provider not found', false);
      return;
    }
    const entries = modelEntriesFromProvider(provider).map((row) => {
      const src = (provider.models || []).find((m) => m && String(m.id || '').toLowerCase() === String(row.id).toLowerCase());
      if (src && src.manual === true) row.manual = true;
      return row;
    });
    apiProviderWizard = {
      mode: 'edit',
      step: 'configure',
      id: provider.id,
      label: provider.label || provider.id,
      base_url: provider.base_url || '',
      enabled: !!provider.enabled,
      models: entries,
      available_models: provider.available_models || [],
      available_models_meta: provider.available_models_meta || {},
      models_fetched: !!provider.models_fetched,
      isCustom: !provider.is_catalog,
      api_key_set: !!provider.api_key_set,
      api_key_preview: provider.api_key_preview || '',
      env_api_key: provider.env_api_key || '',
      env_api_key_present: !!provider.env_api_key_present,
      docs_url: provider.docs_url || '',
      keyDirty: false,
      typedKey: '',
      fetchStatus: '',
      fetchError: false,
    };
    openApiProviderWizardShell();
    renderApiProviderWizard();
  }

  function selectWizardPreset(pickId) {
    if (pickId === '__custom__') {
      apiProviderWizard = {
        ...(apiProviderWizard || {}),
        mode: 'add',
        step: 'configure',
        id: '',
        label: 'Custom provider',
        base_url: 'https://api.openai.com/v1',
        enabled: true,
        models: [],
        available_models: [],
        available_models_meta: {},
        models_fetched: false,
        isCustom: true,
        api_key_set: false,
        keyDirty: false,
        typedKey: '',
        fetchStatus: '',
        fetchError: false,
      };
      renderApiProviderWizard();
      return;
    }
    const preset = (apiProvidersState.catalog || []).find((row) => row.id === pickId);
    if (!preset) {
      toast('Unknown provider preset', false);
      return;
    }
    apiProviderWizard = {
      mode: 'add',
      step: 'configure',
      id: preset.id,
      label: preset.label || preset.id,
      base_url: preset.default_base_url || '',
      enabled: true,
      models: [],
      available_models: [],
      available_models_meta: {},
      models_fetched: false,
      isCustom: false,
      api_key_set: false,
      env_api_key: preset.env_api_key || '',
      env_api_key_present: false,
      docs_url: preset.docs_url || '',
      keyDirty: false,
      typedKey: '',
      fetchStatus: 'Enter an API key and click Test & fetch models.',
      fetchError: false,
    };
    renderApiProviderWizard();
  }

  async function testWizardProvider() {
    readWizardFormIntoState();
    if (!apiProviderWizard) return;
    const baseUrl = String(apiProviderWizard.base_url || '').trim();
    const typedKey = String(apiProviderWizard.typedKey || '').trim();
    if (!baseUrl) {
      toast('Base URL is required', false);
      return;
    }
    const body = { base_url: baseUrl };
    if (typedKey) body.api_key = typedKey;
    const statusEl = document.getElementById('apiProviderWizardStatus');
    if (statusEl) {
      statusEl.classList.remove('lm-settings-load-err');
      statusEl.textContent = 'Testing connection…';
    }
    try {
      let result;
      if (apiProviderWizard.mode === 'edit' && apiProviderWizard.id && (typedKey || apiProviderWizard.api_key_set || apiProviderWizard.env_api_key_present)) {
        result = await api(`/api/api-providers/${encodeURIComponent(apiProviderWizard.id)}/test`, {
          method: 'POST',
          body: JSON.stringify(body),
          timeoutMs: 25000,
        });
      } else {
        if (!typedKey) {
          toast('Enter an API key to test', false);
          if (statusEl) statusEl.textContent = '';
          return;
        }
        result = await api('/api/api-providers/fetch-models', {
          method: 'POST',
          body: JSON.stringify({
            api_key: typedKey,
            base_url: baseUrl,
            provider_id: apiProviderWizard.id || 'custom',
          }),
          timeoutMs: 25000,
        });
      }
      const suggested = result?.suggested_models;
      const fetched = result?.models || result?.upstream_models || [];
      const upstream = Array.isArray(result?.upstream) ? result.upstream : [];
      const meta = result?.available_models_meta || {};
      if (upstream.length && !Object.keys(meta).length) {
        upstream.forEach((row) => {
          if (!row || typeof row !== 'object' || !row.id) return;
          const extras = { ...row };
          delete extras.id;
          if (Object.keys(extras).length) meta[String(row.id)] = extras;
        });
      }
      const prevById = new Map((apiProviderWizard.models || []).map((m) => [String(m.id).toLowerCase(), m]));
      if (Array.isArray(suggested) && suggested.length) {
        apiProviderWizard.models = suggested.map((row) => {
          const id = String(row.id || '');
          const prev = prevById.get(id.toLowerCase()) || {};
          const entry = {
            id,
            active: row.active === true,
          };
          if (row.manual === true || prev.manual === true) entry.manual = true;
          const label = String(row.label || prev.label || '').trim() || defaultModelLabel(id);
          if (label) entry.label = label;
          return entry;
        }).filter((row) => row.id);
      } else {
        const prevActive = new Set((apiProviderWizard.models || []).filter((m) => m.active).map((m) => String(m.id).toLowerCase()));
        if (apiProviderWizard.id === 'deepseek' && !prevActive.size) {
          ['deepseek-flash', 'deepseek-v4-pro'].forEach((id) => {
            if (fetched.some((f) => String(f).toLowerCase() === id)) prevActive.add(id);
          });
        }
        const fetchedKeys = new Set(fetched.map((id) => String(id).toLowerCase()));
        apiProviderWizard.models = fetched.map((id) => {
          const token = String(id);
          const prev = prevById.get(token.toLowerCase()) || {};
          const entry = {
            id: token,
            active: prevActive.has(token.toLowerCase()),
          };
          const label = String(prev.label || '').trim() || defaultModelLabel(token);
          if (label) entry.label = label;
          if (prev.manual === true) entry.manual = true;
          return entry;
        });
        // Keep previously active / manual ids not returned by provider.
        prevById.forEach((prev, key) => {
          if (fetchedKeys.has(key)) return;
          if (prev.active || prev.manual) {
            const entry = {
              id: String(prev.id),
              active: prev.active === true,
              manual: true,
            };
            const label = String(prev.label || '').trim() || defaultModelLabel(prev.id);
            if (label) entry.label = label;
            apiProviderWizard.models.push(entry);
          }
        });
      }
      apiProviderWizard.available_models = fetched.map(String);
      apiProviderWizard.available_models_meta = meta;
      apiProviderWizard.models_fetched = true;
      apiProviderWizard.fetchError = false;
      const modelsUrl = result?.models_url ? ` · ${result.models_url}` : '';
      apiProviderWizard.fetchStatus = `Connected · ${fetched.length} model(s) from provider${modelsUrl}`;
      toast(`Connected · ${fetched.length} model(s)`, true);
      renderApiProviderWizard();
    } catch (err) {
      apiProviderWizard.fetchError = true;
      apiProviderWizard.fetchStatus = err.message || 'Test failed';
      toast(err.message || 'Provider test failed', false);
      if (statusEl) {
        statusEl.classList.add('lm-settings-load-err');
        statusEl.textContent = apiProviderWizard.fetchStatus;
      }
    }
  }

  async function saveWizardProvider() {
    readWizardFormIntoState();
    if (!apiProviderWizard) return;
    let providerId = String(apiProviderWizard.id || '').trim().toLowerCase();
    if (!providerId) {
      toast('Provider id is required', false);
      return;
    }
    if (!/^[a-z0-9][a-z0-9-]{0,63}$/.test(providerId)) {
      toast('Provider id must be lowercase letters, numbers, or dashes', false);
      return;
    }
    const baseUrl = String(apiProviderWizard.base_url || '').trim();
    if (!baseUrl) {
      toast('Base URL is required', false);
      return;
    }
    const patch = {
      id: providerId,
      label: String(apiProviderWizard.label || providerId).trim() || providerId,
      enabled: !!apiProviderWizard.enabled,
      base_url: baseUrl,
      models: (apiProviderWizard.models || []).map((row) => {
        const entry = {
          id: String(row.id || ''),
          active: row.active === true,
        };
        if (row.manual === true) entry.manual = true;
        const label = String(row.label || '').trim();
        if (label) entry.label = label;
        return entry;
      }).filter((row) => row.id),
      available_models: (apiProviderWizard.available_models || []).map(String),
      available_models_meta: apiProviderWizard.available_models_meta || {},
      models_fetched: !!apiProviderWizard.models_fetched,
    };
    const typedKey = String(apiProviderWizard.typedKey || '').trim();
    if (typedKey) patch.api_key = typedKey;

    // If adding with a new key and no models fetched yet, auto-test first.
    if (typedKey && !(apiProviderWizard.models || []).length) {
      try {
        await testWizardProvider();
        readWizardFormIntoState();
        patch.models = (apiProviderWizard.models || []).map((row) => {
          const entry = {
            id: String(row.id || ''),
            active: row.active === true,
          };
          if (row.manual === true) entry.manual = true;
          const label = String(row.label || '').trim();
          if (label) entry.label = label;
          return entry;
        }).filter((row) => row.id);
        patch.available_models = (apiProviderWizard.available_models || []).map(String);
        patch.available_models_meta = apiProviderWizard.available_models_meta || {};
        patch.models_fetched = !!apiProviderWizard.models_fetched;
      } catch (_) {
        /* toast already shown */
      }
    }

    try {
      const result = await api('/api/api-providers', {
        method: 'PUT',
        body: JSON.stringify({ providers: [patch] }),
      });
      toast(result?.success ? 'Provider saved' : 'Could not save provider', !!result?.success);
      closeApiProviderWizard();
      await renderApiProvidersPanel();
    } catch (err) {
      toast(err.message || 'Could not save provider', false);
    }
  }

  async function toggleProviderEnabled(providerId, enabled) {
    try {
      await api('/api/api-providers', {
        method: 'PUT',
        body: JSON.stringify({ providers: [{ id: providerId, enabled: !!enabled }] }),
      });
      await renderApiProvidersPanel();
    } catch (err) {
      toast(err.message || 'Could not update provider', false);
      await renderApiProvidersPanel();
    }
  }

  async function deleteApiProvider(providerId) {
    const provider = (apiProvidersState.providers || []).find((row) => row.id === providerId);
    const label = provider?.label || providerId;
    const confirmed = await openComponentConfirm({
      title: `Delete ${label}?`,
      message: `Remove provider "${label}" from Settings? Active models will disappear from the gateway and Models library.`,
      sub: 'The API key stored for this provider will be deleted from config.json.',
      confirmLabel: 'Delete provider',
      kicker: 'API providers',
      danger: true,
    });
    if (!confirmed) return;
    try {
      const result = await api(`/api/api-providers/${encodeURIComponent(providerId)}`, {
        method: 'DELETE',
      });
      toast(result?.success ? `Deleted ${label}` : 'Could not delete provider', !!result?.success);
      await renderApiProvidersPanel();
    } catch (err) {
      toast(err.message || 'Could not delete provider', false);
    }
  }

  function bindApiProviderUi() {
    document.getElementById('settingsApiProviderAdd')?.addEventListener('click', () => openAddApiProviderWizard());
    document.getElementById('settingsApiProvidersList')?.addEventListener('click', (event) => {
      const btn = event.target.closest('[data-provider-action]');
      if (!btn) return;
      const action = btn.getAttribute('data-provider-action');
      const providerId = btn.getAttribute('data-provider-id');
      if (!providerId) return;
      if (action === 'edit') openEditApiProviderWizard(providerId);
      if (action === 'delete') void deleteApiProvider(providerId);
    });
    document.getElementById('settingsApiProvidersList')?.addEventListener('change', (event) => {
      const input = event.target.closest('input[data-provider-action="toggle-enabled"]');
      if (!input) return;
      void toggleProviderEnabled(input.getAttribute('data-provider-id'), input.checked);
    });

    document.getElementById('apiProviderWizardClose')?.addEventListener('click', () => closeApiProviderWizard());
    document.getElementById('apiProviderWizardCancel')?.addEventListener('click', () => closeApiProviderWizard());
    document.getElementById('apiProviderWizardBack')?.addEventListener('click', () => {
      if (!apiProviderWizard || apiProviderWizard.mode === 'edit') return;
      apiProviderWizard.step = 'pick';
      renderApiProviderWizard();
    });
    document.getElementById('apiProviderWizardTest')?.addEventListener('click', () => void testWizardProvider());
    document.getElementById('apiProviderWizardSave')?.addEventListener('click', () => void saveWizardProvider());
    document.getElementById('apiProviderWizardBody')?.addEventListener('click', (event) => {
      const pick = event.target.closest('[data-provider-pick]');
      if (pick) {
        selectWizardPreset(pick.getAttribute('data-provider-pick'));
        return;
      }
      const removeBtn = event.target.closest('[data-model-remove]');
      if (removeBtn) {
        event.preventDefault();
        removeWizardManualModel(removeBtn.getAttribute('data-model-remove'));
        return;
      }
      if (event.target.closest('#apiProviderWizardManualAdd')) {
        event.preventDefault();
        addWizardManualModel();
      }
    });
    document.getElementById('apiProviderWizardBody')?.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && event.target?.id === 'apiProviderWizardManualModel') {
        event.preventDefault();
        addWizardManualModel();
      }
    });
    document.getElementById('apiProviderWizardEnabled')?.addEventListener('change', (event) => {
      if (!apiProviderWizard) return;
      apiProviderWizard.enabled = !!event.target.checked;
    });
    document.getElementById('apiProviderWizardModal')?.querySelector('.lm-modal-backdrop')?.addEventListener('click', (event) => {
      if (event.target?.classList?.contains('lm-modal-backdrop')) closeApiProviderWizard();
    });
  }

  function addWizardManualModel() {
    if (!apiProviderWizard || apiProviderWizard.step !== 'configure') return;
    readWizardFormIntoState();
    const input = document.getElementById('apiProviderWizardManualModel');
    const raw = String(input?.value || '').trim();
    if (!raw) {
      toast('Enter a model id', false);
      return;
    }
    const key = raw.toLowerCase();
    const existing = (apiProviderWizard.models || []).find((row) => String(row.id).toLowerCase() === key);
    if (existing) {
      existing.active = true;
      existing.manual = true;
      if (!String(existing.label || '').trim()) existing.label = defaultModelLabel(existing.id);
      toast(`Activated ${existing.id}`, true);
    } else {
      apiProviderWizard.models = [
        ...(apiProviderWizard.models || []),
        { id: raw, active: true, manual: true, label: defaultModelLabel(raw) },
      ];
      toast(`Added ${raw}`, true);
    }
    if (input) input.value = '';
    renderApiProviderWizard();
  }

  function removeWizardManualModel(modelId) {
    if (!apiProviderWizard) return;
    readWizardFormIntoState();
    const key = String(modelId || '').toLowerCase();
    apiProviderWizard.models = (apiProviderWizard.models || []).filter((row) => String(row.id).toLowerCase() !== key);
    renderApiProviderWizard();
  }

  function bind() {
    document.querySelectorAll('[data-action="open-settings-panel"]').forEach((btn) => {
      btn.addEventListener('click', () => {
        openSettings(btn.dataset.settingsPanel || DEFAULT_PANEL);
      });
    });

    document.querySelector('[data-action="open-hardware-settings"]')?.addEventListener('click', () => {
      openSettings('hw-strategy');
    });

    document.querySelectorAll('.lm-settings-nav-item[data-settings-panel]').forEach((item) => {
      item.addEventListener('click', () => {
        showPanel(item.dataset.settingsPanel);
      });
    });

    gpuStrategyInputs().forEach((el) => {
      el.addEventListener('change', scheduleHardwareSave);
    });
    gpuPerformanceInputs().forEach((el) => {
      el.addEventListener('change', scheduleHardwareSave);
    });
    document.getElementById('hardwareApplyClose')?.addEventListener('click', closeHardwareApplyModal);
    document.getElementById('settingsLimitDedicatedVram')?.addEventListener('change', scheduleHardwareSave);
    document.getElementById('settingsOffloadKvGpu')?.addEventListener('change', scheduleHardwareSave);
    document.getElementById('settingsGpuOwnershipPolicy')?.addEventListener('change', scheduleHardwareSave);
    document.getElementById('settingsHardwareCopy')?.addEventListener('click', copyHardwareInfo);
    document.getElementById('settingsMcpCopy')?.addEventListener('click', copyMcpJson);
    document.getElementById('runtimeSettingsSave')?.addEventListener('click', () => void persistRuntimes());
    document.getElementById('componentsHubList')?.addEventListener('click', (e) => {
      const installBtn = e.target.closest('[data-action="component-install"]');
      if (installBtn) {
        void installComponent(installBtn.dataset.componentId);
        return;
      }
      const uninstallBtn = e.target.closest('[data-action="component-uninstall"]');
      if (uninstallBtn) void uninstallComponent(uninstallBtn.dataset.componentId);
    });
    document.querySelectorAll('[data-action="open-catalog-tab"]').forEach((btn) => {
      btn.addEventListener('click', () => window.DFlashShell?.setView?.('catalog'));
    });
    document.querySelectorAll('[data-action="open-downloads-tab"]').forEach((btn) => {
      btn.addEventListener('click', () => window.DFlashShell?.setView?.('downloads'));
    });

    const searchInput = document.getElementById('settingsSearchInput');
    const searchResults = document.getElementById('settingsSearchResults');
    if (searchInput) {
      searchInput.addEventListener('input', () => renderSettingsSearchResults(searchInput.value));
      searchInput.addEventListener('focus', () => {
        if (searchInput.value.trim()) renderSettingsSearchResults(searchInput.value);
      });
      searchInput.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          searchInput.value = '';
          renderSettingsSearchResults('');
        }
      });
    }
    if (searchResults) {
      searchResults.addEventListener('click', (e) => {
        const hit = e.target.closest('.lm-settings-search-hit');
        if (!hit) return;
        jumpToSettingsSearchHit(hit.dataset.panelId, hit.dataset.sectionId || '');
      });
    }
    document.addEventListener('click', (e) => {
      if (!e.target.closest('.lm-settings-search-bar')) {
        if (searchResults && !searchInput?.value?.trim()) searchResults.classList.add('hidden');
      }
    });

    buildSettingsSearchIndex();
    window.addEventListener('focus', () => {
      if (document.body.dataset.activeView !== 'settings') return;
      if (hardwareDirty()) return;
      void fetchHardware({ retries: 1 }).catch(() => {});
    });
    document.getElementById('runtimeSettingsList')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-action="stt-load"], [data-action="stt-unload"]');
      if (!btn) return;
      const action = btn.dataset.action === 'stt-unload' ? 'unload' : 'load';
      void runSttAction(Number(btn.dataset.rtIndex || 0), action);
    });
    document.getElementById('settingsAddLibrary')?.addEventListener('click', openLibraryBrowse);
    document.getElementById('settingsScanLibrary')?.addEventListener('click', openLibraryScan);
    document.getElementById('settingsDownloadLibrary')?.addEventListener('change', scheduleLibrariesSave);
    document.getElementById('settingsDownloadConnections')?.addEventListener('change', scheduleDownloadSettingsSave);
    document.getElementById('settingsDownloadBenchmarkBtn')?.addEventListener('click', () => void runDownloadBenchmark());
    document.getElementById('settingsExportConfig')?.addEventListener('click', () => void exportConfigFile());
    document.getElementById('settingsImportConfig')?.addEventListener('click', () => void importConfigFile());
    document.getElementById('settingsExportPresets')?.addEventListener('click', () => void exportPresetFiles());
    document.getElementById('settingsImportPresets')?.addEventListener('click', () => void importPresetFiles());

    ['serverSettingsPort', 'serverSettingsHost', 'serverSettingsContext', 'serverSettingsContextMax', 'serverSettingsIdle',
      'serverSettingsProfile', 'serverSettingsGpu',
      'llamaSettingsGpuLayers', 'llamaSettingsFlashAttention', 'llamaSettingsParallelSlots',
      'llamaSettingsCpuThreads', 'llamaSettingsEvalBatch', 'llamaSettingsPhysicalBatch',
      'llamaSettingsTemperature', 'llamaSettingsTopP', 'llamaSettingsTopK', 'llamaSettingsRepeatPenalty',
      'llamaSettingsMaxTokens', 'llamaSettingsReasoningEffort'].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener('change', scheduleGatewaySave);
      el.addEventListener('input', () => {
        if (id === 'serverSettingsPort' || id === 'serverSettingsHost') updateGatewayApiUrl();
      });
    });

    ['settingsGatewayPort', 'settingsGatewayServer'].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener('change', () => {
        if (id === 'settingsGatewayPort') updateGatewayUrl();
        void saveGatewayConfig();
      });
      if (id === 'settingsGatewayPort') {
        el.addEventListener('input', updateGatewayUrl);
      }
    });

    document.getElementById('serverSettingsPick')?.addEventListener('change', () => {
      renderGatewayPanel();
    });
    document.getElementById('llamaSettingsPick')?.addEventListener('change', () => {
      renderGatewayPanel();
    });
    document.getElementById('componentsAutoUpdate')?.addEventListener('change', (event) => {
      void saveComponentsAutoUpdate(event.target.checked);
    });
    document.getElementById('componentsCheckUpdatesBtn')?.addEventListener('click', () => {
      void checkComponentsNow();
    });
    bindApiProviderUi();
  }

  document.addEventListener('DOMContentLoaded', () => {
    bind();
    void ensureSettingsData().catch(() => {});
  });

  window.DFlashSettingsLive = {
    showPanel,
    activePanelId,
    openSettings,
    onViewEnter,
    onViewLeave,
    refresh: fetchHardware,
    refreshRuntimesPanel,
    refreshComponentsPanel,
    addLibrariesFromScan,
    addLibraryFromBrowse,
    importLibraryAndAdd,
    importLibrariesAndAdd,
  };
})();
