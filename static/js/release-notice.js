/**
 * Show a note when GitHub has a newer release than this running server.
 * On a Linux Git checkout the Console can update itself: a pop-up offers
 * "Update now", which runs scripts/update-linux.sh and restarts the server.
 */
(function () {
  const { api } = window.ConsoleApi || {};
  const LATER_KEY = 'dflash.selfUpdate.later';
  const LATER_MS = 24 * 60 * 60 * 1000;
  const POLL_MS = 2000;
  const RESTART_WAIT_MS = 5 * 60 * 1000;

  let notice = null;
  let updating = false;

  const el = (id) => document.getElementById(id);

  function runningInDesktopApp() {
    return Boolean(window.DFlashDesktop);
  }

  function canUpdate(data) {
    return Boolean(data?.update_available && data.can_self_update && data.latest_version);
  }

  function showReleaseNotice(data) {
    notice = data || null;
    const banner = el('dfReleaseNotice');
    const text = el('dfReleaseNoticeText');
    const link = el('dfReleaseNoticeLink');
    if (!banner || !text) return;
    if (runningInDesktopApp() || !data?.update_available || !data.message) {
      banner.classList.add('hidden');
      return;
    }
    text.textContent = data.message;
    if (link && data.release_url) link.href = data.release_url;
    el('dfReleaseNoticeUpdate')?.classList.toggle('hidden', !canUpdate(data));
    banner.classList.remove('hidden');
    if (canUpdate(data) && !laterChosen(data.latest_version)) openPrompt();
  }

  function laterChosen(version) {
    try {
      const saved = JSON.parse(localStorage.getItem(LATER_KEY) || 'null');
      return saved?.version === version && Date.now() - Number(saved.at || 0) < LATER_MS;
    } catch {
      return false;
    }
  }

  function rememberLater(version) {
    try {
      localStorage.setItem(LATER_KEY, JSON.stringify({ version, at: Date.now() }));
    } catch {
      /* private mode: the pop-up simply shows again next time */
    }
  }

  function setPromptOpen(open) {
    const modal = el('serverUpdateModal');
    if (!modal) return;
    modal.classList.toggle('open', Boolean(open));
    modal.setAttribute('aria-hidden', open ? 'false' : 'true');
    document.body.classList.toggle('modal-open', Boolean(open));
  }

  function setProgress(message, { busy = updating, failed = false } = {}) {
    const progress = el('serverUpdateProgress');
    if (progress) {
      progress.textContent = message || '';
      progress.classList.toggle('hidden', !message);
      progress.classList.toggle('df-update-failed', failed);
    }
    const install = el('serverUpdateInstall');
    if (install) {
      install.disabled = busy;
      install.textContent = busy ? 'Updating…' : (failed ? 'Try again' : 'Update now');
    }
    const later = el('serverUpdateLater');
    if (later) later.disabled = busy;
  }

  function openPrompt() {
    if (!canUpdate(notice)) return;
    const version = notice.latest_version;
    const title = el('serverUpdateTitle');
    if (title) title.textContent = `DFlash Console ${version} is available`;
    const message = el('serverUpdateMessage');
    if (message) {
      message.textContent = `You have ${notice.current_version}. Update now downloads ${version}, `
        + 'installs it, and restarts DFlash Console. It takes about a minute; loaded models reload afterwards.';
    }
    const notes = el('serverUpdateNotes');
    if (notes && notice.release_url) notes.href = notice.release_url;
    if (!updating) setProgress('', { busy: false });
    setPromptOpen(true);
  }

  const wait = (ms) => new Promise((resolve) => { window.setTimeout(resolve, ms); });

  async function waitForNewVersion(version) {
    const until = Date.now() + RESTART_WAIT_MS;
    while (Date.now() < until) {
      await wait(POLL_MS);
      // /api/health exists in every version; /api/self-update may not exist
      // in the version being installed.
      let health = null;
      try {
        health = await api('/api/health', { timeoutMs: 5000 });
      } catch {
        // The server is restarting.
      }
      if (health?.version === version) return { ok: true };
      if (!health) {
        setProgress('Restarting DFlash Console…');
        continue;
      }
      let status = null;
      try {
        status = await api('/api/self-update', { timeoutMs: 5000 });
      } catch {
        // Not there, or restarting.
      }
      if (status?.state === 'failed') return { ok: false, message: status.message };
      if (status?.message) setProgress(status.message);
    }
    return { ok: false, message: 'DFlash Console did not come back with the new version. See logs/self-update.log.' };
  }

  async function startUpdate() {
    if (updating || !canUpdate(notice)) return;
    const version = notice.latest_version;
    updating = true;
    setProgress(`Starting the update to ${version}…`, { busy: true });
    try {
      await api('/api/self-update', {
        method: 'POST',
        body: JSON.stringify({ version }),
        timeoutMs: 15000,
      });
      const result = await waitForNewVersion(version);
      if (result.ok) {
        setProgress(`Updated to ${version}. Reloading…`, { busy: true });
        await wait(800);
        window.location.reload();
        return;
      }
      updating = false;
      setProgress(result.message || 'The update failed.', { busy: false, failed: true });
    } catch (err) {
      updating = false;
      setProgress(err?.message || 'The update could not start.', { busy: false, failed: true });
    }
  }

  async function checkReleaseNotice() {
    if (!api || runningInDesktopApp() || updating) return;
    try {
      const data = await api('/api/release-notice', { timeoutMs: 12000 });
      showReleaseNotice(data);
    } catch {
      /* stay quiet when GitHub cannot be reached */
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    el('dfReleaseNoticeUpdate')?.addEventListener('click', openPrompt);
    el('serverUpdateInstall')?.addEventListener('click', () => { void startUpdate(); });
    el('serverUpdateLater')?.addEventListener('click', () => {
      if (notice?.latest_version) rememberLater(notice.latest_version);
      setPromptOpen(false);
    });
    void checkReleaseNotice();
    window.setInterval(() => { void checkReleaseNotice(); }, 60 * 60 * 1000);
  });

  window.DFlashReleaseNotice = { show: showReleaseNotice, check: checkReleaseNotice, openPrompt };
})();
