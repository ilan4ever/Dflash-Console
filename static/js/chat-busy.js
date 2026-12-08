/** DFlash Console — say so when Chat is waiting for the Console (busy start-up). */
(function () {
  'use strict';

  const DELAY_MS = 3000;

  function init() {
    const view = document.querySelector('.lm-view[data-view="chat"]');
    const pick = document.getElementById('chatCheckpointPick');
    const banner = document.getElementById('chatBusyBanner');
    if (!view || !pick || !banner) return;
    let timer = 0;
    const update = () => {
      // Retries switch the picker's spinner on and off; the banner follows one
      // steady signal instead: has the model list really arrived yet?
      const ready = document.body.dataset.chatCatalog === 'ready';
      const waiting = view.classList.contains('active') && (!ready || pick.classList.contains('is-loading'));
      if (waiting && !banner.classList.contains('hidden')) return; // already showing: keep it
      if (!waiting) {
        window.clearTimeout(timer);
        timer = 0;
        banner.classList.add('hidden');
        return;
      }
      if (!timer && banner.classList.contains('hidden')) {
        timer = window.setTimeout(() => {
          timer = 0;
          const stillWaiting = document.body.dataset.chatCatalog !== 'ready' || pick.classList.contains('is-loading');
          if (view.classList.contains('active') && stillWaiting) {
            banner.classList.remove('hidden');
          }
        }, DELAY_MS);
      }
    };
    const watch = new MutationObserver(update);
    watch.observe(view, { attributes: true, attributeFilter: ['class'] });
    watch.observe(pick, { attributes: true, attributeFilter: ['class'] });
    watch.observe(document.body, { attributes: true, attributeFilter: ['data-chat-catalog'] });
    update();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
