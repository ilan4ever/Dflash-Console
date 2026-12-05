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
      const waiting = view.classList.contains('active') && pick.classList.contains('is-loading');
      if (!waiting) {
        window.clearTimeout(timer);
        timer = 0;
        banner.classList.add('hidden');
        return;
      }
      if (!timer && banner.classList.contains('hidden')) {
        timer = window.setTimeout(() => {
          timer = 0;
          if (view.classList.contains('active') && pick.classList.contains('is-loading')) {
            banner.classList.remove('hidden');
          }
        }, DELAY_MS);
      }
    };
    const watch = new MutationObserver(update);
    watch.observe(view, { attributes: true, attributeFilter: ['class'] });
    watch.observe(pick, { attributes: true, attributeFilter: ['class'] });
    update();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
