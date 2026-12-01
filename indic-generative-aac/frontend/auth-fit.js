/* Sign-in and sign-up pages: one screen, no scrollbar. Natural size first; if the page is taller or wider than the window,
   the whole composition is scaled down just enough (never below 50 %). Runs again when the window, the fonts or the content change
   (an error message appears, the demo-account section opens). Only in the "pro" interface; Classic leaves the old page alone. */
(() => {
  let busy = false, queued = false;
  const root = () => document.querySelector('body[data-mode] .auth-layout');
  function fit() {
    const el = root();
    if (!el) return;
    el.style.zoom = ''; el.style.transform = '';
    if (document.documentElement.getAttribute('data-ui') !== 'pro') return;
    const margin = 12;
    const box = el.getBoundingClientRect();
    const h = window.visualViewport ? window.visualViewport.height : innerHeight;
    const s = Math.max(0.5, Math.min(1, (h - margin * 2) / box.height, (innerWidth - margin * 2) / box.width));
    if (s < 0.999) { if (window.CSS && CSS.supports('zoom', '0.5')) el.style.zoom = String(s); else el.style.transform = 'scale(' + s + ')'; }
  }
  function schedule() {
    if (busy) { queued = true; return; }
    busy = true;
    requestAnimationFrame(() => { fit(); busy = false; if (queued) { queued = false; schedule(); } });
  }
  addEventListener('resize', schedule);
  addEventListener('orientationchange', schedule);
  addEventListener('load', schedule);
  addEventListener('aac-ui-change', schedule);
  if (window.visualViewport) visualViewport.addEventListener('resize', schedule);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(schedule);
  document.addEventListener('DOMContentLoaded', () => {
    schedule();
    const el = root();
    if (el && window.MutationObserver) new MutationObserver(schedule).observe(el, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['open', 'hidden', 'class', 'aria-hidden'] });
  });
})();
