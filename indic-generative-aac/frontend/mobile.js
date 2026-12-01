/* AASHAY on phones: tells the stylesheet how tall the pinned sentence panel is, so the category tabs can be pinned right under it.
   Only a number is written (--m-composer-h on <html>); nothing is read from or sent anywhere. */
(function () {
  var root = document.documentElement, mq = window.matchMedia('(max-width:900px)'), ro = null, watched = null, queued = false;
  function measure() {
    queued = false;
    var panel = document.querySelector('.composer-panel');
    var h = mq.matches && panel ? Math.ceil(panel.getBoundingClientRect().height) : 0;
    root.style.setProperty('--m-composer-h', h ? h + 'px' : '210px');
  }
  function schedule() { if (!queued) { queued = true; (window.requestAnimationFrame || setTimeout)(measure); } }
  function attach() {
    var panel = document.querySelector('.composer-panel');
    if (panel !== watched) { if (ro && watched) ro.unobserve(watched); watched = panel; if (ro && panel) ro.observe(panel); }
    schedule();
  }
  if ('ResizeObserver' in window) ro = new ResizeObserver(schedule);
  if ('MutationObserver' in window) new MutationObserver(attach).observe(root, { childList: true, subtree: true });
  if (mq.addEventListener) mq.addEventListener('change', schedule);
  window.addEventListener('resize', schedule); window.addEventListener('orientationchange', schedule);
  attach();
})();

/* when the on-screen keyboard opens on a phone, bring the sentence panel to the top so the keyboard sheet does not cover it */
(function () {
  var mq = window.matchMedia('(max-width:900px)'), seen = false;
  function check() {
    var open = !!document.querySelector('.phonetic-overlay');
    if (open && !seen && mq.matches) {
      var panel = document.querySelector('.composer-panel');
      if (panel) { var y = panel.getBoundingClientRect().top + (window.pageYOffset || 0); if (y > 4) { try { window.scrollTo({ top: y, behavior: 'smooth' }); } catch (e) { window.scrollTo(0, y); } } }
    }
    seen = open;
  }
  if ('MutationObserver' in window) new MutationObserver(check).observe(document.documentElement, { childList: true, subtree: true });
})();
