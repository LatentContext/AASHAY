/* Interface mode switch. "pro" = the redesigned layout, "classic" = the layout of commit 2ce0104 (tag ui-before-redesign).
   Going back takes well under a second, four ways:
     1. Settings > Preferences > Interface, or press Ctrl+Alt+U (this person only, instant, no reload)
     2. add ?ui=classic to the address (this person only; ?ui=pro comes back)
     3. everybody: scripts/ui_rollback.sh classic  (changes DEFAULT below and raises EPOCH so saved personal choices are ignored)
     4. the files themselves: scripts/ui_rollback.sh restore-files  (git checkout of the tagged frontend)
   Nothing else depends on this file; without it the page stays in the old layout because every new rule needs html[data-ui="pro"]. */
(() => {
  const DEFAULT = 'pro';
  const EPOCH = 3;
  const KEY = 'aac_ui_mode_v1';
  const valid = m => m === 'pro' || m === 'classic';
  let mode = DEFAULT;
  try {
    const asked = new URLSearchParams(location.search).get('ui');
    const saved = JSON.parse(localStorage.getItem(KEY) || 'null');
    if (valid(asked)) { mode = asked; localStorage.setItem(KEY, JSON.stringify({ mode: asked, epoch: EPOCH })); }
    else if (saved && valid(saved.mode) && saved.epoch === EPOCH) mode = saved.mode;
  } catch (_) { /* private window or blocked storage: the default applies */ }
  const apply = m => { document.documentElement.setAttribute('data-ui', m); };
  apply(mode);
  const set = m => {
    if (!valid(m)) return mode;
    mode = m; apply(m);
    try { localStorage.setItem(KEY, JSON.stringify({ mode: m, epoch: EPOCH })); } catch (_) {}
    window.dispatchEvent(new CustomEvent('aac-ui-change', { detail: m }));
    return mode;
  };
  window.AACUi = { get mode() { return mode; }, set, toggle: () => set(mode === 'pro' ? 'classic' : 'pro') };
  addEventListener('keydown', e => {
    if (e.ctrlKey && e.altKey && (e.key === 'u' || e.key === 'U')) { e.preventDefault(); window.AACUi.toggle(); }
  });
})();
