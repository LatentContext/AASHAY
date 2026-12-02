/* The animated AASHAY mark (brand/aashay-loader-v2.gif) loops without end, so it is always moving.
   Only if the person asked for less motion (system "reduce motion", or the app's animation switch off) is the still mark shown instead.
   Images without data-loop would play once and replay on hover, focus or tap. */
(() => {
  const reduced = () => (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches) || document.documentElement.getAttribute('data-motion') === 'off';
  const gif = img => (img.getAttribute('data-gif') || img.getAttribute('src') || '').split('?')[0];
  const still = img => img.getAttribute('data-still');
  function settle() { document.querySelectorAll('img.brand-anim').forEach(img => { if (reduced() && still(img) && img.getAttribute('src') !== still(img)) img.setAttribute('src', still(img)); }); }
  function replay(img) {
    if (!img || reduced() || img.hasAttribute('data-loop')) return;   // a looping mark needs no restart
    const now = Date.now();
    if (img.__t && now - img.__t < 2300) return;            // let one run finish (27 frames x 80 ms)
    img.__t = now;
    img.setAttribute('src', gif(img) + '?r=' + now);        // a new address restarts the GIF from its first frame
  }
  const target = event => event.target && event.target.closest ? event.target.closest('.brand-anim-host') : null;
  const act = event => { const host = target(event); if (host) replay(host.querySelector('img.brand-anim')); };
  document.addEventListener('pointerover', act, true);
  document.addEventListener('focusin', act, true);
  document.addEventListener('click', act, true);
  document.querySelectorAll('img.brand-anim').forEach(img => img.setAttribute('data-gif', gif(img)));
  document.addEventListener('DOMContentLoaded', settle);
  window.addEventListener('load', settle);
  window.addEventListener('aac-ui-change', settle);
})();
