"use strict";
/* AASHAY welcome page, second layer: reveal motion, rotating languages, board preview, live background and the interactive walk-through.
   Motion follows window.AACMotion (the page switch and prefers-reduced-motion); nothing here calls a server. */
(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const anim = () => { const m = window.AACMotion ? window.AACMotion.get() : { enabled: true, reduced: false }; return m.enabled && !m.reduced; };
  const cl = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), seg = (t, a, b) => cl((t - a) / (b - a));
  const ease = x => x < .5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
  const graphemes = s => (window.Intl && Intl.Segmenter) ? [...new Intl.Segmenter(undefined, { granularity: "grapheme" }).segment(s)].map(x => x.segment) : [...s];

  /* ------------------------------------------------------------------ the same sentence in four languages */
  const ORDER = ["en", "hi", "mr", "gu"];
  const NAME = { en: "English", hi: "हिन्दी", mr: "मराठी", gu: "ગુજરાતી" };
  const SENT = { en: "I want water", hi: "मुझे पानी चाहिए", mr: "मला पाणी पाहिजे", gu: "મને પાણી જોઈએ છે" };
  const TILES = { en: ["I", "want", "water"], hi: ["मैं", "चाहिए", "पानी"], mr: ["मी", "पाहिजे", "पाणी"], gu: ["હું", "જોઈએ", "પાણી"] };

  /* ------------------------------------------------------------------ reveal on scroll */
  function reveal() {
    const items = $$(".rv"); if (!items.length) return;
    const parentIdx = new Map();
    items.forEach(el => { const p = el.parentElement; const i = parentIdx.get(p) || 0; parentIdx.set(p, i + 1); el.style.setProperty("--d", (i * 90) + "ms"); });
    if (!("IntersectionObserver" in window)) { items.forEach(e => e.classList.add("in")); return; }
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: .14, rootMargin: "0px 0px -6% 0px" });
    items.forEach(e => io.observe(e));
  }

  /* ------------------------------------------------------------------ hero: rotating languages and the board preview */
  let heroLang = "en", auto = null, pausedUntil = 0, typeToken = 0;
  async function typeInto(el, text, speed, tok) {
    const g = graphemes(text);
    if (!anim()) { el.textContent = text; return; }
    el.textContent = "";
    for (let i = 1; i <= g.length; i++) { if (tok !== typeToken) return; el.textContent = g.slice(0, i).join(""); await new Promise(r => setTimeout(r, speed)); }
  }
  async function showLang(code, byUser) {
    heroLang = code; if (byUser) pausedUntil = Date.now() + 16000;
    $$(".rot .ri").forEach(e => e.classList.toggle("on", e.dataset.l === code));
    $$(".languages .lg").forEach(b => { const on = b.dataset.l === code; b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on)); });
    $$(".lg-card").forEach(b => b.classList.toggle("on", b.dataset.l === code));
    const lab = $("#bpLang"); if (lab) lab.textContent = NAME[code];
    const ok = $(".bp-ok"); if (ok) ok.classList.remove("show");
    const tiles = $$(".preview-tiles .word-tile");
    tiles.forEach((t, i) => { t.classList.add("swap"); setTimeout(() => { const w = $(".wt", t); if (w) w.textContent = TILES[code][i]; t.classList.remove("swap"); }, anim() ? 260 : 0); });
    const msg = $("#bpMsg"); if (!msg) return; msg.lang = code;
    const tok = ++typeToken;
    await typeInto(msg, SENT[code], 58, tok);
    if (tok !== typeToken) return;
    tiles.forEach((t, i) => setTimeout(() => { t.classList.remove("hit"); void t.offsetWidth; t.classList.add("hit"); }, anim() ? 260 * i : 0));
    setTimeout(() => { if (ok && heroLang === code) ok.classList.add("show"); }, anim() ? 900 : 0);
  }
  function hero() {
    $$(".languages .lg").forEach(b => b.addEventListener("click", () => showLang(b.dataset.l, true)));
    $$(".lg-card").forEach(b => b.addEventListener("click", () => showLang(b.dataset.l, true)));
    showLang("en", false);
    auto = setInterval(() => { if (!anim() || document.hidden || Date.now() < pausedUntil) return; showLang(ORDER[(ORDER.indexOf(heroLang) + 1) % 4], false); }, 6200);
    window.addEventListener("aac-motion-change", () => { if (!anim()) { typeToken++; const m = $("#bpMsg"); if (m) m.textContent = SENT[heroLang]; } });
  }

  /* ------------------------------------------------------------------ live background (words in four scripts, soft light, links between near words) */
  function background() {
    const host = $(".live-background"); if (!host) return;
    const cv = document.createElement("canvas"); cv.id = "bgfx"; cv.setAttribute("aria-hidden", "true"); host.prepend(cv);
    const ctx = cv.getContext("2d"); if (!ctx) return;
    const WORDS = ["I", "want", "water", "help", "yes", "no", "मैं", "पानी", "मदद", "हाँ", "नहीं", "चाहिए", "मी", "पाणी", "होय", "नाही", "मदत", "हું", "પાણી", "હા", "ના", "મદદ", "જોઈએ", "more", "मुझे", "मला", "મને"];
    const COL = ["8,116,93", "17,27,46", "89,150,130", "239,160,107"];
    let W = 0, H = 0, dpr = 1, ps = [], mx = .5, my = .5, raf = 0, t0 = performance.now(), tl = performance.now();
    const rnd = (a, b) => a + Math.random() * (b - a);
    function size() {
      dpr = Math.min(window.devicePixelRatio || 1, 1.6); W = document.documentElement.clientWidth || innerWidth; H = innerHeight; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.width = W + "px"; cv.style.height = H + "px"; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const n = Math.round(cl(W * H / 36000, 14, 44)); ps = [];
      for (let i = 0; i < n; i++) ps.push({ x: rnd(0, W), y: rnd(0, H), z: rnd(.35, 1), w: WORDS[(Math.random() * WORDS.length) | 0], c: COL[(Math.random() * COL.length) | 0], ph: rnd(0, 6.28), sp: rnd(5, 11) });
    }
    function draw(ts) {
      const t = (ts - t0) / 1000, dt = Math.min(.1, Math.max(0, (ts - tl) / 1000)); tl = ts; ctx.clearRect(0, 0, W, H);
      // moving soft light
      const blobs = [[.18, .22, 0, .21, "8,116,93", .10], [.82, .78, 2.1, .26, "239,160,107", .10], [.55, .45, 4.2, .2, "89,211,176", .09]];
      blobs.forEach(([bx, by, ph, r, c, a]) => {
        const x = (bx + .09 * Math.sin(t * .13 + ph)) * W, y = (by + .09 * Math.cos(t * .11 + ph)) * H, R = r * Math.max(W, H) * 1.5;
        const g = ctx.createRadialGradient(x, y, 0, x, y, R); g.addColorStop(0, `rgba(${c},${a})`); g.addColorStop(1, `rgba(${c},0)`); ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
      });
      // words
      const px = (mx - .5) * 16, py = (my - .5) * 10;
      ps.forEach(p => {
        p.y -= p.sp * p.z * dt; if (p.y < -40) { p.y = H + 30; p.x = rnd(0, W); }
        p.sx = p.x + Math.sin(t * .18 + p.ph) * 10 * p.z + px * p.z; p.sy = p.y + py * p.z;
      });
      ctx.lineWidth = 1;
      for (let i = 0; i < ps.length; i++) for (let j = i + 1; j < ps.length; j++) {
        const a = ps[i], b = ps[j], dx = a.sx - b.sx, dy = a.sy - b.sy, d = dx * dx + dy * dy;
        if (d < 22000) { ctx.strokeStyle = `rgba(8,116,93,${(1 - d / 22000) * .09})`; ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke(); }
      }
      ps.forEach(p => {
        const fs = 16 + 26 * p.z; ctx.font = `600 ${fs}px "AASHAY Noto Sans","AASHAY Noto Sans Devanagari","AASHAY Noto Sans Gujarati",sans-serif`;
        ctx.fillStyle = `rgba(${p.c},${.05 + .09 * p.z})`; ctx.fillText(p.w, p.sx, p.sy);
      });
    }
    function loop(ts) { draw(ts); if (anim() && !document.hidden) raf = requestAnimationFrame(loop); else raf = 0; }
    function start() { if (!raf) raf = requestAnimationFrame(loop); }
    size(); draw(performance.now());
    addEventListener("resize", () => { size(); draw(performance.now()); });
    addEventListener("pointermove", e => { mx = e.clientX / innerWidth; my = e.clientY / innerHeight; }, { passive: true });
    document.addEventListener("visibilitychange", () => { if (!document.hidden && anim()) start(); });
    addEventListener("aac-motion-change", () => { if (anim()) start(); else draw(performance.now()); });
    if (document.fonts && document.fonts.load) Promise.all([document.fonts.load('600 24px "AASHAY Noto Sans Devanagari"', "मैं"), document.fonts.load('600 24px "AASHAY Noto Sans Gujarati"', "હું")]).catch(() => 0).then(() => { if (anim()) start(); else draw(performance.now()); });
    else if (anim()) start();
  }

  /* ------------------------------------------------------------------ speech samples (made with F5-TTS for English and IndicF5 for the others) */
  const VO = {"en":{"src":"/static/speech/en.wav","dur":860,"env":[0.08,0.41,0.87,0.92,0.69,0.74,1.0,1.0,0.9,0.45,0.15,0.25,0.55,0.73,0.73,0.57,0.34,0.2,0.16,0.13,0.09]},"hi":{"src":"/static/speech/hi.wav","dur":1170,"env":[0.07,0.34,0.76,0.92,0.66,0.63,1.0,0.97,0.46,0.31,0.72,1.0,0.85,0.68,0.85,1.0,0.98,0.48,0.45,0.8,0.88,0.58,0.31,0.3,0.39,0.51,0.66,0.65,0.38]},"mr":{"src":"/static/speech/mr.wav","dur":1170,"env":[0.06,0.26,0.6,0.92,0.99,1.0,1.0,0.95,0.33,0.11,0.43,0.89,0.92,0.62,0.51,0.62,0.69,0.49,0.35,0.54,0.59,0.4,0.35,0.36,0.27,0.27,0.39,0.39,0.24]},"gu":{"src":"/static/speech/gu.wav","dur":1200,"env":[0.07,0.24,0.45,0.62,0.67,0.54,0.28,0.3,0.8,1.0,0.96,0.71,0.63,0.55,0.41,0.39,0.71,1.0,0.97,0.73,0.69,0.81,0.74,0.47,0.41,0.48,0.41,0.41,0.41,0.23]},"en-i":{"src":"/static/speech/en-i.wav","dur":421,"env":[0.0,0.83,1.0,0.83,0.78,0.69,0.86,0.7,0.31,0.02,0.01]},"en-want":{"src":"/static/speech/en-want.wav","dur":400,"env":[0.01,0.53,0.96,1.0,0.71,0.33,0.15,0.01,0.18,0.11]},"en-water":{"src":"/static/speech/en-water.wav","dur":477,"env":[0.0,0.4,0.93,1.0,0.57,0.47,0.19,0.16,0.09,0.08,0.04,0.01]},"en-no":{"src":"/static/speech/en-no.wav","dur":1318,"env":[0.0,0.31,0.5,0.63,0.65,0.24,0.19,0.56,0.64,0.71,1.0,0.95,0.64,0.08,0.05,0.36,0.78,0.8,0.73,0.34,0.01,0.02,0.27,0.73,0.82,0.7,0.54,0.11,0.26,0.23,0.11,0.05,0.01]},"en-ask":{"src":"/static/speech/en-ask.wav","dur":976,"env":[0.01,0.34,0.87,0.61,0.39,0.7,0.82,0.49,0.39,0.77,0.85,0.77,0.4,0.01,0.07,0.54,1.0,0.71,0.59,0.41,0.2,0.24,0.18,0.08,0.01]},"en-req":{"src":"/static/speech/en-req.wav","dur":898,"env":[0.01,0.11,0.46,0.72,0.7,0.47,0.53,0.72,0.96,1.0,0.17,0.02,0.11,0.47,0.86,0.63,0.46,0.16,0.27,0.15,0.1,0.05,0.01]},"en-food":{"src":"/static/speech/en-food.wav","dur":760,"env":[0.0,0.43,0.79,0.82,0.5,0.58,0.86,0.79,0.19,0.04,0.1,0.13,0.61,1.0,0.73,0.27,0.11,0.03,0.15]},"hi-main":{"src":"/static/speech/hi-main.wav","dur":452,"env":[0.01,0.28,0.51,0.69,1.0,0.83,0.56,0.42,0.24,0.14,0.08,0.03]},"hi-chahie":{"src":"/static/speech/hi-chahie.wav","dur":542,"env":[0.03,0.2,0.57,1.0,0.89,0.33,0.16,0.31,0.44,0.4,0.56,0.53,0.37,0.17]},"hi-khana":{"src":"/static/speech/hi-khana.wav","dur":534,"env":[0.03,0.04,0.1,0.22,0.74,1.0,0.62,0.37,0.4,0.4,0.26,0.06,0.04,0.02]},"hi-tap":{"src":"/static/speech/hi-tap.wav","dur":1053,"env":[0.0,0.29,0.63,1.0,0.94,0.51,0.06,0.26,0.65,0.87,0.47,0.25,0.2,0.38,0.46,0.69,0.41,0.06,0.2,0.26,0.57,0.59,0.32,0.47,0.58,0.43,0.04]},"hi-ord":{"src":"/static/speech/hi-ord.wav","dur":1059,"env":[0.0,0.31,0.67,1.0,0.93,0.17,0.06,0.14,0.21,0.52,0.73,0.35,0.58,0.88,0.6,0.14,0.33,0.78,0.58,0.3,0.14,0.26,0.25,0.48,0.56,0.37,0.17]},"hi-food":{"src":"/static/speech/hi-food.wav","dur":1170,"env":[0.0,0.32,0.79,0.95,0.33,0.33,1.0,0.7,0.13,0.07,0.17,0.23,0.52,0.49,0.35,0.54,0.79,0.56,0.13,0.32,0.62,0.39,0.21,0.18,0.33,0.33,0.51,0.48,0.3,0.01]},"hi-no":{"src":"/static/speech/hi-no.wav","dur":1454,"env":[0.02,0.26,0.51,0.73,0.42,0.35,0.29,0.85,0.69,0.18,0.05,0.12,0.14,0.34,0.6,0.38,0.48,0.7,0.82,0.94,1.0,0.77,0.64,0.83,0.44,0.15,0.29,0.56,0.47,0.24,0.09,0.21,0.22,0.41,0.36,0.25,0.04]},"hi-ask":{"src":"/static/speech/hi-ask.wav","dur":1413,"env":[0.02,0.32,1.0,0.85,0.94,0.94,0.76,0.2,0.06,0.08,0.05,0.29,0.61,0.42,0.04,0.07,0.1,0.17,0.43,0.26,0.23,0.34,0.42,0.24,0.15,0.22,0.38,0.19,0.09,0.17,0.22,0.22,0.31,0.34,0.32,0.05]},"mr-food":{"src":"/static/speech/mr-food.wav","dur":1152,"env":[0.0,0.23,0.61,0.72,0.79,1.0,0.89,0.4,0.14,0.29,0.87,0.67,0.44,0.54,0.73,0.72,0.51,0.05,0.43,0.39,0.18,0.26,0.4,0.17,0.18,0.33,0.46,0.31,0.16]},"gu-food":{"src":"/static/speech/gu-food.wav","dur":1485,"env":[0.01,0.05,0.12,0.38,0.61,0.4,0.48,0.3,0.09,0.15,0.18,0.48,1.0,0.88,0.53,0.7,0.6,0.48,0.52,0.69,0.53,0.35,0.69,0.64,0.58,0.54,0.45,0.21,0.27,0.26,0.13,0.21,0.14,0.11,0.06,0.04,0.04,0.01]}};
  const RATE = 0.7;                                     // every spoken sample is played at 0.7 times its speed
  const clips = {};
  function clip(c) {
    if (!clips[c]) { const a = new Audio(); a.preload = "auto"; a.src = VO[c].src; a.preservesPitch = a.mozPreservesPitch = a.webkitPreservesPitch = true; a.defaultPlaybackRate = a.playbackRate = RATE; clips[c] = a; }
    return clips[c];
  }
  const spkSvg = '<svg class="spk" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9.5v5h3.6l4.9 4V5.5l-4.9 4z"/><path d="M16 9a4.2 4.2 0 0 1 0 6M18.6 6.4a8 8 0 0 1 0 11.2" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
  function cards() {
    let busy = null;
    $$(".lg-card").forEach(b => {
      b.title = "Click to hear it"; b.insertAdjacentHTML("beforeend", spkSvg);
      b.addEventListener("click", () => {
        const c = b.dataset.l, a = clip(c); Object.values(clips).forEach(x => { x.pause(); }); a.currentTime = 0;
        $$(".lg-card").forEach(x => x.classList.remove("say")); b.classList.add("say"); clearTimeout(busy);
        a.playbackRate = RATE; a.play().catch(() => 0); busy = setTimeout(() => b.classList.remove("say"), VO[c].dur / RATE + 200);
      });
    });
  }

  /* ------------------------------------------------------------------ interactive walk-through */
  const OKT = "Already right: no change";
  const DEMO = {
    en: { w: ["I", "want", "water"], g: ["", "", ""], bl: ["i", "want", "water"], cn: ["I", "WANT", "WATER"],
      l1: [["want", "", .92], ["go", "", .62], ["eat", "", .5], ["fine", "", .34]], l2: [["water", "", .9], ["food", "", .68], ["glass", "", .5], ["tea", "", .38]],
      chosen: ["I", "want", "water"], ordered: ["I", "want", "water"], swap: false, orders: ["I want water", "I water want", "water I want"], best: 0,
      forms: [["I", "I"], ["want", "want"], ["water", "water"]], sentence: "I want water",
      cands: [["I do not want water", "Polarity differs: it says no", 0], ["Do you want water?", "Act differs: it asks a question", 0], ["I want water", "Act and polarity match", 1]], tones: ["firm tone", "question tone", "request tone"], moved: "", verb: "English",
      sent: { en: "I want water", hi: "मुझे पानी चाहिए", mr: "मला पाणी पाहिजे", gu: "મને પાણી જોઈએ છે" },
      sp: { w: ["en-i", "en-want", "en-water"], tap: "en", ord: "en", sent: "en", c: ["en-no", "en-ask", "en-req"], v: { en: "en", hi: "hi", mr: "mr", gu: "gu" } } },
    hi: { w: ["मैं", "चाहिए", "खाना"], g: ["I", "want", "food"], bl: ["i", "want", "food"], cn: ["I", "WANT", "FOOD"],
      l1: [["चाहिए", "want", .92], ["जाना", "go", .62], ["खाना", "eat", .5], ["ठीक", "fine", .34]], l2: [["खाना", "food", .9], ["पानी", "water", .68], ["गिलास", "glass", .5], ["चाय", "tea", .38]],
      chosen: ["मैं", "चाहिए", "खाना"], ordered: ["मैं", "खाना", "चाहिए"], swap: true, orders: ["मैं चाहिए खाना", "मैं खाना चाहिए", "खाना मैं चाहिए"], best: 1,
      forms: [["मैं", "मुझे"], ["खाना", "खाना"], ["चाहिए", "चाहिए"]], sentence: "मुझे खाना चाहिए",
      cands: [["मुझे खाना नहीं चाहिए", "Polarity differs: it says no", 0], ["क्या आपको खाना चाहिए?", "Act differs: it asks a question", 0], ["मुझे खाना चाहिए", "Act and polarity match", 1]], tones: ["firm tone", "question tone", "request tone"], moved: "चाहिए", verb: "Hindi",
      sent: { en: "I want food", hi: "मुझे खाना चाहिए", mr: "मला जेवण पाहिजे", gu: "મને ખાવાનું જોઈએ છે" },
      sp: { w: ["hi-main", "hi-chahie", "hi-khana"], tap: "hi-tap", ord: "hi-ord", sent: "hi-food", c: ["hi-no", "hi-ask", "hi-food"], v: { en: "en-food", hi: "hi-food", mr: "mr-food", gu: "gu-food" } } }
  };
  const CHECK = c => `<circle cx="23" cy="23" r="21" fill="${c}"/><path d="M13 24l7 7 13-15" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>`;
  const CROSS = c => `<circle cx="23" cy="23" r="21" fill="${c}"/><path d="M15 15l16 16M31 15L15 31" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"/>`;
  const SPIN = a => `<circle cx="23" cy="23" r="17" fill="none" stroke="#CDE4DD" stroke-width="5"/><path d="M23 6a17 17 0 0 1 17 17" fill="none" stroke="#08745D" stroke-width="5" stroke-linecap="round" transform="rotate(${a} 23 23)"/>`;
  const ARROW = id => `<path id="${id}" d="M4 20H34M22 8L34 20L22 32" stroke-dasharray="60" stroke-dashoffset="60"/>`;
  const ASVG = (x, y, id, s = 40) => `<svg class="arr" style="left:${x}px;top:${y}px" width="${s}" height="${s}" viewBox="0 0 40 40" fill="none" stroke="#08745D" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">${ARROW(id)}</svg>`;
  const SUB = ["Next-word suggestions follow what you choose", "AASHAY reads the act and the polarity of the choice", "The word-order search arranges the chosen words", "The word forms are set so the sentence reads correctly", "Every candidate is checked against the act and the polarity", "Speech synthesis speaks the sentence in a clear voice"];
  let Wn = [[0, 7000], [7000, 11200], [11200, 16000], [16000, 20400], [20400, 27000], [27000, 37200]], END = 38800;   // set again by plan() for each example
  const LOGO = `<img src="/static/favicon.svg" alt=""><span translate="no">AASHAY</span>`;

  function demo() {
    const frame = $("#demoFrame"), stage = $("#demoStage"); if (!frame || !stage) return;
    let lang = "en", D = DEMO.en, t = 0, playing = false, last = 0, raf = 0, hold = 0, userPaused = false, seqLangs = ORDER;
    const q = id => stage.querySelector("#d_" + id);
    let sound = true, blocked = false, now = null, nowAt = 0, primed = false, EV = [], SL = [], P5 = {}, lit = [];
    function needHint(on) { const sb = $("#demoSound"); if (sb) sb.classList.toggle("need", on); const f = $(".demo-fabs"); if (f) f.classList.toggle("need", on); }
    /* The timeline is built from the length of each spoken clip at the playback speed, so every phase waits for its voice. */
    const rd = k => VO[k].dur / RATE;
    function plan() {
      const s = D.sp, L = [7000, 4200, Math.max(4800, 2900 + rd(s.ord) + 450), Math.max(4400, 3100 + rd(s.sent) + 550), 0, 0];
      const CS = [], TR = []; let c = 900;
      for (let i = 0; i < 3; i++) { CS[i] = c; TR[i] = c + 350 + rd(s.c[i]) + 250; c = TR[i] + 700; }
      const base = TR[2] + 1200; P5 = { CS, TR, FADE: TR[2] + 500, ARR: TR[2] + 700, LG: TR[2] + 1000, R5: [0, 300, 600, 900].map(x => base + x) }; L[4] = P5.R5[3] + 700;
      SL = []; let a = 2300; seqLangs.forEach(l => { SL.push({ c: l, k: s.v[l], a }); a += rd(s.v[l]) + 450; }); const last = SL[3]; L[5] = last.a + rd(last.k) + 1500;
      Wn = []; let o = 0; L.forEach(n => { Wn.push([o, o + n]); o += n; }); END = o + 1600;
      const T1 = [900, 3900, 6100]; EV = [];
      D.w.forEach((w, i) => EV.push({ a: Wn[0][0] + T1[i] + 250, k: s.w[i], el: "t" + i, tag: "“" + w + "”" }));
      EV.push({ a: Wn[1][0] + 500, k: s.tap, el: "rd", tag: "“" + D.chosen.join(" ") + "”" });
      EV.push({ a: Wn[2][0] + 2900, k: s.ord, el: "o" + D.best, tag: "“" + D.orders[D.best] + "”" });
      EV.push({ a: Wn[3][0] + 3100, k: s.sent, el: "snt", tag: "“" + D.sentence + "”" });
      D.cands.forEach((cd, i) => EV.push({ a: Wn[4][0] + CS[i] + 350, k: s.c[i], el: "k" + i, tag: D.tones[i] }));
      SL.forEach(x => EV.push({ a: Wn[5][0] + x.a, k: x.k, el: "bub", tag: NAME[x.c] }));
    }
    function evAt(tt) { for (const e of EV) { const ms = tt - e.a; if (ms >= 0 && ms < rd(e.k)) return { e, ms }; } return null; }
    function envAt(tt) { const h = evAt(tt); if (!h) return -1; const v = VO[h.e.k].env; return v[Math.min(v.length - 1, Math.floor(h.ms * RATE / 40))]; }
    function stopClip() { if (now) { now.pause(); now = null; } }
    function voiceSync() {
      if (!playing || !sound || blocked) { stopClip(); return; }
      const h = evAt(t); if (!h) { stopClip(); return; }
      const a = clip(h.e.k), off = h.ms / 1000 * RATE;
      if (now !== a) { stopClip(); try { a.currentTime = off; a.playbackRate = RATE; } catch (e) { } now = a; nowAt = performance.now(); const r = a.play(); if (r && r.catch) r.catch(() => { now = null; blocked = true; needHint(true); }); }
      else if (performance.now() - nowAt > 800 && !a.seeking && Math.abs(a.currentTime - off) > .3) { try { a.currentTime = off; } catch (e) { } }      // a browser needs a moment to start its first sound: do not seek before it has
    }
    function unlock() {
      needHint(false); blocked = false; if (primed) return; primed = true;
      Object.keys(VO).forEach(c => { const a = clip(c); if (a.paused && a !== now) { a.muted = true; const r = a.play(); if (r && r.then) r.then(() => { a.pause(); a.currentTime = 0; a.muted = false; }).catch(() => { a.muted = false; }); } });
    }

    function build() {
      const l1 = D.l1.map((r, i) => `<div class="sug" id="d_lA${i}" style="top:${74 + i * 84}px"><div class="t">${r[0]}</div><div class="e">${r[1]}</div><div class="bar" style="width:${Math.round(r[2] * 300)}px"></div></div>`).join("");
      const l2 = D.l2.map((r, i) => `<div class="sug" id="d_lB${i}" style="top:${74 + i * 84}px"><div class="t">${r[0]}</div><div class="e">${r[1]}</div><div class="bar" style="width:${Math.round(r[2] * 300)}px"></div></div>`).join("");
      const bliss = D.bl;
      const tiles = [0, 1, 2].map(i => `<div class="tile" id="d_t${i}" style="left:${60 + i * 180}px;top:170px"><div class="in"><img src="/static/bliss/svg/${bliss[i]}.svg" alt=""><div class="w">${D.w[i]}</div><div class="gl">${D.g[i]}</div></div></div>`).join("");
      const chips2 = [0, 130 + 20, 150 + 20 + 150 + 20].map(() => "").join("");
      const cw = [130, 170, 130], cx = [0, 150, 340];
      const read = D.w.map((w, i) => `<div class="chip" style="left:${cx[i]}px;top:0;width:${cw[i]}px;height:110px;font-size:34px">${w}</div>`).join("") + D.cn.map((c, i) => `<div class="pill" style="left:${cx[i]}px;top:136px;width:${cw[i]}px;color:#08745D;background:#E3F3EE;border-color:#BFE3D8;font-size:22px">${c}</div>`).join("");
      const asCh = [[44, 100], [156, 130], [298, 110]].map(([x, w], i) => `<div class="chip" style="left:${x}px;top:190px;width:${w}px">${D.chosen[i]}</div>`).join("");
      const ords = D.orders.map((o, i) => `<div class="wide" id="d_o${i}" style="left:20px;top:${92 + i * 104}px;width:460px;height:92px;opacity:0"><div class="abs" style="left:18px;top:8px;font-weight:700;font-size:32px;white-space:nowrap">${o}</div><div class="abs" id="d_ob${i}" style="left:18px;top:62px;height:14px;border-radius:7px;background:${i === D.best ? "linear-gradient(90deg,#08745D,#59D3B0)" : "#C9D8D3"};width:0"></div>${i === D.best ? `<svg class="abs" id="d_ok1" style="right:16px;top:20px;width:46px;height:46px;opacity:0" viewBox="0 0 46 46"></svg>` : ""}</div>`).join("");
      const rx = [[1020, 100], [1132, 110], [1254, 110]];
      const resCh = rx.map(([x, w], i) => `<div class="chip" id="d_r${i}" style="left:${x}px;top:190px;width:${w}px;opacity:0">${D.ordered[i]}</div>`).join("");
      const cap3 = D.swap ? `${D.moved} moves to the end, as ${D.verb} puts the verb last` : "Already in order: nothing moves";
      const forms = D.forms.map((f, i) => { const ch = f[0] !== f[1]; const note = ch ? `The form changes: ${f[0]} becomes ${f[1]}` : OKT; return `<div class="panel" id="d_w${i}" style="left:${40 + i * 440}px;top:130px;width:400px;height:270px"><div class="abs" style="left:0;width:400px;top:20px;text-align:center;font-size:24px;color:#41536A">word</div><div class="abs" style="left:0;width:400px;top:56px;text-align:center;font-weight:700;font-size:44px">${f[0]}</div><svg class="abs" style="left:176px;top:122px" width="48" height="40" viewBox="0 0 48 40" fill="none" stroke="#08745D" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M24 4V32M12 22L24 34L36 22"/></svg><div class="abs" id="d_f${i}" style="left:0;width:400px;top:166px;text-align:center;font-weight:700;font-size:50px;color:#08745D">${f[1]}</div><div class="abs" id="d_n${i}" style="left:0;width:400px;top:228px;text-align:center;font-size:22px;color:${ch ? "#B25E09" : "#16783A"}">${note}</div></div>`; }).join("");
      const cands = D.cands.map((c, i) => `<div class="cand" id="d_k${i}" style="top:${84 + i * 98}px"><div class="s">${c[0]}</div><div class="r">${c[1]}</div><svg class="ic" id="d_i${i}" viewBox="0 0 46 46"></svg></div>`).join("");
      const rows = ORDER.map((c, i) => `<div class="row" id="d_rw${i}" style="top:${176 + i * 92}px"><div class="l">${NAME[c]}</div><div class="s" lang="${c}">${D.sent[c]}</div><svg class="ck" viewBox="0 0 46 46"></svg></div>`).join("");
      const tabsW = [[14, 88], [108, 80], [194, 80], [280, 86]];
      const tabs = seqLangs.map((c, i) => `<div class="tab" id="d_tb${i}" style="left:${tabsW[i][0]}px;width:${tabsW[i][1]}px">${NAME[c]}</div>`).join("");
      stage.innerHTML = `
      <div class="sub" id="d_sub"></div><div class="say" id="d_say"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9.5v5h3.6l4.9 4V5.5l-4.9 4z"/><path d="M16 9a4.2 4.2 0 0 1 0 6M18.6 6.4a8 8 0 0 1 0 11.2" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg><span></span></div>
      <div class="g" id="d_s1">${tiles}<div class="cap" style="left:64px;top:404px;width:580px">Faint words turn to colour as you choose them</div>
        <div class="panel" style="left:680px;top:130px;width:680px;height:420px"><div class="hd">Next-word suggestions<small>count + language models</small></div><div id="d_lA">${l1}</div><div id="d_lB">${l2}</div></div></div>
      <div class="g" id="d_s2"><div class="abs" id="d_rd" style="left:60px;top:150px;width:480px">${read}<div class="cap" style="left:0;top:210px;white-space:nowrap">Each word stands for a concept</div></div>
        ${ASVG(520, 236, "d_a2p", 44)}
        <div class="panel" style="left:590px;top:130px;width:770px;height:420px"><div class="hd">${LOGO}<small>reads the choice</small></div>
          <div class="lab" style="left:28px;top:104px">Act</div>
          <div class="pill" id="d_ac0" style="left:28px;top:150px;width:160px">Request</div><div class="pill" id="d_ac1" style="left:204px;top:150px;width:160px">Feeling</div><div class="pill" id="d_ac2" style="left:380px;top:150px;width:160px">Question</div><div class="pill" id="d_ac3" style="left:556px;top:150px;width:160px">Greeting</div>
          <div class="lab" style="left:28px;top:228px">Polarity</div>
          <div class="pill" id="d_po0" style="left:28px;top:274px;width:230px">Yes</div><div class="pill" id="d_po1" style="left:274px;top:274px;width:230px">No</div>
          <div class="cap" id="d_why1" style="left:28px;top:348px;font-size:24px;opacity:0">WANT means a request: Act is request.</div><div class="cap" id="d_why2" style="left:28px;top:382px;font-size:24px;opacity:0">No word says no: Polarity is yes.</div></div></div>
      <div class="g" id="d_s3"><div class="cap" style="left:44px;top:140px;font-size:24px;font-weight:700">As chosen</div>${asCh}<div class="cap" style="left:44px;top:276px">The order of your taps</div>
        ${ASVG(412, 196, "d_a3p", 44)}
        <div class="panel" style="left:460px;top:130px;width:500px;height:420px"><div class="hd">Word-order search<small>same words only</small></div>${ords}<div class="cap" style="left:24px;top:384px;font-size:20px">Longer bar: a more likely order</div></div>
        ${ASVG(966, 196, "d_a3q", 44)}
        <div class="cap" style="left:1020px;top:140px;font-size:24px;font-weight:700">In order</div>${resCh}
        <div class="cap" id="d_swc" style="left:1020px;top:290px;width:340px;opacity:0">${cap3}</div><div class="cap" id="d_same" style="left:1020px;top:400px;width:340px;opacity:0">Same three words: none added, dropped or repeated</div></div>
      <div class="g" id="d_s4">${forms}<div class="wide" id="d_snt" style="left:40px;top:424px;width:1280px;height:126px;opacity:0"><div class="abs" style="left:28px;top:10px;font-size:22px;color:#41536A">Sentence</div><div class="abs" lang="${lang}" style="left:28px;top:38px;font-weight:700;font-size:58px;line-height:1.5;white-space:nowrap">${D.sentence}</div><svg class="abs" id="d_sck" style="right:30px;top:38px;width:50px;height:50px;opacity:0" viewBox="0 0 46 46"></svg></div></div>
      <div class="g" id="d_s5"><div class="cap" style="left:44px;top:132px;font-size:24px;font-weight:700">From steps 2 to 4</div>
        <div class="pill" style="left:44px;top:176px;width:330px;color:#08745D;background:#E3F3EE;border-color:#BFE3D8">Act: request</div><div class="pill" style="left:44px;top:238px;width:330px;color:#08745D;background:#E3F3EE;border-color:#BFE3D8">Polarity: yes</div>
        <div class="wide" style="left:44px;top:312px;width:330px;height:110px"><div class="abs" style="left:18px;top:8px;font-size:20px;color:#41536A">Built sentence</div><div class="abs" lang="${lang}" style="left:18px;top:38px;font-weight:700;font-size:30px;white-space:nowrap">${D.sentence}</div></div>
        ${ASVG(392, 260, "d_a5p", 44)}
        <div class="panel" style="left:450px;top:130px;width:500px;height:420px"><div class="hd">${LOGO}<small>checks every candidate</small></div>${cands}</div>
        ${ASVG(954, 300, "d_a5q")}
        <div class="cap" id="d_lg" style="left:994px;top:134px;font-size:22px;font-weight:700;opacity:0">Written for each language</div>${rows}</div>
      <div class="g" id="d_s6"><div class="panel" style="left:40px;top:130px;width:380px;height:262px">${tabs}<div class="cap" style="left:22px;top:20px;font-weight:700;font-size:24px">Text</div><div class="abs" id="d_tx" style="left:22px;top:140px;font-weight:700;font-size:36px;line-height:1.35;width:340px"></div></div>
        <div class="panel" style="left:40px;top:414px;width:380px;height:136px"><div class="cap" style="left:22px;top:12px;font-weight:700;font-size:22px">Your voice (optional)</div>
          <svg class="abs" style="left:22px;top:48px" width="60" height="70" viewBox="0 0 60 70" fill="none" stroke="#08745D" stroke-width="5" stroke-linecap="round"><rect x="20" y="4" width="20" height="36" rx="10"/><path d="M10 32c0 14 9 22 20 22s20-8 20-22M30 54v12"/></svg><svg class="abs" id="d_ref" style="left:100px;top:56px" width="260" height="56"></svg></div>
        ${ASVG(424, 300, "d_a6p")}
        <div class="panel" style="left:470px;top:130px;width:440px;height:420px"><div class="hd">Speech synthesis</div>
          <div class="abs" style="left:24px;top:76px;width:392px;font-size:20px;color:#41536A;line-height:1.4">The voice follows a short recording: a standard voice, or your own if you add one.</div>
          <div class="wide" style="left:24px;top:182px;width:392px;height:78px;background:#E3F3EE;border-color:#BFE3D8;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:30px;color:#08745D">Text → voice → audio</div>
          <svg class="abs" id="d_wav" style="left:24px;top:278px" width="392" height="120"></svg></div>
        ${ASVG(914, 300, "d_a6q")}
        <div class="panel" style="left:960px;top:130px;width:400px;height:420px"><div class="abs" id="d_bub" style="left:30px;top:22px;width:340px;height:92px;border-radius:22px;background:#E3F3EE;border:2px solid #BFE3D8;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:30px;padding:0 10px;text-align:center"></div>
          <svg class="abs" id="d_tail" style="left:150px;top:112px" width="100" height="30" viewBox="0 0 100 30"><path d="M30 0L50 28L70 0" fill="#E3F3EE" stroke="#BFE3D8" stroke-width="2"/><rect x="31" y="-3" width="38" height="5" fill="#E3F3EE"/></svg>
          <svg class="abs" style="left:0;top:140px" width="400" height="270" viewBox="0 0 400 270"><path d="M70 270C70 205 125 178 200 178C275 178 330 205 330 270Z" fill="#08745D"/><path d="M170 178L200 214L230 178Z" fill="#E8F7F2"/><rect x="180" y="150" width="40" height="40" rx="14" fill="#E9B88E"/><ellipse cx="200" cy="100" rx="62" ry="70" fill="#F0C29B"/><path d="M138 96C134 38 174 22 206 24C246 26 270 52 262 100C250 70 224 62 196 64C168 66 148 76 138 96Z" fill="#26303F"/><circle cx="176" cy="104" r="6.5" fill="#26303F"/><circle cx="224" cy="104" r="6.5" fill="#26303F"/><ellipse id="d_mouth" cx="200" cy="140" rx="17" ry="3" fill="#8A3A3A"/>
            <path id="d_arc1" d="M290 90C310 104 310 134 290 148" fill="none" stroke="#08745D" stroke-width="6" stroke-linecap="round"/><path id="d_arc2" d="M306 72C340 98 340 142 306 166" fill="none" stroke="#08745D" stroke-width="6" stroke-linecap="round"/><path id="d_arc3" d="M322 56C372 92 372 148 322 184" fill="none" stroke="#08745D" stroke-width="6" stroke-linecap="round"/></svg></div></div>
      <div class="foot" style="left:44px;top:606px">Illustration: the suggestions and sentences are examples.</div>
      <div class="foot" style="right:262px;top:608px;font-size:16px">Blissymbols © Blissymbolics Communication International (BCI), CC BY-SA 4.0</div>`;
      const ref = q("ref"); if (ref) ref.innerHTML = [...Array(26)].map((_, i) => { const h = 8 + 22 * Math.abs(Math.sin(i * .75) * Math.cos(i * .33)); return `<rect x="${i * 10}" y="${28 - h / 2}" width="6" rx="3" height="${h}" fill="#7FBFAE"/>`; }).join("");
    }

    function grp(id, i) { const [a, b] = Wn[i]; const o = (i === 0 ? 1 : ease(seg(t, a, a + 350))) * (i === Wn.length - 1 ? 1 : 1 - ease(seg(t, b - 350, b))); const g = q(id); g.style.opacity = o; g.style.display = o <= .001 ? "none" : "block"; }
    function render() {
      let cur = 0; Wn.forEach((w, i) => { if (t >= w[0]) cur = i; });
      q("sub").textContent = SUB[cur];
      ["s1", "s2", "s3", "s4", "s5", "s6"].forEach((id, i) => grp(id, i));
      // 1
      const T = [900, 3900, 6100];
      for (let i = 0; i < 3; i++) { const tl = q("t" + i), k = ease(seg(t, T[i], T[i] + 500));
        tl.style.borderColor = `rgba(8,116,93,${.4 + .6 * k})`; tl.style.background = `rgba(${255 - k * 21},${255 - k * 8},${255 - k * 13},${.35 + .65 * k})`;
        const inn = tl.querySelector(".in"); inn.style.opacity = .22 + .78 * k; inn.style.filter = `grayscale(${1 - k})`;
        tl.style.transform = t >= T[i] ? `scale(${1 + .07 * Math.sin(Math.PI * seg(t, T[i], T[i] + 400))})` : "none"; tl.style.boxShadow = k > 0 ? `0 8px 20px rgba(8,116,93,${.18 * k})` : "none"; }
      q("lA").style.opacity = ease(seg(t, 1500, 1900) * (1 - seg(t, 3950, 4350))); q("lB").style.opacity = ease(seg(t, 4350, 4750) * (1 - seg(t, 6400, 6900)));
      for (let i = 0; i < 4; i++) { const ra = q("lA" + i), rb = q("lB" + i), sa = ease(seg(t, 1700 + i * 180, 2100 + i * 180)), sb = ease(seg(t, 4500 + i * 180, 4900 + i * 180));
        ra.style.transform = `translateX(${(1 - sa) * 24}px)`; rb.style.transform = `translateX(${(1 - sb) * 24}px)`; ra.style.opacity = sa; rb.style.opacity = sb;
        const pa = i === 0 ? ease(seg(t, 3400, 3800)) : 0, pb = i === 0 ? ease(seg(t, 5700, 6100)) : 0;
        ra.style.background = pa > 0 ? `rgba(227,243,238,${pa})` : "#fff"; ra.style.borderColor = pa > 0 ? `rgba(8,116,93,${.3 + .7 * pa})` : "#CDE4DD"; rb.style.background = pb > 0 ? `rgba(227,243,238,${pb})` : "#fff"; rb.style.borderColor = pb > 0 ? `rgba(8,116,93,${.3 + .7 * pb})` : "#CDE4DD"; }
      // 2
      const t2 = t - Wn[1][0]; q("a2p").style.strokeDashoffset = 60 * (1 - ease(seg(t2, 300, 800)));
      const selA = t2 >= 2100, sc = Math.floor(seg(t2, 900, 2000) * 8) % 4;
      for (let i = 0; i < 4; i++) { const el = q("ac" + i), hl = !selA && t2 >= 900 && sc === i, on = selA && i === 0; el.style.background = on ? "#08745D" : hl ? "#E3F3EE" : "#fff"; el.style.color = on ? "#fff" : hl ? "#08745D" : "#6B8680"; el.style.borderColor = on || hl ? "#08745D" : "#CDE4DD"; el.style.opacity = selA && !on ? .45 : 1; }
      const selP = t2 >= 3400, sp = Math.floor(seg(t2, 2700, 3300) * 6) % 2;
      for (let i = 0; i < 2; i++) { const el = q("po" + i), hl = !selP && t2 >= 2700 && sp === i, on = selP && i === 0; el.style.background = on ? "#08745D" : hl ? "#E3F3EE" : "#fff"; el.style.color = on ? "#fff" : hl ? "#08745D" : "#6B8680"; el.style.borderColor = on || hl ? "#08745D" : "#CDE4DD"; el.style.opacity = selP && !on ? .45 : 1; }
      q("why1").style.opacity = ease(seg(t2, 2200, 2600)); q("why2").style.opacity = ease(seg(t2, 3500, 3900));
      // 3
      const t3 = t - Wn[2][0]; q("a3p").style.strokeDashoffset = 60 * (1 - ease(seg(t3, 300, 700)));
      const O = [800, 1300, 1800], best = ease(seg(t3, 2500, 2900));
      for (let i = 0; i < 3; i++) { const o = q("o" + i), a = ease(seg(t3, O[i], O[i] + 350)); o.style.opacity = a * (i === D.best ? 1 : 1 - .5 * best); o.style.transform = `translateY(${(1 - a) * 10}px)`;
        q("ob" + i).style.width = ([150, 420, 100][(i === D.best ? 1 : i === 0 ? 0 : 2)] * ease(seg(t3, O[i] + 300, O[i] + 900))) + "px"; }
      const bo = q("o" + D.best); bo.style.borderColor = best > 0 ? `rgba(22,136,63,${.3 + .7 * best})` : "#CDE4DD"; bo.style.background = `rgb(${255 - 24 * best},${255 - 9 * best},${255 - 17 * best})`;
      q("ok1").style.opacity = best; q("ok1").innerHTML = CHECK("#16883F");
      q("a3q").style.strokeDashoffset = 60 * (1 - ease(seg(t3, 2900, 3300)));
      [3200, 3500, 3500].forEach((s, i) => { q("r" + i).style.opacity = ease(seg(t3, s, s + 300)); });
      const sw = ease(seg(t3, 3500, 4100)), lift = Math.sin(Math.PI * sw) * 38;
      if (D.swap) { q("r1").style.transform = `translate(${(1 - sw) * 122}px,${-lift}px)`; q("r2").style.transform = `translate(${-(1 - sw) * 122}px,${lift}px)`; } else { q("r1").style.transform = "none"; q("r2").style.transform = "none"; }
      q("swc").style.opacity = ease(seg(t3, 3900, 4300)); q("same").style.opacity = ease(seg(t3, 4300, 4700));
      // 4
      const t4 = t - Wn[3][0], WC = [500, 1300, 2100];
      for (let i = 0; i < 3; i++) { const p = q("w" + i), a = ease(seg(t4, WC[i] - 200, WC[i] + 150)); p.style.opacity = a; p.style.transform = `translateY(${(1 - a) * 14}px)`; q("f" + i).style.opacity = ease(seg(t4, WC[i] + 200, WC[i] + 600)); q("n" + i).style.opacity = ease(seg(t4, WC[i] + 500, WC[i] + 850)); }
      const sq = ease(seg(t4, 2900, 3300)); q("snt").style.opacity = sq; q("snt").style.transform = `translateY(${(1 - sq) * 12}px)`; q("sck").style.opacity = ease(seg(t4, 3500, 3800)); q("sck").innerHTML = CHECK("#16883F");
      // 5
      const t5 = t - Wn[4][0]; q("a5p").style.strokeDashoffset = 60 * (1 - ease(seg(t5, 200, 600)));
      const { CS, TR, FADE, ARR, LG, R5 } = P5;
      for (let i = 0; i < 3; i++) { const k = q("k" + i), ic = q("i" + i), a = ease(seg(t5, CS[i], CS[i] + 300)), ok = !!D.cands[i][2], tr = TR[i]; let op = a, bd = "#CDE4DD", bg = "#fff", sh = "none", html = "";
        if (t5 >= CS[i] + 300 && t5 < tr) { html = SPIN((t5 - CS[i]) * .6); bd = "#8FC9B8"; }
        if (t5 >= tr) { ic.style.transform = `scale(${1 + .18 * Math.sin(Math.PI * seg(t5, tr, tr + 260))})`; html = ok ? CHECK("#16883F") : CROSS("#D23B3B"); bd = ok ? "#16883F" : "#D23B3B"; bg = ok ? "#E7F6EC" : "#FDEDED"; k.querySelector(".r").style.color = ok ? "#16783A" : "#B02A2A";
          if (!ok) op = a * (1 - .55 * ease(seg(t5, FADE, FADE + 400))); else sh = `0 0 0 ${4 * ease(seg(t5, FADE, FADE + 400))}px rgba(22,136,63,.28)`; } else ic.style.transform = "scale(1)";
        ic.innerHTML = html; k.style.opacity = op; k.style.borderColor = bd; k.style.background = bg; k.style.boxShadow = sh; k.style.transform = `translateY(${(1 - a) * 10}px)`; }
      q("a5q").style.strokeDashoffset = 60 * (1 - ease(seg(t5, ARR, ARR + 400))); q("lg").style.opacity = ease(seg(t5, LG, LG + 400));
      for (let i = 0; i < 4; i++) { const r = q("rw" + i), a = ease(seg(t5, R5[i] - 300, R5[i] + 100)), cp = ease(seg(t5, R5[i] + 250, R5[i] + 500)), ck = r.querySelector(".ck");
        r.style.opacity = a; r.style.transform = `translateX(${(1 - a) * 34}px)`; ck.style.opacity = cp; ck.innerHTML = CHECK("#16883F"); ck.style.transform = `scale(${.6 + .4 * cp})`; r.style.borderColor = ORDER[i] === lang ? "#08745D" : cp > .5 ? "#9AD3AE" : "#CDE4DD"; }
      // 6
      const t6 = t - Wn[5][0]; q("a6p").style.strokeDashoffset = 60 * (1 - ease(seg(t6, 700, 1100))); q("a6q").style.strokeDashoffset = 60 * (1 - ease(seg(t6, 1700, 2100)));
      let li = 0; SL.forEach((x, i) => { if (t6 >= x.a) li = i; }); const L = seqLangs[li];
      q("tx").textContent = D.sent[L]; q("tx").lang = L; q("bub").textContent = t6 >= 2100 ? D.sent[L] : ""; q("bub").style.opacity = q("tail").style.opacity = ease(seg(t6, 2100, 2400));
      for (let i = 0; i < 4; i++) { const el = q("tb" + i), on = i === li && t6 >= 600; el.style.background = on ? "#08745D" : "#fff"; el.style.color = on ? "#fff" : "#6B8680"; el.style.borderColor = on ? "#08745D" : "#CDE4DD"; }
      const e0 = envAt(t);
      q("mouth").setAttribute("ry", 3 + 11 * Math.max(0, e0));
      [["arc1", .25], ["arc2", .55], ["arc3", .8]].forEach(([id, th]) => q(id).setAttribute("opacity", e0 < 0 ? .12 : Math.min(1, .12 + .88 * Math.max(0, (e0 - th * .6) / (1 - th * .6)))));
      const wv = [];
      for (let i = 0; i < 40; i++) { const e = Math.max(0, envAt(t - (39 - i) * 40)), h = 6 + 84 * e; wv.push(`<rect x="${i * 9.8}" y="${60 - h / 2}" width="6" height="${h}" rx="3" fill="#08745D" opacity="${.3 + .7 * Math.min(1, e + .2)}"/>`); }
      q("wav").innerHTML = wv.join("");
      // what is being spoken: outline on the item and a caption at the top right
      lit.forEach(e => { e.style.outline = "none"; }); lit = [];
      const hs = evAt(t), tg = q("say");
      if (hs) { const el = q(hs.e.el); lit = el ? (hs.e.el === "rd" ? [...el.querySelectorAll(".chip")] : [el]) : []; lit.forEach(e => { e.style.outline = "5px solid rgba(8,116,93,.45)"; e.style.outlineOffset = "4px"; }); tg.lastChild.textContent = hs.e.tag; }
      tg.style.opacity = hs ? 1 : 0;
      // controls
      const bar = $("#demoProg i"); if (bar) bar.style.width = (100 * t / END) + "%";
      $$("#demoSteps button").forEach((b, i) => { b.classList.toggle("on", i === cur); b.classList.toggle("done", i < cur); b.setAttribute("aria-current", i === cur ? "step" : "false"); });
    }
    function fit() { const s = frame.clientWidth / 1400, sc = Math.max(.54, s); stage.style.transform = `scale(${sc})`; frame.style.height = innerWidth <= 760 ? (640 * sc) + "px" : ""; }
    function setLang(c) { stopClip(); lang = c; D = DEMO[c]; seqLangs = [c, ...ORDER.filter(x => x !== c)]; plan(); t = 0; hold = 0; build(); render(); $$("#demoLang button").forEach(b => { const on = b.dataset.l === c; b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on)); }); }
    function loop(ts) { if (!playing) return; const dt = Math.min(64, ts - last); last = ts; t += dt; if (t >= END) { t = END; hold += dt; if (hold > 1800) { t = 0; hold = 0; } } else hold = 0; render(); voiceSync(); raf = requestAnimationFrame(loop); }
    function sync(on) {
      const b = $("#demoPlay"); if (b) { b.textContent = on ? "Pause" : "Play"; b.setAttribute("aria-pressed", String(on)); }
      const f = $("#demoFab"); if (f) { f.classList.toggle("on", on); f.setAttribute("aria-pressed", String(on)); f.setAttribute("aria-label", on ? "Pause animation" : "Play animation"); }
    }
    function toggle() { if (playing) { userPaused = true; pause(); } else { userPaused = false; play(); } }
    function play() { if (playing) return; playing = true; last = performance.now(); sync(true); raf = requestAnimationFrame(loop); }
    function pause() { playing = false; cancelAnimationFrame(raf); stopClip(); sync(false); }

    $$("#demoLang button").forEach(b => b.addEventListener("click", () => { if (b.dataset.l === lang) return; setLang(b.dataset.l); userPaused = false; play(); }));
    $$("#demoSteps button").forEach((b, i) => b.addEventListener("click", () => { t = Wn[i][0] + (i === 0 ? 300 : 450); hold = 0; stopClip(); render(); voiceSync(); }));
    const fab = $("#demoFab"); if (fab) fab.addEventListener("click", toggle);
    $("#demoRestart").addEventListener("click", () => { stopClip(); t = 0; hold = 0; render(); userPaused = false; if (playing) voiceSync(); else play(); });
    const sb = $("#demoSound"); if (sb) sb.addEventListener("click", () => { sound = !sound; sb.classList.toggle("muted", !sound); sb.setAttribute("aria-pressed", String(sound)); sb.setAttribute("aria-label", sound ? "Sound on" : "Sound off"); needHint(false); if (sound) { blocked = false; unlock(); } voiceSync(); });
    Object.keys(VO).forEach(clip);
    const wrap = frame.parentElement; wrap.addEventListener("pointerdown", unlock, { passive: true }); wrap.addEventListener("keydown", unlock);
    new ResizeObserver(fit).observe(frame);
    setLang("en"); fit();
    if (!anim()) { t = Wn[4][1] - 700; render(); }
    if ("IntersectionObserver" in window) new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && e.intersectionRatio > .3) { if (anim() && !userPaused) play(); } else pause(); }), { threshold: [0, .3, .6] }).observe(frame);
    else if (anim()) play();
    addEventListener("aac-motion-change", () => { if (!anim()) pause(); });
  }

  function boot() { reveal(); hero(); background(); demo(); cards(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
