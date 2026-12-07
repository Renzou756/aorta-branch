// aorta-branch: the results screen's glue. Builds the toolbar and the findings panel from the
// page's data, and keeps the 3D view (viewer.js), the three slice panels (slicer.js) and the
// selection in step. Everything here runs in the browser: no interaction goes back to Python.

(function () {
  'use strict';

  const D = JSON.parse(document.getElementById('data').textContent);
  const COL = D.colours;
  const { createViewer } = window.AortaViewer;
  const S = window.AortaSlicer;
  const reduce = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const GLIDE_MS = 480;

  const LAYERS = [
    ['aorta', 'Aorta'], ['ostia', 'Ostia'], ['directions', 'Directions'], ['labels', 'Labels'], ['cutEnds', 'Cut ends'],
    ['plane', 'Planes'], ['outline', 'Mask outline'], ['branches', 'Branches in slices'], ['cross', 'Crosshair'],
  ];
  const VIEWS = {
    axial: { title: 'Axial', col: COL.axial, top: 'A', bottom: 'P', left: 'R', right: 'L', axis: 'z', hCol: COL.coronal, vCol: COL.sagittal },
    coronal: { title: 'Coronal', col: COL.coronal, top: 'S', bottom: 'I', left: 'R', right: 'L', axis: 'y', hCol: COL.axial, vCol: COL.sagittal },
    sagittal: { title: 'Sagittal', col: COL.sagittal, top: 'S', bottom: 'I', left: 'A', right: 'P', axis: 'x', hCol: COL.axial, vCol: COL.coronal },
  };
  const PANELS = ['axial', 'coronal', 'sagittal'];
  const rgbOf = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const rowsById = new Map(D.rows.map((r) => [r.id, r]));
  const branches = D.scene.branches.map((b) => {
    const colour = COL.branch[b.colour % COL.branch.length];
    return { id: b.id, ci: b.colour, colour, rgb: rgbOf(colour), ostium: b.ostium, seed: b.seed, direction: b.direction, diameter_mm: b.diameter_mm, row: rowsById.get(b.id) };
  });
  const byId = new Map(branches.map((b) => [b.id, b]));

  // ------------------------------------------------------------------ state

  const box = D.scene.box;
  const start = branches.length ? branches[0].ostium : [0, 1, 2].map((k) => (box[0][k] + box[1][k]) / 2);
  const st = {
    P: start.slice(), F: start.slice(), sel: branches.length ? branches[0].id : null,
    layers: Object.fromEntries(LAYERS.map(([k]) => [k, true])), orbit: false, max: null, active: null,
  };
  let slicer = null, viewer = null, frame = 0, glide = 0, wheelSum = 0, dragging = null, sliding = null;
  let slicesFailed = false;

  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs, children) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === 'text') e.textContent = v; else if (k === 'style') e.style.cssText = v; else e.setAttribute(k, v);
    }
    for (const c of children || []) e.appendChild(c);
    return e;
  };
  const svg = (html) => { const s = document.createElement('span'); s.innerHTML = html; return s.firstChild; };
  const MAX_ICON = '<svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true"><path d="M2 5V2h3M9 2h3v3M12 9v3H9M5 12H2V9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  // ------------------------------------------------------------------ building the screen

  const layerButtons = LAYERS.map(([key, label]) => {
    const b = el('button', { class: 'ctl layer', 'aria-pressed': 'true' }, [el('span', { class: 'swatch', 'aria-hidden': 'true' })]);
    b.appendChild(document.createTextNode(label));
    b.addEventListener('click', () => {
      st.layers[key] = !st.layers[key];
      b.setAttribute('aria-pressed', String(st.layers[key]));
      if (viewer) viewer.setLayers(st.layers);
      drawSlices();
    });
    $('layers').appendChild(b);
    return b;
  });

  const cells = { '3d': document.querySelector('[data-cell="3d"]') };
  const maxButton = (panel, cell) => {
    const b = el('button', { class: 'ctl maxbtn', 'aria-label': 'Maximize', title: 'Maximize' }, [svg(MAX_ICON)]);
    b.addEventListener('click', () => toggleMax(panel));
    cell.appendChild(b);
    return b;
  };
  const maxButtons = { '3d': maxButton('3d', cells['3d']) };
  const canvases = {}, sliders = {};
  for (const key of PANELS) {
    const v = VIEWS[key];
    const canvas = el('canvas', { class: 'slice', role: 'img', 'aria-label': v.title + ' slice. Drag to move the other planes.' });
    const slider = el('input', { type: 'range', 'aria-label': v.title + ' slice position', style: '--c: ' + v.col });
    const cell = el('div', { class: 'cell ct', 'data-cell': key }, [canvas, slider]);
    $('mpr').appendChild(cell);
    cells[key] = cell; canvases[key] = canvas; sliders[key] = slider;
    maxButtons[key] = maxButton(key, cell);

    canvas.addEventListener('pointerdown', (e) => {
      setActive(key); dragging = key;
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* not capturable */ }
      moveCrosshair(key, e);
    });
    canvas.addEventListener('pointermove', (e) => { if (dragging === key) moveCrosshair(key, e); });
    canvas.addEventListener('pointerup', () => { dragging = null; });
    canvas.addEventListener('pointerleave', () => { if (st.active === key && dragging !== key) setActive(null); });
    canvas.addEventListener('wheel', (e) => sliceWheel(key, e), { passive: false });
    slider.addEventListener('pointerdown', (e) => { e.stopPropagation(); setActive(null); sliding = key; });
    slider.addEventListener('input', () => { stopGlide(); st.P[S.AXIS[key]] = parseFloat(slider.value); schedule(); });
    slider.addEventListener('change', () => { sliding = null; });
  }

  // Findings list and the selected branch.
  $('count').textContent = branches.length === 1 ? '1 branch' : branches.length + ' branches';
  const rowButtons = new Map();
  if (!branches.length) $('list').appendChild(el('p', { class: 'empty', text: 'No branches found.' }));
  for (const b of branches) {
    const r = b.row;
    const button = el('button', { class: 'row', 'aria-pressed': 'false' }, [
      el('span', { class: 'dot', 'aria-hidden': 'true' }),
      el('span', { class: 'text' }, [el('span', { class: 'name', text: r.name }), el('span', { class: 'sub', text: r.wall + ' · z ' + r.z })]),
      el('span', { class: 'num dia', text: r.diameter + ' mm' }),
    ]);
    button.addEventListener('click', () => select(b.id));
    $('list').appendChild(button);
    rowButtons.set(b.id, button);
  }
  const step = (by) => {
    const i = branches.findIndex((b) => b.id === st.sel), n = branches.length;
    if (n) select(branches[(i + by + n) % n].id);
  };
  $('prev').addEventListener('click', () => step(-1));
  $('next').addEventListener('click', () => step(1));

  // Image quality, its warning, the draft report and the status bar's method.
  const Q = D.quality;
  if (Q.warnings.length) {
    $('alert').hidden = false;
    for (const w of Q.warnings) $('alert-text').appendChild(el('p', { text: w }));
  }
  $('quality-level').textContent = Q.label;
  if (Q.level === 'ok' || Q.level === 'info') $('quality-level').classList.add('ok');
  for (const [name, value] of Q.facts) {
    $('quality-facts').appendChild(el('dt', { text: name }));
    $('quality-facts').appendChild(el('dd', { class: /\d/.test(value) ? 'num' : '', text: value }));
  }
  const reportLines = new Map();
  D.report.forEach((text, i) => {
    // One sentence per branch, in the list's order, then the closing sentence(s).
    const b = branches[i], p = el('p', { class: b ? '' : 'end', text });
    if (b) reportLines.set(b.id, p);
    $('report').appendChild(p);
  });
  $('method').textContent = D.method;

  function showSelected() {
    const b = byId.get(st.sel);
    $('selected').hidden = !b;
    if (!b) return;
    for (const [id, button] of rowButtons) button.setAttribute('aria-pressed', String(id === st.sel));
    for (const [id, line] of reportLines) line.classList.toggle('on', id === st.sel);
    revealRow(rowButtons.get(st.sel));
    const r = b.row;
    $('sel-dot').style.background = chromeColour(b);
    $('sel-name').textContent = r.name;
    $('sel-dia').textContent = r.diameter;
    $('sel-origin').textContent = r.origin;
    $('sel-course').textContent = r.course;
    $('sel-ostium').textContent = r.ostium;
    $('sel-seed').textContent = r.seed;
    $('sel-direction').textContent = r.direction;
    $('xsec').setAttribute('aria-label', 'Cross-section of ' + r.name + ' at its seed, with the ' + r.diameter + ' mm diameter drawn to scale');
    if (slicer) slicer.drawCross($('xsec'), st.sel);
  }

  // Scroll the findings column (only it, never the page) so the selected row shows.
  function revealRow(row) {
    const aside = document.querySelector('.findings');
    if (!row || aside.scrollHeight <= aside.clientHeight) return;
    const a = aside.getBoundingClientRect(), r = row.getBoundingClientRect();
    if (r.top < a.top) aside.scrollTop -= a.top - r.top + 8;
    else if (r.bottom > a.bottom) aside.scrollTop += r.bottom - a.bottom + 8;
  }

  // ------------------------------------------------------------------ behaviour

  function select(id) {
    if (!byId.has(id)) return;
    st.sel = id;
    showSelected();
    if (viewer) viewer.setSelected(id);
    goTo(byId.get(id).ostium);
  }

  function setActive(panel) {
    if (st.active === panel) return;
    st.active = panel; wheelSum = 0;
    drawSlices();
  }

  function toggleMax(panel) {
    st.max = st.max === panel ? null : panel;
    $('mpr').classList.toggle('maxed', st.max !== null);
    for (const [key, cell] of Object.entries(cells)) cell.classList.toggle('hidden', st.max !== null && st.max !== key);
    for (const [key, b] of Object.entries(maxButtons)) {
      const label = st.max === key ? 'Restore' : 'Maximize';
      b.setAttribute('aria-label', label); b.title = label;
    }
    requestAnimationFrame(() => { drawSlices(); if (viewer) viewer.draw(); fitFrame(); });
  }

  const clamp = (ax, v) => {
    if (!slicer) return v;
    const [lo, hi] = slicer.range(ax);
    return Math.max(lo, Math.min(hi, v));
  };

  function moveCrosshair(key, e) {
    if (!slicer) return;
    stopGlide();
    const p = slicer.pointAt(canvases[key], key, e, st), ax = S.AXIS[key];
    for (let k = 0; k < 3; k++) if (k !== ax) st.P[k] = clamp(k, p[k]);
    schedule();
  }

  // One step per voxel per wheel notch (Shift: five), only after the panel is clicked into;
  // trackpad deltas are summed, one step per 60 px. Wheel up: superior, posterior or left.
  function sliceWheel(key, e) {
    if (st.active !== key || !slicer) return;
    e.preventDefault();
    wheelSum += e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
    const n = Math.trunc(wheelSum / 60);
    if (!n) return;
    wheelSum -= n * 60;
    const ax = S.AXIS[key];
    stopGlide();
    st.P[ax] = clamp(ax, st.P[ax] - n * slicer.step(ax) * (e.shiftKey ? 5 : 1));
    schedule();
  }

  function stopGlide() { cancelAnimationFrame(glide); glide = 0; }

  // Glide the cursor and the field to a point (a branch's ostium) over 480 ms, eased out.
  function goTo(to) {
    stopGlide();
    const fromP = st.P.slice(), fromF = st.F.slice(), t0 = performance.now();
    const tick = (now) => {
      const u = reduce ? 1 : Math.min(1, (now - t0) / GLIDE_MS), e = 1 - Math.pow(1 - u, 3);
      for (let k = 0; k < 3; k++) { st.P[k] = fromP[k] + (to[k] - fromP[k]) * e; st.F[k] = fromF[k] + (to[k] - fromF[k]) * e; }
      sync();
      glide = u < 1 ? requestAnimationFrame(tick) : 0;
    };
    glide = requestAnimationFrame(tick);
  }

  // Input can arrive faster than the screen refreshes: draw once per frame, with the latest state.
  function schedule() {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; sync(); });
  }
  const minus = (v) => v.toFixed(2).replace('-', '−');
  function showCursor() {
    $('cursor-pos').textContent = 'Crosshair  x ' + minus(st.P[0]) + '  y ' + minus(st.P[1]) + '  z ' + minus(st.P[2]) + ' mm · LPS';
  }
  function sync() {
    showCursor();
    drawSlices();
    syncSliders();
    if (viewer) viewer.setCursor(st.P, st.F);
  }

  function drawSlices() {
    for (const key of PANELS) {
      if (cells[key].classList.contains('hidden')) continue;
      if (slicer) slicer.drawPanel(canvases[key], key, st);
      else waiting(canvases[key], slicesFailed ? 'Slices could not load' : 'Loading slices');
    }
  }
  function waiting(canvas, text) {
    const W = canvas.clientWidth, H = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!W || !H) return;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#8B949E'; ctx.font = '13px ' + COL.fontUi; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(text, W / 2, H / 2);
  }
  function syncSliders() {
    for (const key of PANELS) {
      if (sliding === key && document.activeElement === sliders[key]) continue;
      sliders[key].value = String(st.P[S.AXIS[key]]);
    }
  }

  // ------------------------------------------------------------------ the frame

  // components.html needs a pixel height: fill the browser window below the frame's top
  // (at least 640 px), or, under 900 px wide, take the page's own height.
  function fitFrame() {
    let f = null;
    try { f = window.frameElement; } catch (err) { f = null; }
    if (!f) return;
    const parent = window.parent, narrow = document.documentElement.clientWidth < 900;
    let h;
    if (narrow) h = Math.ceil($('app').getBoundingClientRect().height);
    else {
      const top = f.getBoundingClientRect().top + parent.scrollY;
      h = Math.max(640, Math.floor(parent.innerHeight - top - 16));
    }
    if (f.style.height !== h + 'px') f.style.height = h + 'px';
    // Streamlit's own box around the frame keeps the height the page first asked for (as its
    // flex size); match it, or the page scrolls on into empty space below the view.
    const box = f.parentElement;
    if (box && box.style.flexBasis !== h + 'px') { box.style.height = h + 'px'; box.style.flexBasis = h + 'px'; }
  }

  // ------------------------------------------------------------------ start

  $('reset-planes').addEventListener('click', () => { setActive(null); const b = byId.get(st.sel); goTo(b ? b.ostium : start); });
  $('orbit').addEventListener('click', () => {
    st.orbit = !st.orbit; $('orbit').setAttribute('aria-pressed', String(st.orbit));
    if (viewer) viewer.setOrbit(st.orbit);
  });
  document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => viewer && viewer.view(b.getAttribute('data-view'))));

  const lab = $('label3d');
  lab.addEventListener('pointerdown', (e) => { setActive('3d'); if (viewer) viewer.down(e); });
  lab.addEventListener('pointermove', (e) => viewer && viewer.move(e));
  lab.addEventListener('pointerup', (e) => viewer && viewer.up(e));
  lab.addEventListener('pointerleave', () => { if (viewer) viewer.leave(); if (st.active === '3d') setActive(null); });
  lab.addEventListener('wheel', (e) => { if (st.active === '3d' && viewer) viewer.wheel(e); }, { passive: false });

  // Light or dark mode for the toolbar, findings, 3D view and the app's header (the page's
  // parent); the CT panels and the cross-section stay dark. The system's choice until the user
  // picks one, which the browser remembers.
  const systemLight = window.matchMedia ? window.matchMedia('(prefers-color-scheme: light)') : null;
  const storedTheme = () => { try { return localStorage.getItem(D.themeKey); } catch (err) { return null; } };
  let light = false;
  const palette = () => (light ? Object.assign({}, COL, COL.light) : COL);
  const chromeColour = (b) => { const p = palette(); return p.branch[b.ci % p.branch.length]; };
  function applyTheme(isLight) {
    light = isLight;
    const roots = [[document.documentElement, '']];
    try { roots.push([window.parent.document.documentElement, 'ab-']); } catch (err) { /* not reachable */ }
    for (const [root, prefix] of roots) { root.classList.toggle(prefix + 'light', light); root.classList.toggle(prefix + 'dark', !light); }
    const button = $('theme');
    const label = light ? 'Switch to dark mode' : 'Switch to light mode';
    button.setAttribute('aria-label', label); button.title = label;
    for (const b of branches) rowButtons.get(b.id).querySelector('.dot').style.background = chromeColour(b);
    const sel = byId.get(st.sel);
    if (sel) $('sel-dot').style.background = chromeColour(sel);
    if (viewer) viewer.setColours(palette());
  }
  $('theme').addEventListener('click', () => {
    applyTheme(!light);
    try { localStorage.setItem(D.themeKey, light ? 'light' : 'dark'); } catch (err) { /* not stored */ }
  });
  if (systemLight && systemLight.addEventListener) {
    systemLight.addEventListener('change', (e) => { if (!storedTheme()) applyTheme(e.matches); });
  }

  showSelected();
  showCursor();
  applyTheme(storedTheme() ? storedTheme() === 'light' : !!(systemLight && systemLight.matches));
  fitFrame();
  try { window.parent.addEventListener('resize', fitFrame); } catch (err) { /* not reachable */ }
  if (window.ResizeObserver) {
    const ro = new ResizeObserver(() => { drawSlices(); if (viewer) viewer.draw(); if (slicer) slicer.drawCross($('xsec'), st.sel); fitFrame(); });
    Object.values(cells).forEach((c) => ro.observe(c));
    ro.observe($('app'));
  }

  requestAnimationFrame(() => {
    viewer = createViewer($('gl'), lab, D.scene, palette(), (id) => select(id), (ax, mm) => { stopGlide(); st.P[ax] = clamp(ax, mm); schedule(); });
    if (!viewer) { $('message3d').textContent = "This browser can't draw 3D. The slices still work."; }
    else {
      $('message3d').hidden = true;
      viewer.setLayers(st.layers);
      if (st.sel !== null) viewer.setSelected(st.sel);
      viewer.setCursor(st.P, st.F);
      viewer.intro();
    }
    drawSlices();
  });

  Promise.all(['ct', 'mask', 'labels'].map((k) => S.decodeAtlas(D.atlases[k]).then((data) => [k, { geom: D.atlases[k], data }])))
    .then((pairs) => {
      slicer = S.createSlicer(Object.fromEntries(pairs), branches, COL, VIEWS);
      for (const key of PANELS) {
        const ax = S.AXIS[key], [lo, hi] = slicer.range(ax);
        Object.assign(sliders[key], { min: String(lo), max: String(hi), step: String(slicer.step(ax)) });
      }
      sync();
      showSelected();
    })
    .catch(() => { slicesFailed = true; drawSlices(); });

  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { drawSlices(); if (viewer) viewer.draw(); });
})();
