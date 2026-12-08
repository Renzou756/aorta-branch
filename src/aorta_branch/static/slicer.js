// aorta-branch: live slices cut in the browser from the slice atlases.
//
// aorta_branch.scene.build_atlases stores the scan (8-bit, CTA window), the supplied mask and
// the branch labels as PNG atlases, one tile per axial slice, each with its full voxel-to-mm
// transform. This file decodes them once (without a canvas: readPng) and cuts axial, coronal
// and sagittal slices through any point, plus a cross-section perpendicular to a branch. The
// scan is sampled trilinearly; the mask too (outlined at half way); the labels nearest-neighbour,
// since label numbers must never be blended (0 background, 2*id - 1 a branch's measured
// stretch, 2*id the rest).
//
// The first half is plain maths with no DOM, so Node can test it (tests/test_component.py).
// The second half draws a panel onto a canvas, caching each panel's image so a panel is cut
// again only when its own plane or the field moves.
//
// Orientation is radiological: patient right on the image left; anterior (axial) or superior
// (coronal, sagittal) at the top. Coordinates are LPS millimetres.

(function (root) {
  'use strict';

  const FIELD_HALF_MM = 40; // each slice shows an 80 mm square
  const CROSS_HALF_MM = 15; // the cross-section shows 30 mm
  const MIN_PIXELS = 168; // samples across a slice: about one per two screen pixels,
  const MAX_PIXELS = 320; // within these bounds (a maximized panel gets more)
  const RING_MM = 1.5; // ostia this close to a plane get a ring
  const AXIS = { axial: 2, coronal: 1, sagittal: 0 };

  // ------------------------------------------------------------------ maths (no DOM)

  /** A 3 x 4 transform applied to a point. */
  function affine(m, p) {
    return [0, 1, 2].map((r) => m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3]);
  }

  /** The mm point at (u, v) in [0, 1]^2 of a slice through P, centred on the field F. */
  function planeToMm(key, P, F, half, u, v) {
    if (key === 'axial') return [F[0] - half + 2 * half * u, F[1] - half + 2 * half * v, P[2]];
    if (key === 'coronal') return [F[0] - half + 2 * half * u, P[1], F[2] + half - 2 * half * v];
    return [P[0], F[1] - half + 2 * half * u, F[2] + half - 2 * half * v];
  }

  /** Where a mm point falls on a slice, as (u, v) in [0, 1]^2 (its depth is ignored). */
  function mmToPlane(key, p, F, half) {
    if (key === 'axial') return [(p[0] - F[0] + half) / (2 * half), (p[1] - F[1] + half) / (2 * half)];
    if (key === 'coronal') return [(p[0] - F[0] + half) / (2 * half), (F[2] + half - p[2]) / (2 * half)];
    return [(p[1] - F[1] + half) / (2 * half), (F[2] + half - p[2]) / (2 * half)];
  }

  /** The plane perpendicular to a direction through a centre: (u, v) -> mm. */
  function crossToMm(centre, direction, half) {
    const n = Math.hypot(direction[0], direction[1], direction[2]) || 1, d = direction.map((x) => x / n);
    const ref = Math.abs(d[2]) > 0.9 ? [0, 1, 0] : [0, 0, 1];
    const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return a.map((x) => x / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let U = unit(cross(d, ref)); if (U[0] < 0) U = U.map((x) => -x); // patient left to the right
    let V = unit(cross(d, U)); if (V[2] > 0) V = V.map((x) => -x); // superior at the top
    return (u, v) => [0, 1, 2].map((k) => centre[k] + (2 * u - 1) * half * U[k] + (2 * v - 1) * half * V[k]);
  }

  /** The voxel-index walk of a slice: pixel (x, y)'s centre is at i0 + x * du + y * dv.
   *  ``toMm(u, v)`` maps the slice to mm and must be affine (every plane here is). */
  function sliceWalk(mmToIndex, toMm, n) {
    const at = (x, y) => affine(mmToIndex, toMm((x + 0.5) / n, (y + 0.5) / n));
    const i0 = at(0, 0), iu = at(1, 0), iv = at(0, 1);
    return { i0, du: [iu[0] - i0[0], iu[1] - i0[1], iu[2] - i0[2]], dv: [iv[0] - i0[0], iv[1] - i0[1], iv[2] - i0[2]] };
  }

  /** Trilinear samples of an 8-bit volume (x fastest) into ``out`` (n * n floats, 0 outside). */
  function sampleLinear(vol, size, walk, n, out) {
    const [ni, nj, nk] = size, sj = ni, sk = ni * nj, mi = ni - 1, mj = nj - 1, mk = nk - 1;
    for (let y = 0; y < n; y++) {
      let fi = walk.i0[0] + walk.dv[0] * y, fj = walk.i0[1] + walk.dv[1] * y, fk = walk.i0[2] + walk.dv[2] * y;
      for (let x = 0; x < n; x++, fi += walk.du[0], fj += walk.du[1], fk += walk.du[2]) {
        if (fi < 0 || fj < 0 || fk < 0 || fi > mi || fj > mj || fk > mk) { out[y * n + x] = 0; continue; }
        const i = Math.min(Math.floor(fi), Math.max(mi - 1, 0)), j = Math.min(Math.floor(fj), Math.max(mj - 1, 0)), k = Math.min(Math.floor(fk), Math.max(mk - 1, 0));
        const a = fi - i, b = fj - j, c = fk - k, a1 = 1 - a, b1 = 1 - b, c1 = 1 - c;
        const di = mi > 0 ? 1 : 0, dj = mj > 0 ? sj : 0, dk = mk > 0 ? sk : 0, q = i + sj * j + sk * k;
        out[y * n + x] =
          (vol[q] * a1 + vol[q + di] * a) * b1 * c1 + (vol[q + dj] * a1 + vol[q + dj + di] * a) * b * c1 +
          (vol[q + dk] * a1 + vol[q + dk + di] * a) * b1 * c + (vol[q + dk + dj] * a1 + vol[q + dk + dj + di] * a) * b * c;
      }
    }
    return out;
  }

  /** Nearest-neighbour samples (for labels) into ``out`` (n * n bytes, 0 outside). */
  function sampleNearest(vol, size, walk, n, out) {
    const [ni, nj, nk] = size;
    for (let y = 0; y < n; y++) {
      let fi = walk.i0[0] + walk.dv[0] * y, fj = walk.i0[1] + walk.dv[1] * y, fk = walk.i0[2] + walk.dv[2] * y;
      for (let x = 0; x < n; x++, fi += walk.du[0], fj += walk.du[1], fk += walk.du[2]) {
        const i = Math.floor(fi + 0.5), j = Math.floor(fj + 0.5), k = Math.floor(fk + 0.5);
        out[y * n + x] = i < 0 || j < 0 || k < 0 || i >= ni || j >= nj || k >= nk ? 0 : vol[i + ni * (j + nj * k)];
      }
    }
    return out;
  }

  /** Copy one decoded atlas page into the volume (x fastest, then y, z). ``pixels`` holds
   *  ``channels`` bytes per pixel with the grey value first: 1 from :func:`readPng`, 4 for RGBA. */
  function unpackPage(pixels, pageWidth, geom, page, out, channels = 4) {
    const [ni, nj, nk] = geom.size;
    for (let t = 0; t < geom.per_page; t++) {
      const k = page * geom.per_page + t;
      if (k >= nk) break;
      const x0 = (t % geom.cols) * ni, y0 = Math.floor(t / geom.cols) * nj;
      for (let j = 0; j < nj; j++) {
        const src = ((y0 + j) * pageWidth + x0) * channels, dst = ni * (j + nj * k);
        for (let i = 0; i < ni; i++) out[dst + i] = pixels[src + i * channels];
      }
    }
    return out;
  }

  /**
   * Read an 8-bit greyscale PNG (as scene.py writes them) into its exact bytes, without a
   * canvas. Browsers may alter what a canvas gives back: Safari adds slight random noise to
   * canvas reads against fingerprinting, which turned background label 0 into branch 1 in
   * speckles on iPhones. Here the PNG's data is inflated with the browser's own
   * DecompressionStream and its row filters undone, so every browser gets the same bytes.
   * Returns {width, height, grey} (one byte per pixel, row by row).
   */
  async function readPng(bytes) {
    const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
    if (!SIGNATURE.every((b, i) => bytes[i] === b)) throw new Error('not a PNG');
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let width = 0, height = 0;
    const data = [];
    for (let at = 8; at + 8 <= bytes.length;) {
      const length = view.getUint32(at), type = String.fromCharCode(...bytes.subarray(at + 4, at + 8));
      const body = bytes.subarray(at + 8, at + 8 + length);
      if (type === 'IHDR') {
        width = view.getUint32(at + 8);
        height = view.getUint32(at + 12);
        const [depth, colour, , , interlace] = body.subarray(8, 13);
        if (depth !== 8 || colour !== 0 || interlace !== 0) throw new Error('only 8-bit greyscale, non-interlaced PNGs are read');
      } else if (type === 'IDAT') data.push(body);
      else if (type === 'IEND') break;
      at += 12 + length;
    }
    const stream = new Blob(data).stream().pipeThrough(new DecompressionStream('deflate'));
    const raw = new Uint8Array(await new Response(stream).arrayBuffer());
    if (raw.length !== height * (width + 1)) throw new Error('PNG data has the wrong length');
    const grey = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      const filter = raw[y * (width + 1)], src = y * (width + 1) + 1, row = y * width, up = row - width;
      for (let x = 0; x < width; x++) {
        const a = x > 0 ? grey[row + x - 1] : 0, b = y > 0 ? grey[up + x] : 0, c = x > 0 && y > 0 ? grey[up + x - 1] : 0;
        let predict = 0;
        if (filter === 1) predict = a;
        else if (filter === 2) predict = b;
        else if (filter === 3) predict = (a + b) >> 1;
        else if (filter === 4) {
          const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
          predict = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        } else if (filter !== 0) throw new Error('unknown PNG row filter');
        grey[row + x] = (raw[src + x] + predict) & 255;
      }
    }
    return { width, height, grey };
  }

  /** The mm range a volume covers along one LPS axis (its voxel centres). */
  function axisRange(geom, ax) {
    const [ni, nj, nk] = geom.size, m = geom.index_to_mm;
    let lo = Infinity, hi = -Infinity;
    for (const i of [0, ni - 1]) for (const j of [0, nj - 1]) for (const k of [0, nk - 1]) {
      const v = affine(m, [i, j, k])[ax]; lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    return [lo, hi];
  }

  /** One voxel's step in mm along an LPS axis (the voxel side most aligned with it). */
  function axisStep(geom, ax) {
    const row = geom.index_to_mm[ax];
    return Math.max(Math.abs(row[0]), Math.abs(row[1]), Math.abs(row[2]));
  }

  // Marching squares: for each of the 16 corner cases, which cell edges a contour joins.
  // Corners: a top-left, b top-right, c bottom-right, d bottom-left; edges 0 top, 1 right, 2 bottom, 3 left.
  const CASES = [null, [[3, 2]], [[2, 1]], [[3, 1]], [[0, 1]], [[0, 1], [3, 2]], [[0, 2]], [[0, 3]], [[0, 3]], [[0, 2]], [[0, 3], [2, 1]], [[0, 1]], [[3, 1]], [[2, 1]], [[3, 2]], null];

  /** Contour segments of an n x n field at ``level``, in pixel units (pixel centres at
   *  x + 0.5). ``value(o)`` reads the field at offset o. Returns [x1, y1, x2, y2, ...]. */
  function contour(value, n, level) {
    const out = [];
    for (let y = 0; y < n - 1; y++) for (let x = 0; x < n - 1; x++) {
      const a = value(y * n + x), b = value(y * n + x + 1), c = value((y + 1) * n + x + 1), d = value((y + 1) * n + x);
      const idx = (a > level ? 8 : 0) | (b > level ? 4 : 0) | (c > level ? 2 : 0) | (d > level ? 1 : 0);
      const pairs = CASES[idx];
      if (!pairs) continue;
      const e = [
        [x + (level - a) / (b - a), y], [x + 1, y + (level - b) / (c - b)],
        [x + (level - d) / (c - d), y + 1], [x, y + (level - a) / (d - a)],
      ];
      for (const [p, q] of pairs) out.push(e[p][0] + 0.5, e[p][1] + 0.5, e[q][0] + 0.5, e[q][1] + 0.5);
    }
    return out;
  }

  // ------------------------------------------------------------------ drawing (DOM)

  /** Decode one atlas (base64 greyscale PNG pages, read by readPng) into a Uint8Array volume. */
  async function decodeAtlas(atlas) {
    const [ni, nj, nk] = atlas.size, out = new Uint8Array(ni * nj * nk);
    for (let p = 0; p < atlas.pages.length; p++) {
      const bin = atob(atlas.pages[p]), bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const png = await readPng(bytes);
      unpackPage(png.grey, png.width, atlas, p, out, 1);
    }
    return out;
  }

  function makeCanvas(w, h) {
    return typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h });
  }

  /**
   * The slice drawer. ``volumes`` holds {ct, mask, labels}: each {geom, data}. ``branches``
   * are {id, colour (hex), ostium, seed, direction, diameter_mm}. ``views`` describes each
   * panel (title, colour, edge letters, crosshair colours).
   */
  function createSlicer(volumes, branches, colours, views) {
    const cache = new Map();
    const byId = new Map(branches.map((b) => [b.id, b]));
    const ct = volumes.ct, mask = volumes.mask, labels = volumes.labels;

    const samplesFor = (S) => Math.max(MIN_PIXELS, Math.min(MAX_PIXELS, Math.ceil(S / 2)));

    function newCache(N) {
      const buf = makeCanvas(N, N), tint = makeCanvas(N, N);
      return {
        buf, img: buf.getContext('2d').createImageData(N, N), tint, tintImg: tint.getContext('2d').createImageData(N, N),
        grey: new Float32Array(N * N), mask: new Float32Array(N * N), labels: new Uint8Array(N * N), sig: '',
        maskLines: [], labelLines: [], n: N,
      };
    }

    /** Cut the panel's images if its plane or field moved (``sig`` names them). */
    function cut(C, toMm, sig) {
      if (C.sig === sig) return;
      C.sig = sig;
      const N = C.n;
      sampleLinear(ct.data, ct.geom.size, sliceWalk(ct.geom.mm_to_index, toMm, N), N, C.grey);
      const px = C.img.data;
      for (let o = 0; o < N * N; o++) { const g = (C.grey[o] + 0.5) | 0; px[o * 4] = px[o * 4 + 1] = px[o * 4 + 2] = g; px[o * 4 + 3] = 255; }
      C.buf.getContext('2d').putImageData(C.img, 0, 0);
      sampleLinear(mask.data, mask.geom.size, sliceWalk(mask.geom.mm_to_index, toMm, N), N, C.mask);
      C.maskLines = contour((o) => C.mask[o], N, 127.5);
      sampleNearest(labels.data, labels.geom.size, sliceWalk(labels.geom.mm_to_index, toMm, N), N, C.labels);
      // Each label present: a light fill and its own outline.
      const present = new Set();
      const tp = C.tintImg.data;
      tp.fill(0);
      for (let o = 0; o < N * N; o++) {
        const l = C.labels[o];
        if (!l) continue;
        present.add(l);
        const b = byId.get((l + 1) >> 1);
        if (!b) continue;
        const rgb = b.rgb, measured = l % 2 === 1;
        tp[o * 4] = rgb[0]; tp[o * 4 + 1] = rgb[1]; tp[o * 4 + 2] = rgb[2]; tp[o * 4 + 3] = measured ? 83 : 34;
      }
      C.tint.getContext('2d').putImageData(C.tintImg, 0, 0);
      C.labelLines = [];
      for (const l of present) {
        const b = byId.get((l + 1) >> 1);
        if (b) C.labelLines.push({ b, measured: l % 2 === 1, lines: contour((o) => (C.labels[o] === l ? 1 : 0), N, 0.5) });
      }
    }

    function panelCache(canvas, S) {
      const N = samplesFor(S);
      let C = cache.get(canvas);
      if (!C || C.n !== N) { C = newCache(N); cache.set(canvas, C); }
      return C;
    }

    function strokeLines(ctx, lines, ox, oy, cell) {
      ctx.beginPath();
      for (let i = 0; i < lines.length; i += 4) {
        ctx.moveTo(ox + lines[i] * cell, oy + lines[i + 1] * cell);
        ctx.lineTo(ox + lines[i + 2] * cell, oy + lines[i + 3] * cell);
      }
      ctx.stroke();
    }

    const shadowOn = (ctx) => { ctx.shadowColor = 'rgba(0,0,0,0.95)'; ctx.shadowBlur = 4; };
    const shadowOff = (ctx) => { ctx.shadowBlur = 0; ctx.shadowColor = 'transparent'; };
    const signed = (v, d) => v.toFixed(d).replace('-', '−');

    function prepare(canvas) {
      const W = canvas.clientWidth, H = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
      if (!W || !H) return null;
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = colours.bg; ctx.fillRect(0, 0, W, H);
      const S = Math.min(W, H);
      return { ctx, W, H, S, ox: (W - S) / 2, oy: (H - S) / 2 };
    }

    /** Draw one of the three slice panels. ``st``: {P, F, sel, layers, active}. */
    function drawPanel(canvas, key, st) {
      const f = prepare(canvas);
      if (!f) return;
      const { ctx, W, H, S, ox, oy } = f, def = views[key], ax = AXIS[key], h = FIELD_HALF_MM;
      const C = panelCache(canvas, S), cell = S / C.n;
      const r2 = (x) => Math.round(x * 100) / 100, P = st.P, F = st.F;
      const sig = key === 'axial' ? [r2(P[2]), r2(F[0]), r2(F[1])] : key === 'coronal' ? [r2(P[1]), r2(F[0]), r2(F[2])] : [r2(P[0]), r2(F[1]), r2(F[2])];
      cut(C, (u, v) => planeToMm(key, P, F, h, u, v), key + sig.join());

      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(C.buf, ox, oy, S, S);
      if (st.layers.branches) {
        ctx.drawImage(C.tint, ox, oy, S, S);
        for (const L of C.labelLines) {
          ctx.strokeStyle = L.b.colour; ctx.globalAlpha = L.measured ? 1 : 0.6; ctx.lineWidth = L.measured ? 1.5 : 1;
          strokeLines(ctx, L.lines, ox, oy, cell);
        }
        ctx.globalAlpha = 1;
      }
      if (st.layers.outline) { ctx.strokeStyle = 'rgba(255,255,255,0.45)'; ctx.lineWidth = 1; strokeLines(ctx, C.maskLines, ox, oy, cell); }

      // Crosshair, with a gap at the centre.
      const c = mmToPlane(key, P, F, h), cx = ox + c[0] * S, cy = oy + c[1] * S, gap = 14;
      if (st.layers.cross) {
        ctx.lineWidth = 1; ctx.globalAlpha = 0.85;
        ctx.strokeStyle = def.hCol; ctx.beginPath(); ctx.moveTo(ox, cy); ctx.lineTo(cx - gap, cy); ctx.moveTo(cx + gap, cy); ctx.lineTo(ox + S, cy); ctx.stroke();
        ctx.strokeStyle = def.vCol; ctx.beginPath(); ctx.moveTo(cx, oy); ctx.lineTo(cx, cy - gap); ctx.moveTo(cx, cy + gap); ctx.lineTo(cx, oy + S); ctx.stroke();
        ctx.globalAlpha = 1;
      }
      // A ring on every ostium within RING_MM of this plane.
      for (const b of branches) {
        if (Math.abs(b.ostium[ax] - P[ax]) > RING_MM) continue;
        const q = mmToPlane(key, b.ostium, F, h), isSel = b.id === st.sel;
        ctx.beginPath(); ctx.arc(ox + q[0] * S, oy + q[1] * S, isSel ? 9 : 6.5, 0, Math.PI * 2);
        ctx.lineWidth = isSel ? 2.5 : 1.75; ctx.strokeStyle = b.colour; ctx.stroke();
      }

      // Title and position (the slider sits to their right), window, scale bar, edge letters.
      const mmpx = S / (2 * h);
      ctx.textBaseline = 'middle'; shadowOn(ctx);
      ctx.fillStyle = def.col; ctx.fillRect(12, 11, 3, 14);
      ctx.font = '600 13px ' + colours.fontUi; ctx.fillStyle = '#F1F3F6'; ctx.textAlign = 'left'; ctx.fillText(def.title, 23, 18);
      const tw = ctx.measureText(def.title).width;
      ctx.font = '12px ' + colours.fontData; ctx.fillStyle = '#8B949E';
      ctx.fillText(def.axis + ' ' + signed(P[ax], 1), 31 + tw, 18.5);
      ctx.textAlign = 'right'; ctx.fillText(colours.window, W - 12, H - 16);
      const bx = ox + 14, by = H - 16;
      ctx.strokeStyle = '#E6EAEE'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx + 10 * mmpx, by); ctx.stroke();
      ctx.textAlign = 'left'; ctx.fillStyle = '#C3CAD2'; ctx.fillText('10 mm', bx + 10 * mmpx + 8, by + 0.5);
      ctx.font = '600 12px ' + colours.fontUi; ctx.fillStyle = '#9AA3AE'; ctx.textAlign = 'center';
      ctx.fillText(def.top, ox + S / 2, oy + 44); ctx.fillText(def.bottom, ox + S / 2, oy + S - 12);
      ctx.fillText(def.left, ox + 10, oy + S / 2); ctx.fillText(def.right, ox + S - 10, oy + S / 2);
      shadowOff(ctx);
      if (st.active === key) { ctx.strokeStyle = def.col; ctx.globalAlpha = 0.7; ctx.lineWidth = 1.5; ctx.strokeRect(0.75, 0.75, W - 1.5, H - 1.5); ctx.globalAlpha = 1; }
    }

    /** The cross-section of the selected branch at its seed, its diameter drawn to scale. */
    function drawCross(canvas, sel) {
      const f = prepare(canvas), b = byId.get(sel);
      if (!f || !b) return;
      const { ctx, H, S, ox, oy } = f, h = CROSS_HALF_MM, C = panelCache(canvas, S);
      cut(C, crossToMm(b.seed, b.direction, h), 'cross' + sel);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(C.buf, ox, oy, S, S);
      const mmpx = S / (2 * h), cx = ox + S / 2, cy = oy + S / 2, r = (b.diameter_mm / 2) * mmpx;
      ctx.setLineDash([5, 4]); ctx.strokeStyle = b.colour; ctx.lineWidth = 1.75;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = b.colour; ctx.beginPath(); ctx.arc(cx, cy, 2, 0, Math.PI * 2); ctx.fill();
      shadowOn(ctx);
      ctx.strokeStyle = '#E6EAEE'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(10, H - 12); ctx.lineTo(10 + 5 * mmpx, H - 12); ctx.stroke();
      ctx.font = '12px ' + colours.fontData; ctx.fillStyle = '#C3CAD2'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ctx.fillText('5 mm', 16 + 5 * mmpx, H - 11.5);
      shadowOff(ctx);
    }

    /** The mm point under a pointer event in a slice panel (the plane's own axis unchanged). */
    function pointAt(canvas, key, e, st) {
      const r = canvas.getBoundingClientRect(), S = Math.min(r.width, r.height), ox = (r.width - S) / 2, oy = (r.height - S) / 2;
      const u = Math.max(0, Math.min(1, (e.clientX - r.left - ox) / S)), v = Math.max(0, Math.min(1, (e.clientY - r.top - oy) / S));
      return planeToMm(key, st.P, st.F, FIELD_HALF_MM, u, v);
    }

    return {
      drawPanel, drawCross, pointAt,
      range: (ax) => axisRange(ct.geom, ax),
      step: (ax) => axisStep(ct.geom, ax),
    };
  }

  const api = {
    FIELD_HALF_MM, CROSS_HALF_MM, MIN_PIXELS, MAX_PIXELS, RING_MM, AXIS,
    affine, planeToMm, mmToPlane, crossToMm, sliceWalk, sampleLinear, sampleNearest, unpackPage, readPng,
    axisRange, axisStep, contour, decodeAtlas, createSlicer,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.AortaSlicer = api;
})(typeof window !== 'undefined' ? window : globalThis);
