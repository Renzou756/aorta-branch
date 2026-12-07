// aorta-branch: the 3D view (WebGL, no library).
//
// createViewer(glCanvas, labelCanvas, scene, colours, onPick, onCursor) draws the scene that
// aorta_branch.scene.build_scene makes: the aorta see-through, each branch's measured stretch
// solid in its colour and the rest faint (REST_OPACITY), ostia, 18 mm direction arrows, the
// dashed cut ends, numbered badges, an orientation marker and the three slice planes over the
// 80 mm field. Drag rotates, a click on a branch calls onPick(id), dragging a plane's edge moves
// it along its axis and calls onCursor(axis, mm). Coordinates are LPS millimetres throughout;
// everything is shifted so the aorta's centre is the origin, which keeps the GPU precise.
//
// Ported from the approved mockup's renderer (the Phase 4 plan, section 5.6).

(function (root) {
  'use strict';

  const REST_OPACITY = 0.25;
  const ARROW_MM = 18;
  // How strongly an unselected branch keeps its colour (1 = as selected).
  const DIM = 0.7;
  const FIELD_HALF_MM = 40;
  const GROW_MS = 950;
  const INTRO_MS = 2300;
  const GLIDE_MS = 600;

  const VS = [
    'attribute vec3 p; attribute vec3 n;',
    'uniform mat4 mvp; uniform mat4 mv;',
    'varying vec3 vn; varying vec3 vp; varying vec3 wp;',
    'void main() { vn = (mv * vec4(n, 0.0)).xyz; vp = (mv * vec4(p, 1.0)).xyz; wp = p;',
    '  gl_Position = mvp * vec4(p, 1.0); }',
  ].join('\n');
  // Two lights, a specular highlight and a rim term; "grow" clips a branch to a sphere around its
  // ostium (the opening animation) and "zMin" clips the aorta below the sweeping plane.
  const FS = [
    'precision mediump float;',
    'varying vec3 vn; varying vec3 vp; varying vec3 wp;',
    'uniform vec3 col; uniform float alpha; uniform float amb; uniform float spec; uniform float rim;',
    'uniform vec3 rimCol; uniform float rimA; uniform vec3 org; uniform float grow; uniform float zMin; uniform float lit;',
    'void main() {',
    '  if (wp.z < zMin) discard;',
    '  float dg = distance(wp, org); if (dg > grow) discard;',
    '  if (lit < 0.5) { gl_FragColor = vec4(col, alpha); return; }',
    '  vec3 N = normalize(vn); vec3 V = normalize(-vp); if (dot(N, V) < 0.0) N = -N;',
    '  vec3 L1 = normalize(vec3(0.45, 0.55, 0.70)); vec3 L2 = normalize(vec3(-0.6, -0.25, 0.45));',
    '  float d = max(dot(N, L1), 0.0) * 0.72 + max(dot(N, L2), 0.0) * 0.28;',
    '  vec3 H = normalize(L1 + V); float s = pow(max(dot(N, H), 0.0), 40.0) * spec;',
    '  float r = pow(1.0 - max(dot(N, V), 0.0), 2.2) * rim;',
    '  float edge = 1.0 - smoothstep(0.0, 2.0, grow - dg);',
    '  gl_FragColor = vec4(col * (amb + d) + vec3(s) + rimCol * r + vec3(0.55) * edge, min(1.0, alpha + rimA * r));',
    '}',
  ].join('\n');

  // ------------------------------------------------------------------ small maths (no DOM)

  const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm3 = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  // 4 x 4 matrices, column-major as WebGL expects.
  const mul4 = (a, b) => {
    const o = new Array(16).fill(0);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) o[j * 4 + i] += a[k * 4 + i] * b[j * 4 + k];
    return o;
  };
  const perspective = (fov, aspect, near, far) => {
    const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  };
  const lookAt = (eye, at, up) => {
    const z = norm3(sub3(eye, at)), x = norm3(cross3(up, z)), y = cross3(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1];
  };
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
  const rgba = (h, a) => { const c = hex(h); return 'rgba(' + c.map((x) => Math.round(x * 255)).join(',') + ',' + a + ')'; };
  const ease = (u) => 1 - Math.pow(1 - u, 3);
  const easeInOut = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
  const segDist = (p, a, b) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy || 1;
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l));
    return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
  };
  const decode = (b64, T) => {
    const bin = atob(b64), u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return new T(u.buffer);
  };

  // ------------------------------------------------------------------ the viewer

  function createViewer(glCanvas, labelCanvas, scene, palette, onPick, onCursor) {
    let colours = palette;
    const gl = glCanvas.getContext('webgl', { antialias: true, alpha: false });
    if (!gl || !gl.getExtension('OES_element_index_uint')) return null;
    const ctx = labelCanvas.getContext('2d');
    const reduce = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

    const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const prog = gl.createProgram();
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
    gl.useProgram(prog);
    const U = {};
    ['mvp', 'mv', 'col', 'alpha', 'amb', 'spec', 'rim', 'rimCol', 'rimA', 'org', 'grow', 'zMin', 'lit'].forEach((k) => { U[k] = gl.getUniformLocation(prog, k); });
    const A = { p: gl.getAttribLocation(prog, 'p'), n: gl.getAttribLocation(prog, 'n') };

    // Centre: the middle of the aorta's bounding box.
    const aortaV = decode(scene.aorta.v, Float32Array);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < aortaV.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], aortaV[i + k]); hi[k] = Math.max(hi[k], aortaV[i + k]); }
    const C = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
    const rel = (p) => [p[0] - C[0], p[1] - C[1], p[2] - C[2]];
    const zTop = hi[2] - C[2], zBot = lo[2] - C[2];
    const radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2;

    const buffers = (v, n, f) => {
      const bv = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bv); gl.bufferData(gl.ARRAY_BUFFER, v, gl.DYNAMIC_DRAW);
      const bn = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bn); gl.bufferData(gl.ARRAY_BUFFER, n, gl.STATIC_DRAW);
      const bf = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bf); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, f, gl.STATIC_DRAW);
      return { bv, bn, bf, count: f.length };
    };
    const meshOf = (m, v) => {
      v = v || decode(m.v, Float32Array);
      for (let i = 0; i < v.length; i += 3) { v[i] -= C[0]; v[i + 1] -= C[1]; v[i + 2] -= C[2]; }
      return Object.assign(buffers(v, decode(m.n, Float32Array), decode(m.f, Uint32Array)), { v });
    };
    const aorta = meshOf(scene.aorta, aortaV);
    const branches = scene.branches.map((b) => {
      const o = rel(b.ostium), measured = b.measured ? meshOf(b.measured) : null, rest = b.rest ? meshOf(b.rest) : null;
      // How far the branch reaches from its ostium, so the grow animation ends at its tip.
      let len = ARROW_MM;
      for (const m of [measured, rest]) if (m) for (let i = 0; i < m.v.length; i += 3) len = Math.max(len, Math.hypot(m.v[i] - o[0], m.v[i + 1] - o[1], m.v[i + 2] - o[2]));
      return {
        id: b.id, label: 'Branch ' + b.id, ci: b.colour, colour: colours.branch[b.colour % colours.branch.length],
        o, d: norm3(b.direction), measured, rest, len: len + 2, g: 0, start: null,
      };
    });
    const caps = (scene.cut_ends || []).map((end) => {
      const ring = end.ring.map(rel), c = rel(end.centre);
      const v = [...c], n = [0, 0, 1], f = [];
      ring.forEach((p) => { v.push(p[0], p[1], p[2]); n.push(0, 0, 1); });
      for (let i = 1; i <= ring.length; i++) f.push(0, i, (i % ring.length) + 1);
      return Object.assign(buffers(new Float32Array(v), new Float32Array(n), new Uint32Array(f)), { ring, c });
    });
    const sweepHalf = Math.max(hi[0] - lo[0], hi[1] - lo[1]) * 0.5 + 18;
    const plane = buffers(new Float32Array(12), new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), new Uint32Array([0, 1, 2, 0, 2, 3]));
    const sweepCorners = (z) => [[-sweepHalf, -sweepHalf, z], [sweepHalf, -sweepHalf, z], [sweepHalf, sweepHalf, z], [-sweepHalf, sweepHalf, z]];

    const cam = { yaw: -0.38, pitch: 0.1, zoom: 1 };
    let selected = branches.length ? branches[0].id : null, hovered = null;
    let layers = { aorta: true, ostia: true, directions: true, cutEnds: true, labels: true, plane: true };
    let planeZ = zTop + 4, sweepZ = Infinity, orbit = false, drag = null, planeDrag = null, hovPlane = null;
    let cursor = null, field = null, planeAlpha = 0, mvp = null, W = 1, H = 1, dpr = 1;
    let hits = [], planeHits = [];
    const tw = { cam: null, intro: null, planes: null };

    // The three planes as squares over the field, meeting at the cursor.
    const fieldPlane = (ax) => {
      const F = field, P = cursor, h = FIELD_HALF_MM;
      if (ax === 2) return [[F[0] - h, F[1] - h, P[2]], [F[0] + h, F[1] - h, P[2]], [F[0] + h, F[1] + h, P[2]], [F[0] - h, F[1] + h, P[2]]];
      if (ax === 1) return [[F[0] - h, P[1], F[2] - h], [F[0] + h, P[1], F[2] - h], [F[0] + h, P[1], F[2] + h], [F[0] - h, P[1], F[2] + h]];
      return [[P[0], F[1] - h, F[2] - h], [P[0], F[1] + h, F[2] - h], [P[0], F[1] + h, F[2] + h], [P[0], F[1] - h, F[2] + h]];
    };
    const project = (p) => {
      const m = mvp;
      const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
      const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
      return [(x / w * 0.5 + 0.5) * W, (1 - (y / w * 0.5 + 0.5)) * H];
    };
    const bind = (m) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, m.bv); gl.enableVertexAttribArray(A.p); gl.vertexAttribPointer(A.p, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.bn); gl.enableVertexAttribArray(A.n); gl.vertexAttribPointer(A.n, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.bf);
    };
    const material = (c, alpha, amb, spec, rim, o) => {
      o = o || {};
      gl.uniform3fv(U.col, c); gl.uniform1f(U.alpha, alpha); gl.uniform1f(U.amb, amb); gl.uniform1f(U.spec, spec); gl.uniform1f(U.rim, rim);
      gl.uniform3fv(U.rimCol, o.rimCol || [1, 1, 1]); gl.uniform1f(U.rimA, o.rimA || 0); gl.uniform3fv(U.org, o.org || [0, 0, 0]);
      gl.uniform1f(U.grow, o.grow === undefined ? 1e6 : o.grow); gl.uniform1f(U.zMin, o.zMin === undefined ? -1e6 : o.zMin);
      gl.uniform1f(U.lit, o.lit === undefined ? 1 : o.lit);
    };
    const tipOf = (b, mm) => [b.o[0] + b.d[0] * mm, b.o[1] + b.d[1] * mm, b.o[2] + b.d[2] * mm];
    const pill = (x, y, w, h, r) => {
      ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
    };
    const branchShade = (b) => {
      // Unselected branches fade towards "dim": black in dark mode, white in light mode.
      const c = hex(b.colour), t = hex(colours.dim), k = b.id === selected ? 1.0 : b.id === hovered ? 0.85 : DIM;
      return [0, 1, 2].map((i) => t[i] + (c[i] - t[i]) * k);
    };

    function draw() {
      W = labelCanvas.clientWidth; H = labelCanvas.clientHeight; dpr = window.devicePixelRatio || 1;
      if (!W || !H) return;
      for (const c of [glCanvas, labelCanvas]) {
        if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
      }
      gl.viewport(0, 0, glCanvas.width, glCanvas.height);
      const bg = hex(colours.bg); gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const fov = 0.5, dist = (radius / Math.sin(fov / 2)) * 1.2 / cam.zoom, cp = Math.cos(cam.pitch);
      const eye = [dist * Math.sin(cam.yaw) * cp, -dist * Math.cos(cam.yaw) * cp, dist * Math.sin(cam.pitch)];
      const view = lookAt(eye, [0, 0, 0], [0, 0, 1]);
      mvp = mul4(perspective(fov, W / H, dist * 0.2, dist * 3), view);
      gl.uniformMatrix4fv(U.mvp, false, new Float32Array(mvp)); gl.uniformMatrix4fv(U.mv, false, new Float32Array(view));

      // Opaque pass: each branch's measured stretch.
      gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.depthMask(true);
      for (const b of branches) {
        if (!b.measured || b.g <= 0) continue;
        const isSel = b.id === selected;
        bind(b.measured); material(branchShade(b), 1, 0.3, isSel ? 0.4 : 0.12, isSel ? 0.25 : 0, { org: b.o, grow: b.g * b.len, rimCol: hex(b.colour) });
        gl.drawElements(gl.TRIANGLES, b.measured.count, gl.UNSIGNED_INT, 0);
      }
      // See-through pass: planes, cut ends, the rest of each branch, then the aorta.
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      const planes = [];
      if (tw.intro) planes.push({ c: sweepCorners(planeZ), col: colours.axial, a: 0.09, o: 0.55 });
      else if (layers.plane && cursor && field) {
        [['axial', 2], ['coronal', 1], ['sagittal', 0]].forEach(([name, ax]) => {
          const on = (planeDrag && planeDrag.ax === ax) || hovPlane === ax;
          planes.push({ ax, c: fieldPlane(ax), col: colours[name], a: (on ? 0.12 : 0.06) * planeAlpha, o: (on ? 1 : 0.75) * planeAlpha, w: on ? 2.5 : 1.25 });
        });
      }
      for (const P of planes) {
        gl.bindBuffer(gl.ARRAY_BUFFER, plane.bv); gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(P.c.flat()));
        bind(plane); material(hex(P.col), P.a, 1, 0, 0, { lit: 0 }); gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_INT, 0);
      }
      const capShown = (m) => sweepZ === Infinity || m.c[2] > sweepZ + 0.5;
      if (layers.cutEnds) for (const m of caps) if (capShown(m)) { bind(m); material(hex(colours.cut), 0.2, 1, 0, 0, { lit: 0 }); gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_INT, 0); }
      for (const b of branches) {
        if (!b.rest || b.g <= 0) continue;
        bind(b.rest); material(branchShade(b), REST_OPACITY, 0.3, 0.1, 0, { org: b.o, grow: b.g * b.len, rimCol: hex(b.colour) });
        gl.drawElements(gl.TRIANGLES, b.rest.count, gl.UNSIGNED_INT, 0);
      }
      if (layers.aorta) {
        bind(aorta); material(hex(colours.aorta), colours.aortaAlpha, 0.28, 0.25, 0.6, { rimCol: hex(colours.rim), rimA: colours.rimAlpha, zMin: sweepZ === Infinity ? -1e6 : sweepZ });
        gl.drawElements(gl.TRIANGLES, aorta.count, gl.UNSIGNED_INT, 0);
      }
      gl.depthMask(true);

      // 2D overlay: plane outlines, dashed cut ends, arrows, ostia, badges, orientation marker.
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
      planeHits = [];
      for (const P of planes) {
        const q = P.c.map(project);
        ctx.beginPath(); q.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath();
        ctx.strokeStyle = rgba(P.col, P.o); ctx.lineWidth = P.w || 1.25; ctx.stroke();
        if (P.ax !== undefined) planeHits.push({ ax: P.ax, q });
      }
      if (layers.cutEnds) for (const m of caps) {
        if (!capShown(m)) continue;
        ctx.beginPath(); m.ring.forEach((p, i) => { const q = project(p); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); ctx.closePath();
        ctx.setLineDash([4, 4]); ctx.strokeStyle = colours.cut; ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]);
      }
      hits = [];
      const order = branches.slice().sort((a, b) => (a.id === selected) - (b.id === selected));
      for (const b of order) {
        if (b.g <= 0) continue;
        const isSel = b.id === selected, isHov = b.id === hovered, g = Math.min(1, b.g * 1.6);
        const o = project(b.o), t = project(tipOf(b, ARROW_MM * g));
        ctx.globalAlpha = g;
        if (layers.directions) {
          ctx.strokeStyle = isSel ? colours.ink : rgba(colours.ink, 0.5); ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = isSel ? 2 : 1.5;
          ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(t[0], t[1]); ctx.stroke();
          const a = Math.atan2(t[1] - o[1], t[0] - o[0]), L = 8;
          ctx.beginPath(); ctx.moveTo(t[0], t[1]);
          ctx.lineTo(t[0] - L * Math.cos(a - 0.42), t[1] - L * Math.sin(a - 0.42));
          ctx.lineTo(t[0] - L * Math.cos(a + 0.42), t[1] - L * Math.sin(a + 0.42)); ctx.closePath(); ctx.fill();
        }
        if (layers.ostia) {
          if (isSel) { ctx.beginPath(); ctx.arc(o[0], o[1], 11, 0, Math.PI * 2); ctx.strokeStyle = b.colour; ctx.globalAlpha = g * 0.45; ctx.lineWidth = 1.5; ctx.stroke(); ctx.globalAlpha = g; }
          ctx.beginPath(); ctx.arc(o[0], o[1], isSel ? 5.5 : 4.5, 0, Math.PI * 2); ctx.fillStyle = '#FFFFFF'; ctx.fill();
          ctx.lineWidth = 2.5; ctx.strokeStyle = b.colour; ctx.stroke();
        }
        let badge = null;
        if (layers.labels) {
          const dir = Math.atan2(t[1] - o[1], t[0] - o[0]), bx = t[0] + Math.cos(dir) * 20, by = t[1] + Math.sin(dir) * 20;
          if (isSel) {
            ctx.font = '600 13px ' + colours.fontUi;
            const w = ctx.measureText(b.label).width + 22, h = 26, x = bx - (Math.cos(dir) < 0 ? w - 13 : 13), y = by - h / 2;
            pill(x, y, w, h, 13); ctx.fillStyle = b.colour; ctx.fill();
            ctx.fillStyle = colours.pillText; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(b.label, x + 11, y + h / 2 + 0.5);
            badge = [x + w / 2, by];
          } else {
            ctx.beginPath(); ctx.arc(bx, by, 11, 0, Math.PI * 2); ctx.fillStyle = colours.badge; ctx.fill();
            ctx.lineWidth = isHov ? 2 : 1.25; ctx.strokeStyle = b.colour; ctx.stroke();
            ctx.font = '600 12px ' + colours.fontUi; ctx.fillStyle = b.colour; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
            ctx.fillText(String(b.id), bx, by + 0.5);
            badge = [bx, by];
          }
        }
        ctx.globalAlpha = 1;
        hits.push({ id: b.id, pts: [o, t].concat(badge ? [badge] : []) });
      }
      // Orientation marker, bottom right: each axis in its plane's colour, positive end bright.
      const ax0 = W - 54, ay0 = H - 54, L = 24;
      ctx.font = '600 12px ' + colours.fontUi; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      [[[1, 0, 0], 'L', 'R', colours.sagittal], [[0, 1, 0], 'P', 'A', colours.coronal], [[0, 0, 1], 'S', 'I', colours.axial]].forEach(([v, pos, neg, col]) => {
        const sx = view[0] * v[0] + view[4] * v[1] + view[8] * v[2], sy = -(view[1] * v[0] + view[5] * v[1] + view[9] * v[2]);
        ctx.strokeStyle = rgba(col, 0.35); ctx.lineWidth = 1.25; ctx.beginPath(); ctx.moveTo(ax0 - sx * L, ay0 - sy * L); ctx.lineTo(ax0, ay0); ctx.stroke();
        ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(ax0, ay0); ctx.lineTo(ax0 + sx * L, ay0 + sy * L); ctx.stroke();
        ctx.fillStyle = col; ctx.fillText(pos, ax0 + sx * (L + 10), ay0 + sy * (L + 10));
        ctx.fillStyle = rgba(col, 0.5); ctx.fillText(neg, ax0 - sx * (L + 10), ay0 - sy * (L + 10));
      });
    }

    // Animation loop: runs only while something moves.
    let running = false, last = 0;
    function loop(now) {
      const dt = last ? Math.min(64, now - last) : 16; last = now;
      let active = false;
      if (tw.intro) {
        const u = Math.min(1, (now - tw.intro.t0) / INTRO_MS);
        sweepZ = zTop + 6 - (zTop - zBot + 12) * easeInOut(u);
        planeZ = sweepZ;
        if (u >= 1) { tw.intro = null; sweepZ = Infinity; tw.planes = { t0: now }; }
        active = true;
      }
      for (const b of branches) {
        if (b.start === null && b.o[2] >= sweepZ - 0.01 && b.g === 0) b.start = now;
        if (b.start !== null && b.g < 1) { b.g = ease(Math.min(1, (now - b.start) / GROW_MS)); active = true; }
      }
      if (tw.planes) { const u = Math.min(1, (now - tw.planes.t0) / GLIDE_MS); planeAlpha = ease(u); if (u >= 1) tw.planes = null; active = true; }
      if (tw.cam) {
        const u = Math.min(1, (now - tw.cam.t0) / tw.cam.ms), e = ease(u), f = tw.cam.from, to = tw.cam.to;
        cam.yaw = f.yaw + tw.cam.dy * e; cam.pitch = f.pitch + (to.pitch - f.pitch) * e;
        cam.zoom = f.zoom + ((to.zoom === undefined ? f.zoom : to.zoom) - f.zoom) * e;
        if (u >= 1) tw.cam = null;
        active = true;
      }
      if (orbit && !drag && !tw.cam) { cam.yaw += dt * 0.00011; active = true; }
      draw();
      if (active) requestAnimationFrame(loop); else running = false;
    }
    const kick = () => { if (!running) { running = true; last = 0; requestAnimationFrame(loop); } };
    const camTo = (to, ms) => {
      let dy = to.yaw - cam.yaw;
      while (dy > Math.PI) dy -= 2 * Math.PI;
      while (dy < -Math.PI) dy += 2 * Math.PI;
      tw.cam = { from: Object.assign({}, cam), to, dy, t0: performance.now(), ms };
      kick();
    };
    const pointer = (e) => { const r = labelCanvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    // A plane's edge can be dragged only where its axis shows at least 2 px per mm on screen.
    const axisOnScreen = (ax) => {
      const n = [0, 0, 0]; n[ax] = 10;
      const a = project(cursor), b = project([cursor[0] + n[0], cursor[1] + n[1], cursor[2] + n[2]]);
      return [b[0] - a[0], b[1] - a[1]];
    };
    const planeAt = (e) => {
      if (tw.intro || !layers.plane || !cursor) return null;
      const p = pointer(e);
      let best = null, bd = 7;
      for (const h of planeHits) for (let i = 0; i < 4; i++) { const d = segDist(p, h.q[i], h.q[(i + 1) % 4]); if (d < bd) { bd = d; best = h.ax; } }
      if (best === null) return null;
      const sd = axisOnScreen(best);
      return Math.hypot(sd[0], sd[1]) > 20 ? best : null;
    };
    const pickAt = (e) => {
      const [x, y] = pointer(e);
      let best = null, bd = 26;
      for (const c of hits) for (const p of c.pts) { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = c.id; } }
      return best;
    };
    const capture = (e) => { try { labelCanvas.setPointerCapture(e.pointerId); } catch (err) { /* not capturable */ } };

    return {
      draw,
      setSelected(id) { if (id === selected) return; selected = id; kick(); },
      setColours(c) {
        colours = c;
        for (const b of branches) b.colour = colours.branch[b.ci % colours.branch.length];
        draw();
      },
      setLayers(l) { layers = Object.assign({}, layers, l); draw(); },
      setOrbit(on) { orbit = !!on && !reduce; kick(); },
      view(name) {
        const v = { front: { yaw: 0, pitch: 0.06 }, left: { yaw: Math.PI / 2, pitch: 0.06 }, back: { yaw: Math.PI, pitch: 0.06 }, reset: { yaw: -0.38, pitch: 0.1, zoom: 1 } }[name];
        camTo(v, reduce ? 1 : GLIDE_MS);
      },
      intro() {
        if (reduce) { branches.forEach((b) => { b.g = 1; }); sweepZ = Infinity; planeAlpha = 1; draw(); return; }
        cam.yaw = -1.35; cam.pitch = 0.32; cam.zoom = 0.9;
        tw.intro = { t0: performance.now() };
        camTo({ yaw: -0.38, pitch: 0.1, zoom: 1 }, 2600);
      },
      setCursor(P, F) { cursor = rel(P); field = rel(F); if (!running) draw(); },
      down(e) {
        const ax = planeAt(e);
        if (ax !== null && pickAt(e) === null) {
          planeDrag = { ax, x: e.clientX, y: e.clientY, start: cursor[ax], sd: axisOnScreen(ax) };
          capture(e); draw(); return;
        }
        drag = { x: e.clientX, y: e.clientY, yaw: cam.yaw, pitch: cam.pitch, moved: 0 }; tw.cam = null; capture(e);
      },
      move(e) {
        if (planeDrag) {
          const dx = e.clientX - planeDrag.x, dy = e.clientY - planeDrag.y, sd = planeDrag.sd;
          const mm = ((dx * sd[0] + dy * sd[1]) / (sd[0] * sd[0] + sd[1] * sd[1])) * 10;
          onCursor(planeDrag.ax, planeDrag.start + mm + C[planeDrag.ax]);
          return;
        }
        if (!drag) {
          const h = pickAt(e), hp = h === null ? planeAt(e) : null;
          if (h !== hovered || hp !== hovPlane) { hovered = h; hovPlane = hp; if (!running) draw(); }
          labelCanvas.style.cursor = h !== null ? 'pointer' : hp !== null ? 'move' : 'grab';
          return;
        }
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        drag.moved = Math.max(drag.moved, Math.abs(dx) + Math.abs(dy));
        cam.yaw = drag.yaw - dx * 0.008; cam.pitch = Math.max(-1.3, Math.min(1.3, drag.pitch + dy * 0.008));
        if (!running) draw();
      },
      up(e) {
        if (planeDrag) { planeDrag = null; draw(); return; }
        if (!drag) return;
        const click = drag.moved < 5; drag = null; kick();
        if (click) { const id = pickAt(e); if (id !== null) onPick(id); }
      },
      leave() { if (hovered !== null || hovPlane !== null) { hovered = null; hovPlane = null; if (!running) draw(); } },
      wheel(e) { e.preventDefault(); cam.zoom = Math.max(0.6, Math.min(4, cam.zoom * Math.exp(-e.deltaY * 0.0015))); if (!running) draw(); },
      stop() { orbit = false; tw.intro = null; tw.cam = null; },
    };
  }

  const api = { createViewer, REST_OPACITY, ARROW_MM, FIELD_HALF_MM };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.AortaViewer = api;
})(typeof window !== 'undefined' ? window : globalThis);
