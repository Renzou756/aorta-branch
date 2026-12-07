// Runs slicer.js's maths in Node for tests/test_component.py.
//
//   node slicer_check.js <path to slicer.js> <input.json>
//
// The input holds decoded atlas pages (RGBA, base64, as the browser's getImageData gives them)
// and the slices to cut; the output (stdout, JSON) holds the volumes slicer.js unpacks and the
// slices it cuts, for Python to compare with its own answers.

'use strict';

const fs = require('fs');
const S = require(process.argv[2]);
const input = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const b64 = (bytes) => Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');

const volumes = {};
const out = { volumes: {}, ranges: {}, steps: {}, slices: [], crosses: [], contours: [] };
for (const [kind, a] of Object.entries(input.atlases)) {
  const [ni, nj, nk] = a.geom.size, vol = new Uint8Array(ni * nj * nk);
  a.pages.forEach((page, p) => S.unpackPage(new Uint8Array(Buffer.from(page.rgba, 'base64')), page.width, a.geom, p, vol));
  volumes[kind] = { geom: a.geom, data: vol };
  out.volumes[kind] = b64(vol);
  out.ranges[kind] = [0, 1, 2].map((ax) => S.axisRange(a.geom, ax));
  out.steps[kind] = [0, 1, 2].map((ax) => S.axisStep(a.geom, ax));
}

for (const q of input.slices) {
  const toMm = (u, v) => S.planeToMm(q.key, q.P, q.F, S.FIELD_HALF_MM, u, v);
  const L = volumes.labels, C = volumes.ct;
  const labels = S.sampleNearest(L.data, L.geom.size, S.sliceWalk(L.geom.mm_to_index, toMm, q.n), q.n, new Uint8Array(q.n * q.n));
  const ct = S.sampleLinear(C.data, C.geom.size, S.sliceWalk(C.geom.mm_to_index, toMm, q.n), q.n, new Float32Array(q.n * q.n));
  const target = q.target ? S.mmToPlane(q.key, q.target, q.F, S.FIELD_HALF_MM) : null;
  out.slices.push({ labels: b64(labels), ct: b64(ct), corner: toMm(0.5 / q.n, 0.5 / q.n), target });
}

for (const q of input.crosses) {
  const toMm = S.crossToMm(q.centre, q.direction, S.CROSS_HALF_MM);
  out.crosses.push({ centre: toMm(0.5, 0.5), right: toMm(1, 0.5), up: toMm(0.5, 0) });
}

for (const q of input.contours) {
  const field = Float32Array.from(q.field);
  out.contours.push(S.contour((o) => field[o], q.n, q.level));
}

process.stdout.write(JSON.stringify(out));
