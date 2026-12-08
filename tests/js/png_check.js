// Runs slicer.js's PNG reading in Node for tests/test_component.py.
//
//   node png_check.js <path to slicer.js> <input.json>
//
// The input holds atlases exactly as the page receives them (Atlas.to_json: geometry and
// base64 PNG pages) and loose PNGs (base64). The output (stdout, JSON) holds what
// decodeAtlas makes of each atlas and what readPng makes of each PNG (or its error message).

'use strict';

const fs = require('fs');
const S = require(process.argv[2]);
const input = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const b64 = (bytes) => Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');

(async () => {
  const out = { atlases: {}, pngs: [] };
  for (const [kind, atlas] of Object.entries(input.atlases)) out.atlases[kind] = b64(await S.decodeAtlas(atlas));
  for (const png of input.pngs) {
    try {
      const got = await S.readPng(new Uint8Array(Buffer.from(png, 'base64')));
      out.pngs.push({ width: got.width, height: got.height, grey: b64(got.grey) });
    } catch (err) {
      out.pngs.push({ error: err.message });
    }
  }
  process.stdout.write(JSON.stringify(out));
})();
