import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { GET as handleFile } from '../api/file.js';
import { GET as handleFunction } from '../api/function.js';
import { GET as handleIndex } from '../api/index.js';
import { signManifestId, verifySignedToken } from '../lib/auth.js';
import { clearManifestCache } from '../lib/manifest-cache.js';
import {
  ARCFACE_DST,
  l2Normalize,
  matchEmbedding,
  nms,
  parseIndexBin,
  solveSimilarity2D,
} from '../public/face-matcher.js';

function makeIndexBin(photoIds, vectors) {
  const numFaces = photoIds.length;
  const dim = 512;
  const buf = new ArrayBuffer(16 + numFaces * 4 + numFaces * dim * 2);
  const view = new DataView(buf);
  view.setUint8(0, 'W'.charCodeAt(0));
  view.setUint8(1, 'P'.charCodeAt(0));
  view.setUint8(2, 'F'.charCodeAt(0));
  view.setUint8(3, 'S'.charCodeAt(0));
  view.setUint32(4, 1, true);
  view.setUint32(8, numFaces, true);
  view.setUint32(12, dim, true);

  let off = 16;
  for (let i = 0; i < numFaces; i++) {
    view.setUint32(off + i * 4, photoIds[i], true);
  }
  off += numFaces * 4;

  // Encode float32 -> IEEE-754 float16
  for (let i = 0; i < numFaces; i++) {
    for (let d = 0; d < dim; d++) {
      const f32 = vectors[i][d];
      const fView = new DataView(new ArrayBuffer(4));
      fView.setFloat32(0, f32, true);
      const x = fView.getUint32(0, true);
      const sign = (x >> 16) & 0x8000;
      const exp = ((x >> 23) & 0xff) - 127 + 15;
      const mant = (x >> 13) & 0x3ff;
      let h = 0;
      if (f32 !== 0) {
        if (exp <= 0) h = sign;
        else if (exp >= 31) h = sign | 0x7c00;
        else h = sign | (exp << 10) | mant;
      }
      view.setUint16(off + (i * dim + d) * 2, h, true);
    }
  }
  return Buffer.from(buf);
}

test('token verification blocks tampering and traversal', () => {
  const secret = 'super-secret';
  const tok = signManifestId('manifest_1234', secret);
  assert.equal(verifySignedToken(tok, secret), 'manifest_1234');
  assert.equal(verifySignedToken(tok + 'x', secret), null);
  assert.equal(verifySignedToken('other_id.' + tok.split('.')[1], secret), null);
  assert.equal(verifySignedToken(signManifestId('../etc/passwd', secret), secret), null);
});

test('API enforces per-function isolation and streams files', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'wps-test-'));
  fs.mkdirSync(path.join(tmpDir, 'originals'));
  fs.mkdirSync(path.join(tmpDir, 'previews'));

  const vecA = new Float32Array(512);
  vecA[0] = 1;
  const vecB = new Float32Array(512);
  vecB[1] = 1;

  fs.writeFileSync(path.join(tmpDir, 'idx_fnA.bin'), makeIndexBin([0, 1], [vecA, vecB]));
  fs.writeFileSync(path.join(tmpDir, 'previews', 'prevA0.jpg'), Buffer.from('PREVIEW_A0'));
  fs.writeFileSync(path.join(tmpDir, 'originals', 'origA0.jpg'), Buffer.from('ORIGINAL_A0_FULL'));
  fs.writeFileSync(path.join(tmpDir, 'previews', 'otherFnB.jpg'), Buffer.from('SECRET_B'));

  const manifestA = {
    v: 1,
    name: 'Haldi',
    indexDriveId: 'idx_fnA',
    totalPhotos: 1,
    totalFaces: 2,
    photos: [{ id: 0, n: 'IMG_001.JPG', w: 100, h: 100, o: 'origA0', os: 16, p: 'prevA0', ps: 10, ext: '.jpg' }],
  };
  fs.writeFileSync(path.join(tmpDir, 'man_fnA.json'), JSON.stringify(manifestA));

  process.env.LOCAL_BUNDLE_DIR = tmpDir;
  process.env.LINK_SIGNING_SECRET = 'unit-test-secret';
  clearManifestCache();

  try {
    const token = signManifestId('man_fnA', process.env.LINK_SIGNING_SECRET);

    const badFnRes = await handleFunction(new Request('http://localhost/api/function?f=bad.sig'));
    assert.equal(badFnRes.status, 403);

    const fnRes = await handleFunction(new Request(`http://localhost/api/function?f=${token}`));
    assert.equal(fnRes.status, 200);
    const fnJson = await fnRes.json();
    assert.equal(fnJson.name, 'Haldi');

    const idxRes = await handleIndex(new Request(`http://localhost/api/index?f=${token}`));
    assert.equal(idxRes.status, 200);
    const idxBuf = await idxRes.arrayBuffer();
    const parsed = parseIndexBin(idxBuf);
    assert.equal(parsed.numFaces, 2);
    const { matches } = matchEmbedding(vecA, parsed, 0.5);
    assert.deepEqual(matches.map((m) => m.photoId), [0]);

    const prevRes = await handleFile(new Request(`http://localhost/api/file?f=${token}&id=prevA0&mode=preview`));
    assert.equal(prevRes.status, 200);
    assert.match(prevRes.headers.get('cache-control'), /s-maxage=31536000/);
    assert.equal(await prevRes.text(), 'PREVIEW_A0');

    const origRes = await handleFile(new Request(`http://localhost/api/file?f=${token}&id=origA0&mode=original`));
    assert.equal(origRes.status, 200);
    assert.match(origRes.headers.get('content-disposition'), /attachment; filename="IMG_001\.JPG"/);
    assert.equal(await origRes.text(), 'ORIGINAL_A0_FULL');

    // Cross-function file access blocked
    const leakRes = await handleFile(new Request(`http://localhost/api/file?f=${token}&id=otherFnB&mode=preview`));
    assert.equal(leakRes.status, 403);

    // Mode mismatch blocked
    const mismatchRes = await handleFile(new Request(`http://localhost/api/file?f=${token}&id=origA0&mode=preview`));
    assert.equal(mismatchRes.status, 403);
  } finally {
    delete process.env.LOCAL_BUNDLE_DIR;
    clearManifestCache();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('similarity alignment, normalization, and NMS behave accurately', () => {
  // Exact scaled/translated copy of ARCFACE_DST should invert cleanly back onto ARCFACE_DST
  const src = ARCFACE_DST.map(([x, y]) => [x * 2 + 10, y * 2 - 5]);
  const [a, b, tx, ty] = solveSimilarity2D(src, ARCFACE_DST);
  assert.ok(Math.abs(a - 0.5) < 1e-6);
  assert.ok(Math.abs(b) < 1e-6);
  assert.ok(Math.abs(tx - -5) < 1e-5);
  assert.ok(Math.abs(ty - 2.5) < 1e-5);

  const norm = l2Normalize(new Float32Array([3, 4]));
  assert.ok(Math.abs(norm[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(norm[1] - 0.8) < 1e-6);

  const kept = nms([
    { bbox: [0, 0, 100, 100], score: 0.9 },
    { bbox: [5, 5, 98, 98], score: 0.8 },
    { bbox: [200, 200, 250, 250], score: 0.7 },
  ], 0.4);
  assert.equal(kept.length, 2);
});
