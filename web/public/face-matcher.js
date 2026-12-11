export const ARCFACE_DST = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

export function float16ToFloat32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

export function parseIndexBin(buffer) {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== 'WPFS') throw new Error(`Invalid index.bin magic: ${magic}`);
  const version = view.getUint32(4, true);
  if (version !== 1) throw new Error(`Unsupported index.bin version: ${version}`);
  const numFaces = view.getUint32(8, true);
  const dim = view.getUint32(12, true);

  let offset = 16;
  const photoIds = new Uint32Array(numFaces);
  for (let i = 0; i < numFaces; i++) {
    photoIds[i] = view.getUint32(offset + i * 4, true);
  }
  offset += numFaces * 4;

  const embeddings = new Float32Array(numFaces * dim);
  for (let i = 0; i < numFaces * dim; i++) {
    embeddings[i] = float16ToFloat32(view.getUint16(offset + i * 2, true));
  }
  return { numFaces, dim, photoIds, embeddings };
}

export function solveSimilarity2D(srcPts, dstPts = ARCFACE_DST) {
  const n = srcPts.length;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    sx += srcPts[i][0];
    sy += srcPts[i][1];
    dx += dstPts[i][0];
    dy += dstPts[i][1];
  }
  sx /= n; sy /= n; dx /= n; dy /= n;

  let denom = 0, numA = 0, numB = 0;
  for (let i = 0; i < n; i++) {
    const ux = srcPts[i][0] - sx;
    const uy = srcPts[i][1] - sy;
    const vx = dstPts[i][0] - dx;
    const vy = dstPts[i][1] - dy;
    denom += ux * ux + uy * uy;
    numA += ux * vx + uy * vy;
    numB += ux * vy - uy * vx;
  }
  if (denom < 1e-8) return [1, 0, 0, 0];
  const a = numA / denom;
  const b = numB / denom;
  const tx = dx - (a * sx - b * sy);
  const ty = dy - (b * sx + a * sy);
  return [a, b, tx, ty];
}

export function nms(dets, thresh = 0.4) {
  const order = dets
    .map((d, i) => [d.score, i])
    .sort((a, b) => b[0] - a[0])
    .map((x) => x[1]);
  const keep = [];
  const suppressed = new Uint8Array(dets.length);
  for (let oi = 0; oi < order.length; oi++) {
    const i = order[oi];
    if (suppressed[i]) continue;
    keep.push(i);
    const a = dets[i].bbox;
    const areaA = (a[2] - a[0] + 1) * (a[3] - a[1] + 1);
    for (let oj = oi + 1; oj < order.length; oj++) {
      const j = order[oj];
      if (suppressed[j]) continue;
      const b = dets[j].bbox;
      const xx1 = Math.max(a[0], b[0]);
      const yy1 = Math.max(a[1], b[1]);
      const xx2 = Math.min(a[2], b[2]);
      const yy2 = Math.min(a[3], b[3]);
      const w = Math.max(0, xx2 - xx1 + 1);
      const h = Math.max(0, yy2 - yy1 + 1);
      const inter = w * h;
      const areaB = (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
      if (inter / (areaA + areaB - inter) > thresh) {
        suppressed[j] = 1;
      }
    }
  }
  return keep.map((idx) => dets[idx]);
}

export function decodeSCRFD(outputs, outputNames, detScale, detThresh = 0.5, nmsThresh = 0.4, inputSize = 640) {
  const strides = [8, 16, 32];
  const fmc = strides.length;
  const dets = [];

  for (let sIdx = 0; sIdx < fmc; sIdx++) {
    const stride = strides[sIdx];
    const scores = outputs[outputNames[sIdx]].data;
    const bboxes = outputs[outputNames[sIdx + fmc]].data;
    const kpss = outputs[outputNames[sIdx + fmc * 2]].data;
    const featW = Math.floor(inputSize / stride);

    for (let aIdx = 0; aIdx < scores.length; aIdx++) {
      const score = scores[aIdx];
      if (score < detThresh) continue;
      const cellIdx = Math.floor(aIdx / 2);
      const cx = (cellIdx % featW) * stride;
      const cy = Math.floor(cellIdx / featW) * stride;

      const bOff = aIdx * 4;
      const bbox = [
        (cx - bboxes[bOff] * stride) / detScale,
        (cy - bboxes[bOff + 1] * stride) / detScale,
        (cx + bboxes[bOff + 2] * stride) / detScale,
        (cy + bboxes[bOff + 3] * stride) / detScale,
      ];

      const kOff = aIdx * 10;
      const kps = [];
      for (let k = 0; k < 5; k++) {
        kps.push([
          (cx + kpss[kOff + k * 2] * stride) / detScale,
          (cy + kpss[kOff + k * 2 + 1] * stride) / detScale,
        ]);
      }
      dets.push({ bbox, score, kps });
    }
  }

  return nms(dets, nmsThresh);
}

export function rgbaToCHWFloat32(rgba, width, height, mean = 127.5, std = 128.0) {
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = (rgba[p] - mean) / std;
    out[plane + i] = (rgba[p + 1] - mean) / std;
    out[2 * plane + i] = (rgba[p + 2] - mean) / std;
  }
  return out;
}

export function l2Normalize(vec) {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  const out = new Float32Array(vec.length);
  if (norm > 0) {
    for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  }
  return out;
}

export function matchEmbedding(queryVec, index, threshold = 0.36) {
  const { numFaces, dim, photoIds, embeddings } = index;
  const bestByPhoto = new Map();
  let topScore = -1;

  for (let f = 0; f < numFaces; f++) {
    const base = f * dim;
    let dot = 0;
    for (let d = 0; d < dim; d++) {
      dot += queryVec[d] * embeddings[base + d];
    }
    if (dot > topScore) topScore = dot;
    if (dot >= threshold) {
      const pid = photoIds[f];
      const prev = bestByPhoto.get(pid);
      if (prev === undefined || dot > prev) {
        bestByPhoto.set(pid, dot);
      }
    }
  }

  const matches = Array.from(bestByPhoto.entries())
    .map(([photoId, score]) => ({ photoId, score }))
    .sort((a, b) => b.score - a.score || a.photoId - b.photoId);

  return { matches, topScore };
}
