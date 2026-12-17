import { fetchDriveText, verifySignedToken } from './auth.js';

const MAX_CACHED_MANIFESTS = 40;
const manifestCache = new Map();

export function clearManifestCache() {
  manifestCache.clear();
}

export async function getVerifiedManifest(token, config) {
  const manifestId = verifySignedToken(token, config.signingSecret);
  if (!manifestId) {
    const err = new Error('Invalid or missing function link signature');
    err.status = 403;
    throw err;
  }

  const cacheKey = `${config.localBundleDir || 'drive'}:${manifestId}`;
  const cached = manifestCache.get(cacheKey);
  if (cached && Date.now() - cached.loadedAt < 60_000) {
    return cached;
  }

  const raw = await fetchDriveText(manifestId, config);
  const manifest = JSON.parse(raw);
  const allowedFiles = new Map();

  for (const p of manifest.photos || []) {
    if (p.o) {
      allowedFiles.set(p.o, { mode: 'original', filename: p.n || `photo_${p.id}.jpg`, ext: p.ext || '' });
      // Fallback: serve original as preview when no preview exists
      if (!p.p) {
        allowedFiles.set(p.o, { mode: 'preview', filename: (p.n || `photo_${p.id}`).replace(/\.[^.]+$/, '') + '_small.jpg', ext: '.jpg' });
      }
    }
    if (p.p) {
      const stem = (p.n || `photo_${p.id}`).replace(/\.[^.]+$/, '');
      allowedFiles.set(p.p, { mode: 'preview', filename: `${stem}_small.jpg`, ext: '.jpg' });
    }
  }

  const entry = { manifestId, manifest, allowedFiles, loadedAt: Date.now() };
  if (manifestCache.size >= MAX_CACHED_MANIFESTS) {
    const firstKey = manifestCache.keys().next().value;
    manifestCache.delete(firstKey);
  }
  manifestCache.set(cacheKey, entry);
  return entry;
}
