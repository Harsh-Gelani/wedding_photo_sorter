import crypto from 'node:crypto';
import fs from 'node:fs';
import { Readable } from 'node:stream';
import path from 'node:path';

const SAFE_ID_RE = /^[A-Za-z0-9_-]{4,120}$/;
let cachedToken = null;
let cachedTokenExpiry = 0;

export function getConfig() {
  return {
    signingSecret: process.env.LINK_SIGNING_SECRET || 'local-dev-secret-change-me',
    serviceAccountJson: process.env.GOOGLE_SERVICE_ACCOUNT_JSON || '',
    localBundleDir: process.env.LOCAL_BUNDLE_DIR || '',
  };
}

export function signManifestId(manifestId, secret) {
  const sig = crypto.createHmac('sha256', secret).update(manifestId).digest('base64url');
  return `${manifestId}.${sig}`;
}

export function verifySignedToken(token, secret) {
  if (!token || typeof token !== 'string') return null;
  const dot = token.indexOf('.');
  if (dot <= 0 || dot === token.length - 1) return null;
  const manifestId = token.slice(0, dot);
  const sig = token.slice(dot + 1);
  if (!SAFE_ID_RE.test(manifestId)) return null;

  const expected = crypto.createHmac('sha256', secret).update(manifestId).digest('base64url');
  const a = Buffer.from(sig);
  const b = Buffer.from(expected);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
  return manifestId;
}

function base64urlJson(obj) {
  return Buffer.from(JSON.stringify(obj), 'utf8').toString('base64url');
}

export async function getDriveAccessToken(serviceAccountJson) {
  if (cachedToken && Date.now() < cachedTokenExpiry - 60_000) {
    return cachedToken;
  }
  const sa = typeof serviceAccountJson === 'string' ? JSON.parse(serviceAccountJson) : serviceAccountJson;
  if (!sa?.client_email || !sa?.private_key) {
    throw new Error('Invalid GOOGLE_SERVICE_ACCOUNT_JSON');
  }
  const now = Math.floor(Date.now() / 1000);
  const header = base64urlJson({ alg: 'RS256', typ: 'JWT' });
  const claim = base64urlJson({
    iss: sa.client_email,
    scope: 'https://www.googleapis.com/auth/drive.readonly',
    aud: sa.token_uri || 'https://oauth2.googleapis.com/token',
    exp: now + 3600,
    iat: now,
  });
  const unsigned = `${header}.${claim}`;
  const signer = crypto.createSign('RSA-SHA256');
  signer.update(unsigned);
  const signature = signer.sign(sa.private_key, 'base64url');
  const assertion = `${unsigned}.${signature}`;

  const res = await fetch(sa.token_uri || 'https://oauth2.googleapis.com/token', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer',
      assertion,
    }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Google token exchange failed (${res.status}): ${text}`);
  }
  const data = await res.json();
  cachedToken = data.access_token;
  cachedTokenExpiry = Date.now() + (Number(data.expires_in || 3600) * 1000);
  return cachedToken;
}

function resolveLocalFile(localDir, fileId, kind, ext = '') {
  if (!SAFE_ID_RE.test(fileId)) return null;
  if (kind === 'manifest') return path.join(localDir, `${fileId}.json`);
  if (kind === 'index') return path.join(localDir, `${fileId}.bin`);
  if (kind === 'preview') return path.join(localDir, 'previews', `${fileId}.jpg`);
  if (kind === 'original') return path.join(localDir, 'originals', `${fileId}${ext || '.jpg'}`);
  return null;
}

export async function fetchDriveText(fileId, config) {
  if (config.localBundleDir) {
    const target = resolveLocalFile(config.localBundleDir, fileId, 'manifest');
    if (!target || !fs.existsSync(target)) {
      const err = new Error('Manifest not found');
      err.status = 404;
      throw err;
    }
    return fs.readFileSync(target, 'utf8');
  }
  const token = await getDriveAccessToken(config.serviceAccountJson);
  const res = await fetch(`https://www.googleapis.com/drive/v3/files/${encodeURIComponent(fileId)}?alt=media`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) {
    const err = new Error(`Drive fetch failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return await res.text();
}

export async function fetchDriveStream(fileId, config, { kind = 'preview', ext = '', range = null } = {}) {
  if (config.localBundleDir) {
    const target = resolveLocalFile(config.localBundleDir, fileId, kind, ext);
    if (!target || !fs.existsSync(target)) {
      const err = new Error('File not found');
      err.status = 404;
      throw err;
    }
    const stat = fs.statSync(target);
    const ct = kind === 'index' ? 'application/octet-stream' : 'image/jpeg';
    if (range && Number.isFinite(range.start) && Number.isFinite(range.end)) {
      const start = Math.max(0, range.start);
      const end = Math.min(stat.size - 1, range.end);
      const stream = Readable.toWeb(fs.createReadStream(target, { start, end }));
      return { status: 200, body: stream, contentType: ct, contentLength: String(Math.max(0, end - start + 1)) };
    }
    const stream = Readable.toWeb(fs.createReadStream(target));
    return { status: 200, body: stream, contentType: ct, contentLength: String(stat.size) };
  }

  const token = await getDriveAccessToken(config.serviceAccountJson);
  const reqHeaders = { Authorization: `Bearer ${token}` };
  if (range && Number.isFinite(range.start) && Number.isFinite(range.end)) {
    reqHeaders.Range = `bytes=${range.start}-${range.end}`;
  }
  const res = await fetch(`https://www.googleapis.com/drive/v3/files/${encodeURIComponent(fileId)}?alt=media`, {
    headers: reqHeaders,
  });
  if (!res.ok) {
    const err = new Error(`Drive stream failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return {
    status: 200,
    body: res.body,
    contentType: res.headers.get('content-type') || 'application/octet-stream',
    contentLength: res.headers.get('content-length') || '',
  };
}
