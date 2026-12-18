import { getConfig } from '../lib/auth.js';
import { getVerifiedManifest } from '../lib/manifest-cache.js';

function sanitizeFilename(name) {
  return String(name || 'photo.jpg').replace(/["\\\r\n/]/g, '_');
}

export async function GET(request) {
  try {
    const url = new URL(request.url);
    const f = url.searchParams.get('f');
    const id = url.searchParams.get('id');
    const mode = url.searchParams.get('mode') === 'original' ? 'original' : 'preview';
    const dl = url.searchParams.get('dl') === '1';
    if (!id) {
      return new Response(JSON.stringify({ error: 'Missing file id' }), {
        status: 400,
        headers: { 'Content-Type': 'application/json; charset=utf-8' },
      });
    }

    const config = getConfig();
    const { allowedFiles } = await getVerifiedManifest(f, config);
    const entry = allowedFiles.get(id);
    if (!entry || entry.mode !== mode) {
      return new Response(JSON.stringify({ error: 'File not allowed for this function' }), {
        status: 403,
        headers: { 'Content-Type': 'application/json; charset=utf-8' },
      });
    }

    // 302 redirect to Google Drive CDN - images load from Google, not Vercel origin
    const driveUrl = mode === 'preview' && !dl
      ? `https://lh3.googleusercontent.com/d/${encodeURIComponent(id)}`
      : `https://drive.google.com/uc?export=download&id=${encodeURIComponent(id)}`;
    const headers = {
      'Cache-Control':
        mode === 'preview' && !dl
          ? 'public, max-age=86400, s-maxage=31536000, immutable'
          : 'private, no-store',
    };
    if (dl || mode === 'original') {
      headers['Content-Disposition'] = `attachment; filename="${sanitizeFilename(entry.filename)}"`;
    }
    return new Response(null, { status: 302, headers: { ...headers, Location: driveUrl } });
  } catch (err) {
    const status = err.status || 500;
    return new Response(JSON.stringify({ error: err.message || 'Failed to redirect file' }), {
      status,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }
}
