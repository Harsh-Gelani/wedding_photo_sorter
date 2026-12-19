import { fetchDriveStream, getConfig } from '../lib/auth.js';
import { getVerifiedManifest } from '../lib/manifest-cache.js';

const DEFAULT_CHUNK_BYTES = 3_670_016; // 3.5 MiB: safely under Vercel's 4.5 MB payload & CDN cache limits
const MAX_CHUNK_BYTES = 4_194_304;

export async function GET(request) {
  try {
    const url = new URL(request.url);
    const f = url.searchParams.get('f');
    const config = getConfig();
    const { manifest } = await getVerifiedManifest(f, config);
    if (!manifest.indexDriveId) {
      return new Response(JSON.stringify({ error: 'Index file missing in manifest' }), {
        status: 404,
        headers: { 'Content-Type': 'application/json; charset=utf-8' },
      });
    }
    const v = url.searchParams.get('v');
    const isVersioned = Boolean(v && v === manifest.indexDriveId);
    const cacheControl = isVersioned
      ? 'public, max-age=86400, s-maxage=31536000, immutable'
      : 'public, max-age=300, s-maxage=86400, stale-while-revalidate=604800';

    const partParam = url.searchParams.get('part');
    if (partParam !== null) {
      const part = Number.parseInt(partParam, 10);
      const csRaw = Number.parseInt(url.searchParams.get('cs') || String(DEFAULT_CHUNK_BYTES), 10);
      const chunkBytes = Number.isFinite(csRaw) && csRaw > 0 ? Math.min(csRaw, MAX_CHUNK_BYTES) : DEFAULT_CHUNK_BYTES;
      const totalFaces = Number(manifest.totalFaces || 0);
      const totalBytes = 16 + totalFaces * 1028;
      if (!Number.isFinite(part) || part < 0) {
        return new Response(JSON.stringify({ error: 'Invalid part index' }), {
          status: 400,
          headers: { 'Content-Type': 'application/json; charset=utf-8' },
        });
      }
      const start = part * chunkBytes;
      if (start >= totalBytes) {
        return new Response(JSON.stringify({ error: 'Part out of range' }), {
          status: 400,
          headers: { 'Content-Type': 'application/json; charset=utf-8' },
        });
      }
      const end = Math.min(totalBytes - 1, start + chunkBytes - 1);
      const stream = await fetchDriveStream(manifest.indexDriveId, config, {
        kind: 'index',
        range: { start, end },
      });
      const buf = await new Response(stream.body).arrayBuffer();
      return new Response(buf, {
        status: 200,
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(buf.byteLength),
          'Cache-Control': cacheControl,
        },
      });
    }

    const stream = await fetchDriveStream(manifest.indexDriveId, config, { kind: 'index' });
    const headers = {
      'Content-Type': 'application/octet-stream',
      'Cache-Control': cacheControl,
    };
    if (stream.contentLength) headers['Content-Length'] = stream.contentLength;
    return new Response(stream.body, { status: 200, headers });
  } catch (err) {
    const status = err.status || 500;
    return new Response(JSON.stringify({ error: err.message || 'Failed to stream index' }), {
      status,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }
}
