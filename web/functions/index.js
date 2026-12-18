import { fetchDriveStream, getConfig } from '../lib/auth.js';
import { getVerifiedManifest } from '../lib/manifest-cache.js';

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
    const stream = await fetchDriveStream(manifest.indexDriveId, config, { kind: 'index' });
    const headers = {
      'Content-Type': 'application/octet-stream',
      'Cache-Control': 'public, max-age=60, s-maxage=60, stale-while-revalidate=300',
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
