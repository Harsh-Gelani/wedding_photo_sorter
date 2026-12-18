import { getConfig } from '../lib/auth.js';
import { getVerifiedManifest } from '../lib/manifest-cache.js';

export async function GET(request) {
  try {
    const url = new URL(request.url);
    const f = url.searchParams.get('f');
    const config = getConfig();
    const { manifest } = await getVerifiedManifest(f, config);
    return new Response(JSON.stringify(manifest), {
      status: 200,
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'public, max-age=60, s-maxage=60, stale-while-revalidate=300',
      },
    });
  } catch (err) {
    const status = err.status || 500;
    return new Response(JSON.stringify({ error: err.message || 'Failed to load function' }), {
      status,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }
}
