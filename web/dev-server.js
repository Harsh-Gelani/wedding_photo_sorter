import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';

import { GET as handleFunction } from './api/function.js';
import { GET as handleIndex } from './api/index.js';
import { GET as handleFile } from './api/file.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, 'public');
const PORT = Number(process.env.PORT || 3000);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.onnx': 'application/octet-stream',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
};

const ROUTES = {
  '/api/function': handleFunction,
  '/api/index': handleIndex,
  '/api/file': handleFile,
};

export function createAppServer() {
  return http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
      const apiHandler = ROUTES[reqUrl.pathname];
      if (apiHandler) {
        const webReq = new Request(reqUrl.toString(), { method: req.method, headers: req.headers });
        const webRes = await apiHandler(webReq);
        const outHeaders = {};
        webRes.headers.forEach((v, k) => { outHeaders[k] = v; });
        res.writeHead(webRes.status, outHeaders);
        if (webRes.body) {
          Readable.fromWeb(webRes.body).pipe(res);
        } else {
          res.end();
        }
        return;
      }

      const relPath = reqUrl.pathname === '/' ? 'index.html' : reqUrl.pathname.replace(/^\/+/, '');
      const fullPath = path.resolve(PUBLIC_DIR, relPath);
      if (!fullPath.startsWith(PUBLIC_DIR) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('Not found');
        return;
      }
      const ext = path.extname(fullPath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(fullPath).pipe(res);
    } catch (err) {
      res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end(err.message || 'Server error');
    }
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const server = createAppServer();
  server.listen(PORT, '127.0.0.1', () => {
    console.log(`Local Wedding Photo Sorter server running at http://127.0.0.1:${PORT}`);
  });
}
