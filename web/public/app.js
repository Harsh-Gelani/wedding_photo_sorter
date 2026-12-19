import {
  decodeSCRFD,
  l2Normalize,
  matchEmbedding,
  parseIndexBin,
  rgbaToCHWFloat32,
  solveSimilarity2D,
} from '/face-matcher.js';

const params = new URLSearchParams(location.search);
const fnToken = params.get('f');

const el = (id) => document.getElementById(id);
const fnTitle = el('fnTitle');
const fnMeta = el('fnMeta');
const scanView = el('scanView');
const galleryView = el('galleryView');
const statusBox = el('statusBox');
const cameraBox = el('cameraBox');
const camPreview = el('camPreview');
const startCamBtn = el('startCamBtn');
const captureBtn = el('captureBtn');
const stopCamBtn = el('stopCamBtn');
const selfieInput = el('selfieInput');
const thresholdRange = el('thresholdRange');
const thresholdVal = el('thresholdVal');
const matchSummary = el('matchSummary');
const emptyMatches = el('emptyMatches');
const galleryGrid = el('galleryGrid');
const stickyBar = el('stickyBar');
const selectedCount = el('selectedCount');
const dlSmallerBtn = el('dlSmallerBtn');
const dlOriginalBtn = el('dlOriginalBtn');
const dlProgress = el('dlProgress');
const lightbox = el('lightbox');
const lightboxImg = el('lightboxImg');

let manifest = null;
let photoById = new Map();
let faceIndex = null;
let detSession = null;
let recSession = null;
let queryEmbedding = null;
let currentMatches = [];
let selectedIds = new Set();
let camStream = null;
let lbIndex = 0;
let selectedDate = '';

function setStatus(msg, isError = false) {
  statusBox.textContent = msg;
  statusBox.classList.toggle('error', isError);
  statusBox.classList.remove('hidden');
}

let toastTimer = null;
function toast(msg) {
  let t = document.getElementById('copyToast');
  if (!t) {
    t = document.createElement('div');
    t.id = 'copyToast';
    t.className = 'toast';
    document.body.appendChild(t);
  }
  t.textContent = msg;
  t.classList.add('show');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 1800);
}

async function copyLink(url) {
  try {
    await navigator.clipboard.writeText(url);
    toast('Link copied');
    return;
  } catch (err) {
    // fall through to fallback
  }
  const ta = document.createElement('textarea');
  ta.value = url;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand('copy');
    toast('Link copied');
  } catch {
    setStatus('Copy blocked by browser', true);
  } finally {
    ta.remove();
  }
}

function isLocalBundle() {
  return Boolean(manifest?.indexDriveId && String(manifest.indexDriveId).startsWith('local_'));
}

function fileUrl(driveId, mode, dl = false) {
  const u = `/api/file?f=${encodeURIComponent(fnToken)}&id=${encodeURIComponent(driveId)}&mode=${mode}`;
  return dl ? `${u}&dl=1` : u;
}

function previewSrc(photo) {
  const id = photo.p ?? photo.o;
  if (isLocalBundle()) return fileUrl(id, 'preview');
  return `https://lh3.googleusercontent.com/d/${encodeURIComponent(id)}`;
}

function directDownloadUrls(photo, mode) {
  const driveId = mode === 'original' ? photo.o : (photo.p ?? photo.o);
  if (isLocalBundle()) {
    return [fileUrl(driveId, mode, true)];
  }
  return [
    `https://lh3.googleusercontent.com/d/${encodeURIComponent(driveId)}=d`,
    fileUrl(driveId, mode, true),
  ];
}

function downloadFilename(photo, mode) {
  const raw = photo.n || `photo_${photo.id}.jpg`;
  if (mode === 'original') return raw;
  const ext = photo.p ? '.webp' : '.jpg';
  return raw.replace(/\.[^.]+$/, '') + `_small${ext}`;
}

async function fetchPhotoBlob(photo, mode) {
  const urls = directDownloadUrls(photo, mode);
  let lastErr = null;
  for (const url of urls) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.blob();
      lastErr = new Error(`HTTP ${res.status}`);
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error(`Download failed for ${photo.n}`);
}

function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

async function ensureModelsAndIndex() {
  if (typeof window.ort === 'undefined') {
    throw new Error('ONNX Runtime Web failed to load');
  }
  window.ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  window.ort.env.wasm.numThreads = 1;

  const jobs = [];
  if (!detSession) {
    setStatus('Loading face detection AI (~16 MB cached once)...');
    jobs.push(
      window.ort.InferenceSession.create('/models/det_500m.onnx', { executionProviders: ['wasm'] }).then((s) => {
        detSession = s;
      })
    );
  }
  if (!recSession) {
    jobs.push(
      window.ort.InferenceSession.create('/models/w600k_mbf.onnx', { executionProviders: ['wasm'] }).then((s) => {
        recSession = s;
      })
    );
  }
  if (!faceIndex) {
    const versionParam = manifest?.indexDriveId ? `&v=${encodeURIComponent(manifest.indexDriveId)}` : '';
    const indexUrl = `/api/index?f=${encodeURIComponent(fnToken)}${versionParam}`;
    const cacheKey = manifest?.indexDriveId ? `https://wps.local/index/${manifest.indexDriveId}` : indexUrl;
    jobs.push(
      (async () => {
        let buf = null;
        try {
          if ('caches' in window) {
            const cache = await caches.open('wps-index-v1');
            const cached = await cache.match(cacheKey);
            if (cached) buf = await cached.arrayBuffer();
          }
        } catch {
          // ignore cache errors in restricted/private contexts
        }
        if (!buf) {
          const totalFaces = Number(manifest?.totalFaces || 0);
          const expectedBytes = 16 + totalFaces * 1028;
          const CHUNK_BYTES = 3_670_016;
          if (!isLocalBundle() && totalFaces > 0 && expectedBytes > CHUNK_BYTES) {
            const numParts = Math.ceil(expectedBytes / CHUNK_BYTES);
            const parts = new Array(numParts);
            let doneParts = 0;
            const concurrency = Math.min(4, numParts);
            let nextPart = 0;
            async function chunkWorker() {
              while (nextPart < numParts) {
                const p = nextPart++;
                const r = await fetch(`${indexUrl}&part=${p}&cs=${CHUNK_BYTES}`);
                if (!r.ok) throw new Error(`Failed to load face index part ${p + 1}/${numParts}`);
                parts[p] = new Uint8Array(await r.arrayBuffer());
                doneParts += 1;
                setStatus(`Loading face index (${doneParts}/${numParts})...`);
              }
            }
            await Promise.all(Array.from({ length: concurrency }, () => chunkWorker()));
            const totalLoaded = parts.reduce((s, a) => s + a.byteLength, 0);
            if (totalLoaded !== expectedBytes) {
              throw new Error(`Face index size mismatch: ${totalLoaded} != ${expectedBytes}`);
            }
            const combined = new Uint8Array(totalLoaded);
            let offset = 0;
            for (const partArr of parts) {
              combined.set(partArr, offset);
              offset += partArr.byteLength;
            }
            buf = combined.buffer;
            try {
              if ('caches' in window && manifest?.indexDriveId) {
                const cache = await caches.open('wps-index-v1');
                await cache.put(cacheKey, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } }));
              }
            } catch {
              // ignore quota/cache errors
            }
          } else {
            const r = await fetch(indexUrl);
            if (!r.ok) throw new Error('Failed to load face index');
            const cloned = r.clone();
            buf = await r.arrayBuffer();
            try {
              if ('caches' in window && manifest?.indexDriveId) {
                const cache = await caches.open('wps-index-v1');
                await cache.put(cacheKey, cloned);
              }
            } catch {
              // ignore quota/cache errors
            }
          }
        }
        faceIndex = parseIndexBin(buf);
      })()
    );
  }
  if (jobs.length) await Promise.all(jobs);
}

async function extractSelfieEmbedding(sourceEl, srcW, srcH) {
  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = srcW;
  srcCanvas.height = srcH;
  const ctx = srcCanvas.getContext('2d');
  ctx.drawImage(sourceEl, 0, 0, srcW, srcH);

  const inSize = 640;
  const detScale = Math.min(inSize / srcW, inSize / srcH);
  const newW = Math.round(srcW * detScale);
  const newH = Math.round(srcH * detScale);

  const detCanvas = document.createElement('canvas');
  detCanvas.width = inSize;
  detCanvas.height = inSize;
  const dCtx = detCanvas.getContext('2d');
  dCtx.fillStyle = '#000';
  dCtx.fillRect(0, 0, inSize, inSize);
  dCtx.drawImage(srcCanvas, 0, 0, newW, newH);

  const detImgData = dCtx.getImageData(0, 0, inSize, inSize).data;
  const detTensorData = rgbaToCHWFloat32(detImgData, inSize, inSize, 127.5, 128.0);
  const detTensor = new window.ort.Tensor('float32', detTensorData, [1, 3, inSize, inSize]);
  const detOutputs = await detSession.run({ [detSession.inputNames[0]]: detTensor });
  const faces = decodeSCRFD(detOutputs, detSession.outputNames, detScale, 0.45, 0.4, inSize);

  if (!faces.length) {
    throw new Error('No clear face detected in selfie. Try facing good light and retake.');
  }

  faces.sort((a, b) => {
    const areaA = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]);
    const areaB = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]);
    return areaB - areaA;
  });

  const [a, b, tx, ty] = solveSimilarity2D(faces[0].kps);
  const alignCanvas = document.createElement('canvas');
  alignCanvas.width = 112;
  alignCanvas.height = 112;
  const aCtx = alignCanvas.getContext('2d');
  aCtx.fillStyle = '#000';
  aCtx.fillRect(0, 0, 112, 112);
  aCtx.setTransform(a, b, -b, a, tx, ty);
  aCtx.drawImage(srcCanvas, 0, 0);

  const recImgData = aCtx.getImageData(0, 0, 112, 112).data;
  const recTensorData = rgbaToCHWFloat32(recImgData, 112, 112, 127.5, 127.5);
  const recTensor = new window.ort.Tensor('float32', recTensorData, [1, 3, 112, 112]);
  const recOut = await recSession.run({ [recSession.inputNames[0]]: recTensor });
  const rawFeat = recOut[recSession.outputNames[0]].data;
  return l2Normalize(rawFeat);
}

function updateStickyBar() {
  selectedCount.textContent = `${selectedIds.size} selected`;
  stickyBar.classList.toggle('hidden', selectedIds.size === 0);
}

function renderDateFilter(matchedPhotos) {
  let filterWrap = document.getElementById('galleryTabs');
  if (!filterWrap) {
    filterWrap = document.createElement('div');
    filterWrap.id = 'galleryTabs';
    filterWrap.className = 'toolbar-group';
    filterWrap.innerHTML = `
      <label style="display:inline-flex;align-items:center;gap:6px;">
        <strong style="font-size:13px;color:var(--muted);">Date:</strong>
        <select id="dateFilter" style="padding:6px 8px;font-size:13px;border-radius:8px;border:1px solid var(--border);background:var(--surface-alt);">
          <option value="">All dates</option>
        </select>
      </label>
    `;
    const toolbar = document.querySelector('.toolbar');
    if (toolbar && toolbar.parentNode) {
      toolbar.parentNode.insertBefore(filterWrap, toolbar.nextSibling);
    }
    filterWrap.querySelector('#dateFilter').addEventListener('change', (e) => {
      selectedDate = e.target.value;
      renderMatches();
    });
  }
  const sel = filterWrap.querySelector('#dateFilter');
  if (sel) {
    const current = sel.value;
    const dates = new Set();
    for (const p of matchedPhotos) { if (p.d) dates.add(p.d); }
    sel.innerHTML = '<option value="">All dates</option>';
    for (const d of [...dates].sort()) {
      const o = document.createElement('option');
      o.value = d;
      o.textContent = d;
      sel.appendChild(o);
    }
    if (dates.has(current)) {
      sel.value = current;
    } else {
      sel.value = '';
      selectedDate = '';
    }
    filterWrap.classList.toggle('hidden', dates.size <= 1);
  }
}

function renderMatches() {
  const thresh = Number(thresholdRange.value);
  thresholdVal.textContent = thresh.toFixed(2);
  const { matches } = matchEmbedding(queryEmbedding, faceIndex, thresh);
  currentMatches = matches;

  const validSet = new Set(matches.map((m) => m.photoId));
  for (const id of Array.from(selectedIds)) {
    if (!validSet.has(id)) selectedIds.delete(id);
  }

  const matchedPhotos = matches.map((m) => photoById.get(m.photoId)).filter(Boolean);
  renderDateFilter(matchedPhotos);

  let photosToShow = matchedPhotos;
  if (selectedDate) {
    photosToShow = photosToShow.filter((p) => p.d === selectedDate);
  }

  photosToShow.sort((a, b) => {
    const da = (a.d || '').localeCompare(b.d || '');
    if (da !== 0) return da;
    return a.id - b.id;
  });

  const dateLabel = selectedDate ? ` · ${selectedDate}` : '';
  matchSummary.textContent = `${photosToShow.length} photo${photosToShow.length === 1 ? '' : 's'} matched${dateLabel}`;
  emptyMatches.classList.toggle('hidden', photosToShow.length > 0);
  galleryGrid.innerHTML = '';

  const staleHeading = document.getElementById('galleryHeading');
  if (staleHeading) staleHeading.remove();

  window.__galleryChunk = 24;
  window.__galleryPhotos = photosToShow;
  renderChunk(0, window.__galleryChunk);

  const sentinel = document.createElement('div');
  sentinel.id = 'gallerySentinel';
  sentinel.style.height = '1px';
  galleryGrid.appendChild(sentinel);

  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        const start = window.__galleryChunk;
        const end = Math.min(start + 24, window.__galleryPhotos.length);
        if (start < end) {
          window.__galleryChunk = end;
          renderChunk(start, end - start);
          galleryGrid.appendChild(sentinel);
        }
        if (end >= window.__galleryPhotos.length) io.unobserve(sentinel);
      }
    });
  }, { rootMargin: '200px' });
  io.observe(sentinel);

  updateStickyBar();
}

function renderChunk(start, count) {
  const end = Math.min(start + count, window.__galleryPhotos.length);
  const frag = document.createDocumentFragment();
  for (let i = start; i < end; i++) {
    const photo = window.__galleryPhotos[i];
    if (!photo) continue;
    const card = document.createElement('div');
    card.className = 'photo-card' + (selectedIds.has(photo.id) ? ' selected' : '');
    card.style.contain = 'content';

    const img = document.createElement('img');
    img.loading = 'lazy';
    img.decoding = 'async';
    img.alt = photo.n || `Photo ${photo.id}`;
    img.src = previewSrc(photo);
    img.addEventListener('click', () => {
      const idx = currentMatches.findIndex((x) => x.photoId === photo.id);
      if (idx >= 0) openLightbox(idx);
    });

    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'select-toggle';
    toggle.textContent = selectedIds.has(photo.id) ? '✓' : '+';
    toggle.setAttribute('aria-label', 'Select photo');
    toggle.addEventListener('click', (e) => {
      e.stopPropagation();
      if (selectedIds.has(photo.id)) selectedIds.delete(photo.id);
      else selectedIds.add(photo.id);
      card.classList.toggle('selected', selectedIds.has(photo.id));
      toggle.textContent = selectedIds.has(photo.id) ? '✓' : '+';
      updateStickyBar();
    });

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'copy-link';
    copyBtn.textContent = 'Link';
    copyBtn.setAttribute('aria-label', 'Copy photo link');
    copyBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      copyLink(new URL(fileUrl(photo.p ?? photo.o, 'preview'), location.href).href);
    });

    const badge = document.createElement('span');
    badge.className = 'score-badge';
    badge.textContent = `${Math.round((photo.score || 1) * 100)}%`;

    card.append(img, toggle, copyBtn, badge);
    frag.appendChild(card);
  }
  galleryGrid.appendChild(frag);
}

function stopCamera() {
  if (camStream) {
    for (const t of camStream.getTracks()) t.stop();
    camStream = null;
  }
  cameraBox.classList.add('hidden');
}

async function processSelfieSource(sourceEl, w, h) {
  try {
    setStatus('Loading AI model & face index...');
    await ensureModelsAndIndex();
    setStatus(`Matching your face against ${faceIndex.numFaces} faces...`);
    queryEmbedding = await extractSelfieEmbedding(sourceEl, w, h);
    stopCamera();
    scanView.classList.add('hidden');
    galleryView.classList.remove('hidden');
    renderMatches();
  } catch (err) {
    setStatus(err.message || 'Face scan failed', true);
  }
}

function openLightbox(idx) {
  lbIndex = idx;
  const m = currentMatches[lbIndex];
  const photo = photoById.get(m.photoId);
  lightboxImg.src = previewSrc(photo);
  el('lbSelect').textContent = selectedIds.has(photo.id) ? 'Selected ✓' : 'Select';
  lightbox.classList.remove('hidden');
}

async function triggerSingleDownload(photo, mode) {
  if (!photo) return;
  const name = downloadFilename(photo, mode);
  dlSmallerBtn.disabled = true;
  dlOriginalBtn.disabled = true;
  try {
    dlProgress.textContent = `Downloading ${name}...`;
    toast(`Downloading ${name}...`);
    const blob = await fetchPhotoBlob(photo, mode);
    saveBlob(blob, name);
    dlProgress.textContent = '';
  } catch (err) {
    const msg = err.message || 'Download failed';
    dlProgress.textContent = msg;
    toast(msg);
  } finally {
    dlSmallerBtn.disabled = false;
    dlOriginalBtn.disabled = false;
  }
}

async function downloadSelected(mode) {
  const ids = Array.from(selectedIds);
  if (!ids.length) return;
  if (ids.length === 1) {
    await triggerSingleDownload(photoById.get(ids[0]), mode);
    return;
  }

  const estimatedBytes = ids.reduce((sum, id) => {
    const p = photoById.get(id);
    if (mode === 'preview') return sum + (p?.ps || 250_000);
    return sum + (p?.os || 12_000_000);
  }, 0);

  dlSmallerBtn.disabled = true;
  dlOriginalBtn.disabled = true;
  try {
    if (estimatedBytes > 200 * 1024 * 1024) {
      for (let i = 0; i < ids.length; i++) {
        const photo = photoById.get(ids[i]);
        if (!photo) continue;
        dlProgress.textContent = `Downloading ${i + 1} / ${ids.length}...`;
        const blob = await fetchPhotoBlob(photo, mode);
        saveBlob(blob, downloadFilename(photo, mode));
        await new Promise((r) => setTimeout(r, 350));
      }
      dlProgress.textContent = '';
      return;
    }

    const zipEntries = {};
    const usedNames = new Map();
    let totalBytes = 0;
    let completed = 0;
    const concurrency = Math.min(4, ids.length);
    let cursor = 0;

    async function worker() {
      while (cursor < ids.length) {
        const idx = cursor++;
        const photo = photoById.get(ids[idx]);
        if (!photo) continue;
        const blob = await fetchPhotoBlob(photo, mode);
        const buf = new Uint8Array(await blob.arrayBuffer());
        totalBytes += buf.byteLength;

        let name = downloadFilename(photo, mode);
        const seen = usedNames.get(name) || 0;
        usedNames.set(name, seen + 1);
        if (seen > 0) name = `${photo.id}_${name}`;
        zipEntries[name] = buf;

        completed += 1;
        dlProgress.textContent = `Fetching ${completed} / ${ids.length}...`;
      }
    }

    dlProgress.textContent = `Fetching 0 / ${ids.length}...`;
    await Promise.all(Array.from({ length: concurrency }, () => worker()));

    if (typeof window.fflate === 'undefined') {
      throw new Error('ZIP library not loaded');
    }
    dlProgress.textContent = `Packaging ${Math.max(1, Math.round(totalBytes / 1048576))} MB ZIP...`;
    const zipped = window.fflate.zipSync(zipEntries, { level: 0 });
    const zipBlob = new Blob([zipped], { type: 'application/zip' });
    const zipName = `${(manifest.name || 'wedding-photos').replace(/[^A-Za-z0-9._-]+/g, '_')}_${mode}.zip`;
    saveBlob(zipBlob, zipName);
    dlProgress.textContent = '';
  } catch (err) {
    dlProgress.textContent = err.message || 'Download failed';
  } finally {
    dlSmallerBtn.disabled = false;
    dlOriginalBtn.disabled = false;
  }
}

startCamBtn.addEventListener('click', async () => {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
    camPreview.srcObject = camStream;
    cameraBox.classList.remove('hidden');
  } catch (err) {
    setStatus('Camera unavailable or permission denied. Please use "Upload Selfie" instead.', true);
  }
});

stopCamBtn.addEventListener('click', stopCamera);

captureBtn.addEventListener('click', () => {
  if (!camPreview.videoWidth) return;
  processSelfieSource(camPreview, camPreview.videoWidth, camPreview.videoHeight);
});

selfieInput.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const bmp = await createImageBitmap(file);
  await processSelfieSource(bmp, bmp.width, bmp.height);
  bmp.close();
  selfieInput.value = '';
});

thresholdRange.addEventListener('input', () => {
  if (queryEmbedding && faceIndex) renderMatches();
});

el('rescanBtn').addEventListener('click', () => {
  galleryView.classList.add('hidden');
  stickyBar.classList.add('hidden');
  scanView.classList.remove('hidden');
});

el('selectAllBtn').addEventListener('click', () => {
  for (const p of (window.__galleryPhotos || [])) selectedIds.add(p.id);
  renderMatches();
});

el('clearSelBtn').addEventListener('click', () => {
  selectedIds.clear();
  renderMatches();
});

dlSmallerBtn.addEventListener('click', () => downloadSelected('preview'));
dlOriginalBtn.addEventListener('click', () => downloadSelected('original'));

el('lbClose').addEventListener('click', () => lightbox.classList.add('hidden'));
el('lbPrev').addEventListener('click', () => {
  if (currentMatches.length) openLightbox((lbIndex - 1 + currentMatches.length) % currentMatches.length);
});
el('lbNext').addEventListener('click', () => {
  if (currentMatches.length) openLightbox((lbIndex + 1) % currentMatches.length);
});
el('lbSelect').addEventListener('click', () => {
  const pid = currentMatches[lbIndex]?.photoId;
  if (pid === undefined) return;
  if (selectedIds.has(pid)) selectedIds.delete(pid);
  else selectedIds.add(pid);
  renderMatches();
  el('lbSelect').textContent = selectedIds.has(pid) ? 'Selected ✓' : 'Select';
});
el('lbCopy').addEventListener('click', () => {
  const m = currentMatches[lbIndex];
  if (!m) return;
  const photo = photoById.get(m.photoId);
  if (!photo) return;
  copyLink(new URL(fileUrl(photo.p ?? photo.o, 'preview'), location.href).href);
});
el('lbDlSmall').addEventListener('click', () => triggerSingleDownload(photoById.get(currentMatches[lbIndex].photoId), 'preview'));
el('lbDlOrig').addEventListener('click', () => triggerSingleDownload(photoById.get(currentMatches[lbIndex].photoId), 'original'));

async function boot() {
  if (!fnToken) {
    fnTitle.textContent = 'Invalid Wedding Link';
    fnMeta.textContent = 'Missing ?f= parameter';
    setStatus('Open the exact function link shared by your photographer.', true);
    startCamBtn.disabled = true;
    return;
  }
  try {
    const res = await fetch(`/api/function?f=${encodeURIComponent(fnToken)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Link invalid or expired');
    manifest = data;
    photoById = new Map((manifest.photos || []).map((p) => [p.id, p]));
    fnTitle.textContent = manifest.name || 'Wedding Photos';
    fnMeta.textContent = `${manifest.totalPhotos} photos · Face-matched private view`;
  } catch (err) {
    fnTitle.textContent = 'Unable to Load Function';
    fnMeta.textContent = 'Access error';
    setStatus(err.message, true);
    startCamBtn.disabled = true;
  }
}

boot();
