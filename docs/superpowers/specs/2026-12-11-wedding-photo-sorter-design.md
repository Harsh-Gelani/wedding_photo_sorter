# Wedding Photo Sorter — Design Specification

**Date:** 2026-12-11  
**Status:** Draft (updated for Vercel + single personal Google Drive; pending builder check and user approval)

## 1. Intent & Why

A wedding photographer needs a zero-cost ($0, no credit card) system to deliver ~3,000+ photos per wedding function to guests via a single shareable link per function. Guests open the link on their phone or computer, scan their face, browse only the photos they appear in, select photos, and download them in either full-resolution Original or Smaller size.

Heavy face indexing runs once on the photographer's Windows PC. Storage lives in the photographer's single personal Google Drive account (`mybusinesstoday19@gmail.com`), and the guest-facing website runs on Vercel Hobby (`*.vercel.app`) so the photographer's PC does not stay online.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **$0 operating cost, no credit card required:** Local PC indexing + single personal Google Drive (`mybusinesstoday19@gmail.com`) + Vercel Hobby (`*.vercel.app`) static frontend and serverless proxy.
- **Strict per-function isolation:** One link represents exactly one wedding function (e.g., Haldi, Sangeet, Reception). Opening a function link grants zero access to photos from any other function, even if the same guest appears in multiple functions.
- **Guest privacy within a function:** Guests only see and fetch photos that match their scanned face—never the full un-matched gallery.
- **Non-expiring guest links:** Live guest links must not break after 7 days due to Google personal-account OAuth token expiration.
- **Fast mobile browsing + dual download quality:** Guests browse compressed previews cached at Vercel's edge and can download selected photos as **Original** (full resolution from Google Drive) or **Smaller** (compressed web-friendly JPEG).
- **Multi-wedding scalability:** Simple repeatable PC command/tool for the photographer to process any new function folder, upload it to Drive, and receive a shareable URL.

### Non-Goals
- Full photographer CRM, invoicing, payments, watermarking, or multi-function wedding portals.
- Guest accounts, logins, or email collection.
- Allowing guests to browse un-matched photos in a function.
- Direct in-app decoding of camera RAW formats (`.CR3`, `.NEF`, `.ARW`, `.DNG`) or video files (photographer exports JPEGs before scanning; proposal—correct if RAW input is needed).

### Anti-Goals
- Using services that require a credit/debit card to activate free tiers (e.g., Cloudflare R2).
- Using free Python app hosts that sleep on idle or crash under concurrent guest traffic (e.g., Hugging Face Spaces / Render free tier).
- Exposing Google Drive credentials, Service Account keys, or cross-function Drive file IDs in browser JavaScript.

## 3. Constraints

- **Scale per function:** ~3,000+ photos, potentially 10–30+ GB of originals per function.
- **Cost & Hosting:** Strictly $0 with no credit card on file, deployed on **Vercel Hobby** using a `*.vercel.app` subdomain (100 GB/month Free Fast Data Transfer; 4.5 MB limit on buffered Serverless responses, bypassed by streaming responses up to 300s max duration; `s-maxage` edge caching works on production `*.vercel.app`).
- **Storage & Auth:** Single personal `@gmail.com` Google Drive (`mybusinesstoday19@gmail.com`). Personal Gmail accounts cannot let a Service Account own uploaded files (`storageQuotaExceeded`), while unverified desktop OAuth refresh tokens expire after 7 days in Testing mode. Therefore: PC uploads use desktop OAuth (`drive.file` scope), share each function folder read-only (`reader`) with a Google Service Account, and Vercel reads exclusively via that non-expiring Service Account.
- **Compute split & Model parity:** Face indexing runs on the photographer's PC (`scripts/scan_faces.py` already uses InsightFace `buffalo_sc`: `det_500m.onnx` + `w600k_mbf.onnx`, 512-d L2-normalized embeddings, `float16` quantized output); guest face matching runs in the guest's browser using the exact same ONNX models via `onnxruntime-web`.
- **Supported input files (proposed default):** Standard exported images (`.jpg`, `.jpeg`, `.png`, `.webp`) with EXIF orientation normalization; videos and non-image files are ignored.

## 4. Approaches Considered

1. **Approach 1 — Browser-Side ONNX Face Match + Google Drive + Vercel Hobby Proxy (Chosen)**
   - PC scans photos with `det_500m.onnx` + `w600k_mbf.onnx`, generates lightweight previews + compact `embeddings.f16.bin`, uploads them to a Drive folder in `mybusinesstoday19@gmail.com`, shares that folder read-only with the Service Account, and prints a signed shareable URL on `*.vercel.app`.
   - Vercel serves the static web app + ONNX models (`*.vercel.app`), caches `manifest.json` / `index.bin` / previews on Vercel's Edge CDN (`Cache-Control: public, s-maxage=...`), and streams full-resolution Originals (>4.5 MB) directly from Drive using the Service Account.
   - **Tradeoffs:** Guest downloads ~16 MB of ONNX models once (browser-cached) + ~5–8 MB of embeddings per function; Vercel Hobby caps free bandwidth at 100 GB/month across all active weddings. Zero cost, no credit card, no cold-start sleep, and `*.vercel.app` natively supports `s-maxage` edge caching without a custom domain.
2. **Approach 2 — Cloudflare R2 (Thumbnails) + Google Drive (Originals) (Rejected)**
   - Requires a credit/debit card on file to activate R2 and splits storage across two providers.
3. **Approach 3 — Free Cloud Python Server + Google Drive (Rejected)**
   - Sleeps when idle (30–60s cold start) and crashes under simultaneous guest scans.

## 5. System Architecture (Decided)

### 5.1 PC Indexer, Preview Builder & Drive Uploader (Local Windows Python Tool)
1. **Input:** Path to a local folder of exported images for one wedding function, plus a function display name (and optional `--exclude` folder names).
2. **Face Processing (reusing `scripts/scan_faces.py`):**
   - Runs `det_500m.onnx` (SCRFD) + `w600k_mbf.onnx` (ArcFace, 512-d L2-normalized) across all supported images, handling EXIF orientation.
   - Stores every detected face embedding in `float16` binary format (`embeddings.f16.bin` or chunked shards if large) paired with photo IDs so group photos match every person in the frame.
3. **Preview Generation:**
   - Generates a compressed JPEG derivative per photo (used for fast gallery browsing and the "Smaller" download option, or separate grid thumbnail + Smaller JPEG as decided by the builder) and records sizes/dimensions.
4. **Google Drive Upload & Service Account Share:**
   - Authenticates to `mybusinesstoday19@gmail.com` via Google Drive OAuth (`drive.file` scope, persisted locally with automatic refresh/re-auth prompt if expired) and creates a dedicated Drive folder for the function containing:
     - `originals/` (original uploaded image files)
     - `previews/` (compressed JPEGs for browsing and Smaller downloads)
     - `manifest.json` (function name, photo list mapping `photoId -> { originalDriveId, previewDriveId, filename, originalSize, previewSize, width, height }`)
     - `embeddings.f16.bin` (or chunked `embeddings.<n>.f16.bin` + `face_map.json` / compact binary header)
   - Grants `reader` permission on the function Drive folder to the configured Google Service Account email (keeps the folder private from public Drive browsing while giving Vercel permanent read access).
5. **Signed Link Generation:**
   - Signs the function's `manifestDriveId` using the shared `LINK_SIGNING_SECRET` (HMAC-SHA256) and prints the guest link: `https://<app>.vercel.app/?f=<manifestDriveId>.<sig>`.

### 5.2 Vercel Proxy & Static App (`*.vercel.app`)
- **Environment Secrets (Vercel):**
  - `GOOGLE_SERVICE_ACCOUNT_JSON` (Service Account credentials for non-expiring Drive reads)
  - `LINK_SIGNING_SECRET` (HMAC secret to verify `manifestDriveId` tokens)
- **API Endpoints (Vercel Serverless / Streaming Functions):**
  - `GET /api/function?f=<token>`: Verifies HMAC signature on `manifestDriveId`, fetches `manifest.json` from Drive via Service Account, strips/keeps only safe fields, and returns with `Cache-Control: public, s-maxage=86400, stale-while-revalidate=604800`.
  - `GET /api/index?f=<token>(&part=<n>)`: Verifies token, verifies `indexFileId` belongs to that `manifest.json`, and streams the binary embedding index with long `s-maxage` edge caching (chunked under 4 MB if buffered, or streamed cleanly).
  - `GET /api/file?f=<token>&id=<driveFileId>&mode=preview|original`:
    1. Verifies HMAC token on `f`.
    2. Loads the function's `manifest.json` (edge/memory cached) and checks that `id` is explicitly listed as a `previewDriveId` or `originalDriveId` inside that specific function's manifest—rejecting any other Drive file ID with `403`.
    3. Fetches the file stream from Drive API (`alt=media`) using the Service Account access token and **streams** the response (`ReadableStream`) so Originals >4.5 MB never hit Vercel's buffered payload limit.
    4. Sets long `Cache-Control: public, s-maxage=31536000, immutable` for `mode=preview` (Vercel Edge CDN absorbs repeat views) and `Content-Disposition: attachment; filename="..."` with `no-store` (or CDN-optional) for `mode=original` downloads so 100 GB bandwidth is conserved.

### 5.3 Guest Web App (Static Frontend on Vercel)
1. **Landing & Face Scan:**
   - Shows function name, privacy note (matching runs locally in browser), and live camera capture + selfie upload button.
   - Loads `onnxruntime-web` (WASM) and the exact same `det_500m.onnx` + `w600k_mbf.onnx` models (served statically from `/models/` with immutable caching) alongside the function's manifest and face embeddings.
2. **Client-Side Matching:**
   - Runs face detection, 5-point ArcFace affine alignment, and 512-d normalized embedding extraction on the guest's selfie; computes cosine similarity against all `float16` embeddings in browser memory; deduplicates matched `photoId`s and sorts by match quality / photo order.
   - Only matched photo previews are requested from `/api/file?...&mode=preview`. Unmatched photos are never fetched or shown.
3. **Selection & Download:**
   - Tap to select/deselect, Select All / Clear, full-screen lightbox preview, and download button offering **Original** (full resolution) or **Smaller** (compressed JPEG).

## 6. Left to the Builder

The builder has freedom to decide the cleanest, simplest implementation details for:
- **Vercel runtime & streaming details** (Node.js streaming via Web `Response` / `ReadableStream` or Edge runtime to stay under Hobby 300s/100 GB limits, plus chunked `embeddings.f16.bin` delivery if needed for >4.5 MB functions).
- **Selfie alignment & threshold UX** (reusing exact SCRFD + ArcFace 5-point alignment math in browser JS, default cosine threshold e.g. `~0.38–0.45`, multi-face selfie handling—pick largest/centered face—and "Try another photo / adjust sensitivity" prompt if 0 matches).
- **Preview asset sizing** (single ~1400–1600px progressive JPEG vs separate ~400px grid thumb + ~1600px Smaller JPEG, keeping per-preview size small for mobile and Vercel 100 GB bandwidth).
- **Multi-photo download UX on mobile browsers** (e.g., sequential file downloads vs client-side `fflate` ZIP without compression for selected batches, guarding mobile RAM on large Original sets).
- **CLI & resumable Drive uploader ergonomics** (checkpoint/resume state file so interrupted ~3,000-photo uploads skip already-uploaded files, progress bar, retry/backoff on Drive 429/5xx, and clear setup docs for Google Cloud + Vercel).
