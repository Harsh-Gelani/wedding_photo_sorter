# Wedding Photo Sorter (Free Google Drive + Vercel Hobby)

Delivers wedding function photos by face scan for $0:
- **PC (`scripts/scan_faces.py`, `scripts/publish_function.py`)**: Scans faces locally with InsightFace `buffalo_sc` ONNX models (`det_500m.onnx` + `w600k_mbf.onnx`), generates compressed 1400px progressive JPEG previews, uploads originals + previews + `index.bin` + `web_manifest.json` to your Google Drive (`mybusinesstoday19@gmail.com`), shares each function folder read-only with your Service Account, and prints a signed per-function link.
- **Cloud (`web/`)**: Static frontend + streaming API proxy on **Vercel Hobby (`*.vercel.app`)**. Guests scan their face in the browser (`onnxruntime-web`), see only their matched photos for that single function, and download **Original** or **Smaller** photos (single or ZIP).

---

## 1. Local Test Right Now (No Cloud Credentials Needed)

Using the existing scan in `scans/10=12=2026`:

```powershell
# 1. Build a local test bundle for "Vana Rasam" (from the existing 10=12=2026 scan)
.\.venv\Scripts\python.exe scripts\publish_function.py `
  --name "Vana Rasam" `
  --scan-dir "scans\10=12=2026" `
  --filter-folder "vana rasam" `
  --local-bundle "local_bundle"

# 2. Start the local web server
$env:LOCAL_BUNDLE_DIR = "B:\general\Harsh Gelani\projects\wedding photo sorter\local_bundle"
node web\dev-server.js
```

Open the printed `SHARE_URL` (e.g. `http://127.0.0.1:3000/?f=local_Vana-Rasam.<sig>`) in your browser.

---

## 2. One-Time Cloud Setup ($0, No Credit Card)

### A. Google Cloud (for `mybusinesstoday19@gmail.com`)
1. Go to [Google Cloud Console](https://console.cloud.google.com/), create a project, and enable **Google Drive API**.
2. **OAuth Client (for PC uploads):**
   - **APIs & Services -> OAuth consent screen**: External, add `mybusinesstoday19@gmail.com` as a Test user (or publish to Production so desktop refresh tokens do not expire every 7 days).
   - **Credentials -> Create Credentials -> OAuth client ID -> Desktop app** -> download JSON to `config\client_secret.json`.
3. **Service Account (for permanent Vercel reads):**
   - **Credentials -> Create Credentials -> Service account** -> create a JSON key -> save to `config\service_account.json`.
4. **Link Signing Secret:**
   - Generate any random secret string and save it in `config\link_secret.txt` (and set the exact same value in Vercel as `LINK_SIGNING_SECRET`).

### B. Vercel Hobby Deploy (`web/`)
```powershell
npx vercel login
cd web
npx vercel --prod
```
In your Vercel project **Settings -> Environment Variables**, add:
- `LINK_SIGNING_SECRET`: exact contents of `config\link_secret.txt`
- `GOOGLE_SERVICE_ACCOUNT_JSON`: exact one-line JSON contents of `config\service_account.json`

Redeploy once (`npx vercel --prod`) so environment variables take effect.

---

## 3. Publishing Any New Wedding Function

```powershell
.\.venv\Scripts\python.exe scripts\publish_function.py `
  --name "Haldi - Patel Wedding" `
  --photos-dir "B:\path\to\haldi\exported_jpgs" `
  --site-url "https://your-project.vercel.app"
```

- Interrupted uploads resume automatically from `scans\pub_<name>\upload_state.json`.
- Each link `?f=<manifestId>.<sig>` is cryptographically scoped to that single function.
