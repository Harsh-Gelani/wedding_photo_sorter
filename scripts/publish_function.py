"""Publish one wedding function: scan faces, build previews, upload to Google Drive, and print signed guest link."""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import mimetypes
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import scan_faces  # noqa: E402

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.file"]
DEFAULT_SIGNING_SECRET = "local-dev-secret-change-me"


def sign_manifest_id(manifest_id: str, secret: str) -> str:
    mac = hmac.new(secret.encode("utf-8"), manifest_id.encode("utf-8"), hashlib.sha256).digest()
    sig = base64.urlsafe_b64encode(mac).rstrip(b"=").decode("ascii")
    return f"{manifest_id}.{sig}"


def slugify(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return s or "function"


def build_preview(src: Path, dst: Path, max_px: int = 1400, quality: int = 80) -> tuple[int, int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_px / float(max(w, h)))
        if scale < 1.0:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        pw, ph = im.size
        if not dst.exists():
            tmp_dst = dst.with_name(f".{dst.name}.tmp")
            im.save(tmp_dst, format="WEBP", quality=quality, method=6)
            tmp_dst.replace(dst)
    return pw, ph, dst.stat().st_size


def orig_dimensions(src: Path) -> tuple[int, int]:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        return im.size


def load_filtered_scan(scan_dir: Path, filter_prefix: str | None = None) -> tuple[list[dict], list[int], np.ndarray]:
    manifest = json.loads((scan_dir / "manifest.json").read_text(encoding="utf-8"))
    face_map = json.loads((scan_dir / "face_map.json").read_text(encoding="utf-8"))["faces"]
    emb_path = scan_dir / "embeddings.f16.bin"
    if not emb_path.exists():
        emb_path = scan_dir / "embeddings.f32.bin"
        emb_all = np.fromfile(emb_path, dtype=np.float32).reshape(-1, 512)
    else:
        emb_all = np.fromfile(emb_path, dtype="<f2").reshape(-1, 512).astype(np.float32)

    photos_in = manifest["photos"]
    if filter_prefix:
        norm_prefix = filter_prefix.strip("/\\").replace("\\", "/").lower()
        selected_photos = [
            p for p in photos_in
            if p["relative_path"].replace("\\", "/").lower().startswith(norm_prefix + "/")
            or p["function_folder"].lower() == norm_prefix
        ]
    else:
        selected_photos = photos_in

    if not selected_photos:
        raise RuntimeError(f"No photos matched filter={filter_prefix!r} in {scan_dir}")

    id_remap = {p["id"]: new_id for new_id, p in enumerate(selected_photos)}
    new_photo_ids: list[int] = []
    keep_emb_indices: list[int] = []
    for entry in face_map:
        old_pid = entry["photo_id"]
        if old_pid in id_remap:
            new_photo_ids.append(id_remap[old_pid])
            keep_emb_indices.append(entry["embedding_idx"])

    emb_filtered = emb_all[keep_emb_indices] if keep_emb_indices else np.zeros((0, 512), dtype=np.float32)
    return selected_photos, new_photo_ids, emb_filtered


def retry_call(fn, retries: int = 5, on_auth_error=None):
    delay = 1.5
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            status = getattr(getattr(exc, "resp", None), "status", None)
            if status == 401 and on_auth_error is not None and attempt < retries - 1:
                on_auth_error()
                time.sleep(0.5)
                continue
            if attempt == retries - 1 or (status is not None and status not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)


def get_drive_creds(client_secret: Path, token_file: Path):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), DRIVE_SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                creds = None
        if not creds:
            if not client_secret.exists():
                raise FileNotFoundError(f"Missing Google OAuth client_secret.json at {client_secret}")
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), DRIVE_SCOPES)
            creds = flow.run_local_server(port=0)
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(creds.to_json(), encoding="utf-8")
    return creds


def get_drive_service(client_secret: Path, token_file: Path):
    from googleapiclient.discovery import build

    creds = get_drive_creds(client_secret, token_file)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def drive_create_folder(service, name: str, parent_id: str | None = None) -> str:
    meta: dict = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
    if parent_id:
        meta["parents"] = [parent_id]
    res = retry_call(lambda: service.files().create(body=meta, fields="id").execute())
    return res["id"]


def drive_find_folder(service, name: str, parent_id: str | None = None) -> str | None:
    safe_name = name.replace("'", "\\'")
    q = f"mimeType='application/vnd.google-apps.folder' and name='{safe_name}' and trashed=false"
    if parent_id:
        q += f" and '{parent_id}' in parents"
    res = retry_call(lambda: service.files().list(q=q, fields="files(id)", pageSize=1).execute())
    files = res.get("files", [])
    return files[0]["id"] if files else None


def drive_upload_file(service, local_path: Path, drive_name: str, parent_id: str, existing_id: str | None = None, on_auth_error=None) -> str:
    from googleapiclient.http import MediaFileUpload

    mime, _ = mimetypes.guess_type(local_path.name)
    mime = mime or "application/octet-stream"
    size = local_path.stat().st_size
    # Use single multipart POST for files under 50 MB, 32MB chunks for larger originals
    if size <= 50 * 1024 * 1024 and not existing_id:
        media = MediaFileUpload(str(local_path), mimetype=mime, resumable=False)
    else:
        media = MediaFileUpload(str(local_path), mimetype=mime, resumable=True, chunksize=32 * 1024 * 1024)
    if existing_id:
        res = retry_call(lambda: service.files().update(fileId=existing_id, media_body=media, fields="id").execute(), on_auth_error=on_auth_error)
        return res["id"]
    body = {"name": drive_name, "parents": [parent_id]}
    res = retry_call(lambda: service.files().create(body=body, media_body=media, fields="id").execute(), on_auth_error=on_auth_error)
    return res["id"]


def drive_share_reader(service, folder_id: str, email: str) -> None:
    perm = {"type": "user", "role": "reader", "emailAddress": email}
    retry_call(
        lambda: service.permissions().create(
            fileId=folder_id, body=perm, sendNotificationEmail=False, fields="id"
        ).execute()
    )


RCLONE_DIR = r"C:\Users\bhagat\Downloads\rclone-v1.76.1-windows-amd64\rclone-v1.76.1-windows-amd64"


def rclone_available() -> bool:
    import os
    import shutil as _sh
    if _sh.which("rclone") is not None:
        return True
    return os.path.exists(os.path.join(RCLONE_DIR, "rclone.exe"))


def rclone_upload_file(local_path: Path, remote_dest: str) -> bool:
    import os
    import subprocess
    if not rclone_available():
        raise RuntimeError("rclone not installed. Install from https://rclone.org")
    env = os.environ.copy()
    env["PATH"] = RCLONE_DIR + os.pathsep + env.get("PATH", "")
    res = subprocess.run(
        ["rclone", "copy", str(local_path), remote_dest],
        capture_output=True, text=True, env=env,
    )
    return res.returncode == 0


def drive_find_file_by_name(service, name: str, parent_id: str) -> str | None:
    safe_name = name.replace("'", "\\'")
    q = f"name='{safe_name}' and '{parent_id}' in parents and trashed=false"
    res = retry_call(lambda: service.files().list(q=q, fields="files(id)", pageSize=1).execute())
    files = res.get("files", [])
    return files[0]["id"] if files else None


def load_signing_secret(cli_secret: str | None) -> str:
    if cli_secret:
        return cli_secret
    env_sec = os.environ.get("LINK_SIGNING_SECRET")
    if env_sec:
        return env_sec
    sec_file = PROJECT_ROOT / "config" / "link_secret.txt"
    if sec_file.exists():
        return sec_file.read_text(encoding="utf-8").strip()
    return DEFAULT_SIGNING_SECRET


def load_service_account_email(cli_email: str | None, sa_path: Path) -> str | None:
    if cli_email:
        return cli_email
    if sa_path.exists():
        data = json.loads(sa_path.read_text(encoding="utf-8"))
        return data.get("client_email")
    return os.environ.get("GOOGLE_SERVICE_ACCOUNT_EMAIL")


def run_publish(args: argparse.Namespace) -> int:
    work_slug = slugify(args.name)
    work_dir = Path(args.work_dir) if args.work_dir else PROJECT_ROOT / "scans" / f"pub_{work_slug}"
    work_dir.mkdir(parents=True, exist_ok=True)

    scan_dir = Path(args.scan_dir) if args.scan_dir else work_dir / "scan"
    model_dir = Path(args.model_dir)
    if not (model_dir / "det_500m.onnx").exists():
        model_dir = PROJECT_ROOT / "web" / "public" / "models"

    state_path = work_dir / "upload_state.json"
    precomputed_append = None

    if args.append:
        if not args.photos_dir:
            raise ValueError("--photos-dir is required with --append")
        if not (scan_dir / "manifest.json").exists() or not state_path.exists():
            raise FileNotFoundError(f"--append requires existing scan/manifest.json and upload_state.json in {work_dir}")
        photos_dir = Path(args.photos_dir)
        precomputed_append = scan_faces.find_append_candidates(
            include_dirs=[photos_dir],
            out_dir=scan_dir,
            recursive=args.recursive,
            exclude_patterns=args.exclude_dirs,
        )

    if args.append and args.local_bundle:
        photos_dir = Path(args.photos_dir)
        _, added_count = scan_faces.scan_photos_append(
            source_root=photos_dir,
            include_dirs=[photos_dir],
            model_dir=model_dir,
            out_dir=scan_dir,
            det_thresh=args.det_thresh,
            recursive=args.recursive,
            exclude_patterns=args.exclude_dirs,
            precomputed=precomputed_append,
        )
        print(f"APPEND_SCAN_DONE added_photos={added_count}", flush=True)
    elif not args.append and args.photos_dir and (args.rescan or not (scan_dir / "manifest.json").exists()):
        photos_dir = Path(args.photos_dir)
        scan_faces.scan_folder(
            source_root=photos_dir,
            include_dirs=[photos_dir],
            model_dir=model_dir,
            out_dir=scan_dir,
            det_thresh=args.det_thresh,
            recursive=args.recursive,
            exclude_patterns=args.exclude_dirs,
            dedupe=True,
        )

    if not (scan_dir / "manifest.json").exists():
        raise FileNotFoundError(f"Scan manifest missing in {scan_dir}. Pass --photos-dir or a valid --scan-dir.")

    previews_dir = work_dir / "previews"
    web_manifest_path = work_dir / "web_manifest.json"
    prev_meta_by_id: dict[int, dict] = {}
    if web_manifest_path.exists():
        old_wm = json.loads(web_manifest_path.read_text(encoding="utf-8"))
        prev_meta_by_id = {int(wp["id"]): wp for wp in old_wm.get("photos", [])}

    secret = load_signing_secret(args.signing_secret)

    if args.local_bundle:
        selected_photos, photo_ids, emb_matrix = load_filtered_scan(scan_dir, args.filter_folder)
        index_path = work_dir / "index.bin"
        scan_faces.write_index_bin(index_path, photo_ids, emb_matrix)
        photo_items = []
        for new_id, p in enumerate(selected_photos):
            src_path = Path(p["full_path"])
            if not src_path.exists():
                raise FileNotFoundError(f"Original photo missing: {src_path}")
            prev_name = f"{new_id:05d}_{Path(p['filename']).stem}.jpg"
            prev_path = previews_dir / prev_name
            pw, ph, psize = build_preview(src_path, prev_path, max_px=args.preview_max_px, quality=args.preview_quality)
            photo_items.append(
                {
                    "id": new_id,
                    "filename": p["filename"],
                    "src_path": src_path,
                    "prev_path": prev_path,
                    "w": int(p["width"]),
                    "h": int(p["height"]),
                    "os": int(p["size_bytes"]),
                    "pw": pw,
                    "ph": ph,
                    "ps": psize,
                }
            )
        bundle_dir = Path(args.local_bundle)
        (bundle_dir / "originals").mkdir(parents=True, exist_ok=True)
        (bundle_dir / "previews").mkdir(parents=True, exist_ok=True)
        manifest_id = f"local_{work_slug}"
        index_id = f"{manifest_id}_index"
        shutil.copy2(index_path, bundle_dir / f"{index_id}.bin")

        web_photos = []
        for item in photo_items:
            oid = f"{manifest_id}_o_{item['id']}"
            pid = f"{manifest_id}_p_{item['id']}"
            ext = item["src_path"].suffix or ".jpg"
            shutil.copy2(item["src_path"], bundle_dir / "originals" / f"{oid}{ext}")
            shutil.copy2(item["prev_path"], bundle_dir / "previews" / f"{pid}.jpg")
            web_photos.append(
                {
                    "id": item["id"],
                    "n": item["filename"],
                    "w": item["w"],
                    "h": item["h"],
                    "o": oid,
                    "os": item["os"],
                    "p": pid,
                    "ps": item["ps"],
                    "ext": ext,
                }
            )

        web_manifest = {
            "v": 1,
            "name": args.name,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "indexDriveId": index_id,
            "totalPhotos": len(web_photos),
            "totalFaces": len(photo_ids),
            "photos": web_photos,
        }
        (bundle_dir / f"{manifest_id}.json").write_text(json.dumps(web_manifest), encoding="utf-8")
        token = sign_manifest_id(manifest_id, secret)
        url = f"{args.site_url.rstrip('/')}/?f={token}"
        print(f"LOCAL_BUNDLE_READY photos={len(web_photos)} faces={len(photo_ids)} dir={bundle_dir}")
        print(f"SHARE_URL={url}")
        return 0

    sa_email = load_service_account_email(args.service_account_email, Path(args.service_account))
    if not sa_email:
        raise RuntimeError("Service account email required (--service-account or --service-account-email) so Vercel can read Drive folders.")
    if secret == DEFAULT_SIGNING_SECRET:
        print("WARNING: Using default LINK_SIGNING_SECRET; set LINK_SIGNING_SECRET before production deploy.", file=sys.stderr)

    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build

    token_file_path = Path(args.token_file)
    creds = get_drive_creds(Path(args.client_secret), token_file_path)
    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    tls = threading.local()
    state_lock = threading.Lock()
    creds_lock = threading.Lock()

    def refresh_creds_locked():
        with creds_lock:
            if not creds.valid or creds.expired:
                creds.refresh(Request())
                token_file_path.write_text(creds.to_json(), encoding="utf-8")

    def thread_service():
        if not hasattr(tls, "svc"):
            tls.svc = build("drive", "v3", credentials=creds, cache_discovery=False)
        return tls.svc

    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    def save_state():
        with state_lock:
            tmp_state = state_path.with_suffix(".tmp")
            tmp_state.write_text(json.dumps(state, indent=2), encoding="utf-8")
            tmp_state.replace(state_path)

    root_id = state.get("root_folder_id") or drive_find_folder(service, "Wedding Photo Sorter")
    if not root_id:
        root_id = drive_create_folder(service, "Wedding Photo Sorter")
    state["root_folder_id"] = root_id

    if not state.get("fn_folder_id"):
        fn_label = f"{args.name} ({datetime.now().strftime('%Y-%m-%d_%H%M')})"
        state["fn_folder_id"] = drive_create_folder(service, fn_label, root_id)
        state["orig_folder_id"] = drive_create_folder(service, "originals", state["fn_folder_id"])
        state["prev_folder_id"] = drive_create_folder(service, "previews", state["fn_folder_id"])
        state["uploaded"] = {}
        save_state()

    if not state.get("shared_with_sa"):
        drive_share_reader(service, state["fn_folder_id"], sa_email)
        state["shared_with_sa"] = sa_email
        save_state()

    uploaded = state.setdefault("uploaded", {})

    use_rclone = args.upload_backend in ("rclone", "both")

    def upload_item(item_id: int, filename: str, src_path: Path) -> bool:
        key = str(item_id)
        with state_lock:
            rec = uploaded.setdefault(key, {})
            need_o = "o" not in rec
            need_p = "p" not in rec
        if not need_o and not need_p:
            return False

        prev_path = previews_dir / f"{item_id:05d}_{Path(filename).stem}.webp"
        if need_p:
            pw, ph, psize = build_preview(src_path, prev_path, max_px=args.preview_max_px, quality=args.preview_quality)
        else:
            pw, ph, psize = 0, 0, 0

        if use_rclone:
            if not args.rclone_remote:
                raise RuntimeError("--rclone-remote required when --upload-backend is rclone or both")
            if need_o:
                remote_dest = f"{args.rclone_remote}/originals"
                if not rclone_upload_file(src_path, remote_dest):
                    raise RuntimeError(f"rclone failed for {src_path}")
                oid = drive_find_file_by_name(service, f"{item_id:05d}_{filename}", state["orig_folder_id"])
                if not oid:
                    raise RuntimeError(f"Uploaded {src_path.name} via rclone but could not find Drive file ID in {state['orig_folder_id']}")
            else:
                oid = None
            if need_p:
                remote_dest = f"{args.rclone_remote}/previews"
                if not rclone_upload_file(prev_path, remote_dest):
                    raise RuntimeError(f"rclone failed for {prev_path}")
                pid = drive_find_file_by_name(service, prev_path.name, state["prev_folder_id"])
                if not pid:
                    raise RuntimeError(f"Uploaded {prev_path.name} via rclone but could not find Drive file ID in {state['prev_folder_id']}")
        else:
            svc = thread_service()
            oid = drive_upload_file(
                svc, src_path, f"{item_id:05d}_{filename}", state["orig_folder_id"], on_auth_error=refresh_creds_locked
            ) if need_o else None
            pid = drive_upload_file(
                svc, prev_path, prev_path.name, state["prev_folder_id"], on_auth_error=refresh_creds_locked
            ) if need_p else None

        with state_lock:
            rec = uploaded.setdefault(key, {})
            if oid:
                rec["o"] = oid
            if pid:
                rec["p"] = pid
                rec["ps"] = psize
                rec["pw"] = pw
                rec["ph"] = ph
        save_state()
        return True

    if args.append:
        assert precomputed_append is not None
        existing_photos = precomputed_append[0]["photos"]
        next_id = (max(p["id"] for p in existing_photos) + 1) if existing_photos else 0
        new_photos = precomputed_append[3]
        append_jobs = [(next_id + idx, p.name, p) for idx, p in enumerate(new_photos)]
        print(f"PARALLEL_START scan_and_upload_new={len(append_jobs)} workers={args.workers}", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(upload_item, pid, fname, spath) for pid, fname, spath in append_jobs]
            _, added_count = scan_faces.scan_photos_append(
                source_root=Path(args.photos_dir),
                include_dirs=[Path(args.photos_dir)],
                model_dir=model_dir,
                out_dir=scan_dir,
                det_thresh=args.det_thresh,
                recursive=args.recursive,
                exclude_patterns=args.exclude_dirs,
                precomputed=precomputed_append,
            )
            print(f"APPEND_SCAN_DONE added_photos={added_count}", flush=True)

            done_new = 0
            for fut in as_completed(futures):
                fut.result()
                done_new += 1
                if done_new % 25 == 0 or done_new == len(append_jobs):
                    print(f"UPLOADED_NEW {done_new}/{len(append_jobs)} photos", flush=True)

        selected_photos, photo_ids, emb_matrix = load_filtered_scan(scan_dir, args.filter_folder)
        index_path = work_dir / "index.bin"
        scan_faces.write_index_bin(index_path, photo_ids, emb_matrix)
    else:
        selected_photos, photo_ids, emb_matrix = load_filtered_scan(scan_dir, args.filter_folder)
        index_path = work_dir / "index.bin"
        scan_faces.write_index_bin(index_path, photo_ids, emb_matrix)
        jobs = [(new_id, p["filename"], Path(p["full_path"])) for new_id, p in enumerate(selected_photos)]
        total = len(jobs)
        done_count = sum(
            1 for pid, _, _ in jobs
            if "o" in uploaded.get(str(pid), {}) and "p" in uploaded.get(str(pid), {})
        )
        if done_count < total:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futures = [pool.submit(upload_item, pid, fname, spath) for pid, fname, spath in jobs]
                for fut in as_completed(futures):
                    if fut.result():
                        done_count += 1
                        if done_count % 25 == 0 or done_count == total:
                            print(f"UPLOADED {done_count}/{total} photos", flush=True)

    photo_items = []
    for new_id, p in enumerate(selected_photos):
        rec_state = uploaded[str(new_id)]
        # Extract date folder from full_path (P:\10=12=26\... -> 10=12=26)
        date = ""
        parts = p.get("full_path", "").replace("\\", "/").split("/")
        # Subfolder name under the function root (e.g. P:\15=12=26\10=12=LGAN -> "10=12=LGAN")
        if len(parts) >= 3:
            date = parts[2]
        photo_items.append(
            {
                "id": new_id,
                "filename": p["filename"],
                "w": int(p["width"]),
                "h": int(p["height"]),
                "os": int(p["size_bytes"]),
                "date": date,
                "ps": int(rec_state.get("ps") or 0),
                "pw": int(rec_state.get("pw") or p["width"]),
                "ph": int(rec_state.get("ph") or p["height"]),
            }
        )

    state["index_drive_id"] = drive_upload_file(
        service,
        index_path,
        "index.bin",
        state["fn_folder_id"],
        existing_id=state.get("index_drive_id"),
        on_auth_error=refresh_creds_locked,
    )
    save_state()

    web_manifest = {
        "v": 1,
        "name": args.name,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "indexDriveId": state["index_drive_id"],
        "totalPhotos": len(photo_items),
        "totalFaces": len(photo_ids),
        "photos": [
            {
                "id": item["id"],
                "n": item["filename"],
                "w": item["w"],
                "h": item["h"],
                "o": uploaded[str(item["id"])]["o"],
                "os": item["os"],
                "d": item["date"],
                "p": uploaded[str(item["id"])]["p"],
                "ps": item["ps"],
            }
            for item in photo_items
        ],
    }
    web_manifest_path.write_text(json.dumps(web_manifest), encoding="utf-8")

    manifest_id = drive_upload_file(
        service,
        web_manifest_path,
        "web_manifest.json",
        state["fn_folder_id"],
        existing_id=state.get("manifest_drive_id"),
        on_auth_error=refresh_creds_locked,
    )
    state["manifest_drive_id"] = manifest_id
    save_state()

    token = sign_manifest_id(manifest_id, secret)
    url = f"{args.site_url.rstrip('/')}/?f={token}"
    links_log = PROJECT_ROOT / "scans" / "published_links.jsonl"
    links_log.parent.mkdir(parents=True, exist_ok=True)
    with links_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"name": args.name, "manifestId": manifest_id, "url": url, "ts": web_manifest["createdAt"]}) + "\n")

    print(f"PUBLISHED name={args.name!r} photos={len(photo_items)} faces={len(photo_ids)}")
    print(f"SHARE_URL={url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Scan, build previews, upload to Google Drive, and print guest link.")
    p.add_argument("--name", required=True, help="Display name for this wedding function (e.g. 'Vana Rasam').")
    p.add_argument("--photos-dir", help="Folder of photos for this function.")
    p.add_argument("--scan-dir", help="Reuse an existing scan directory from scan_faces.py.")
    p.add_argument("--filter-folder", help="Optional relative subfolder prefix when reusing a combined scan.")
    p.add_argument("--work-dir", help="Working directory for previews and upload resume state.")
    p.add_argument("--model-dir", default=str(PROJECT_ROOT / "models" / "buffalo_sc"))
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--exclude-dirs", nargs="*", default=["*reel*", "_rea_ref", "_source_catalog", "_tg_inbox"])
    p.add_argument("--det-thresh", type=float, default=0.5)
    p.add_argument("--rescan", action="store_true")
    p.add_argument("--append", action="store_true", help="Append new deduplicated photos into an existing --work-dir and Drive link.")
    p.add_argument("--preview-max-px", type=int, default=1400)
    p.add_argument("--preview-quality", type=int, default=80)
    p.add_argument("--workers", type=int, default=6, help="Concurrent Google Drive upload workers.")
    p.add_argument("--upload-backend", choices=["api", "rclone", "both"], default="api", help="Upload backend: api, rclone, or both (rclone for originals, api for manifest/index)")
    p.add_argument("--rclone-remote", default="", help="Rclone remote path prefix, e.g. drive:Wedding Photo Sorter")
    p.add_argument("--site-url", default="http://127.0.0.1:3000")
    p.add_argument("--client-secret", default=str(PROJECT_ROOT / "config" / "client_secret.json"))
    p.add_argument("--token-file", default=str(PROJECT_ROOT / "config" / "oauth_token.json"))
    p.add_argument("--service-account", default=str(PROJECT_ROOT / "config" / "service_account.json"))
    p.add_argument("--service-account-email")
    p.add_argument("--signing-secret")
    p.add_argument("--local-bundle", help="Write local bundle instead of uploading to Google Drive.")
    return p


if __name__ == "__main__":
    raise SystemExit(run_publish(build_parser().parse_args()))
