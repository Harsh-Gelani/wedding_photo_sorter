"""Publish ALL wedding function folders under G:\My Drive\Wedding Photo Sorter as ONE link with face search.

Aggregates every function folder's originals + previews into a single
Google Drive folder, builds one web_manifest.json with face data, and signs
ONE manifest token -> one shareable URL that covers every photo with face search.

Uses scan data from scans/pub_All-Functions/scan/ (manifest.json + index.bin)
for width/height/face info. Uploads originals + previews to Drive cloud.

Resume-safe: upload_state.json tracks per-photo Drive IDs; re-run skips
already-uploaded photos.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from publish_function import (  # noqa: E402
    RCLONE_DIR,
    build_preview,
    drive_create_folder,
    drive_find_folder,
    drive_share_reader,
    drive_upload_file,
    get_drive_creds,
    get_drive_service,
    load_signing_secret,
    rclone_available,
    retry_call,
    sign_manifest_id,
    slugify,
)

G_ROOT = Path(r"G:\My Drive\Wedding Photo Sorter")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
INDEX_MAGIC = b"WPFS"
DEFAULT_FN_LABEL = "All Functions"
DEFAULT_DRIVE_REMOTE = "drive:Wedding Photo Sorter"
SCAN_DIR = PROJECT_ROOT / "scans" / "pub_All-Functions" / "scan"


def collect_photos_from_scan(work_dir: Path) -> list[dict]:
    """Build photo list from scan manifest, resolving local originals/previews with P: fallback."""
    scan_manifest_path = SCAN_DIR / "manifest.json"
    if not scan_manifest_path.exists():
        raise FileNotFoundError(f"Scan manifest missing: {SCAN_DIR / 'manifest.json'}. Run scan_all.py first.")

    scan_manifest = json.loads(scan_manifest_path.read_text(encoding="utf-8"))
    scan_photos = scan_manifest["photos"]

    photos: list[dict] = []
    for sp in scan_photos:
        function_folder = sp["function_folder"]
        filename = sp["filename"]
        size_bytes = int(sp["size_bytes"])

        g_orig = G_ROOT / function_folder / "originals" / filename
        if g_orig.exists() and g_orig.stat().st_size == size_bytes:
            orig_path = g_orig
        else:
            orig_path = Path(sp["full_path"])

        stem = Path(filename).stem
        prev_candidates = [
            G_ROOT / function_folder / "previews" / f"{stem}.webp",
            G_ROOT / function_folder / "Bhagat" / "previews" / f"{stem}.webp",
        ]
        prev_path = next((p for p in prev_candidates if p.exists() and p.stat().st_size >= 1000), None)
        build_prev_path = work_dir / "previews" / f"{sp['id']:05d}_{stem}.webp"

        photos.append(
            {
                "id": sp["id"],
                "function": function_folder,
                "filename": filename,
                "size_bytes": size_bytes,
                "src_path": orig_path,
                "prev_path": prev_path,
                "build_prev_path": build_prev_path,
                "w": sp["width"],
                "h": sp["height"],
                "face_count": sp["face_count"],
            }
        )
    return photos


def _rclone_exe() -> str:
    return shutil.which("rclone") or os.path.join(RCLONE_DIR, "rclone.exe")


def _try_silent_drive_creds(client_secret: Path, token_file: Path):
    """Return valid Drive OAuth credentials without opening an interactive browser."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from publish_function import DRIVE_SCOPES

    if not token_file.exists():
        return None
    creds = Credentials.from_authorized_user_file(str(token_file), DRIVE_SCOPES)
    if creds.valid:
        return creds
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_file.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except Exception:
            return None
    return None


def rclone_upload_to_folder(local_path: Path, drive_name: str, folder_id: str, remote_name: str = "drive:") -> str:
    """Upload a local file directly into a Google Drive folder ID via rclone and return its Drive ID."""
    rclone = _rclone_exe()
    target = f"{remote_name}{drive_name}"

    def _do_upload():
        res_cp = subprocess.run(
            [rclone, "copyto", "--drive-root-folder-id", folder_id, str(local_path), target],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if res_cp.returncode != 0:
            raise RuntimeError(f"rclone copyto failed ({res_cp.returncode}) for {drive_name}: {res_cp.stderr.strip()}")
        res = subprocess.run(
            [rclone, "lsjson", "--drive-root-folder-id", folder_id, target],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if res.returncode != 0:
            raise RuntimeError(f"rclone lsjson failed ({res.returncode}) for {drive_name}: {res.stderr.strip()}")
        items = json.loads(res.stdout)
        if not items:
            raise RuntimeError(f"rclone upload succeeded but file not found in folder {folder_id}: {drive_name}")
        items.sort(key=lambda x: x.get("ModTime", ""), reverse=True)
        return items[0]["ID"]

    return retry_call(_do_upload, retries=5)


def hydrate_state_from_rclone(
    remote: str,
    photo_items: list[dict],
    uploaded: dict,
    orig_folder_id: str | None = None,
) -> tuple[int, int]:
    """Reuse already-uploaded Drive file IDs from an rclone remote without re-uploading."""
    rclone_exe = _rclone_exe()
    res = subprocess.run(
        [rclone_exe, "lsjson", "--recursive", "--files-only", remote],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    entries = json.loads(res.stdout)

    drive_orig: dict[tuple[str, str], dict] = {}
    drive_prev: dict[tuple[str, str], dict] = {}
    for item in entries:
        fn = item["Path"].split("/")[0]
        name = item["Name"]
        lower = name.lower()
        if lower.endswith((".jpg", ".jpeg", ".png")):
            k = (fn, lower)
            if k not in drive_orig or item["Size"] > drive_orig[k]["Size"]:
                drive_orig[k] = item
        elif lower.endswith(".webp"):
            k = (fn, Path(name).stem.lower())
            if k not in drive_prev or item["Size"] > drive_prev[k]["Size"]:
                drive_prev[k] = item

    # Also recover any originals already uploaded to orig_folder_id in prior partial runs
    folder_orig_by_name: dict[str, dict] = {}
    if orig_folder_id:
        remote_prefix = remote.split(":", 1)[0] + ":"
        res_orig = subprocess.run(
            [rclone_exe, "lsjson", "--files-only", "--drive-root-folder-id", orig_folder_id, remote_prefix],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        for item in json.loads(res_orig.stdout):
            folder_orig_by_name[item["Name"]] = item

    added_o = 0
    added_p = 0
    for pi in photo_items:
        key = str(pi["id"])
        rec = uploaded.setdefault(key, {})
        if "o" not in rec:
            prefixed_name = f"{pi['id']:05d}_{pi['filename']}"
            f_o = folder_orig_by_name.get(prefixed_name)
            if f_o and int(f_o["Size"]) == pi["size_bytes"]:
                rec["o"] = f_o["ID"]
                rec["os"] = int(f_o["Size"])
                added_o += 1
            else:
                d_o = drive_orig.get((pi["function"], pi["filename"].lower()))
                if d_o and int(d_o["Size"]) == pi["size_bytes"]:
                    rec["o"] = d_o["ID"]
                    rec["os"] = int(d_o["Size"])
                    added_o += 1
        if "p" not in rec:
            d_p = drive_prev.get((pi["function"], Path(pi["filename"]).stem.lower()))
            if d_p and int(d_p["Size"]) >= 1000:
                rec["p"] = d_p["ID"]
                rec["ps"] = int(d_p["Size"])
                added_p += 1
    return added_o, added_p


def run_publish(args: argparse.Namespace) -> int:
    work_slug = slugify(args.name)
    work_dir = Path(args.work_dir) if args.work_dir else PROJECT_ROOT / "scans" / f"pub_{work_slug}"
    work_dir.mkdir(parents=True, exist_ok=True)

    secret = load_signing_secret(args.signing_secret)
    state_path = work_dir / "upload_state.json"
    web_manifest_path = work_dir / "web_manifest.json"

    creds = _try_silent_drive_creds(Path(args.client_secret), Path(args.token_file))
    use_rclone_upload = False
    if creds is not None:
        from googleapiclient.discovery import build
        service = build("drive", "v3", credentials=creds, cache_discovery=False)
    elif rclone_available():
        service = None
        use_rclone_upload = True
        print("OAuth token expired/unavailable; using rclone for Google Drive uploads.", flush=True)
    else:
        creds = get_drive_creds(Path(args.client_secret), Path(args.token_file))
        service = get_drive_service(Path(args.client_secret), Path(args.token_file))

    tls = threading.local()
    state_lock = threading.Lock()
    creds_lock = threading.Lock()

    def refresh_creds_locked():
        if creds is None:
            return
        with creds_lock:
            if not creds.valid or creds.expired:
                creds.refresh(__import__("google.auth.transport.requests", fromlist=["Request"]).Request())
                Path(args.token_file).write_text(creds.to_json(), encoding="utf-8")

    def thread_service():
        if use_rclone_upload:
            return None
        if not hasattr(tls, "svc"):
            tls.svc = get_drive_service(Path(args.client_secret), Path(args.token_file))
        return tls.svc

    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    def save_state():
        with state_lock:
            tmp_state = state_path.with_suffix(".tmp")
            tmp_state.write_text(json.dumps(state, indent=2), encoding="utf-8")
            tmp_state.replace(state_path)

    if service is not None:
        root_id = state.get("root_folder_id") or drive_find_folder(service, "Wedding Photo Sorter")
        if not root_id:
            root_id = drive_create_folder(service, "Wedding Photo Sorter")
        state["root_folder_id"] = root_id

        if not state.get("fn_folder_id"):
            fn_label = f"{DEFAULT_FN_LABEL} ({datetime.now().strftime('%Y-%m-%d_%H%M')})"
            state["fn_folder_id"] = drive_create_folder(service, fn_label, root_id)
            state["orig_folder_id"] = drive_create_folder(service, "originals", state["fn_folder_id"])
            state["prev_folder_id"] = drive_create_folder(service, "previews", state["fn_folder_id"])
            state["uploaded"] = {}
            save_state()

        if not state.get("shared_with_sa"):
            sa_email = args.service_account_email
            if not sa_email:
                import json as _json
                sa_path = Path(args.service_account)
                if sa_path.exists():
                    sa_email = _json.loads(sa_path.read_text(encoding="utf-8")).get("client_email")
            if sa_email:
                drive_share_reader(service, state["fn_folder_id"], sa_email)
                state["shared_with_sa"] = sa_email
                save_state()
    elif not state.get("fn_folder_id") or not state.get("orig_folder_id") or not state.get("prev_folder_id"):
        raise RuntimeError("upload_state.json is missing folder IDs and Drive OAuth token is invalid.")

    photo_items = collect_photos_from_scan(work_dir)
    print(f"Total photos across all functions: {len(photo_items)}")

    uploaded = state.setdefault("uploaded", {})

    if args.drive_remote and rclone_available():
        missing_any = any(
            "o" not in uploaded.get(str(pi["id"]), {}) or "p" not in uploaded.get(str(pi["id"]), {})
            for pi in photo_items
        )
        if missing_any:
            added_o, added_p = hydrate_state_from_rclone(
                args.drive_remote,
                photo_items,
                uploaded,
                orig_folder_id=state.get("orig_folder_id"),
            )
            if added_o or added_p:
                save_state()
                print(f"Reused from Drive ({args.drive_remote}): +{added_o} originals, +{added_p} previews", flush=True)

    remote_prefix = (args.drive_remote.split(":", 1)[0] + ":") if args.drive_remote else "drive:"

    def upload_file(local_path: Path, drive_name: str, folder_id: str, existing_id: str | None = None) -> str:
        if use_rclone_upload:
            return rclone_upload_to_folder(local_path, drive_name, folder_id, remote_name=remote_prefix)
        svc = thread_service()
        return drive_upload_file(
            svc,
            local_path,
            drive_name,
            folder_id,
            existing_id=existing_id,
            on_auth_error=refresh_creds_locked,
        )

    def upload_item(item):
        key = str(item["id"])
        with state_lock:
            rec = uploaded.setdefault(key, {})
            need_o = "o" not in rec
            need_p = "p" not in rec
        if not need_o and not need_p:
            return False

        oid = None
        pid = None
        o_size = 0
        p_size = 0
        pw = ph_ = 0

        if need_o:
            o_st = item["src_path"].stat()
            o_size = o_st.st_size
            oid = upload_file(
                item["src_path"],
                f"{item['id']:05d}_{item['filename']}",
                state["orig_folder_id"],
            )

        if need_p:
            prev_file = item["prev_path"]
            if prev_file is not None and prev_file.exists():
                p_size = prev_file.stat().st_size
                with Image.open(prev_file) as im:
                    pw, ph_ = im.size
            else:
                prev_file = item["build_prev_path"]
                pw, ph_, p_size = build_preview(item["src_path"], prev_file)
            pid = upload_file(
                prev_file,
                f"{item['id']:05d}_{Path(item['filename']).stem}.webp",
                state["prev_folder_id"],
            )

        with state_lock:
            rec = uploaded.setdefault(key, {})
            if oid:
                rec["o"] = oid
                rec["os"] = o_size
            if pid:
                rec["p"] = pid
                rec["ps"] = p_size
                rec["pw"] = pw
                rec["ph"] = ph_
        save_state()
        return True

    total = len(photo_items)
    done_count = sum(
        1 for pi in photo_items
        if "o" in uploaded.get(str(pi["id"]), {}) and "p" in uploaded.get(str(pi["id"]), {})
    )
    print(f"Already uploaded: {done_count}/{total}")

    if done_count < total:
        remaining = [
            pi for pi in photo_items
            if not ("o" in uploaded.get(str(pi["id"]), {}) and "p" in uploaded.get(str(pi["id"]), {}))
        ]
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(upload_item, pi) for pi in remaining]
            for fut in as_completed(futures):
                if fut.result():
                    done_count += 1
                    if done_count % 25 == 0 or done_count == total:
                        print(f"UPLOADED {done_count}/{total} photos", flush=True)

    # Build web_manifest with Drive IDs + scan data (w, h, face info)
    scan_manifest = json.loads((SCAN_DIR / "manifest.json").read_text(encoding="utf-8"))
    total_faces = scan_manifest["total_faces"]

    wm_photos = []
    for pi in photo_items:
        rec = uploaded[str(pi["id"])]
        wm_photos.append(
            {
                "id": pi["id"],
                "n": pi["filename"],
                "w": pi["w"],
                "h": pi["h"],
                "o": rec["o"],
                "os": rec.get("os", 0),
                "d": pi["function"],
                "p": rec.get("p"),
                "ps": rec.get("ps", 0),
            }
        )

    web_manifest = {
        "v": 1,
        "name": args.name,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "indexDriveId": "",
        "totalPhotos": len(wm_photos),
        "totalFaces": total_faces,
        "photos": wm_photos,
    }
    web_manifest_path.write_text(json.dumps(web_manifest), encoding="utf-8")

    # Use real index.bin from scan output (has face embeddings)
    index_path = SCAN_DIR / "index.bin"
    work_index_path = work_dir / "index.bin"
    if index_path.resolve() != work_index_path.resolve():
        shutil.copy2(index_path, work_index_path)

    # Upload index.bin + web_manifest.json to the single fn folder
    if use_rclone_upload:
        index_drive_id = rclone_upload_to_folder(index_path, "index.bin", state["fn_folder_id"], remote_name=remote_prefix)
    else:
        index_drive_id = drive_upload_file(
            service, index_path, "index.bin", state["fn_folder_id"],
            existing_id=state.get("index_drive_id"), on_auth_error=refresh_creds_locked,
        )
    state["index_drive_id"] = index_drive_id
    save_state()

    web_manifest["indexDriveId"] = index_drive_id
    web_manifest_path.write_text(json.dumps(web_manifest), encoding="utf-8")

    if use_rclone_upload:
        manifest_drive_id = rclone_upload_to_folder(web_manifest_path, "web_manifest.json", state["fn_folder_id"], remote_name=remote_prefix)
    else:
        manifest_drive_id = drive_upload_file(
            service, web_manifest_path, "web_manifest.json", state["fn_folder_id"],
            existing_id=state.get("manifest_drive_id"), on_auth_error=refresh_creds_locked,
        )
    state["manifest_drive_id"] = manifest_drive_id
    save_state()

    token = sign_manifest_id(manifest_drive_id, secret)
    url = f"{args.site_url.rstrip('/')}/?f={token}"

    links_log = PROJECT_ROOT / "scans" / "published_links.jsonl"
    links_log.parent.mkdir(parents=True, exist_ok=True)
    with links_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"name": args.name, "manifestId": manifest_drive_id, "url": url, "ts": web_manifest["createdAt"]}) + "\n")

    print(f"PUBLISHED_ALL name={args.name!r} photos={len(wm_photos)} faces={total_faces}")
    print(f"SHARE_URL={url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Publish ALL wedding function folders as ONE link with face search.")
    p.add_argument("--name", default="All Functions", help="Display name for the combined link.")
    p.add_argument("--work-dir", help="Working directory for upload resume state.")
    p.add_argument("--model-dir", default=str(PROJECT_ROOT / "models" / "buffalo_sc"))
    p.add_argument("--workers", type=int, default=12, help="Concurrent Google Drive upload workers.")
    p.add_argument("--site-url", default="https://weddingphotosorter.vercel.app")
    p.add_argument("--client-secret", default=str(PROJECT_ROOT / "config" / "client_secret.json"))
    p.add_argument("--token-file", default=str(PROJECT_ROOT / "config" / "oauth_token.json"))
    p.add_argument("--service-account", default=str(PROJECT_ROOT / "config" / "service_account.json"))
    p.add_argument("--service-account-email")
    p.add_argument("--drive-remote", default=DEFAULT_DRIVE_REMOTE, help="rclone remote folder to reuse existing Drive IDs from (empty to disable).")
    p.add_argument("--signing-secret")
    return p


if __name__ == "__main__":
    raise SystemExit(run_publish(build_parser().parse_args()))
