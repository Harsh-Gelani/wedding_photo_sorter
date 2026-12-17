"""Verify local publish state and live Vercel + Google Drive delivery for a published function link."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


def fetch_bytes(url: str, timeout: int = 60) -> tuple[bytes, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "wps-verifier/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), dict(resp.headers)


def verify_local(work_dir: Path, min_photos: int) -> tuple[dict, str]:
    state = json.loads((work_dir / "upload_state.json").read_text(encoding="utf-8"))
    wm = json.loads((work_dir / "web_manifest.json").read_text(encoding="utf-8"))
    sm = json.loads((work_dir / "scan" / "manifest.json").read_text(encoding="utf-8"))

    total = int(wm["totalPhotos"])
    assert total >= min_photos, f"Expected >= {min_photos} photos, got {total}"
    assert len(wm["photos"]) == total == len(sm["photos"]), "Photo count mismatch across manifests"

    uploaded = state["uploaded"]
    for i, wp in enumerate(wm["photos"]):
        assert int(wp["id"]) == i, f"Non-contiguous ID at {i}: {wp['id']}"
        rec = uploaded[str(i)]
        assert wp["o"] == rec["o"], f"Drive ID mismatch at photo {i}"
        if "p" in wp:
            assert wp["p"] == rec.get("p"), f"Preview Drive ID mismatch at photo {i}"

    idx_raw = (work_dir / "index.bin").read_bytes()
    magic, ver, num_faces, dim = struct.unpack_from("<4sIII", idx_raw, 0)
    assert magic == b"WPFS" and ver == 1 and dim == 512, f"Bad local index.bin header: {magic!r} v{ver} d={dim}"
    assert num_faces == int(wm["totalFaces"]), f"index.bin faces {num_faces} != web_manifest {wm['totalFaces']}"
    assert len(idx_raw) == 16 + num_faces * 4 + num_faces * dim * 2, "index.bin byte length mismatch"

    links_log = work_dir.parent / "published_links.jsonl"
    last_url = ""
    if links_log.exists():
        for line in links_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("manifestId") == state.get("manifest_drive_id"):
                    last_url = row["url"]
    return wm, last_url


def verify_live(site_url: str, token: str, expected_photos: int, expected_faces: int, retries: int = 3) -> None:
    base = site_url.rstrip("/")
    q_tok = urllib.parse.quote(token, safe="")

    fn = None
    for attempt in range(retries):
        raw_fn, _ = fetch_bytes(f"{base}/api/function?f={q_tok}")
        fn = json.loads(raw_fn.decode("utf-8"))
        if int(fn["totalPhotos"]) == expected_photos:
            break
        if attempt < retries - 1:
            time.sleep(65)

    assert fn is not None
    assert int(fn["totalPhotos"]) == expected_photos, (
        f"Live manifest totalPhotos={fn['totalPhotos']} != expected {expected_photos}"
    )
    assert int(fn["totalFaces"]) == expected_faces, (
        f"Live manifest totalFaces={fn['totalFaces']} != expected {expected_faces}"
    )

    idx_raw, _ = fetch_bytes(f"{base}/api/index?f={q_tok}", timeout=120)
    magic, ver, num_faces, dim = struct.unpack_from("<4sIII", idx_raw, 0)
    assert magic == b"WPFS" and ver == 1 and dim == 512
    assert num_faces == expected_faces, f"Live index faces={num_faces} != expected {expected_faces}"

    for sample in (fn["photos"][0], fn["photos"][-1]):
        orig_raw, orig_headers = fetch_bytes(
            f"{base}/api/file?f={q_tok}&id={urllib.parse.quote(sample['o'], safe='')}&mode=original",
            timeout=120,
        )
        assert len(orig_raw) == int(sample["os"]), (
            f"Original size mismatch for id={sample['id']}: {len(orig_raw)} != {sample['os']}"
        )
        disp = orig_headers.get("Content-Disposition") or orig_headers.get("content-disposition") or ""
        assert sample["n"] in disp, f"Unexpected Content-Disposition for id={sample['id']}: {disp!r}"

        if sample.get("p") and sample.get("ps"):
            prev_raw, _ = fetch_bytes(
                f"{base}/api/file?f={q_tok}&id={urllib.parse.quote(sample['p'], safe='')}&mode=preview",
                timeout=120,
            )
            assert len(prev_raw) == int(sample["ps"]), (
                f"Preview size mismatch for id={sample['id']}: {len(prev_raw)} != {sample['ps']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--min-photos", type=int, default=1)
    parser.add_argument("--site-url", default="https://weddingphotosorter.vercel.app")
    parser.add_argument("--token", help="Override ?f= token instead of reading published_links.jsonl")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    wm, last_url = verify_local(work_dir, args.min_photos)
    token = args.token
    if not token:
        if "?f=" not in last_url:
            raise RuntimeError("Could not find published URL token; pass --token")
        token = last_url.split("?f=", 1)[1]

    verify_live(args.site_url, token, int(wm["totalPhotos"]), int(wm["totalFaces"]), retries=args.retries)
    print(f"VERIFY_OK photos={wm['totalPhotos']} faces={wm['totalFaces']} url={args.site_url.rstrip('/')}/?f={token}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
