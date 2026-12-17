import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import publish_function  # noqa: E402
import scan_faces  # noqa: E402


def test_index_bin_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(5, 512)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    pids = [0, 0, 2, 7, 7]

    out = tmp_path / "index.bin"
    scan_faces.write_index_bin(out, pids, vecs)
    got_ids, got_emb = scan_faces.read_index_bin(out)

    assert got_ids.tolist() == pids
    assert got_emb.shape == (5, 512)
    cos = np.sum(vecs * got_emb, axis=1)
    assert np.all(cos > 0.9999)


def test_filter_function_isolation_and_local_bundle(tmp_path: Path):
    scan_dir = ROOT / "scans" / "10=12=2026"
    assert (scan_dir / "manifest.json").exists(), "Run scan_faces.py on 10=12=2026 first"

    photos, photo_ids, emb = publish_function.load_filtered_scan(scan_dir, "kankotri lekhan")
    assert len(photos) == 21
    assert all(p["function_folder"] == "kankotri lekhan" for p in photos)
    assert max(photo_ids) == 20
    assert len(photo_ids) == len(emb)

    bundle_dir = tmp_path / "bundle"
    work_dir = tmp_path / "work"
    rc = publish_function.run_publish(
        publish_function.build_parser().parse_args(
            [
                "--name",
                "Kankotri Lekhan",
                "--scan-dir",
                str(scan_dir),
                "--filter-folder",
                "kankotri lekhan",
                "--work-dir",
                str(work_dir),
                "--local-bundle",
                str(bundle_dir),
                "--signing-secret",
                "test-secret-123",
            ]
        )
    )
    assert rc == 0

    manifest_path = bundle_dir / "local_Kankotri-Lekhan.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["totalPhotos"] == 21
    assert manifest["totalFaces"] == len(photo_ids)
    assert (bundle_dir / f"{manifest['indexDriveId']}.bin").exists()
    first = manifest["photos"][0]
    assert (bundle_dir / "previews" / f"{first['p']}.jpg").exists()
    assert (bundle_dir / "originals" / f"{first['o']}{first['ext']}").exists()


def test_python_node_hmac_compatibility():
    token = publish_function.sign_manifest_id("abc123_DriveId", "my-secret")
    out = subprocess.check_output(
        [
            "node",
            "--input-type=module",
            "-e",
            f"import {{ verifySignedToken }} from './web/lib/auth.js'; console.log(verifySignedToken({json.dumps(token)}, 'my-secret'));",
        ],
        cwd=str(ROOT),
        text=True,
    ).strip()
    assert out == "abc123_DriveId"


def test_find_photos_excludes_reels_and_dedupes(tmp_path: Path):
    (tmp_path / "keep").mkdir()
    (tmp_path / "reel").mkdir()
    (tmp_path / "sub" / "reels raw shoots").mkdir(parents=True)

    (tmp_path / "keep" / "a.jpg").write_bytes(b"same-photo-bytes")
    (tmp_path / "keep" / "a_copy.jpg").write_bytes(b"same-photo-bytes")
    (tmp_path / "keep" / "b.jpg").write_bytes(b"other-photo-bytes")
    (tmp_path / "reel" / "r1.jpg").write_bytes(b"reel-bytes")
    (tmp_path / "sub" / "reels raw shoots" / "r2.jpg").write_bytes(b"reel-bytes-2")

    found = scan_faces.find_photos([tmp_path], recursive=True, exclude_patterns=["*reel*"], dedupe=True)
    assert [p.name for p in found] == ["a.jpg", "b.jpg"]


def test_scan_photos_append_dedupes_moved_and_existing(tmp_path: Path):
    import shutil

    src_man = json.loads((ROOT / "scans" / "10=12=2026" / "manifest.json").read_text(encoding="utf-8"))
    real_photos = [Path(p["full_path"]) for p in src_man["photos"] if Path(p["full_path"]).exists()]
    assert len(real_photos) >= 3

    batch1 = tmp_path / "batch1"
    batch1.mkdir()
    p0 = batch1 / real_photos[0].name
    p1 = batch1 / real_photos[1].name
    shutil.copy2(real_photos[0], p0)
    shutil.copy2(real_photos[1], p1)

    scan_dir = tmp_path / "scan"
    model_dir = ROOT / "web" / "public" / "models"
    m1 = scan_faces.scan_folder(batch1, [batch1], model_dir, scan_dir, recursive=True, dedupe=True)
    assert m1["total_photos"] == 2
    faces_before = m1["total_faces"]

    # Simulate moved p0 (old path deleted), p1 still exists
    p0.unlink()

    batch2 = tmp_path / "batch2"
    batch2.mkdir()
    shutil.copy2(real_photos[0], batch2 / real_photos[0].name)  # moved dup by (name, size)
    shutil.copy2(real_photos[1], batch2 / "renamed_dup.JPG")    # exact-bytes dup vs existing p1
    shutil.copy2(real_photos[2], batch2 / "new_photo.JPG")      # truly new
    shutil.copy2(real_photos[2], batch2 / "new_photo_copy.JPG") # internal dup inside batch2

    m2, added = scan_faces.scan_photos_append(batch2, [batch2], model_dir, scan_dir, recursive=True)
    assert added == 1
    assert m2["total_photos"] == 3
    assert [p["id"] for p in m2["photos"]] == [0, 1, 2]
    assert m2["photos"][2]["filename"] == "new_photo.JPG"
    assert m2["total_faces"] >= faces_before

    ids, emb = scan_faces.read_index_bin(scan_dir / "index.bin")
    assert len(ids) == m2["total_faces"] == len(emb)
    assert set(ids.tolist()).issubset({0, 1, 2})


def test_append_ignores_truncated_checkpoint_line(tmp_path: Path):
    import shutil

    src_man = json.loads((ROOT / "scans" / "10=12=2026" / "manifest.json").read_text(encoding="utf-8"))
    real_photos = [Path(p["full_path"]) for p in src_man["photos"] if Path(p["full_path"]).exists()]
    batch1 = tmp_path / "b1"
    batch2 = tmp_path / "b2"
    batch1.mkdir()
    batch2.mkdir()
    shutil.copy2(real_photos[0], batch1 / "first.JPG")
    shutil.copy2(real_photos[1], batch2 / "second.JPG")

    scan_dir = tmp_path / "scan"
    model_dir = ROOT / "web" / "public" / "models"
    scan_faces.scan_folder(batch1, [batch1], model_dir, scan_dir, dedupe=True)
    # Simulate crash mid-line on append_checkpoint.jsonl
    (scan_dir / "append_checkpoint.jsonl").write_text('{"partial_corrupt": ', encoding="utf-8")

    m, added = scan_faces.scan_photos_append(batch2, [batch2], model_dir, scan_dir)
    assert added == 1
    assert m["total_photos"] == 2
