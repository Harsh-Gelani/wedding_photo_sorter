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
