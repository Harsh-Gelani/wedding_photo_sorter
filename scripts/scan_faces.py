"""Local face scanner using InsightFace buffalo_sc ONNX models (det_500m + w600k_mbf).

Scans target photo folders, extracts 512-d L2-normalized face embeddings and
bounding boxes/keypoints, and stores manifest + binary embeddings for later
cloud upload or local clustering.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_image_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        rgb = np.asarray(im)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    def __init__(self, model_path: Path, input_size: tuple[int, int] = (640, 640)):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.strides = [8, 16, 32]
        self.num_anchors = 2
        self.center_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key not in self.center_cache:
            shift_x, shift_y = np.mgrid[:height, :width][::-1]
            anchor_centers = np.stack([shift_x, shift_y], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            anchor_centers = np.stack([anchor_centers] * self.num_anchors, axis=1).reshape((-1, 2))
            self.center_cache[key] = anchor_centers
        return self.center_cache[key]

    def detect(
        self, img_bgr: np.ndarray, det_thresh: float = 0.5, nms_thresh: float = 0.4
    ) -> tuple[np.ndarray, np.ndarray]:
        in_w, in_h = self.input_size
        im_h, im_w = img_bgr.shape[:2]
        im_ratio = im_h / im_w
        model_ratio = in_h / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = new_h / im_h

        resized = cv2.resize(img_bgr, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        outputs = self.session.run(None, {self.input_name: blob})

        fmc = len(self.strides)
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc] * stride
            kps_preds = outputs[idx + fmc * 2] * stride
            feat_h, feat_w = in_h // stride, in_w // stride
            centers = self._anchors(feat_h, feat_w, stride)

            pos = np.where(scores >= det_thresh)[0]
            if pos.size == 0:
                continue

            c = centers[pos]
            bp = bbox_preds[pos]
            bboxes = np.stack(
                [c[:, 0] - bp[:, 0], c[:, 1] - bp[:, 1], c[:, 0] + bp[:, 2], c[:, 1] + bp[:, 3]],
                axis=-1,
            )
            kp = kps_preds[pos]
            kps = np.empty((pos.size, 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = c[:, 0] + kp[:, k * 2]
                kps[:, k, 1] = c[:, 1] + kp[:, k * 2 + 1]

            scores_list.append(scores[pos])
            bboxes_list.append(bboxes)
            kpss_list.append(kps)

        if not scores_list:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        scores = np.hstack(scores_list)
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores[:, None])).astype(np.float32)
        order = scores.argsort()[::-1]
        pre_det = pre_det[order, :]
        kpss = kpss[order, :, :]
        keep = nms(pre_det, nms_thresh)
        return pre_det[keep, :], kpss[keep, :, :]


class ArcFaceRecognizer:
    def __init__(self, model_path: Path):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def align(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
        if M is None:
            return cv2.resize(img_bgr, (112, 112))
        return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0.0)

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        feat = self.session.run(None, {self.input_name: blob})[0][0].astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat /= norm
        return feat


def _is_excluded(path: Path, root: Path, exclude_patterns: list[str]) -> bool:
    if not exclude_patterns:
        return False
    parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    pats = [pat.lower() for pat in exclude_patterns]
    return any(fnmatch.fnmatch(part, pat) for part in parts for pat in pats)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_photos(
    include_dirs: list[Path],
    recursive: bool = False,
    exclude_patterns: list[str] | None = None,
    dedupe: bool = False,
    skip_name_sizes: set[tuple[str, int]] | None = None,
    skip_existing_by_size: dict[int, list[Path]] | None = None,
) -> list[Path]:
    photos: list[Path] = []
    patterns = exclude_patterns or []
    by_size: dict[int, list[Path]] = {}
    seen_hashes: set[str] = set()
    existing_hashes_by_size: dict[int, set[str]] = {}
    name_sizes = skip_name_sizes or set()
    existing_by_size = skip_existing_by_size or {}

    for folder in include_dirs:
        it = sorted(folder.rglob("*")) if recursive else sorted(folder.iterdir())
        for p in it:
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS and not _is_excluded(p, folder, patterns)):
                continue
            sz = p.stat().st_size if (dedupe or name_sizes or existing_by_size) else 0
            if name_sizes and (p.name.lower(), sz) in name_sizes:
                continue
            cur_h: str | None = None
            if sz in existing_by_size:
                if sz not in existing_hashes_by_size:
                    existing_hashes_by_size[sz] = {
                        _sha256_file(ep) for ep in existing_by_size[sz] if ep.exists()
                    }
                if existing_hashes_by_size[sz]:
                    cur_h = _sha256_file(p)
                    if cur_h in existing_hashes_by_size[sz]:
                        continue
            if dedupe:
                candidates = by_size.setdefault(sz, [])
                if candidates:
                    for prev in candidates:
                        seen_hashes.add(_sha256_file(prev))
                    cur_h = cur_h or _sha256_file(p)
                    if cur_h in seen_hashes:
                        continue
                    seen_hashes.add(cur_h)
                candidates.append(p)
            photos.append(p)
    return photos


INDEX_MAGIC = b"WPFS"


def write_index_bin(out_path: Path, photo_ids: list[int], emb_matrix: np.ndarray) -> None:
    num_faces = len(photo_ids)
    dim = int(emb_matrix.shape[1]) if emb_matrix.ndim == 2 and num_faces > 0 else 512
    f16 = np.asarray(emb_matrix, dtype="<f2")
    if num_faces > 0:
        assert f16.shape == (num_faces, dim)
    ids_arr = np.asarray(photo_ids, dtype="<u4")
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<4sIII", INDEX_MAGIC, 1, num_faces, dim))
        if num_faces > 0:
            fh.write(ids_arr.tobytes())
            fh.write(f16.tobytes())


def read_index_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    magic, version, num_faces, dim = struct.unpack_from("<4sIII", raw, 0)
    if magic != INDEX_MAGIC or version != 1:
        raise ValueError(f"Invalid index.bin header: {magic!r} v{version}")
    offset = 16
    ids = np.frombuffer(raw, dtype="<u4", count=num_faces, offset=offset).copy()
    offset += num_faces * 4
    emb = np.frombuffer(raw, dtype="<f2", count=num_faces * dim, offset=offset).reshape(num_faces, dim).astype(np.float32)
    return ids, emb


def scan_folder(
    source_root: Path,
    include_dirs: list[Path],
    model_dir: Path,
    out_dir: Path,
    det_thresh: float = 0.5,
    recursive: bool = False,
    exclude_patterns: list[str] | None = None,
    dedupe: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    det = SCRFDDetector(model_dir / "det_500m.onnx")
    rec = ArcFaceRecognizer(model_dir / "w600k_mbf.onnx")

    photos = find_photos(include_dirs, recursive=recursive, exclude_patterns=exclude_patterns, dedupe=dedupe)
    if not photos:
        raise RuntimeError(f"No photos found in {[str(d) for d in include_dirs]}")

    t0 = time.time()
    photo_records = []
    embeddings: list[np.ndarray] = []
    face_map: list[dict] = []

    for photo_id, path in enumerate(photos):
        img = load_image_bgr(path)
        h, w = img.shape[:2]
        bboxes, kpss = det.detect(img, det_thresh=det_thresh)

        faces_meta = []
        for f_idx in range(len(bboxes)):
            aligned = rec.align(img, kpss[f_idx])
            emb = rec.embed(aligned)
            emb_idx = len(embeddings)
            embeddings.append(emb)
            faces_meta.append(
                {
                    "face_idx": f_idx,
                    "embedding_idx": emb_idx,
                    "bbox": [round(float(x), 2) for x in bboxes[f_idx, :4]],
                    "score": round(float(bboxes[f_idx, 4]), 4),
                    "kps": [[round(float(x), 2) for x in pt] for pt in kpss[f_idx]],
                }
            )
            face_map.append({"embedding_idx": emb_idx, "photo_id": photo_id, "face_idx": f_idx})

        try:
            rel = path.relative_to(source_root).as_posix()
        except ValueError:
            rel = path.name
        photo_records.append(
            {
                "id": photo_id,
                "relative_path": rel,
                "full_path": str(path),
                "function_folder": rel.split("/")[0],
                "filename": path.name,
                "width": int(w),
                "height": int(h),
                "size_bytes": path.stat().st_size,
                "face_count": len(faces_meta),
                "faces": faces_meta,
            }
        )

    emb_matrix = (
        np.vstack(embeddings).astype(np.float32)
        if embeddings
        else np.zeros((0, 512), dtype=np.float32)
    )
    assert not np.isnan(emb_matrix).any(), "NaN in embeddings"
    if len(emb_matrix) > 0:
        norms = np.linalg.norm(emb_matrix, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4), f"Bad embedding norms: {norms.min()}..{norms.max()}"

    emb_matrix.tofile(out_dir / "embeddings.f32.bin")
    emb_matrix.astype("<f2").tofile(out_dir / "embeddings.f16.bin")
    write_index_bin(out_dir / "index.bin", [f["photo_id"] for f in face_map], emb_matrix)

    manifest = {
        "version": 1,
        "source_root": str(source_root),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "model": {"det": "det_500m.onnx", "rec": "w600k_mbf.onnx", "dim": 512, "det_thresh": det_thresh},
        "total_photos": len(photo_records),
        "photos_with_faces": sum(1 for p in photo_records if p["face_count"] > 0),
        "total_faces": len(face_map),
        "elapsed_sec": round(time.time() - t0, 2),
        "photos": photo_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "face_map.json").write_text(
        json.dumps({"dim": 512, "total_faces": len(face_map), "faces": face_map}, indent=2),
        encoding="utf-8",
    )
    return manifest


def find_append_candidates(
    include_dirs: list[Path],
    out_dir: Path,
    recursive: bool = False,
    exclude_patterns: list[str] | None = None,
) -> tuple[dict, list[dict], np.ndarray, list[Path]]:
    manifest_path = out_dir / "manifest.json"
    face_map_path = out_dir / "face_map.json"
    f32_path = out_dir / "embeddings.f32.bin"
    if not manifest_path.exists() or not face_map_path.exists():
        raise FileNotFoundError(f"Existing scan missing in {out_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    face_map = json.loads(face_map_path.read_text(encoding="utf-8"))["faces"]
    photo_records: list[dict] = manifest["photos"]
    emb_existing = (
        np.fromfile(f32_path, dtype=np.float32).reshape(-1, 512)
        if f32_path.exists() and f32_path.stat().st_size > 0
        else np.zeros((0, 512), dtype=np.float32)
    )

    skip_name_sizes = {(p["filename"].lower(), int(p["size_bytes"])) for p in photo_records}
    skip_existing_by_size: dict[int, list[Path]] = {}
    for p in photo_records:
        skip_existing_by_size.setdefault(int(p["size_bytes"]), []).append(Path(p["full_path"]))

    new_photos = find_photos(
        include_dirs,
        recursive=recursive,
        exclude_patterns=exclude_patterns,
        dedupe=True,
        skip_name_sizes=skip_name_sizes,
        skip_existing_by_size=skip_existing_by_size,
    )
    return manifest, face_map, emb_existing, new_photos


def scan_photos_append(
    source_root: Path,
    include_dirs: list[Path],
    model_dir: Path,
    out_dir: Path,
    det_thresh: float = 0.5,
    recursive: bool = False,
    exclude_patterns: list[str] | None = None,
    precomputed: tuple[dict, list[dict], np.ndarray, list[Path]] | None = None,
) -> tuple[dict, int]:
    manifest, face_map, emb_existing, new_photos = (
        precomputed
        if precomputed is not None
        else find_append_candidates(include_dirs, out_dir, recursive=recursive, exclude_patterns=exclude_patterns)
    )
    manifest_path = out_dir / "manifest.json"
    face_map_path = out_dir / "face_map.json"
    f32_path = out_dir / "embeddings.f32.bin"
    photo_records: list[dict] = manifest["photos"]
    if not new_photos:
        return manifest, 0

    ckpt_path = out_dir / "append_checkpoint.jsonl"
    done_by_path: dict[str, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done_by_path[rec["full_path"]] = rec
            except json.JSONDecodeError:
                continue

    det = None
    rec_model = None
    t0 = time.time()
    next_photo_id = (max(p["id"] for p in photo_records) + 1) if photo_records else 0
    next_emb_idx = len(emb_existing)
    new_embeddings: list[np.ndarray] = []

    with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
        for idx, path in enumerate(new_photos, start=1):
            key = str(path)
            cached = done_by_path.get(key)
            if cached is None:
                if det is None:
                    det = SCRFDDetector(model_dir / "det_500m.onnx")
                    rec_model = ArcFaceRecognizer(model_dir / "w600k_mbf.onnx")
                img = load_image_bgr(path)
                h, w = img.shape[:2]
                bboxes, kpss = det.detect(img, det_thresh=det_thresh)
                faces_raw = []
                for f_idx in range(len(bboxes)):
                    aligned = rec_model.align(img, kpss[f_idx])
                    emb = rec_model.embed(aligned)
                    faces_raw.append(
                        {
                            "face_idx": f_idx,
                            "bbox": [round(float(x), 2) for x in bboxes[f_idx, :4]],
                            "score": round(float(bboxes[f_idx, 4]), 4),
                            "kps": [[round(float(x), 2) for x in pt] for pt in kpss[f_idx]],
                            "emb": [float(x) for x in emb],
                        }
                    )
                try:
                    rel = path.relative_to(source_root).as_posix()
                except ValueError:
                    rel = path.name
                cached = {
                    "relative_path": rel,
                    "full_path": key,
                    "function_folder": rel.split("/")[0],
                    "filename": path.name,
                    "width": int(w),
                    "height": int(h),
                    "size_bytes": path.stat().st_size,
                    "faces_raw": faces_raw,
                }
                ckpt_fh.write(json.dumps(cached) + "\n")
                if idx % 50 == 0 or idx == len(new_photos):
                    ckpt_fh.flush()
                    print(f"SCANNED_APPEND {idx}/{len(new_photos)} new photos", flush=True)

            photo_id = next_photo_id
            next_photo_id += 1
            faces_meta = []
            for f in cached["faces_raw"]:
                emb_arr = np.asarray(f["emb"], dtype=np.float32)
                new_embeddings.append(emb_arr)
                emb_idx = next_emb_idx
                next_emb_idx += 1
                faces_meta.append(
                    {
                        "face_idx": f["face_idx"],
                        "embedding_idx": emb_idx,
                        "bbox": f["bbox"],
                        "score": f["score"],
                        "kps": f["kps"],
                    }
                )
                face_map.append({"embedding_idx": emb_idx, "photo_id": photo_id, "face_idx": f["face_idx"]})

            photo_records.append(
                {
                    "id": photo_id,
                    "relative_path": cached["relative_path"],
                    "full_path": cached["full_path"],
                    "function_folder": cached["function_folder"],
                    "filename": cached["filename"],
                    "width": cached["width"],
                    "height": cached["height"],
                    "size_bytes": cached["size_bytes"],
                    "face_count": len(faces_meta),
                    "faces": faces_meta,
                }
            )

    emb_added = (
        np.vstack(new_embeddings).astype(np.float32)
        if new_embeddings
        else np.zeros((0, 512), dtype=np.float32)
    )
    emb_matrix = np.vstack([emb_existing, emb_added]) if len(emb_existing) or len(emb_added) else np.zeros((0, 512), dtype=np.float32)
    assert not np.isnan(emb_matrix).any(), "NaN in embeddings"
    if len(emb_matrix) > 0:
        norms = np.linalg.norm(emb_matrix, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4), f"Bad embedding norms: {norms.min()}..{norms.max()}"

    emb_matrix.tofile(f32_path)
    emb_matrix.astype("<f2").tofile(out_dir / "embeddings.f16.bin")
    write_index_bin(out_dir / "index.bin", [f["photo_id"] for f in face_map], emb_matrix)

    manifest["scanned_at"] = datetime.now(timezone.utc).isoformat()
    manifest["total_photos"] = len(photo_records)
    manifest["photos_with_faces"] = sum(1 for p in photo_records if p["face_count"] > 0)
    manifest["total_faces"] = len(face_map)
    manifest["elapsed_sec"] = round(float(manifest.get("elapsed_sec", 0)) + (time.time() - t0), 2)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    face_map_path.write_text(
        json.dumps({"dim": 512, "total_faces": len(face_map), "faces": face_map}, indent=2),
        encoding="utf-8",
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    return manifest, len(new_photos)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--include-dirs", nargs="+", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--det-thresh", type=float, default=0.5)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--exclude-dirs", nargs="*", default=[])
    parser.add_argument("--dedupe", action="store_true")
    args = parser.parse_args()

    try:
        manifest = scan_folder(
            source_root=Path(args.source_root),
            include_dirs=[Path(d) for d in args.include_dirs],
            model_dir=Path(args.model_dir),
            out_dir=Path(args.out_dir),
            det_thresh=args.det_thresh,
            recursive=args.recursive,
            exclude_patterns=args.exclude_dirs,
            dedupe=args.dedupe,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"SCANNED photos={manifest['total_photos']} with_faces={manifest['photos_with_faces']} "
        f"total_faces={manifest['total_faces']} elapsed={manifest['elapsed_sec']}s out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
