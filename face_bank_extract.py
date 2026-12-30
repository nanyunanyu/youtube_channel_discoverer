"""Video face tracking, Intel 0095 / SFace embeddings, and outfit + background appearance descriptors.

Zero external dependencies beyond stdlib + OpenCV + NumPy (+ OpenVINO when using intel0095).
Designed to run cleanly under face_dedup/.venv/bin/python as well as system python3 (with sface).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import math
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from . import WORKSPACE_DIR

MODELS_DIR = WORKSPACE_DIR / "face_dedup" / "models"
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
INTEL_MODEL = "face-reidentification-retail-0095.xml"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"
DEFAULT_RECOGNIZER = "intel0095"
RECOGNIZERS = ("intel0095", "sface")

MAX_TEMPLATES = 6
INTEL_FACE_SIZE = 128
INTEL_LANDMARKS = INTEL_FACE_SIZE * np.array(
    [
        (0.31556875, 0.4615741071428571),
        (0.6826229166666667, 0.4615741071428571),
        (0.5002625, 0.6405053571428571),
        (0.349471875, 0.8246919642857142),
        (0.6534364583333333, 0.8246919642857142),
    ]
)

OUTFIT_VEC_DIM = 24 * 12 + 16 * 16 + 12  # 556 dims (HSV 2D + Lab ab 2D + 2x2 Lab mean)
BG_VEC_DIM = 4 * (12 * 8) + 16 * 16 + 16  # 656 dims (2x2 grid HS + Lab ab + 16-bin edge orient)


def file_digest(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class FaceObservation:
    time: float
    bbox: tuple[float, float, float, float]  # (x, y, w, h) in resized frame
    quality: float
    vector: Optional[np.ndarray]
    outfit_vec: Optional[np.ndarray] = None
    outfit_conf: float = 0.0
    bg_vec: Optional[np.ndarray] = None
    bg_conf: float = 0.0
    face_crop: Optional[np.ndarray] = None
    scene_thumb: Optional[np.ndarray] = None


@dataclass
class FaceTrack:
    observations: list[FaceObservation] = field(default_factory=list)
    templates: list[FaceObservation] = field(default_factory=list)

    def add(self, obs: FaceObservation) -> None:
        self.observations.append(obs)
        if obs.vector is None:
            return
        nearby = next(
            (i for i, item in enumerate(self.templates) if abs(item.time - obs.time) < 0.45),
            None,
        )
        if nearby is not None:
            if self.templates[nearby].quality >= obs.quality:
                return
            del self.templates[nearby]
        self.templates.append(obs)
        self.templates.sort(key=lambda item: (-item.quality, item.time))
        del self.templates[MAX_TEMPLATES:]

    def aggregate_outfit(self) -> tuple[Optional[np.ndarray], float]:
        vecs = [o.outfit_vec for o in (self.templates or self.observations) if o.outfit_vec is not None and o.outfit_conf >= 0.15]
        confs = [o.outfit_conf for o in (self.templates or self.observations) if o.outfit_vec is not None and o.outfit_conf >= 0.15]
        if not vecs:
            return None, 0.0
        med = np.median(np.stack(vecs, axis=0), axis=0).astype("<f4")
        norm = float(np.linalg.norm(med))
        if not math.isfinite(norm) or norm <= 1e-8:
            return None, 0.0
        return (med / norm).astype("<f4"), float(np.median(confs))

    def aggregate_background(self) -> tuple[Optional[np.ndarray], float]:
        vecs = [o.bg_vec for o in (self.templates or self.observations) if o.bg_vec is not None and o.bg_conf >= 0.10]
        confs = [o.bg_conf for o in (self.templates or self.observations) if o.bg_vec is not None and o.bg_conf >= 0.10]
        if not vecs:
            return None, 0.0
        med = np.median(np.stack(vecs, axis=0), axis=0).astype("<f4")
        norm = float(np.linalg.norm(med))
        if not math.isfinite(norm) or norm <= 1e-8:
            return None, 0.0
        return (med / norm).astype("<f4"), float(np.median(confs))

    def best_observation(self) -> Optional[FaceObservation]:
        if self.templates:
            return self.templates[0]
        return self.observations[0] if self.observations else None


@dataclass
class ClipExtraction:
    tracks: list[FaceTrack]
    sample_step: float
    duration: float


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    shared = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return shared / max(aw * ah + bw * bh - shared, 1.0)


def _link_tracks(active: list[FaceTrack], observations: list[FaceObservation]) -> list[FaceTrack]:
    edges: list[tuple[float, int, int]] = []
    for ti, track in enumerate(active):
        last = track.observations[-1]
        rep = last.vector if last.vector is not None else (track.templates[0].vector if track.templates else None)
        for oi, obs in enumerate(observations):
            spatial = _bbox_iou(last.bbox, obs.bbox)
            if spatial < 0.16:
                continue
            sim = None
            if rep is not None and obs.vector is not None:
                sim = float(rep @ obs.vector)
                if sim < 0.35:
                    continue
            score = spatial + (0.35 * sim if sim is not None else 0.0)
            edges.append((score, ti, oi))

    used_t: set[int] = set()
    used_o: set[int] = set()
    for _score, ti, oi in sorted(edges, reverse=True):
        if ti in used_t or oi in used_o:
            continue
        active[ti].add(observations[oi])
        used_t.add(ti)
        used_o.add(oi)

    started: list[FaceTrack] = []
    for oi, obs in enumerate(observations):
        if oi not in used_o:
            t = FaceTrack()
            t.add(obs)
            started.append(t)
    return started


def extract_outfit_descriptor(
    frame: np.ndarray,
    face_bbox: tuple[float, float, float, float],
    all_face_bboxes: Sequence[tuple[float, float, float, float]],
    *,
    bottom_mask_ratio: float = 0.18,
) -> tuple[Optional[np.ndarray], float]:
    """Extract L2-normalized HSV+Lab torso clothing descriptor below a person's face."""
    h, w = frame.shape[:2]
    fx, fy, fw, fh = face_bbox
    sub_y_limit = int(round(h * (1.0 - bottom_mask_ratio)))

    x0 = max(0, int(round(fx - 0.55 * fw)))
    x1 = min(w, int(round(fx + 1.55 * fw)))
    y0 = max(0, int(round(fy + 1.15 * fh)))
    y1 = min(sub_y_limit, int(round(fy + 2.75 * fh)))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, 0.0

    roi = frame[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    mask = np.full((rh, rw), 255, dtype=np.uint8)
    # Exclude other people's faces/shoulders overlapping this torso crop
    for ox, oy, ow, oh in all_face_bboxes:
        if abs(ox - fx) < 1.0 and abs(oy - fy) < 1.0 and abs(ow - fw) < 1.0:
            continue
        ex0 = max(0, int(round(ox - 0.35 * ow)) - x0)
        ex1 = min(rw, int(round(ox + 1.35 * ow)) - x0)
        ey0 = max(0, int(round(oy - 0.20 * oh)) - y0)
        ey1 = min(rh, int(round(oy + 2.20 * oh)) - y0)
        if ex1 > ex0 and ey1 > ey0:
            mask[ey0:ey1, ex0:ex1] = 0

    visible_ratio = float(np.mean(mask > 0))
    if visible_ratio < 0.20 or int(np.count_nonzero(mask)) < 160:
        return None, visible_ratio

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    h_hs = cv2.calcHist([hsv], [0, 1], mask, [24, 12], [0, 180, 0, 256]).ravel().astype(np.float32)
    h_hs /= max(1e-6, float(h_hs.sum()))

    h_ab = cv2.calcHist([lab], [1, 2], mask, [16, 16], [0, 256, 0, 256]).ravel().astype(np.float32)
    h_ab /= max(1e-6, float(h_ab.sum()))

    # Coarse 2x2 Lab mean (captures upper/lower color blocks like jacket + inner tee)
    means: list[float] = []
    mh, mw = rh // 2, rw // 2
    for gy in (0, 1):
        for gx in (0, 1):
            sub_lab = lab[gy * mh : (gy + 1) * mh if gy == 0 else rh, gx * mw : (gx + 1) * mw if gx == 0 else rw]
            sub_m = mask[gy * mh : (gy + 1) * mh if gy == 0 else rh, gx * mw : (gx + 1) * mw if gx == 0 else rw]
            if int(np.count_nonzero(sub_m)) >= 16:
                mvals = cv2.mean(sub_lab, mask=sub_m)[:3]
                means.extend([mvals[0] / 255.0 * 0.25, (mvals[1] - 128.0) / 128.0 * 0.4, (mvals[2] - 128.0) / 128.0 * 0.4])
            else:
                means.extend([0.0, 0.0, 0.0])

    # Weight histograms & spatial color harmoniously
    vec = np.concatenate([h_hs * 1.1, h_ab * 1.1, np.array(means, dtype=np.float32) * 0.6]).astype("<f4")
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-8:
        return None, 0.0
    return (vec / norm).astype("<f4"), round(visible_ratio, 3)


def extract_background_descriptor(
    frame: np.ndarray,
    all_face_bboxes: Sequence[tuple[float, float, float, float]],
    *,
    bottom_mask_ratio: float = 0.18,
) -> tuple[Optional[np.ndarray], float]:
    """Extract L2-normalized background scene descriptor after masking out all people & subtitles."""
    h, w = frame.shape[:2]
    sub_y_limit = max(16, int(round(h * (1.0 - bottom_mask_ratio))))
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[sub_y_limit:, :] = 0

    for fx, fy, fw, fh in all_face_bboxes:
        x0 = max(0, int(round(fx - 0.90 * fw)))
        x1 = min(w, int(round(fx + 1.90 * fw)))
        y0 = max(0, int(round(fy - 0.50 * fh)))
        y1 = min(h, int(round(fy + 3.60 * fh)))
        mask[y0:y1, x0:x1] = 0

    bg_ratio = float(np.mean(mask[:sub_y_limit, :] > 0))
    if bg_ratio < 0.08 or int(np.count_nonzero(mask)) < 400:
        return None, round(bg_ratio, 3)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2x2 spatial grid HS histograms (distinguishes background layout & colors)
    grid_parts: list[np.ndarray] = []
    mh, mw = sub_y_limit // 2, w // 2
    for gy in (0, 1):
        for gx in (0, 1):
            y_s, y_e = (0, mh) if gy == 0 else (mh, sub_y_limit)
            x_s, x_e = (0, mw) if gx == 0 else (mw, w)
            sub_hsv = hsv[y_s:y_e, x_s:x_e]
            sub_m = mask[y_s:y_e, x_s:x_e]
            if int(np.count_nonzero(sub_m)) >= 64:
                gh = cv2.calcHist([sub_hsv], [0, 1], sub_m, [12, 8], [0, 180, 0, 256]).ravel().astype(np.float32)
                gh /= max(1e-6, float(gh.sum()))
            else:
                gh = np.zeros(12 * 8, dtype=np.float32)
            grid_parts.append(gh * 0.65)

    h_ab = cv2.calcHist([lab], [1, 2], mask, [16, 16], [0, 256, 0, 256]).ravel().astype(np.float32)
    h_ab /= max(1e-6, float(h_ab.sum()))

    # Background edge orientation histogram (16 bins, captures walls/shelves/outdoor foliage texture)
    gx_img = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_img = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx_img, gy_img, angleInDegrees=True)
    valid = (mask > 0) & (mag > 18.0)
    if int(np.count_nonzero(valid)) >= 64:
        bins = np.floor((ang[valid] % 180.0) / (180.0 / 16.0)).astype(np.int32)
        bins = np.clip(bins, 0, 15)
        orient = np.bincount(bins, weights=mag[valid], minlength=16).astype(np.float32)
        orient /= max(1e-6, float(orient.sum()))
    else:
        orient = np.zeros(16, dtype=np.float32)

    vec = np.concatenate([*grid_parts, h_ab * 1.1, orient * 0.55]).astype("<f4")
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-8:
        return None, round(bg_ratio, 3)
    return (vec / norm).astype("<f4"), round(bg_ratio, 3)


def _crop_face_thumb(frame: np.ndarray, bbox: tuple[float, float, float, float], size: int = 160) -> np.ndarray:
    h, w = frame.shape[:2]
    fx, fy, fw, fh = bbox
    pad_x, pad_y = fw * 0.30, fh * 0.30
    x0 = max(0, int(round(fx - pad_x)))
    y0 = max(0, int(round(fy - pad_y)))
    x1 = min(w, int(round(fx + fw + pad_x)))
    y1 = min(h, int(round(fy + fh + pad_y)))
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return cv2.resize(frame, (size, size))
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def _make_scene_thumb(frame: np.ndarray, bbox: tuple[float, float, float, float], max_width: int = 384) -> np.ndarray:
    img = frame.copy()
    fx, fy, fw, fh = bbox
    cv2.rectangle(img, (int(fx), int(fy)), (int(fx + fw), int(fy + fh)), (60, 220, 120), 2)
    h, w = img.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * max_width / float(w))))
        img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
    return img


class IntelFaceRecognizer:
    def __init__(self, model_path: Path):
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeError("Intel 0095 需要 OpenVINO（请使用 face_dedup/.venv/bin/python）") from exc
        self.runtime_version = ov.__version__
        self.compiled = ov.Core().compile_model(str(model_path), "CPU")
        self.output = self.compiled.output(0)

    def alignCrop(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
        x, y = face[4:14].reshape(5, 2).T
        ones, zeros = np.ones(5), np.zeros(5)
        system = np.column_stack([np.r_[x, y], np.r_[-y, x], np.r_[ones, zeros], np.r_[zeros, ones]])
        sx, sy, tx, ty = np.linalg.lstsq(system, INTEL_LANDMARKS.T.reshape(-1), rcond=None)[0]
        warp = np.array([[sx, -sy, tx], [sy, sx, ty]])
        return cv2.warpAffine(frame, warp, (INTEL_FACE_SIZE, INTEL_FACE_SIZE))

    def feature(self, aligned: np.ndarray) -> np.ndarray:
        image = np.ascontiguousarray(aligned.transpose(2, 0, 1)[None, :], dtype=np.float32)
        return self.compiled([image])[self.output]


class ClipFaceExtractor:
    """Extract foreground face tracks (with Intel 0095 / SFace vectors) + outfit/bg descriptors."""

    def __init__(
        self,
        *,
        models_dir: Path = MODELS_DIR,
        sample_fps: float = 4.0,
        max_side: int = 960,
        recognizer: str = DEFAULT_RECOGNIZER,
        face_score_thresh: float = 0.72,
        min_face_height_ratio: float = 0.06,
        rel_max_face_ratio: float = 0.30,
    ) -> None:
        det_path = Path(models_dir) / YUNET_MODEL
        if not det_path.is_file():
            raise FileNotFoundError(f"找不到 YuNet 模型: {det_path}")
        if recognizer == "intel0095":
            rec_path = Path(models_dir) / INTEL_MODEL
            fps_paths = (det_path, rec_path, rec_path.with_suffix(".bin"))
            fingerprints = ":".join(file_digest(p) for p in fps_paths)
            self.recognizer = IntelFaceRecognizer(rec_path)
            runtime = f"{cv2.__version__}:{self.recognizer.runtime_version}"
        elif recognizer == "sface":
            rec_path = Path(models_dir) / SFACE_MODEL
            fingerprints = ":".join(file_digest(p) for p in (det_path, rec_path))
            self.recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")
            runtime = cv2.__version__
        else:
            raise ValueError(f"未知识别模型: {recognizer}")

        recipe = f"facebank-yunet-{recognizer}:v1:{runtime}:{sample_fps}:{max_side}:{fingerprints}"
        self.version = f"yunet-{recognizer}-v1-" + sha256(recipe.encode()).hexdigest()[:16]
        self.detector = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), float(face_score_thresh), 0.3)
        self.sample_fps = float(sample_fps)
        self.max_side = int(max_side)
        self.min_face_height_ratio = float(min_face_height_ratio)
        self.rel_max_face_ratio = float(rel_max_face_ratio)

    def extract_frame(self, frame: np.ndarray, timestamp: float) -> list[FaceObservation]:
        h, w = frame.shape[:2]
        ratio = min(1.0, self.max_side / float(max(h, w)))
        if ratio < 1.0:
            frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
        fh_img, fw_img = frame.shape[:2]
        self.detector.setInputSize((fw_img, fh_img))
        _ok, raw_faces = self.detector.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        parsed: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []
        for f in raw_faces:
            x, y, bw, bh = map(float, f[:4])
            left, top = max(0.0, x), max(0.0, y)
            right, bottom = min(float(fw_img), x + bw), min(float(fh_img), y + bh)
            cw, ch = right - left, bottom - top
            if min(cw, ch) < 18.0:
                continue
            parsed.append((f, (left, top, cw, ch)))
        if not parsed:
            return []

        # Foreground filter: keep primary subjects, suppress tiny background passersby/audience
        max_h = max(b[3] for _f, b in parsed)
        fg_items = [
            (f, b)
            for f, b in parsed
            if b[3] >= self.min_face_height_ratio * fh_img and b[3] >= self.rel_max_face_ratio * max_h
        ]
        if not fg_items:
            return []

        all_boxes = [b for _f, b in parsed]
        bg_vec, bg_conf = extract_background_descriptor(frame, all_boxes)

        obs_list: list[FaceObservation] = []
        for face_row, bbox in fg_items:
            vector = None
            quality = 0.0
            face_crop = None
            scene_thumb = None
            if min(bbox[2:]) >= 34.0:
                aligned = self.recognizer.alignCrop(frame, face_row)
                gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
                if sharpness >= 22.0:
                    feat = self.recognizer.feature(aligned).reshape(-1).copy()
                    length = float(np.linalg.norm(feat))
                    if math.isfinite(length) and length > 0:
                        vector = (feat / length).astype("<f4")
                        quality = (
                            float(face_row[-1])
                            * min(1.0, sharpness / 220.0)
                            * min(1.0, min(bbox[2:]) / 100.0)
                        )
                        face_crop = _crop_face_thumb(frame, bbox)
                        scene_thumb = _make_scene_thumb(frame, bbox)
            outfit_vec, outfit_conf = extract_outfit_descriptor(frame, bbox, all_boxes)
            obs_list.append(
                FaceObservation(
                    time=timestamp,
                    bbox=bbox,
                    quality=quality,
                    vector=vector,
                    outfit_vec=outfit_vec,
                    outfit_conf=outfit_conf,
                    bg_vec=bg_vec,
                    bg_conf=bg_conf,
                    face_crop=face_crop,
                    scene_thumb=scene_thumb,
                )
            )
        return obs_list

    def run(self, video_path: Path) -> ClipExtraction:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"无法打开视频: {video_path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("视频帧率不可用")
            tracks: list[FaceTrack] = []
            active: list[FaceTrack] = []
            frame_idx = 0
            last_time = -1.0
            next_sample = 0.0
            period = 1.0 / self.sample_fps
            while cap.grab():
                frame_idx += 1
                pos = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                if not math.isfinite(pos) or pos <= last_time:
                    pos = (frame_idx - 1) / fps
                last_time = max(last_time, pos)
                if last_time + 0.5 / fps + 1e-7 < next_sample:
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                active = [t for t in active if last_time - t.observations[-1].time <= max(0.65, 2.2 * period)]
                started = _link_tracks(active, self.extract_frame(frame, last_time))
                active.extend(started)
                tracks.extend(started)
                next_sample = (math.floor((last_time + 0.5 / fps) / period) + 1) * period
            if frame_idx == 0:
                raise ValueError("视频没有可解码的帧")
            duration = max(0.1, last_time + 1.0 / fps)
            return ClipExtraction(tracks=tracks, sample_step=max(period, 1.0 / fps), duration=duration)
        finally:
            cap.release()
