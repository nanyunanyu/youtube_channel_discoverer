"""Reusable video visual QC core: cut detection, camera stability, and foreground face counting.

Designed for both remote continuous DASH fragments (in youtube_channel_discoverer)
and full local video/clip files during later slicing.
"""

from __future__ import annotations

import math
import statistics
import subprocess
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from . import WORKSPACE_DIR
from .semantic_qc import (
    SemanticAnalyzer,
    SemanticThresholds,
    aggregate_semantic_results,
    get_default_semantic_analyzer,
    semantic_models_available,
)

DEFAULT_YUNET_MODEL = WORKSPACE_DIR / "face_dedup" / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class VisualThresholds:
    decode_fps: float = 10.0
    max_width: int = 640
    bottom_mask_ratio: float = 0.18
    min_segment_sec: float = 5.0

    # Cut detection (hard cut + same-background jump-cut)
    hist_cut_thresh: float = 0.36
    hist_combo_thresh: float = 0.24
    mad_combo_thresh: float = 22.0
    mad_hard_thresh: float = 42.0
    jump_mad_mult: float = 3.2
    jump_mad_floor: float = 16.0
    jump_hist_thresh: float = 0.14
    jump_inlier_thresh: float = 0.35
    cut_merge_gap_sec: float = 0.25

    # Camera stability (allows subtle breathing / light desk vibration, blocks handheld / pan / zoom)
    min_static_score: float = 62.0
    max_drift_per_sec: float = 0.025  # 2.5% of frame diagonal per second
    max_jitter_rms: float = 0.0055  # 0.55% of diagonal per step acceleration
    max_zoom_per_sec: float = 0.045  # 4.5% scale change per second
    step_static_shift: float = 0.0045
    step_static_zoom: float = 0.008
    step_static_rot_deg: float = 0.35

    # Foreground face counting (YuNet)
    face_sample_fps: float = 2.0
    face_score_thresh: float = 0.68
    min_face_height_ratio: float = 0.06
    rel_max_face_ratio: float = 0.30
    conv_min_ge2_ratio: float = 0.60
    obj_min_eq1_ratio: float = 0.70
    obj_max_ge2_ratio: float = 0.0  # strict single-person only for object_interaction

    # Stricter clear-face rules for object_interaction (blocks tiny/blurry faces, corner PiPs, food pareidolia)
    obj_min_face_height_ratio: float = 0.11
    obj_max_face_height_ratio: float = 0.55
    obj_min_face_score: float = 0.88
    obj_min_face_sharpness: float = 90.0

    # Static avatar / frozen 2D/AI illustration filter (face-ROI temporal diff over ~0.5s)
    face_motion_gap_sec: float = 0.5
    min_face_motion_mad: float = 1.6
    min_face_active_ratio: float = 0.04
    face_motion_pixel_diff: float = 6.0
    min_face_motion_pairs: int = 3

    # Hard rejection toggles for split-screen, corner PiP, AI illustrations & empty-handed object_interaction
    fail_on_split_screen: bool = True
    fail_on_pip: bool = True
    fail_on_ai_illustration: bool = True
    fail_on_no_hand_object: bool = True
    semantic_sample_count: int = 5
    semantic_thresholds: SemanticThresholds = field(default_factory=SemanticThresholds)


@dataclass
class FaceBox:
    x: float
    y: float
    w: float
    h: float
    score: float
    is_foreground: bool


@dataclass
class StabilityMetrics:
    trackable_pairs: int
    step_shift_p90: float
    drift_per_sec: float
    jitter_rms: float
    zoom_per_sec: float
    rot_p90_deg: float
    static_ratio: float
    static_score: float
    is_static: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SegmentVisualResult:
    start_sec: float
    end_sec: float
    duration_sec: float
    stability: StabilityMetrics
    face_counts: list[int]
    face_p50: float
    ratio_eq0: float
    ratio_eq1: float
    ratio_ge2: float
    person_ok: bool
    person_note: str
    split_screen_suspected: bool
    passed: bool
    mid_frame_idx: int
    mid_faces: list[FaceBox] = field(default_factory=list)
    face_motion_mad: float = -1.0
    face_motion_active: float = -1.0
    static_avatar_suspected: bool = False
    pip_suspected: bool = False
    ai_frame_prob_max: float = -1.0
    ai_face_prob_max: float = -1.0
    ai_suspected_ratio: float = -1.0
    ai_illustration_suspected: bool = False
    hands_visible_ratio: float = -1.0
    hand_hold_prob_mean: float = -1.0
    person_hold_prob_mean: float = -1.0
    combined_hold_score_mean: float = -1.0
    holding_object_ratio: float = -1.0
    no_hand_object_suspected: bool = False
    coco_held_labels: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
            "stability": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in self.stability.as_dict().items()},
            "face_counts": self.face_counts,
            "face_p50": round(self.face_p50, 2),
            "ratio_eq0": round(self.ratio_eq0, 3),
            "ratio_eq1": round(self.ratio_eq1, 3),
            "ratio_ge2": round(self.ratio_ge2, 3),
            "person_ok": self.person_ok,
            "person_note": self.person_note,
            "split_screen_suspected": self.split_screen_suspected,
            "pip_suspected": self.pip_suspected,
            "face_motion_mad": round(self.face_motion_mad, 3),
            "face_motion_active": round(self.face_motion_active, 4),
            "static_avatar_suspected": self.static_avatar_suspected,
            "ai_frame_prob_max": round(self.ai_frame_prob_max, 3),
            "ai_face_prob_max": round(self.ai_face_prob_max, 3),
            "ai_suspected_ratio": round(self.ai_suspected_ratio, 3),
            "ai_illustration_suspected": self.ai_illustration_suspected,
            "hands_visible_ratio": round(self.hands_visible_ratio, 3),
            "hand_hold_prob_mean": round(self.hand_hold_prob_mean, 3),
            "person_hold_prob_mean": round(self.person_hold_prob_mean, 3),
            "combined_hold_score_mean": round(self.combined_hold_score_mean, 3),
            "holding_object_ratio": round(self.holding_object_ratio, 3),
            "no_hand_object_suspected": self.no_hand_object_suspected,
            "coco_held_labels": list(self.coco_held_labels),
            "passed": self.passed,
        }


@dataclass
class WindowVisualResult:
    start_offset_sec: float
    duration_sec: float
    frame_count: int
    cut_times: list[float]
    uncut_segments: list[SegmentVisualResult]
    clean_segments_count: int
    clean_seconds_total: float
    best_frame: Optional[np.ndarray] = None
    best_frame_label: str = ""
    best_frame_faces: list[FaceBox] = field(default_factory=list)
    best_frame_passed: bool = False


class YuNetDetector:
    """Thread-safe wrapper around OpenCV FaceDetectorYN using workspace YuNet ONNX."""

    def __init__(self, model_path: Path = DEFAULT_YUNET_MODEL, *, score_thresh: float = 0.68) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"找不到 YuNet 模型: {model_path}")
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), float(score_thresh), 0.3)

    def detect(self, frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        with self._lock:
            self._detector.setInputSize((w, h))
            _ok, faces = self._detector.detect(frame)
        if faces is None or len(faces) == 0:
            return []
        out: list[tuple[float, float, float, float, float]] = []
        for f in faces:
            x, y, bw, bh = map(float, f[:4])
            score = float(f[-1])
            left, top = max(0.0, x), max(0.0, y)
            right, bottom = min(float(w), x + bw), min(float(h), y + bh)
            cw, ch = right - left, bottom - top
            if cw >= 12.0 and ch >= 12.0:
                out.append((left, top, cw, ch, score))
        return out


def _crop_subtitle_strip(img: np.ndarray, bottom_mask_ratio: float) -> np.ndarray:
    h = img.shape[0]
    keep_h = max(16, int(round(h * (1.0 - max(0.0, min(0.45, bottom_mask_ratio))))))
    return img[:keep_h, :]


def _hsv_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def _build_motion_mask(
    shape_hw: tuple[int, int],
    *,
    bottom_mask_ratio: float = 0.18,
    face_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> np.ndarray:
    h, w = shape_hw
    mask = np.full((h, w), 255, dtype=np.uint8)
    keep_h = max(16, int(round(h * (1.0 - max(0.0, min(0.45, bottom_mask_ratio))))))
    mask[keep_h:, :] = 0
    for fx, fy, fw, fh in face_boxes:
        x0 = max(0, int(fx - 0.35 * fw))
        x1 = min(w, int(fx + 1.35 * fw))
        y0 = max(0, int(fy - 0.25 * fh))
        y1 = min(h, int(fy + 2.2 * fh))  # loosely exclude upper body / gesturing hands
        mask[y0:y1, x0:x1] = 0
    return mask


def _estimate_global_step(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    mask: np.ndarray,
) -> tuple[bool, float, float, float, float, float, int]:
    """Return (ok, dx, dy, scale, rot_deg, inlier_ratio, tracked_pts)."""
    pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=140,
        qualityLevel=0.015,
        minDistance=10,
        blockSize=5,
        mask=mask,
    )
    if pts is None or len(pts) < 12:
        return False, 0.0, 0.0, 1.0, 0.0, 0.0, 0
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if nxt is None or status is None:
        return False, 0.0, 0.0, 1.0, 0.0, 0.0, len(pts)
    good_prev = pts[status.ravel() == 1]
    good_curr = nxt[status.ravel() == 1]
    if len(good_prev) < 8:
        return False, 0.0, 0.0, 1.0, 0.0, 0.0, len(pts)
    mat, inliers = cv2.estimateAffinePartial2D(
        good_prev,
        good_curr,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=200,
    )
    if mat is None or inliers is None:
        return False, 0.0, 0.0, 1.0, 0.0, 0.0, len(pts)
    inlier_cnt = int(inliers.sum())
    inlier_ratio = inlier_cnt / float(len(pts))
    a, b, dx = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
    c, d, dy = float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])
    scale = math.hypot(a, c)
    rot_deg = math.degrees(math.atan2(c, a))
    # Guard against wild degenerate affine matrices
    if not (math.isfinite(scale) and 0.5 <= scale <= 2.0 and math.isfinite(dx) and math.isfinite(dy)):
        return False, 0.0, 0.0, 1.0, 0.0, 0.0, len(pts)
    return True, dx, dy, scale, rot_deg, inlier_ratio, len(pts)


def decode_fragment_frames(
    init_bytes: bytes,
    frag_bytes: bytes,
    *,
    fps: float = 10.0,
    max_width: int = 640,
) -> tuple[list[np.ndarray], list[float]]:
    """Decode a continuous MP4 init+fragment buffer at target fps into BGR frames + relative timestamps."""
    if not init_bytes or not frag_bytes:
        return [], []
    with tempfile.TemporaryDirectory(prefix="yt_vqc_") as tmpdir:
        src = Path(tmpdir) / "seg.mp4"
        src.write_bytes(init_bytes + frag_bytes)
        return decode_video_window(src, start_sec=0.0, duration_sec=0.0, fps=fps, max_width=max_width)


def decode_video_window(
    video_path: Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 0.0,
    fps: float = 10.0,
    max_width: int = 640,
) -> tuple[list[np.ndarray], list[float]]:
    """Decode a continuous window of a local video file via ffmpeg -> OpenCV at fixed fps."""
    with tempfile.TemporaryDirectory(prefix="yt_vqc_dec_") as tmpdir:
        out_mp4 = Path(tmpdir) / "win.mp4"
        cmd = ["ffmpeg", "-y"]
        if start_sec > 0:
            cmd.extend(["-ss", f"{start_sec:.3f}"])
        cmd.extend(["-i", str(video_path)])
        if duration_sec > 0:
            cmd.extend(["-t", f"{duration_sec:.3f}"])
        vf = f"fps={fps:.2f},scale='min({int(max_width)},iw)':-2"
        cmd.extend(
            [
                "-an",
                "-vf",
                vf,
                "-c:v",
                "mpeg4",
                "-q:v",
                "4",
                "-loglevel",
                "error",
                str(out_mp4),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode != 0 or not out_mp4.is_file():
            return [], []
        cap = cv2.VideoCapture(str(out_mp4))
        frames: list[np.ndarray] = []
        times: list[float] = []
        try:
            eff_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 10.0)
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames.append(frame)
                times.append(idx / eff_fps)
                idx += 1
        finally:
            cap.release()
        return frames, times


def detect_cuts(
    frames: Sequence[np.ndarray],
    times: Sequence[float],
    thresholds: VisualThresholds = VisualThresholds(),
) -> list[float]:
    """Detect hard cuts and same-background jump-cuts while masking bottom subtitle region."""
    n = len(frames)
    if n < 3:
        return []
    mads: list[float] = []
    hists: list[float] = []
    inliers: list[float] = []
    pt_counts: list[int] = []

    prev_crop = _crop_subtitle_strip(frames[0], thresholds.bottom_mask_ratio)
    prev_gray = cv2.cvtColor(prev_crop, cv2.COLOR_BGR2GRAY)
    prev_hist = _hsv_hist(prev_crop)
    full_mask = np.full(prev_gray.shape, 255, dtype=np.uint8)

    for i in range(1, n):
        curr_crop = _crop_subtitle_strip(frames[i], thresholds.bottom_mask_ratio)
        curr_gray = cv2.cvtColor(curr_crop, cv2.COLOR_BGR2GRAY)
        curr_hist = _hsv_hist(curr_crop)
        mad = float(cv2.absdiff(curr_gray, prev_gray).mean())
        hdist = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
        # Fast-path: clearly static frames cannot be jump-cuts; skip expensive optical flow
        if hdist < 0.08 and mad < 10.0:
            in_ratio, n_pts, ok = 1.0, 0, True
        else:
            ok, _dx, _dy, _s, _r, in_ratio, n_pts = _estimate_global_step(prev_gray, curr_gray, full_mask)
        mads.append(mad)
        hists.append(hdist)
        inliers.append(in_ratio if ok else 0.0)
        pt_counts.append(n_pts)
        prev_gray = curr_gray
        prev_hist = curr_hist

    med_mad = float(statistics.median(mads)) if mads else 0.0
    jump_mad_gate = max(thresholds.jump_mad_floor, thresholds.jump_mad_mult * max(1.0, med_mad))

    raw_cuts: list[float] = []
    for idx, (mad, hdist, in_ratio, n_pts) in enumerate(zip(mads, hists, inliers, pt_counts)):
        hard_cut = (
            hdist >= thresholds.hist_cut_thresh
            or (hdist >= thresholds.hist_combo_thresh and mad >= thresholds.mad_combo_thresh)
            or mad >= thresholds.mad_hard_thresh
        )
        jump_cut = (
            mad >= jump_mad_gate
            and (
                hdist >= thresholds.jump_hist_thresh
                or (n_pts >= 20 and in_ratio < thresholds.jump_inlier_thresh)
            )
        )
        if hard_cut or jump_cut:
            raw_cuts.append(float(times[idx + 1]))

    merged: list[float] = []
    for t in raw_cuts:
        if not merged or (t - merged[-1]) >= thresholds.cut_merge_gap_sec:
            merged.append(t)
    return merged


def split_uncut_ranges(
    times: Sequence[float],
    cut_times: Sequence[float],
    *,
    min_duration_sec: float = 5.0,
) -> list[tuple[int, int]]:
    """Return (start_idx, end_idx_exclusive) slices of continuous uncut frames >= min_duration_sec."""
    if len(times) < 2:
        return []
    cut_set = list(cut_times)
    ranges: list[tuple[int, int]] = []
    seg_start = 0
    cut_ptr = 0
    for i in range(1, len(times)):
        if cut_ptr < len(cut_set) and times[i] >= cut_set[cut_ptr] - 1e-6:
            if times[i - 1] - times[seg_start] >= min_duration_sec:
                ranges.append((seg_start, i))
            seg_start = i
            while cut_ptr < len(cut_set) and cut_set[cut_ptr] <= times[i] + 1e-6:
                cut_ptr += 1
    if times[-1] - times[seg_start] >= min_duration_sec:
        ranges.append((seg_start, len(times)))
    return ranges


def measure_camera_stability(
    frames: Sequence[np.ndarray],
    times: Sequence[float],
    *,
    face_boxes_by_idx: Optional[dict[int, list[tuple[float, float, float, float]]]] = None,
    thresholds: VisualThresholds = VisualThresholds(),
) -> StabilityMetrics:
    """Estimate background camera drift, jitter, and zoom via LK flow + RANSAC affine fit."""
    if len(frames) < 3:
        return StabilityMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 50.0, False)

    h, w = frames[0].shape[:2]
    diag = math.hypot(w, h)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    dxs: list[float] = []
    dys: list[float] = []
    step_shifts: list[float] = []
    zoom_rates: list[float] = []
    rots: list[float] = []
    dts: list[float] = []
    static_flags: list[bool] = []
    flat_static_pairs = 0

    for i in range(1, len(frames)):
        dt = max(1e-3, float(times[i] - times[i - 1]))
        boxes = (face_boxes_by_idx or {}).get(i - 1, ())
        mask = _build_motion_mask((h, w), bottom_mask_ratio=thresholds.bottom_mask_ratio, face_boxes=boxes)
        ok, dx, dy, scale, rot_deg, _in_r, _npts = _estimate_global_step(grays[i - 1], grays[i], mask)
        if not ok and boxes:
            # Close-up shots: retry masking only bottom subtitle strip
            mask_sub = _build_motion_mask((h, w), bottom_mask_ratio=thresholds.bottom_mask_ratio)
            ok, dx, dy, scale, rot_deg, _in_r, _npts = _estimate_global_step(grays[i - 1], grays[i], mask_sub)
        if not ok:
            # Degenerate flat wall check
            crop_diff = float(cv2.absdiff(
                _crop_subtitle_strip(grays[i], thresholds.bottom_mask_ratio),
                _crop_subtitle_strip(grays[i - 1], thresholds.bottom_mask_ratio),
            ).mean())
            if crop_diff < 2.5:
                flat_static_pairs += 1
            continue
        nx, ny = dx / diag, dy / diag
        shift = math.hypot(nx, ny)
        zoom_delta = abs(scale - 1.0)
        dxs.append(nx)
        dys.append(ny)
        dts.append(dt)
        step_shifts.append(shift)
        zoom_rates.append(zoom_delta / dt)
        rots.append(abs(rot_deg))
        static_flags.append(
            shift <= thresholds.step_static_shift
            and zoom_delta <= thresholds.step_static_zoom
            and abs(rot_deg) <= thresholds.step_static_rot_deg
        )

    trackable = len(step_shifts)
    if trackable == 0:
        if flat_static_pairs >= max(2, len(frames) // 2):
            return StabilityMetrics(flat_static_pairs, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 90.0, True)
        return StabilityMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 40.0, False)

    # Cumulative drift measured over ~1.0s sliding windows (catches slow smooth pans)
    cum_x = [0.0]
    cum_y = [0.0]
    cum_t = [0.0]
    for dx, dy, dt in zip(dxs, dys, dts):
        cum_x.append(cum_x[-1] + dx)
        cum_y.append(cum_y[-1] + dy)
        cum_t.append(cum_t[-1] + dt)
    window_drifts: list[float] = []
    j = 0
    for i in range(1, len(cum_t)):
        while j + 1 < i and (cum_t[i] - cum_t[j + 1]) >= 1.0:
            j += 1
        span = cum_t[i] - cum_t[j]
        if span >= 0.8:
            window_drifts.append(math.hypot(cum_x[i] - cum_x[j], cum_y[i] - cum_y[j]) / span)
    drift_per_sec = max(window_drifts) if window_drifts else (math.hypot(cum_x[-1], cum_y[-1]) / max(1e-3, cum_t[-1]))

    # High-frequency jitter = second derivative of translation (RMS)
    accels: list[float] = []
    for i in range(1, len(dxs)):
        accels.append(math.hypot(dxs[i] - dxs[i - 1], dys[i] - dys[i - 1]))
    jitter_rms = math.sqrt(sum(a * a for a in accels) / len(accels)) if accels else 0.0

    shift_p90 = float(np.percentile(step_shifts, 90))
    zoom_p90 = float(np.percentile(zoom_rates, 90))
    rot_p90 = float(np.percentile(rots, 90))
    static_ratio = sum(1 for f in static_flags if f) / float(len(static_flags))

    # Composite 0-100 stability score (tripod ~90+, slight desk bump ~65-85, handheld/pan <60)
    drift_pen = min(45.0, (drift_per_sec / max(1e-5, thresholds.max_drift_per_sec)) * 24.0)
    jitter_pen = min(35.0, (jitter_rms / max(1e-5, thresholds.max_jitter_rms)) * 20.0)
    zoom_pen = min(20.0, (zoom_p90 / max(1e-5, thresholds.max_zoom_per_sec)) * 12.0)
    static_score = max(0.0, min(100.0, 100.0 - drift_pen - jitter_pen - zoom_pen + (static_ratio - 0.85) * 20.0))

    is_static = (
        static_score >= thresholds.min_static_score
        and drift_per_sec <= thresholds.max_drift_per_sec
        and jitter_rms <= thresholds.max_jitter_rms
        and zoom_p90 <= thresholds.max_zoom_per_sec
    )
    return StabilityMetrics(
        trackable_pairs=trackable,
        step_shift_p90=round(shift_p90, 5),
        drift_per_sec=round(drift_per_sec, 5),
        jitter_rms=round(jitter_rms, 5),
        zoom_per_sec=round(zoom_p90, 5),
        rot_p90_deg=round(rot_p90, 3),
        static_ratio=round(static_ratio, 3),
        static_score=round(static_score, 1),
        is_static=is_static,
    )


def count_foreground_faces(
    frame: np.ndarray,
    detector: YuNetDetector,
    *,
    min_face_height_ratio: float = 0.06,
    max_face_height_ratio: float = 1.0,
    min_face_score: float = 0.0,
    min_face_sharpness: float = 0.0,
    rel_max_face_ratio: float = 0.30,
) -> list[FaceBox]:
    """Run YuNet and mark foreground participants vs tiny/blurry/oversized false detections."""
    h = float(frame.shape[0])
    raw = detector.detect(frame)
    if not raw:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if min_face_sharpness > 0 else None
    max_h = max(box[3] for box in raw)
    out: list[FaceBox] = []
    for x, y, w, fh, score in raw:
        h_ratio = fh / max(1.0, h)
        is_fg = (
            (h_ratio >= min_face_height_ratio)
            and (h_ratio <= max_face_height_ratio)
            and (fh >= rel_max_face_ratio * max_h)
            and (score >= min_face_score)
        )
        if is_fg and gray is not None:
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(gray.shape[1], int(round(x + w))), min(gray.shape[0], int(round(y + fh)))
            roi = gray[y0:y1, x0:x1]
            if roi.size < 16 or float(cv2.Laplacian(roi, cv2.CV_32F).var()) < min_face_sharpness:
                is_fg = False
        out.append(FaceBox(x=x, y=y, w=w, h=fh, score=score, is_foreground=is_fg))
    return out


def detect_split_screen(frames: Sequence[np.ndarray]) -> bool:
    """Detect persistent pixel-locked vertical/horizontal digital split seams (35%-65% region).

    Requires all three signals to curb false positives from background pillars/doorframes:
    1) strong column/row mean gradient vs scene median gradient,
    2) high edge continuity along the line (>=78% of pixels have gradient > 12),
    3) exact seam position stays pixel-locked (<=2px drift) across >=60% of sampled frames.
    """
    if not frames:
        return False
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, num=min(5, len(frames)), dtype=int)]
    vert_positions: list[int] = []
    horiz_positions: list[int] = []

    for frame in picks:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        if w < 64 or h < 64:
            continue
        gx = np.abs(np.diff(gray, axis=1))
        gy = np.abs(np.diff(gray, axis=0))

        # Check vertical seams within 35%-65% width (handles 50/50 and ~40/60 layouts)
        x0, x1 = int(w * 0.35), int(w * 0.65)
        band_x = gx[:, x0:x1]
        bg_x = float(np.median(gx[:, max(0, w // 4) : min(w - 1, 3 * w // 4)]))
        if band_x.size:
            col_means = band_x.mean(axis=0)
            best_rel_x = int(np.argmax(col_means))
            peak_x = float(col_means[best_rel_x])
            cont_x = float(np.mean(band_x[:, best_rel_x] > 12.0))
            if peak_x > 24.0 and peak_x > 5.5 * max(1.0, bg_x) and cont_x >= 0.78:
                vert_positions.append(x0 + best_rel_x)

        # Check horizontal seams within 35%-65% height
        y0, y1 = int(h * 0.35), int(h * 0.65)
        band_y = gy[y0:y1, :]
        bg_y = float(np.median(gy[max(0, h // 4) : min(h - 1, 3 * h // 4), :]))
        if band_y.size:
            row_means = band_y.mean(axis=1)
            best_rel_y = int(np.argmax(row_means))
            peak_y = float(row_means[best_rel_y])
            cont_y = float(np.mean(band_y[best_rel_y, :] > 12.0))
            if peak_y > 24.0 and peak_y > 5.5 * max(1.0, bg_y) and cont_y >= 0.78:
                horiz_positions.append(y0 + best_rel_y)

    need = max(2, math.ceil(len(picks) * 0.6))

    def _has_locked_cluster(positions: list[int]) -> bool:
        if len(positions) < need:
            return False
        for anchor in positions:
            if sum(1 for p in positions if abs(p - anchor) <= 2) >= need:
                return True
        return False

    return _has_locked_cluster(vert_positions) or _has_locked_cluster(horiz_positions)


def detect_pip_overlay(
    frames: Sequence[np.ndarray],
    fg_boxes_by_idx: dict[int, list[tuple[float, float, float, float]]],
) -> bool:
    """Detect a persistent pixel-locked rectangular Picture-in-Picture (PiP) overlay box.

    Checks whether a foreground face sits inside a smaller rectangular inset near a frame
    corner/edge bordered by >= 2 orthogonal sharp pixel-locked lines (strong mean gradient,
    >= 72% edge continuity, consistent across >= 60% of sampled frames).
    """
    if len(frames) < 2:
        return False
    all_fg = [box for boxes in fg_boxes_by_idx.values() for box in boxes]
    if not all_fg:
        return False

    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, num=min(5, len(frames)), dtype=int)]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in picks]
    h, w = grays[0].shape
    if w < 120 or h < 90:
        return False

    med = np.median(np.stack(grays, axis=0), axis=0)
    gx_med = np.abs(np.diff(med, axis=1))
    gy_med = np.abs(np.diff(med, axis=0))
    need = max(2, math.ceil(len(grays) * 0.6))

    def _edge_locked_x(x_pos: int, y0: int, y1: int) -> bool:
        if x_pos < 2 or x_pos >= w - 2 or y1 - y0 < 30:
            return False
        seg_med = gx_med[y0:y1, x_pos]
        if float(np.mean(seg_med)) < 16.0 or float(np.mean(seg_med > 10.0)) < 0.72:
            return False
        hits = 0
        for g in grays:
            gx = np.abs(np.diff(g[y0:y1, max(0, x_pos - 2) : min(w - 1, x_pos + 3)], axis=1))
            if gx.size and float(np.max(np.mean(gx, axis=0))) >= 14.0:
                col_idx = int(np.argmax(np.mean(gx, axis=0)))
                if float(np.mean(gx[:, col_idx] > 10.0)) >= 0.68:
                    hits += 1
        return hits >= need

    def _edge_locked_y(y_pos: int, x0: int, x1: int) -> bool:
        if y_pos < 2 or y_pos >= h - 2 or x1 - x0 < 30:
            return False
        seg_med = gy_med[y_pos, x0:x1]
        if float(np.mean(seg_med)) < 16.0 or float(np.mean(seg_med > 10.0)) < 0.72:
            return False
        hits = 0
        for g in grays:
            gy = np.abs(np.diff(g[max(0, y_pos - 2) : min(h - 1, y_pos + 3), x0:x1], axis=0))
            if gy.size and float(np.max(np.mean(gy, axis=1))) >= 14.0:
                row_idx = int(np.argmax(np.mean(gy, axis=1)))
                if float(np.mean(gy[row_idx, :] > 10.0)) >= 0.68:
                    hits += 1
        return hits >= need

    centers: list[tuple[float, float, float, float]] = []
    for bx, by, bw, bh in all_fg:
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        if not any(abs(cx - ec[0]) < 24 and abs(cy - ec[1]) < 24 for ec in centers):
            centers.append((cx, cy, bw, bh))

    min_box_w, max_box_w = int(w * 0.14), int(w * 0.50)
    min_box_h, max_box_h = int(h * 0.16), int(h * 0.58)
    edge_margin_x, edge_margin_y = int(w * 0.08), int(h * 0.10)

    for cx, cy, bw, bh in centers:
        in_left = cx < w * 0.42
        in_right = cx > w * 0.58
        in_top = cy < h * 0.48
        in_bottom = cy > h * 0.52
        if not ((in_left or in_right) and (in_top or in_bottom)):
            continue

        vx_lo = int(cx + bw * 0.45) if in_left else max(4, int(cx - max_box_w * 0.85))
        vx_hi = min(w - 5, int(cx + max_box_w * 0.85)) if in_left else int(cx - bw * 0.45)
        hy_lo = int(cy + bh * 0.45) if in_top else max(4, int(cy - max_box_h * 0.85))
        hy_hi = min(h - 5, int(cy + max_box_h * 0.85)) if in_top else int(cy - bh * 0.45)
        if vx_hi <= vx_lo + 4 or hy_hi <= hy_lo + 4:
            continue

        ys_cand = (0, min(h, int(cy + max_box_h * 0.7))) if in_top else (max(0, int(cy - max_box_h * 0.7)), h)
        xs_cand = (0, min(w, int(cx + max_box_w * 0.7))) if in_left else (max(0, int(cx - max_box_w * 0.7)), w)

        # Pick top-K well-separated candidate vertical/horizontal edge lines so nearby objects (e.g. a phone) don't shadow the real PiP border
        def _top_v_edges(y0: int, y1: int, x0: int, x1: int, k: int = 3) -> list[int]:
            patch = gx_med[y0:y1, x0:x1]
            if patch.size == 0:
                return []
            means = np.mean(patch, axis=0)
            conts = np.mean(patch > 10.0, axis=0)
            scores = (conts ** 2) * np.minimum(means, 60.0)
            chosen: list[int] = []
            for rel in np.argsort(scores)[::-1]:
                if scores[rel] <= 0:
                    break
                pos = x0 + int(rel)
                if all(abs(pos - c) >= 12 for c in chosen):
                    chosen.append(pos)
                    if len(chosen) >= k:
                        break
            return chosen

        def _best_h_edge(y0: int, y1: int, x0: int, x1: int) -> int:
            patch = gy_med[y0:y1, x0:x1]
            if patch.size == 0:
                return y0
            means = np.mean(patch, axis=1)
            conts = np.mean(patch > 10.0, axis=1)
            scores = (conts ** 2) * np.minimum(means, 60.0)
            return y0 + int(np.argmax(scores))

        y_inner_lo = int(cy + bh * 0.45) if in_top else max(4, int(cy - max_box_h * 0.85))
        y_inner_hi = min(h - 5, int(cy + max_box_h * 0.85)) if in_top else int(cy - bh * 0.45)
        x_inner_lo = int(cx + bw * 0.45) if in_left else max(4, int(cx - max_box_w * 0.85))
        x_inner_hi = min(w - 5, int(cx + max_box_w * 0.85)) if in_left else int(cx - bw * 0.45)
        if x_inner_hi <= x_inner_lo + 4 or y_inner_hi <= y_inner_lo + 4:
            continue

        y_local_0 = max(0, int(cy - max_box_h * 0.35))
        y_local_1 = min(h, int(cy + max_box_h * 0.45))
        x_local_0 = max(0, int(cx - max_box_w * 0.35))
        x_local_1 = min(w, int(cx + max_box_w * 0.35))

        init_hy = _best_h_edge(y_inner_lo, y_inner_hi, x_local_0, x_local_1)
        cand_vxs = _top_v_edges(y_local_0, y_local_1, x_inner_lo, x_inner_hi, k=3)
        outer_x = 0 if in_left else w - 1
        outer_y = 0 if in_top else h - 1

        for best_vx in cand_vxs:
            span_x0, span_x1 = (outer_x, best_vx) if in_left else (best_vx, outer_x)
            span_y0, span_y1 = (outer_y, init_hy) if in_top else (init_hy, outer_y)

            # Snap outer horizontal edge (allows floating PiP boxes slightly off frame border)
            if in_top:
                oy_hi = max(2, min(init_hy - min_box_h, int(cy - bh * 0.45)))
                if oy_hi > 4:
                    cand_oy = _best_h_edge(2, oy_hi, span_x0, span_x1)
                    if float(np.mean(gy_med[cand_oy, span_x0:span_x1])) >= 14.0 and float(np.mean(gy_med[cand_oy, span_x0:span_x1] > 10.0)) >= 0.62:
                        span_y0 = cand_oy
            else:
                oy_lo = min(h - 3, max(init_hy + min_box_h, int(cy + bh * 0.45)))
                if oy_lo < h - 5:
                    cand_oy = _best_h_edge(oy_lo, h - 2, span_x0, span_x1)
                    if float(np.mean(gy_med[cand_oy, span_x0:span_x1])) >= 14.0 and float(np.mean(gy_med[cand_oy, span_x0:span_x1] > 10.0)) >= 0.62:
                        span_y1 = cand_oy

            # Snap outer vertical edge using the tightened [span_y0, span_y1] interval
            if in_left:
                ox_hi = max(2, min(best_vx - min_box_w, int(cx - bw * 0.45)))
                if ox_hi > 4:
                    cands_ox = _top_v_edges(span_y0, span_y1, 2, ox_hi, k=1)
                    if cands_ox:
                        cand_ox = cands_ox[0]
                        if float(np.mean(gx_med[span_y0:span_y1, cand_ox])) >= 12.0 and float(np.mean(gx_med[span_y0:span_y1, cand_ox] > 10.0)) >= 0.62:
                            span_x0 = cand_ox
            else:
                ox_lo = min(w - 3, max(best_vx + min_box_w, int(cx + bw * 0.45)))
                if ox_lo < w - 5:
                    cands_ox = _top_v_edges(span_y0, span_y1, ox_lo, w - 2, k=1)
                    if cands_ox:
                        cand_ox = cands_ox[0]
                        if float(np.mean(gx_med[span_y0:span_y1, cand_ox])) >= 12.0 and float(np.mean(gx_med[span_y0:span_y1, cand_ox] > 10.0)) >= 0.62:
                            span_x1 = cand_ox

            best_hy = _best_h_edge(y_inner_lo, y_inner_hi, span_x0, span_x1)
            if in_top:
                span_y1 = best_hy
            else:
                span_y0 = best_hy

            box_w = span_x1 - span_x0
            box_h = span_y1 - span_y0
            if not (min_box_w <= box_w <= max_box_w and min_box_h <= box_h <= max_box_h):
                continue
            if (box_w * box_h) > 0.34 * w * h:
                continue

            near_x_edge = span_x0 <= edge_margin_x or (w - span_x1) <= edge_margin_x
            near_y_edge = span_y0 <= edge_margin_y or (h - span_y1) <= edge_margin_y
            if not (near_x_edge or near_y_edge):
                continue

            if _edge_locked_x(best_vx, span_y0, span_y1) and _edge_locked_y(best_hy, span_x0, span_x1):
                return True

    return False


def _estimate_global_affine(
    prev_gray_u8: np.ndarray,
    curr_gray_u8: np.ndarray,
    mask: np.ndarray,
) -> Optional[np.ndarray]:
    """Return 2x3 RANSAC similarity matrix mapping prev->curr, or None."""
    pts = cv2.goodFeaturesToTrack(
        prev_gray_u8,
        maxCorners=140,
        qualityLevel=0.015,
        minDistance=10,
        blockSize=5,
        mask=mask,
    )
    if pts is None or len(pts) < 12:
        return None
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray_u8,
        curr_gray_u8,
        pts,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if nxt is None or status is None:
        return None
    good_prev = pts[status.ravel() == 1]
    good_curr = nxt[status.ravel() == 1]
    if len(good_prev) < 8:
        return None
    mat, inliers = cv2.estimateAffinePartial2D(
        good_prev,
        good_curr,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=200,
    )
    if mat is None or inliers is None:
        return None
    scale = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
    if not (math.isfinite(scale) and 0.5 <= scale <= 2.0):
        return None
    return mat


def measure_face_motion(
    frames: Sequence[np.ndarray],
    fg_boxes_by_idx: dict[int, list[tuple[float, float, float, float]]],
    *,
    thresholds: VisualThresholds = VisualThresholds(),
) -> tuple[float, float, bool]:
    """Measure affine-compensated temporal pixel motion inside foreground face ROIs over ~0.5s gaps.

    Detects frozen 2D cartoon / AI static illustration podcasts and static PPT portraits
    (including slow Ken Burns zoom/pan warps) where faces exhibit virtually zero real non-rigid motion.
    Returns (mad_p75, active_ratio_p75, static_avatar_suspected).
    """
    gap = max(1, int(round(thresholds.decode_fps * thresholds.face_motion_gap_sec)))
    if len(frames) <= gap:
        return -1.0, -1.0, False

    mads: list[float] = []
    actives: list[float] = []
    gray_u8_cache: dict[int, np.ndarray] = {}

    def _get_gray_u8(idx: int) -> np.ndarray:
        g = gray_u8_cache.get(idx)
        if g is None:
            g = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
            gray_u8_cache[idx] = g
        return g

    for i in sorted(fg_boxes_by_idx.keys()):
        j = i + gap
        if j >= len(frames):
            continue
        boxes = fg_boxes_by_idx[i]
        if not boxes:
            continue
        g0_u8 = _get_gray_u8(i)
        g1_u8 = _get_gray_u8(j)
        h, w = g0_u8.shape

        # Compensate global camera pan/zoom so slow Ken Burns motion on a static illustration stays ~0.
        bg_mask = _build_motion_mask((h, w), bottom_mask_ratio=thresholds.bottom_mask_ratio, face_boxes=boxes)
        mat = _estimate_global_affine(g0_u8, g1_u8, bg_mask)
        if mat is None:
            sub_mask = _build_motion_mask((h, w), bottom_mask_ratio=thresholds.bottom_mask_ratio)
            mat = _estimate_global_affine(g0_u8, g1_u8, sub_mask)

        if mat is not None:
            g1_aligned = cv2.warpAffine(
                g1_u8,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(np.float32)
            valid_mask = cv2.warpAffine(
                np.full((h, w), 255, dtype=np.uint8),
                mat,
                (w, h),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ) > 127
        else:
            g1_aligned = g1_u8.astype(np.float32)
            valid_mask = None

        diff = np.abs(g1_aligned - g0_u8.astype(np.float32))
        for x, y, bw, bh in boxes:
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
            roi = diff[y0:y1, x0:x1]
            if roi.size < 100:
                continue
            if valid_mask is not None:
                vm = valid_mask[y0:y1, x0:x1]
                valid_vals = roi[vm]
                if valid_vals.size < max(64, int(roi.size * 0.6)):
                    continue
            else:
                valid_vals = roi
            mads.append(float(np.mean(valid_vals)))
            actives.append(float(np.mean(valid_vals > thresholds.face_motion_pixel_diff)))

    if len(mads) < thresholds.min_face_motion_pairs:
        return -1.0, -1.0, False

    mad_p75 = float(np.percentile(mads, 75))
    act_p75 = float(np.percentile(actives, 75))
    is_static_avatar = (
        mad_p75 < thresholds.min_face_motion_mad
        and act_p75 < thresholds.min_face_active_ratio
    )
    return mad_p75, act_p75, is_static_avatar


def _evaluate_person_counts(
    face_counts: list[int],
    target_kind: str,
    thresholds: VisualThresholds,
) -> tuple[bool, str, float, float, float, float]:
    if not face_counts:
        return False, "无人脸采样", 0.0, 0.0, 0.0, 0.0
    n = float(len(face_counts))
    r0 = sum(1 for c in face_counts if c == 0) / n
    r1 = sum(1 for c in face_counts if c == 1) / n
    r2 = sum(1 for c in face_counts if c >= 2) / n
    p50 = float(statistics.median(face_counts))
    if target_kind == "conversation":
        ok = r2 >= thresholds.conv_min_ge2_ratio
        note = f"前景≥2人占{r2:.0%}" if ok else f"前景≥2人仅{r2:.0%}(需≥{thresholds.conv_min_ge2_ratio:.0%})"
    elif target_kind == "object_interaction":
        if r0 >= 0.75:
            ok = False
            note = f"pov_no_face(0人脸占{r0:.0%})"
        else:
            ok = (r1 >= thresholds.obj_min_eq1_ratio) and (r2 <= thresholds.obj_max_ge2_ratio)
            if ok:
                note = f"单人前景占{r1:.0%}"
            elif r2 > thresholds.obj_max_ge2_ratio:
                note = f"多人干扰(≥2人占{r2:.0%})"
            else:
                note = f"单人露脸仅{r1:.0%}(需≥{thresholds.obj_min_eq1_ratio:.0%})"
    else:
        ok = (r1 + r2) >= 0.60
        note = f"≥1人占{r1 + r2:.0%}"
    return ok, note, p50, r0, r1, r2


def annotate_thumbnail(
    frame: np.ndarray,
    faces: Sequence[FaceBox],
    label: str,
    *,
    passed: bool,
    max_width: int = 420,
) -> np.ndarray:
    """Draw compact face boxes and status banner onto a thumbnail copy."""
    img = frame.copy()
    h, w = img.shape[:2]
    for fb in faces:
        color = (80, 220, 130) if fb.is_foreground else (150, 150, 150)
        thickness = 2 if fb.is_foreground else 1
        cv2.rectangle(img, (int(fb.x), int(fb.y)), (int(fb.x + fb.w), int(fb.y + fb.h)), color, thickness)
    if w > max_width:
        nh = max(1, int(round(h * max_width / float(w))))
        img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
    bar_color = (22, 101, 52) if passed else (127, 29, 29)
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), bar_color, -1)
    cv2.putText(img, label[:44], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def analyze_continuous_window(
    frames: Sequence[np.ndarray],
    times: Sequence[float],
    *,
    target_kind: str,
    detector: YuNetDetector,
    start_offset_sec: float = 0.0,
    thresholds: VisualThresholds = VisualThresholds(),
    semantic_analyzer: Optional[SemanticAnalyzer] = None,
) -> WindowVisualResult:
    """Analyze one continuous ~10-20s frame sequence for cuts, stability, and foreground faces."""
    if len(frames) < 3:
        return WindowVisualResult(start_offset_sec, 0.0, len(frames), [], [], 0, 0.0)

    duration = max(0.0, float(times[-1] - times[0]))
    cuts = detect_cuts(frames, times, thresholds)
    ranges = split_uncut_ranges(times, cuts, min_duration_sec=thresholds.min_segment_sec)

    segments: list[SegmentVisualResult] = []
    clean_cnt = 0
    clean_sec = 0.0
    best_seg: Optional[SegmentVisualResult] = None

    for s_idx, e_idx in ranges:
        sub_frames = frames[s_idx:e_idx]
        sub_times = times[s_idx:e_idx]
        seg_dur = float(sub_times[-1] - sub_times[0])

        # Face detection sampled at face_sample_fps across the uncut segment
        stride = max(1, int(round(thresholds.decode_fps / max(0.5, thresholds.face_sample_fps))))
        face_counts: list[int] = []
        face_boxes_by_rel: dict[int, list[tuple[float, float, float, float]]] = {}
        fg_boxes_by_sample: dict[int, list[tuple[float, float, float, float]]] = {}
        last_boxes: list[tuple[float, float, float, float]] = []
        mid_rel = len(sub_frames) // 2
        mid_faces: list[FaceBox] = []
        if target_kind == "object_interaction":
            f_min_h = thresholds.obj_min_face_height_ratio
            f_max_h = thresholds.obj_max_face_height_ratio
            f_min_score = thresholds.obj_min_face_score
            f_min_sharp = thresholds.obj_min_face_sharpness
        else:
            f_min_h = thresholds.min_face_height_ratio
            f_max_h = 1.0
            f_min_score = 0.0
            f_min_sharp = 0.0

        for rel_i in range(len(sub_frames)):
            if rel_i % stride == 0 or rel_i == mid_rel:
                fboxes = count_foreground_faces(
                    sub_frames[rel_i],
                    detector,
                    min_face_height_ratio=f_min_h,
                    max_face_height_ratio=f_max_h,
                    min_face_score=f_min_score,
                    min_face_sharpness=f_min_sharp,
                    rel_max_face_ratio=thresholds.rel_max_face_ratio,
                )
                fg = [fb for fb in fboxes if fb.is_foreground]
                if rel_i % stride == 0:
                    face_counts.append(len(fg))
                    fg_boxes_by_sample[rel_i] = [(fb.x, fb.y, fb.w, fb.h) for fb in fg]
                if rel_i == mid_rel:
                    mid_faces = fboxes
                last_boxes = [(fb.x, fb.y, fb.w, fb.h) for fb in fboxes]
            face_boxes_by_rel[rel_i] = last_boxes

        stability = measure_camera_stability(
            sub_frames,
            sub_times,
            face_boxes_by_idx=face_boxes_by_rel,
            thresholds=thresholds,
        )
        person_ok, person_note, p50, r0, r1, r2 = _evaluate_person_counts(face_counts, target_kind, thresholds)
        face_mad, face_active, static_avatar = measure_face_motion(
            sub_frames,
            fg_boxes_by_sample,
            thresholds=thresholds,
        )
        if static_avatar:
            person_ok = False
            person_note = f"static_avatar(人脸帧差{face_mad:.2f},活跃像素{face_active:.1%})"
        split_suspected = detect_split_screen(sub_frames)
        pip_suspected = detect_pip_overlay(sub_frames, fg_boxes_by_sample)

        # Optional semantic checks: AI illustration / non-photorealistic avatar & hand-holding-object
        ai_frame_prob_max = -1.0
        ai_face_prob_max = -1.0
        ai_suspected_ratio = -1.0
        ai_suspected = False
        hands_visible_ratio = -1.0
        hand_hold_prob_mean = -1.0
        person_hold_prob_mean = -1.0
        combined_hold_score_mean = -1.0
        holding_object_ratio = -1.0
        no_hand_obj = False
        coco_labels: list[str] = []

        if semantic_analyzer is not None and sub_frames:
            cand_idxs = sorted(fg_boxes_by_sample.keys()) or list(range(len(sub_frames)))
            n_pick = max(1, min(thresholds.semantic_sample_count, len(cand_idxs)))
            pick_pos = np.linspace(0, len(cand_idxs) - 1, num=n_pick, dtype=int)
            sem_idxs = [cand_idxs[int(p)] for p in pick_pos]
            sem_frames = [sub_frames[idx] for idx in sem_idxs]
            sem_fboxes = [fg_boxes_by_sample.get(idx, []) for idx in sem_idxs]
            sem_per = semantic_analyzer.analyze_frames(
                sem_frames,
                face_boxes_per_frame=sem_fboxes,
                check_ai=True,
                check_hand_object=(target_kind == "object_interaction"),
                thresholds=thresholds.semantic_thresholds,
            )
            sem_agg = aggregate_semantic_results(
                sem_per,
                target_kind=target_kind,
                is_thumb_screen=False,
                thresholds=thresholds.semantic_thresholds,
            )
            ai_frame_prob_max = sem_agg.ai_frame_prob_max
            ai_face_prob_max = sem_agg.ai_face_prob_max
            ai_suspected_ratio = sem_agg.ai_suspected_ratio
            ai_suspected = sem_agg.ai_illustration_suspected
            if target_kind == "object_interaction":
                hands_visible_ratio = sem_agg.hands_visible_ratio
                hand_hold_prob_mean = sem_agg.hand_hold_prob_mean
                person_hold_prob_mean = sem_agg.person_hold_prob_mean
                combined_hold_score_mean = sem_agg.combined_hold_score_mean
                holding_object_ratio = sem_agg.holding_object_ratio
                no_hand_obj = sem_agg.no_hand_object_suspected
                coco_labels = list(sem_agg.coco_held_labels)
            if ai_suspected and thresholds.fail_on_ai_illustration:
                person_ok = False
                person_note = (
                    f"ai_illustration(AI帧占比{ai_suspected_ratio:.0%},"
                    f"整帧{ai_frame_prob_max:.2f},人脸{ai_face_prob_max:.2f})"
                )
            elif target_kind == "object_interaction" and no_hand_obj and thresholds.fail_on_no_hand_object:
                person_ok = False
                if hands_visible_ratio <= 0.0:
                    person_note = f"no_hand_object(未见手部入镜,整帧分{person_hold_prob_mean:.2f})"
                else:
                    person_note = (
                        f"no_hand_object(手持占比{holding_object_ratio:.0%},"
                        f"手部{hand_hold_prob_mean:.2f},整帧{person_hold_prob_mean:.2f})"
                    )
            elif target_kind == "object_interaction" and person_ok and holding_object_ratio >= 0.0:
                lbl_txt = f"[{','.join(coco_labels[:3])}]" if coco_labels else ""
                person_note = f"{person_note};手持{holding_object_ratio:.0%}{lbl_txt}"

        passed = (
            stability.is_static
            and person_ok
            and (not static_avatar)
            and (not (thresholds.fail_on_ai_illustration and ai_suspected))
            and (not (thresholds.fail_on_no_hand_object and target_kind == "object_interaction" and no_hand_obj))
            and (not (thresholds.fail_on_split_screen and split_suspected))
            and (not (thresholds.fail_on_pip and pip_suspected))
        )
        seg_res = SegmentVisualResult(
            start_sec=start_offset_sec + float(sub_times[0]),
            end_sec=start_offset_sec + float(sub_times[-1]),
            duration_sec=seg_dur,
            stability=stability,
            face_counts=face_counts,
            face_p50=p50,
            ratio_eq0=r0,
            ratio_eq1=r1,
            ratio_ge2=r2,
            person_ok=person_ok,
            person_note=person_note,
            split_screen_suspected=split_suspected,
            passed=passed,
            mid_frame_idx=s_idx + mid_rel,
            mid_faces=mid_faces,
            face_motion_mad=face_mad,
            face_motion_active=face_active,
            static_avatar_suspected=static_avatar,
            pip_suspected=pip_suspected,
            ai_frame_prob_max=ai_frame_prob_max,
            ai_face_prob_max=ai_face_prob_max,
            ai_suspected_ratio=ai_suspected_ratio,
            ai_illustration_suspected=ai_suspected,
            hands_visible_ratio=hands_visible_ratio,
            hand_hold_prob_mean=hand_hold_prob_mean,
            person_hold_prob_mean=person_hold_prob_mean,
            combined_hold_score_mean=combined_hold_score_mean,
            holding_object_ratio=holding_object_ratio,
            no_hand_object_suspected=no_hand_obj,
            coco_held_labels=coco_labels,
        )
        segments.append(seg_res)
        if passed:
            clean_cnt += 1
            clean_sec += seg_dur
        if best_seg is None or (seg_res.passed, seg_res.stability.static_score, seg_res.duration_sec) > (
            best_seg.passed, best_seg.stability.static_score, best_seg.duration_sec
        ):
            best_seg = seg_res

    if best_seg is not None:
        fg_n = sum(1 for fb in best_seg.mid_faces if fb.is_foreground)
        if best_seg.passed:
            tag = "OK"
        elif best_seg.static_avatar_suspected:
            tag = "STAT"
        elif best_seg.ai_illustration_suspected:
            tag = "AI"
        elif best_seg.no_hand_object_suspected:
            tag = "NOOBJ"
        elif best_seg.pip_suspected:
            tag = "PIP"
        elif best_seg.split_screen_suspected:
            tag = "SPLIT"
        elif not best_seg.stability.is_static:
            tag = "UNST"
        else:
            tag = "FACE"
        label = f"{tag} st={best_seg.stability.static_score:.0f} f={fg_n} cut={len(cuts)} {best_seg.duration_sec:.1f}s"
        if best_seg.split_screen_suspected and tag != "SPLIT":
            label += " SPLIT?"
        if best_seg.pip_suspected and tag != "PIP":
            label += " PIP?"
        best_frame = frames[best_seg.mid_frame_idx]
        best_faces = best_seg.mid_faces
        best_passed = best_seg.passed
    else:
        mid_idx = len(frames) // 2
        best_faces = count_foreground_faces(
            frames[mid_idx],
            detector,
            min_face_height_ratio=thresholds.min_face_height_ratio,
            rel_max_face_ratio=thresholds.rel_max_face_ratio,
        )
        fg_n = sum(1 for fb in best_faces if fb.is_foreground)
        label = f"CUTS={len(cuts)} f={fg_n} (no >=5s)"
        best_frame = frames[mid_idx]
        best_passed = False

    return WindowVisualResult(
        start_offset_sec=start_offset_sec,
        duration_sec=duration,
        frame_count=len(frames),
        cut_times=cuts,
        uncut_segments=segments,
        clean_segments_count=clean_cnt,
        clean_seconds_total=clean_sec,
        best_frame=best_frame,
        best_frame_label=label,
        best_frame_faces=best_faces,
        best_frame_passed=best_passed,
    )


def analyze_local_video_visual(
    video_path: Path,
    *,
    target_kind: str,
    start_sec: float = 0.0,
    duration_sec: float = 15.0,
    detector: Optional[YuNetDetector] = None,
    thresholds: VisualThresholds = VisualThresholds(),
    semantic_analyzer: Optional[SemanticAnalyzer] = None,
    enable_semantic: bool = False,
) -> WindowVisualResult:
    """Entry point for reusing the exact same visual QC logic on local mp4 files/clips."""
    det = detector or YuNetDetector(score_thresh=thresholds.face_score_thresh)
    sem = semantic_analyzer
    if sem is None and enable_semantic and semantic_models_available():
        sem = get_default_semantic_analyzer()
    frames, times = decode_video_window(
        video_path,
        start_sec=start_sec,
        duration_sec=duration_sec,
        fps=thresholds.decode_fps,
        max_width=thresholds.max_width,
    )
    return analyze_continuous_window(
        frames,
        times,
        target_kind=target_kind,
        detector=det,
        start_offset_sec=start_sec,
        thresholds=thresholds,
        semantic_analyzer=sem,
    )
