"""Ultra-fast Tier-2.5 pre-screener using YouTube's static preview frames (hq1/hq2/hq3.jpg).

Fetches https://i.ytimg.com/vi/<video_id>/hq{1,2,3}.jpg anonymously (no yt-dlp, no youtube.com cookies),
crops 4:3 letterbox bars, counts foreground faces with YuNet, and checks center split-screen seams.
Used to rapidly eliminate pure POV (0-face) object_interaction channels and solo (1-face) conversation
channels before running the heavier sidx continuous-segment visual QC.
"""

from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter

from youtube_tools.media.frame_qc import crop_letterbox

from .config import DiscoverConfig
from .visual_qc import YuNetDetector, count_foreground_faces, detect_split_screen

PREVIEW_SLOTS = (1, 2, 3)


@dataclass
class ThumbScreenSummary:
    status: str  # pass / borderline / fail / error
    frame_count: int
    face_counts: list[int] = field(default_factory=list)
    ratio_eq0: float = 0.0
    ratio_eq1: float = 0.0
    ratio_ge2: float = 0.0
    face_p50: float = 0.0
    split_screen_suspected: bool = False
    per_video: dict[str, list[int]] = field(default_factory=dict)
    note: str = ""

    def as_summary_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frame_count,
            "face_counts": self.face_counts,
            "ratio_eq0": round(self.ratio_eq0, 3),
            "ratio_eq1": round(self.ratio_eq1, 3),
            "ratio_ge2": round(self.ratio_ge2, 3),
            "p50": round(self.face_p50, 2),
            "split_screen_suspected": self.split_screen_suspected,
            "per_video": self.per_video,
        }


def _make_cdn_session(config: DiscoverConfig, *, pool_size: int = 16) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    if config.proxy:
        s.proxies = {"http": config.proxy, "https": config.proxy}
    s.headers.update({"User-Agent": config.user_agent})
    return s


def _fetch_hq_frame(session: requests.Session, video_id: str, slot: int, *, timeout: float = 8.0) -> Optional[np.ndarray]:
    # Prefer hq{1,2,3}.jpg (always available at 480x360 and lightweight ~15KB each)
    url = f"https://i.ytimg.com/vi/{video_id}/hq{slot}.jpg"
    try:
        resp = session.get(url, timeout=timeout)
    except requests.RequestException:
        return None
    if resp.status_code != 200 or not resp.content:
        return None
    arr = np.frombuffer(resp.content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    # YouTube hq1/2/3.jpg are 480x360 4:3 letterboxed for 16:9 videos; strip black bars first
    return crop_letterbox(img, max_bar_ratio=0.18, black_thresh=14.0)


def evaluate_thumb_counts(
    face_counts: list[int],
    target_kind: str,
    *,
    split_suspected: bool = False,
) -> tuple[str, str]:
    """Strict clear-face pre-filter verdict from hq1/2/3 foreground face counts.

    Rejects faceless/low-face channels (r0 > 0.35 for object_interaction, r0 > 0.45 for conversation)
    and suspected split-screen conversation channels up front.
    """
    if not face_counts:
        return "error", "未获取到有效预览帧"
    n = len(face_counts)
    eq0 = sum(1 for c in face_counts if c == 0)
    eq1 = sum(1 for c in face_counts if c == 1)
    ge2 = sum(1 for c in face_counts if c >= 2)
    r0 = eq0 / n
    r1 = eq1 / n
    r2 = ge2 / n

    if target_kind == "conversation":
        if split_suspected:
            return "fail", f"疑似分屏(≥2人 {ge2}/{n}帧) [疑似分屏]"
        if ge2 == 0 or r0 > 0.45:
            return "fail", f"不见人物脸/无多人同框(0人脸 {eq0}/{n}, ≥2人 {ge2}/{n}帧)"
        if (r2 >= 0.44 or (n <= 4 and ge2 >= 2)) and r0 <= 0.25:
            return "pass", f"3帧预筛通过(≥2人 {ge2}/{n}帧)"
        return "borderline", f"边缘(≥2人 {ge2}/{n}, 0人脸 {eq0}/{n}帧)"

    if target_kind == "object_interaction":
        if r0 >= 0.75:
            return "fail", f"pov_no_face(0人脸 {eq0}/{n}帧)"
        if r0 > 0.35:
            return "fail", f"不见人物脸/无脸帧过多(0人脸 {eq0}/{n}帧)"
        if r2 >= 0.50:
            return "fail", f"多人频道(≥2人 {ge2}/{n}帧)"
        if r1 >= 0.55 and r0 <= 0.25 and r2 <= 0.35:
            return "pass", f"3帧预筛通过(=1人 {eq1}/{n}帧)"
        return "borderline", f"边缘(=1人 {eq1}/{n}, 0人 {eq0}/{n}, ≥2人 {ge2}/{n})"

    status = "pass" if (eq1 + ge2) >= max(1, n // 2) and r0 <= 0.35 else "fail"
    note = f"人脸帧 {eq1 + ge2}/{n}"
    if split_suspected:
        note += " [疑似分屏]"
    return status, note


def screen_channel_thumbnails(
    config: DiscoverConfig,
    video_ids: Sequence[str],
    *,
    target_kind: str,
    detector: YuNetDetector,
    max_videos: int = 3,
    workers: int = 4,
    min_face_height_ratio: float = 0.06,
    max_face_height_ratio: float = 1.0,
    min_face_score: float = 0.0,
    min_face_sharpness: float = 0.0,
    rel_max_face_ratio: float = 0.30,
    session: Optional[requests.Session] = None,
) -> ThumbScreenSummary:
    """Fetch hq1/hq2/hq3.jpg for up to 3 videos from i.ytimg.com CDN and score face visibility."""
    vids = [str(v).strip() for v in video_ids if str(v).strip()][:max_videos]
    if not vids:
        return ThumbScreenSummary("error", 0, note="无样本视频ID")

    # Apply stricter clear-face rules on object_interaction (aligned with visual_qc clear-face gate)
    eff_min_h = max(min_face_height_ratio, 0.10) if target_kind == "object_interaction" else min_face_height_ratio
    eff_max_h = min(max_face_height_ratio, 0.58) if target_kind == "object_interaction" else max_face_height_ratio
    eff_min_score = max(min_face_score, 0.82) if target_kind == "object_interaction" else min_face_score
    eff_min_sharp = max(min_face_sharpness, 35.0) if target_kind == "object_interaction" else min_face_sharpness

    tasks = [(vid, slot) for vid in vids for slot in PREVIEW_SLOTS]
    owns_session = session is None
    sess = session if session is not None else _make_cdn_session(config, pool_size=max(8, workers + 2))

    def _job(pair: tuple[str, int]) -> tuple[str, int, Optional[np.ndarray]]:
        vid, slot = pair
        return vid, slot, _fetch_hq_frame(sess, vid, slot)

    max_w = max(1, min(workers, len(tasks)))
    try:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            fetched = list(pool.map(_job, tasks))
    finally:
        if owns_session:
            sess.close()

    all_frames: list[np.ndarray] = []
    face_counts: list[int] = []
    per_video: dict[str, list[int]] = {}
    for vid, _slot, img in fetched:
        if img is None:
            continue
        fg = [
            b
            for b in count_foreground_faces(
                img,
                detector,
                min_face_height_ratio=eff_min_h,
                max_face_height_ratio=eff_max_h,
                min_face_score=eff_min_score,
                min_face_sharpness=eff_min_sharp,
                rel_max_face_ratio=rel_max_face_ratio,
            )
            if b.is_foreground
        ]
        all_frames.append(img)
        face_counts.append(len(fg))
        per_video.setdefault(vid, []).append(len(fg))

    if not face_counts:
        return ThumbScreenSummary("error", 0, note="i.ytimg.com 预览帧拉取失败")

    split_suspected = detect_split_screen(all_frames) if target_kind == "conversation" else False
    status, note = evaluate_thumb_counts(face_counts, target_kind, split_suspected=split_suspected)
    n = float(len(face_counts))
    return ThumbScreenSummary(
        status=status,
        frame_count=len(face_counts),
        face_counts=face_counts,
        ratio_eq0=sum(1 for c in face_counts if c == 0) / n,
        ratio_eq1=sum(1 for c in face_counts if c == 1) / n,
        ratio_ge2=sum(1 for c in face_counts if c >= 2) / n,
        face_p50=float(statistics.median(face_counts)),
        split_screen_suspected=split_suspected,
        per_video=per_video,
        note=note,
    )
