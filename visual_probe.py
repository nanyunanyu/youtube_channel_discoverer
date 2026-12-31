"""Remote sidx continuous-segment visual prober for YouTube channels (no full video download)."""

from __future__ import annotations

import json
import re
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import requests

from youtube_tools.workflows.remote_screener import (
    INITIAL_HEADER_BYTES,
    MAX_SIDX_HEADER_BYTES,
    SidxEntry,
    _fetch_range_bytes,
    parse_sidx_header,
)

from .config import DiscoverConfig
from .semantic_qc import SemanticAnalyzer
from .visual_qc import (
    VisualThresholds,
    WindowVisualResult,
    YuNetDetector,
    analyze_continuous_window,
    annotate_thumbnail,
    decode_fragment_frames,
)
from .youtube_client import CircuitBreakError, _check_response_safety, evaluate_formats_spec

VISUAL_PREVIEW_FORMAT = (
    "135/134/"
    "bv*[height<=480][vcodec^=avc1][ext=mp4]/"
    "bv*[height<=480][ext=mp4]/"
    "bv*[height<=480]"
)


@dataclass
class ChannelVisualSummary:
    visual_status: str  # pass / borderline / fail / error
    visual_score: float
    clean_segments_count: int
    clean_seconds_total: float
    sampled_seconds_total: float
    avg_static_score: float
    cut_count: int
    face_summary: dict[str, Any]
    thumbs: list[str]
    note: str
    window_details: list[dict[str, Any]] = field(default_factory=list)
    spec_meta: Optional[dict[str, Any]] = None


def _safe_dir_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_@.-]+", "_", str(key or "unknown"))[:80]


def _pick_preview_stream(payload: dict[str, Any]) -> str:
    """Choose a seekable <=480p H.264 DASH MP4 video URL from yt-dlp -J formats."""
    requested = payload.get("requested_formats") or []
    for fmt in requested:
        if isinstance(fmt, dict) and str(fmt.get("vcodec") or "none") != "none" and str(fmt.get("url") or "").startswith("http"):
            return str(fmt["url"])
    url = str(payload.get("url") or "")
    if url.startswith("http") and str(payload.get("vcodec") or "none") != "none":
        return url
    formats = payload.get("formats") or []
    candidates: list[tuple[int, dict[str, Any]]] = []
    for fmt in formats:
        if not isinstance(fmt, dict):
            continue
        furl = str(fmt.get("url") or "")
        if not furl.startswith("http"):
            continue
        vcodec = str(fmt.get("vcodec") or "none")
        ext = str(fmt.get("ext") or "")
        if vcodec == "none":
            continue
        h = int(fmt.get("height") or 0)
        if h <= 0 or h > 480:
            continue
        fid = str(fmt.get("format_id") or "")
        score = 0
        if fid == "135":
            score = 100
        elif fid == "134":
            score = 90
        else:
            if vcodec.startswith("avc1"):
                score += 40
            if ext == "mp4":
                score += 25
            if h >= 360:
                score += 15
        candidates.append((score, fmt))
    if not candidates:
        return ""
    candidates.sort(key=lambda pair: (-pair[0], -int(pair[1].get("height") or 0)))
    return str(candidates[0][1]["url"])


def _select_contiguous_windows(
    entries: Sequence[SidxEntry],
    *,
    num_windows: int = 3,
    segs_per_window: int = 3,
    body_start_ratio: float = 0.15,
    body_end_ratio: float = 0.85,
) -> list[list[SidxEntry]]:
    total = len(entries)
    if total == 0:
        return []
    k = max(1, min(segs_per_window, total))
    if total <= k:
        return [list(entries)]
    lo = max(0, int(round(total * body_start_ratio)))
    hi = max(lo, min(total - k, int(round(total * body_end_ratio)) - k))
    if hi <= lo:
        return [list(entries[lo : lo + k])]
    if num_windows <= 1:
        starts = [(lo + hi) // 2]
    else:
        starts = sorted({int(round(lo + (hi - lo) * i / float(num_windows - 1))) for i in range(num_windows)})
    # Avoid overlapping windows when video is short
    windows: list[list[SidxEntry]] = []
    last_end = -1
    for st in starts:
        if st < last_end:
            continue
        windows.append(list(entries[st : st + k]))
        last_end = st + k
    return windows or [list(entries[lo : lo + k])]


def _save_thumb(image: Any, thumb_dir: Path, filename: str) -> str:
    thumb_dir.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    if not ok:
        return ""
    (thumb_dir / filename).write_bytes(buf.tobytes())
    return filename


def _fetch_video_payload(config: DiscoverConfig, video_id: str, *, use_cookies: bool = True) -> dict[str, Any]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    cmd = [config.ytdlp_bin, "--no-warnings", "--no-playlist", "-J", "-f", VISUAL_PREVIEW_FORMAT]
    if use_cookies and config.cookie_file.is_file():
        cmd.extend(["--cookies", str(config.cookie_file)])
    if config.proxy:
        cmd.extend(["--proxy", config.proxy])
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=80, env=config.proxy_env())
    if proc.returncode != 0:
        stderr = (proc.stderr or proc.stdout or "").strip()
        _check_response_safety(url, 200, stderr)
        # Retry without -f selector if exact 480p avc1 selector missing
        if "requested format is not available" in stderr.lower():
            cmd_fb = [c for c in cmd]
            fi = cmd_fb.index("-f")
            del cmd_fb[fi : fi + 2]
            proc = subprocess.run(cmd_fb, capture_output=True, text=True, timeout=80, env=config.proxy_env())
            if proc.returncode != 0:
                stderr2 = (proc.stderr or proc.stdout or "").strip()
                _check_response_safety(url, 200, stderr2)
                raise RuntimeError(stderr2.splitlines()[-1][:200] if stderr2 else "yt-dlp failed")
        else:
            raise RuntimeError(stderr.splitlines()[-1][:200] if stderr else "yt-dlp failed")
    return json.loads(proc.stdout)


def probe_video_visual(
    session: requests.Session,
    config: DiscoverConfig,
    video_id: str,
    *,
    target_kind: str,
    detector: YuNetDetector,
    thresholds: VisualThresholds = VisualThresholds(),
    num_windows: int = 3,
    segs_per_window: int = 3,
    stop_after_clean: int = 1,
    log: Callable[[str], None] = print,
    semantic_analyzer: Optional[SemanticAnalyzer] = None,
) -> tuple[list[WindowVisualResult], Optional[dict[str, Any]]]:
    """Fetch up to num_windows contiguous sidx windows (~15s each) and analyze cuts/stability/faces.

    When stop_after_clean > 0 (default 1), stops early once that many clean >=5s segments are found.
    """
    payload = _fetch_video_payload(config, video_id, use_cookies=config.use_cookies)
    spec = evaluate_formats_spec(payload, min_height=config.target_min_height, min_fps=config.target_min_fps)
    stream_url = _pick_preview_stream(payload)
    if not stream_url:
        raise RuntimeError(f"{video_id} 未找到可拉取的 <=480p 视频流")

    raw_hdr = _fetch_range_bytes(session, stream_url, 0, INITIAL_HEADER_BYTES - 1)
    hdr = parse_sidx_header(raw_hdr)
    if hdr.need_bytes_until > len(raw_hdr) and hdr.need_bytes_until <= MAX_SIDX_HEADER_BYTES:
        more = _fetch_range_bytes(session, stream_url, len(raw_hdr), hdr.need_bytes_until - 1)
        hdr = parse_sidx_header(raw_hdr + more)
    if not hdr.init_bytes or not hdr.entries:
        raise RuntimeError(f"{video_id} 无可用 sidx 索引")

    windows = _select_contiguous_windows(hdr.entries, num_windows=num_windows, segs_per_window=segs_per_window)
    results: list[WindowVisualResult] = []
    clean_found = 0
    for w_idx, segs in enumerate(windows):
        start_b = segs[0].byte_offset
        end_b = segs[-1].byte_offset + segs[-1].byte_size - 1
        frag_bytes = _fetch_range_bytes(session, stream_url, start_b, end_b, timeout=30.0)
        frames, times = decode_fragment_frames(
            hdr.init_bytes,
            frag_bytes,
            fps=thresholds.decode_fps,
            max_width=thresholds.max_width,
        )
        if len(frames) < 10:
            log(f"[视觉] {video_id} 窗{w_idx+1} 解码帧过少 ({len(frames)})")
            continue
        wres = analyze_continuous_window(
            frames,
            times,
            target_kind=target_kind,
            detector=detector,
            start_offset_sec=segs[0].start_sec,
            thresholds=thresholds,
            semantic_analyzer=semantic_analyzer,
        )
        results.append(wres)
        clean_found += wres.clean_segments_count
        if stop_after_clean > 0 and clean_found >= stop_after_clean:
            break

    spec_meta = {
        "video_id": video_id,
        "status": spec.status,
        "max_height": spec.max_height,
        "max_fps": spec.max_fps,
        "has_audio": spec.has_audio,
        "detail": spec.detail,
    }
    return results, spec_meta


def probe_channel_visual(
    session: requests.Session,
    config: DiscoverConfig,
    channel_key: str,
    video_ids: Sequence[str],
    *,
    target_kind: str,
    detector: YuNetDetector,
    thumbs_root: Path,
    thresholds: VisualThresholds = VisualThresholds(),
    num_windows: int = 3,
    segs_per_window: int = 3,
    stop_after_clean: int = 1,
    log: Callable[[str], None] = print,
    semantic_analyzer: Optional[SemanticAnalyzer] = None,
) -> ChannelVisualSummary:
    """Probe up to 2 representative videos; stops early and passes once stop_after_clean segments found."""
    if not video_ids:
        return ChannelVisualSummary("error", 0.0, 0, 0.0, 0.0, 0.0, 0, {}, [], "无可探测视频")

    all_windows: list[tuple[str, WindowVisualResult]] = []
    errors: list[str] = []
    best_spec: Optional[dict[str, Any]] = None
    clean_so_far = 0
    for vid in list(video_ids)[:2]:
        try:
            remaining = max(1, stop_after_clean - clean_so_far) if stop_after_clean > 0 else 0
            wlist, spec = probe_video_visual(
                session,
                config,
                vid,
                target_kind=target_kind,
                detector=detector,
                thresholds=thresholds,
                num_windows=num_windows,
                segs_per_window=segs_per_window,
                stop_after_clean=remaining,
                log=log,
                semantic_analyzer=semantic_analyzer,
            )
            if spec is not None and (best_spec is None or (spec.get("status") == "pass" and best_spec.get("status") != "pass")):
                best_spec = spec
            for w in wlist:
                all_windows.append((vid, w))
                clean_so_far += w.clean_segments_count
            if stop_after_clean > 0 and clean_so_far >= stop_after_clean:
                break
        except CircuitBreakError:
            raise
        except Exception as exc:
            errors.append(f"{vid}:{str(exc)[:100]}")
            log(f"[视觉] {channel_key} / {vid} 失败: {str(exc)[:120]}")

    if not all_windows:
        return ChannelVisualSummary(
            "error", 0.0, 0, 0.0, 0.0, 0.0, 0, {}, [], "; ".join(errors)[:220] or "未取到有效连续画面"
        )

    clean_cnt = sum(w.clean_segments_count for _v, w in all_windows)
    clean_sec = sum(w.clean_seconds_total for _v, w in all_windows)
    sampled_sec = sum(w.duration_sec for _v, w in all_windows)
    cut_cnt = sum(len(w.cut_times) for _v, w in all_windows)
    clean_ratio = clean_sec / max(1.0, sampled_sec)

    all_segs = [seg for _v, w in all_windows for seg in w.uncut_segments]
    static_scores = [seg.stability.static_score for seg in all_segs]
    avg_static = float(statistics.mean(static_scores)) if static_scores else 0.0
    all_face_counts = [c for seg in all_segs for c in seg.face_counts]
    ratio_eq0 = sum(1 for c in all_face_counts if c == 0) / len(all_face_counts) if all_face_counts else 1.0
    ratio_eq1 = sum(1 for c in all_face_counts if c == 1) / len(all_face_counts) if all_face_counts else 0.0
    ratio_ge2 = sum(1 for c in all_face_counts if c >= 2) / len(all_face_counts) if all_face_counts else 0.0
    p50 = float(statistics.median(all_face_counts)) if all_face_counts else 0.0
    split_suspected = any(seg.split_screen_suspected for seg in all_segs)
    pip_suspected = any(seg.pip_suspected for seg in all_segs)
    static_avatar_suspected = any(seg.static_avatar_suspected for seg in all_segs)
    ai_illustration_suspected = any(seg.ai_illustration_suspected for seg in all_segs)
    no_hand_object_suspected = any(seg.no_hand_object_suspected for seg in all_segs)
    coco_held_labels: list[str] = []
    for seg in all_segs:
        for lbl in seg.coco_held_labels:
            if lbl not in coco_held_labels:
                coco_held_labels.append(lbl)
    hold_ratios = [seg.holding_object_ratio for seg in all_segs if seg.holding_object_ratio >= 0.0]
    avg_hold_ratio = float(statistics.mean(hold_ratios)) if hold_ratios else -1.0

    # Channel verdict: finding >= 1 clean >=5s uncut static segment with valid person count passes!
    if clean_cnt >= 1:
        status = "pass"
    else:
        status = "fail"

    # Composite visual score 0-100
    score = max(
        0.0,
        min(
            100.0,
            clean_ratio * 55.0 + min(30.0, clean_cnt * 7.5) + (avg_static * 0.15),
        ),
    )

    # Build concise Chinese reason/note
    if status == "pass":
        note = f"达标：{clean_cnt}段≥5s({clean_sec:.0f}s/{sampled_sec:.0f}s，均稳{avg_static:.0f})"
        if target_kind == "object_interaction" and avg_hold_ratio >= 0.0:
            lbl_txt = f"[{','.join(coco_held_labels[:3])}]" if coco_held_labels else ""
            note += f"，手持{avg_hold_ratio:.0%}{lbl_txt}"
    elif status == "borderline":
        note = f"边缘：仅1段≥5s达标({clean_sec:.0f}s/{sampled_sec:.0f}s，均稳{avg_static:.0f})"
    else:
        reasons: list[str] = []
        if not all_segs:
            reasons.append(f"切镜过频(共{cut_cnt}切，无≥5s连续段)")
        else:
            if not any(s.stability.is_static for s in all_segs):
                reasons.append(f"机位不稳(均稳{avg_static:.0f})")
            if ai_illustration_suspected:
                reasons.append("AI插画/非真人画面")
            if static_avatar_suspected:
                reasons.append("静止动画/插画")
            if target_kind == "object_interaction" and no_hand_object_suspected and not any(s.person_ok for s in all_segs):
                reasons.append("未见手持物品")
            elif not any(s.person_ok for s in all_segs) and not ai_illustration_suspected and not static_avatar_suspected:
                if target_kind == "object_interaction" and ratio_eq0 >= 0.70:
                    reasons.append(f"pov_no_face(0人脸{ratio_eq0:.0%})")
                elif target_kind == "conversation":
                    reasons.append(f"人数不足(≥2人仅{ratio_ge2:.0%})")
                else:
                    reasons.append(f"人数不符(=1人{ratio_eq1:.0%},≥2人{ratio_ge2:.0%})")
            if split_suspected:
                reasons.append("分屏")
            if pip_suspected:
                reasons.append("画中画(PiP)")
            if not reasons:
                reasons.append("稳定与人数未同时满足")
        note = "未过：" + "；".join(reasons)
    if split_suspected and status == "pass":
        note += " [疑似分屏]"
    if pip_suspected and status == "pass":
        note += " [疑似画中画]"

    # Save up to 3 representative annotated thumbnails (prefer passed windows first)
    safe_dir = thumbs_root / _safe_dir_name(channel_key)
    for old in safe_dir.glob("*.jpg") if safe_dir.is_dir() else ():
        old.unlink(missing_ok=True)
    ranked_wins = sorted(
        all_windows,
        key=lambda pair: (0 if pair[1].best_frame_passed else 1, -pair[1].clean_seconds_total, -pair[1].duration_sec),
    )
    thumbs: list[str] = []
    for idx, (vid, w) in enumerate(ranked_wins[:3]):
        if w.best_frame is None:
            continue
        annotated = annotate_thumbnail(
            w.best_frame,
            w.best_frame_faces,
            w.best_frame_label,
            passed=w.best_frame_passed,
        )
        fname = f"w{idx+1}_{vid}.jpg"
        saved = _save_thumb(annotated, safe_dir, fname)
        if saved:
            thumbs.append(f"{_safe_dir_name(channel_key)}/{saved}")

    face_summary = {
        "p50": round(p50, 2),
        "ratio_eq0": round(ratio_eq0, 3),
        "ratio_eq1": round(ratio_eq1, 3),
        "ratio_ge2": round(ratio_ge2, 3),
        "split_screen_suspected": split_suspected,
        "pip_suspected": pip_suspected,
        "static_avatar_suspected": static_avatar_suspected,
        "ai_illustration_suspected": ai_illustration_suspected,
        "no_hand_object_suspected": no_hand_object_suspected,
        "holding_object_ratio": round(avg_hold_ratio, 3) if avg_hold_ratio >= 0.0 else -1.0,
        "coco_held_labels": coco_held_labels[:8],
        "uncut_segments": len(all_segs),
        "clean_ratio": round(clean_ratio, 3),
    }
    details = [
        {
            "video_id": vid,
            "offset_sec": round(w.start_offset_sec, 1),
            "dur_sec": round(w.duration_sec, 1),
            "cuts": len(w.cut_times),
            "clean_cnt": w.clean_segments_count,
            "clean_sec": round(w.clean_seconds_total, 1),
            "segments": [s.as_dict() for s in w.uncut_segments],
        }
        for vid, w in all_windows
    ]
    return ChannelVisualSummary(
        visual_status=status,
        visual_score=round(score, 1),
        clean_segments_count=clean_cnt,
        clean_seconds_total=round(clean_sec, 1),
        sampled_seconds_total=round(sampled_sec, 1),
        avg_static_score=round(avg_static, 1),
        cut_count=cut_cnt,
        face_summary=face_summary,
        thumbs=thumbs,
        note=note,
        window_details=details,
        spec_meta=best_spec,
    )
