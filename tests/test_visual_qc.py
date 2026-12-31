from __future__ import annotations

import numpy as np
import cv2
import pytest

from youtube_channel_discoverer.db import DiscoveryDB
from youtube_channel_discoverer.visual_qc import (
    FaceBox,
    VisualThresholds,
    YuNetDetector,
    _evaluate_person_counts,
    count_foreground_faces,
    detect_cuts,
    detect_split_screen,
    measure_camera_stability,
    split_uncut_ranges,
)


def _textured_bg(w: int = 480, h: int = 270, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), (70, 90, 110), dtype=np.uint8)
    # Draw crisp high-contrast corner features (shelves / wall art / geometric grid)
    for _ in range(55):
        x = int(rng.integers(10, w - 30))
        y = int(rng.integers(10, int(h * 0.78) - 25))
        bw = int(rng.integers(10, 36))
        bh = int(rng.integers(10, 28))
        color = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, -1 if rng.random() < 0.5 else 2)
    return canvas


def test_static_background_with_large_moving_object_passes():
    base = _textured_bg(seed=1)
    frames = []
    times = []
    for i in range(60):
        f = base.copy()
        # Large foreground box waving across center (simulating hands/gestures on tripod)
        cx = 160 + int(60 * np.sin(i * 0.35))
        cy = 110 + int(20 * np.cos(i * 0.5))
        cv2.rectangle(f, (cx, cy), (cx + 80, cy + 80), (20, 180, 250), -1)
        frames.append(f)
        times.append(i / 10.0)
    cuts = detect_cuts(frames, times)
    assert cuts == []
    stab = measure_camera_stability(frames, times)
    assert stab.is_static is True
    assert stab.static_score >= 80.0


def test_handheld_pan_and_jitter_are_flagged_unsteady():
    big = _textured_bg(w=640, h=360, seed=7)
    rng = np.random.default_rng(123)
    frames_jitter = []
    frames_pan = []
    times = [i / 10.0 for i in range(60)]
    for i in range(60):
        # Jittering crop
        jx = int(80 + rng.integers(-12, 13))
        jy = int(45 + rng.integers(-9, 10))
        frames_jitter.append(big[jy : jy + 270, jx : jx + 480].copy())
        # Smooth horizontal pan (>5% diag/sec)
        px = int(10 + i * 2.3)
        frames_pan.append(big[45 : 315, px : px + 480].copy())

    stab_j = measure_camera_stability(frames_jitter, times)
    assert stab_j.is_static is False
    stab_p = measure_camera_stability(frames_pan, times)
    assert stab_p.is_static is False


def test_hard_cut_detection_and_uncut_splitting():
    scene_a = _textured_bg(seed=11)
    scene_b = cv2.cvtColor(_textured_bg(seed=99), cv2.COLOR_BGR2RGB)
    # Shift hue dramatically for scene B
    scene_b[:, :, 0] = 220
    scene_b[:, :, 2] = 30
    frames = [scene_a.copy() for _ in range(30)] + [scene_b.copy() for _ in range(60)]
    times = [i / 10.0 for i in range(90)]
    cuts = detect_cuts(frames, times)
    assert len(cuts) == 1
    assert 2.8 <= cuts[0] <= 3.2
    ranges = split_uncut_ranges(times, cuts, min_duration_sec=5.0)
    # First 3.0s segment discarded; second 5.9s segment kept
    assert len(ranges) == 1
    assert ranges[0][0] >= 29


def test_bottom_subtitle_changes_do_not_trigger_cut_or_shake():
    base = _textured_bg(seed=21)
    frames = []
    times = []
    for i in range(60):
        f = base.copy()
        # Rapidly flashing bright white/black banner strictly inside bottom 18% subtitle strip
        color = (255, 255, 255) if (i % 4 < 2) else (10, 10, 10)
        cv2.rectangle(f, (20, 232), (460, 266), color, -1)
        if i % 4 < 2:
            cv2.putText(f, f"SUBTITLE LINE {i}", (50, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        frames.append(f)
        times.append(i / 10.0)
    assert detect_cuts(frames, times) == []
    stab = measure_camera_stability(frames, times)
    assert stab.is_static is True


def test_foreground_face_filtering_and_person_rules(monkeypatch: pytest.MonkeyPatch):
    class _StubDetector:
        def detect(self, _frame):
            # Two large foreground faces + one tiny background passerby
            return [
                (80.0, 60.0, 80.0, 90.0, 0.95),
                (260.0, 65.0, 72.0, 80.0, 0.91),
                (400.0, 120.0, 10.0, 12.0, 0.80),  # tiny < 6% height
            ]

    dummy = np.zeros((270, 480, 3), dtype=np.uint8)
    boxes = count_foreground_faces(dummy, _StubDetector())  # type: ignore[arg-type]
    fg = [b for b in boxes if b.is_foreground]
    assert len(fg) == 2

    th = VisualThresholds()
    ok_conv, *_ = _evaluate_person_counts([2, 2, 2, 1, 2], "conversation", th)
    assert ok_conv is True
    bad_conv, *_ = _evaluate_person_counts([1, 1, 1, 1, 1], "conversation", th)
    assert bad_conv is False

    ok_obj, *_ = _evaluate_person_counts([1, 1, 1, 1, 0], "object_interaction", th)
    assert ok_obj is True
    pov_obj, note_pov, *_ = _evaluate_person_counts([0, 0, 0, 0, 0], "object_interaction", th)
    assert pov_obj is False
    assert "pov_no_face" in note_pov
    multi_obj, *_ = _evaluate_person_counts([1, 2, 2, 1, 1], "object_interaction", th)
    assert multi_obj is False


def test_split_screen_heuristic_and_db_visual_columns(tmp_path):
    # Strong vertical seam in exact center (pixel-locked across frames)
    f = np.full((270, 480, 3), 80, dtype=np.uint8)
    f[:, 240:] = 190
    assert detect_split_screen([f, f, f]) is True

    # Moving vertical pillar across frames (simulates handheld street interview) -> NOT split screen
    moving = []
    for pos in (200, 225, 248, 270, 292):
        mf = np.full((270, 480, 3), 80, dtype=np.uint8)
        mf[:, pos:] = 190
        moving.append(mf)
    assert detect_split_screen(moving) is False

    # Partial/broken vertical edge (<78% continuity) -> NOT split screen
    partial = np.full((270, 480, 3), 80, dtype=np.uint8)
    partial[70:190, 240:] = 240
    assert detect_split_screen([partial, partial, partial]) is False

    solid = _textured_bg(seed=5)
    assert detect_split_screen([solid, solid, solid]) is False

    with DiscoveryDB(tmp_path / "vis.db") as db:
        db.upsert_channel(channel_id="UCVIS00000000000001", title="Vis Test")
        db.save_channel_visual(
            "UCVIS00000000000001",
            visual_status="pass",
            visual_score=88.5,
            clean_segments_count=3,
            clean_seconds_total=25.0,
            sampled_seconds_total=45.0,
            avg_static_score=91.2,
            cut_count=1,
            face_summary={"p50": 2, "ratio_ge2": 0.9},
            thumbs=["UCVIS00000000000001/w1_abc.jpg"],
            note="达标",
        )
        rows = db.list_channels(visual_status="pass")
        assert len(rows) == 1
        assert rows[0]["clean_segments_count"] == 3
        assert rows[0]["visual_thumbs"] == ["UCVIS00000000000001/w1_abc.jpg"]
        assert db.stats()["channels"]["visual_pass"] == 1


def test_probe_channel_visual_early_exit_passes_on_single_clean_segment(tmp_path, monkeypatch):
    from youtube_channel_discoverer import visual_probe
    from youtube_channel_discoverer.config import DiscoverConfig
    from youtube_channel_discoverer.visual_qc import WindowVisualResult

    calls: list[tuple[str, int]] = []

    def _fake_probe_video(_sess, _cfg, vid, **kwargs):
        calls.append((vid, kwargs["stop_after_clean"]))
        return [WindowVisualResult(0.0, 15.0, 150, [], [], clean_segments_count=1, clean_seconds_total=10.0)], None

    monkeypatch.setattr(visual_probe, "probe_video_visual", _fake_probe_video)
    summary = visual_probe.probe_channel_visual(
        None,  # type: ignore[arg-type]
        DiscoverConfig(),
        "UC_EARLY",
        ["vid_one", "vid_two"],
        target_kind="conversation",
        detector=None,  # type: ignore[arg-type]
        thumbs_root=tmp_path,
        stop_after_clean=1,
    )
    assert summary.visual_status == "pass"
    assert summary.clean_segments_count == 1
    assert calls == [("vid_one", 1)]


def test_measure_face_motion_rejects_static_avatar_and_allows_real_motion():
    from youtube_channel_discoverer.visual_qc import analyze_continuous_window, measure_face_motion

    base = _textured_bg(seed=33)
    cv2.rectangle(base, (120, 60), (200, 150), (190, 195, 220), -1)
    cv2.rectangle(base, (280, 60), (360, 150), (185, 190, 215), -1)
    fboxes = [(120.0, 60.0, 80.0, 90.0), (280.0, 60.0, 80.0, 90.0)]

    # Frozen 2D/AI illustration with slight H.264 compression shimmer (+/- 1 gray level)
    rng = np.random.default_rng(7)
    static_frames = [
        np.clip(base.astype(np.int16) + rng.integers(-1, 2, size=base.shape), 0, 255).astype(np.uint8)
        for _ in range(60)
    ]
    fg_map = {i: fboxes for i in range(0, 60, 5)}
    mad_s, act_s, is_static_s = measure_face_motion(static_frames, fg_map)
    assert is_static_s is True
    assert mad_s < 1.6
    assert act_s < 0.04

    # Real speaking face: mouth/head inside first face box moves subtly across frames
    live_frames = []
    for i in range(60):
        f = base.copy()
        shift = int(6 * np.sin(i * 0.4))
        cv2.rectangle(f, (135 + shift, 85), (185 + shift, 130), (120, 100, 110), -1)
        live_frames.append(f)
    mad_l, act_l, is_static_l = measure_face_motion(live_frames, fg_map)
    assert is_static_l is False
    assert mad_l > 5.0
    assert act_l > 0.04

    # End-to-end inside analyze_continuous_window: static avatar segment must NOT pass!
    class _TwoFaceStub:
        def detect(self, _frame):
            return [
                (120.0, 60.0, 80.0, 90.0, 0.96),
                (280.0, 60.0, 80.0, 90.0, 0.95),
            ]

    times = [i / 10.0 for i in range(60)]
    w_static = analyze_continuous_window(static_frames, times, target_kind="conversation", detector=_TwoFaceStub())  # type: ignore[arg-type]
    assert w_static.clean_segments_count == 0
    assert w_static.uncut_segments[0].static_avatar_suspected is True
    assert w_static.best_frame_label.startswith("STAT ")

    w_live = analyze_continuous_window(live_frames, times, target_kind="conversation", detector=_TwoFaceStub())  # type: ignore[arg-type]
    assert w_live.clean_segments_count == 1
    assert w_live.uncut_segments[0].static_avatar_suspected is False
    assert w_live.best_frame_label.startswith("OK ")


def test_pip_overlay_and_split_screen_hard_reject():
    from youtube_channel_discoverer.visual_qc import analyze_continuous_window, detect_pip_overlay

    # Build a 480x270 main frame with a persistent top-right floating PiP box containing a moving face
    bg = np.full((270, 480, 3), (125, 110, 95), dtype=np.uint8)
    frames_pip = []
    frames_clean = []
    for i in range(60):
        # Clean full-screen frame: person on right side without any rectangular PiP border
        fc = bg.copy()
        shift = int(5 * np.sin(i * 0.4))
        cv2.rectangle(fc, (365 + shift, 55), (415 + shift, 110), (140, 120, 100), -1)
        frames_clean.append(fc)

        # PiP frame: dark inset box at x=[325..460], y=[20..150] with bright crisp border
        fp = bg.copy()
        cv2.rectangle(fp, (325, 20), (460, 150), (35, 35, 40), -1)
        cv2.rectangle(fp, (325, 20), (460, 150), (225, 225, 225), 2)
        cv2.rectangle(fp, (365 + shift, 55), (415 + shift, 110), (185, 165, 150), -1)
        frames_pip.append(fp)

    fg_map = {i: [(365.0, 55.0, 50.0, 55.0)] for i in range(0, 60, 5)}
    assert detect_pip_overlay(frames_pip, fg_map) is True
    assert detect_pip_overlay(frames_clean, fg_map) is False

    class _PipFaceStub:
        def detect(self, _frame):
            return [(365.0, 55.0, 50.0, 55.0, 0.96)]

    times = [i / 10.0 for i in range(60)]
    w_pip = analyze_continuous_window(frames_pip, times, target_kind="object_interaction", detector=_PipFaceStub())  # type: ignore[arg-type]
    assert w_pip.clean_segments_count == 0
    assert w_pip.uncut_segments[0].pip_suspected is True
    assert w_pip.best_frame_label.startswith("PIP ")

    # Split-screen must also hard-fail when fail_on_split_screen=True
    split_frames = []
    for i in range(60):
        sf = np.full((270, 480, 3), 70, dtype=np.uint8)
        sf[:, 240:] = 200
        sh = int(5 * np.sin(i * 0.4))
        cv2.rectangle(sf, (80 + sh, 80), (140 + sh, 150), (170, 150, 130), -1)
        cv2.rectangle(sf, (320 + sh, 80), (380 + sh, 150), (90, 80, 70), -1)
        split_frames.append(sf)

    class _SplitFaceStub:
        def detect(self, _frame):
            return [(80.0, 80.0, 60.0, 70.0, 0.96), (320.0, 80.0, 60.0, 70.0, 0.95)]

    w_split = analyze_continuous_window(split_frames, times, target_kind="conversation", detector=_SplitFaceStub())  # type: ignore[arg-type]
    assert w_split.clean_segments_count == 0
    assert w_split.uncut_segments[0].split_screen_suspected is True
    assert w_split.best_frame_label.startswith("SPLIT ")


def test_object_interaction_clear_face_rules():
    # Sharp textured frame
    sharp_frame = _textured_bg(w=480, h=270, seed=55)
    # Blurry frame
    blurry_frame = cv2.GaussianBlur(sharp_frame, (21, 21), 8.0)

    class _ClearFaceStub:
        def detect(self, _frame):
            return [(180.0, 60.0, 60.0, 72.0, 0.94)]  # h_ratio=0.267, score=0.94

    class _SmallFaceStub:
        def detect(self, _frame):
            return [(180.0, 60.0, 20.0, 24.0, 0.94)]  # h_ratio=0.089 (<0.11)

    class _PancakeStub:
        def detect(self, _frame):
            return [(120.0, 30.0, 150.0, 165.0, 0.87)]  # h_ratio=0.611 (>0.55), score=0.87 (<0.88)

    th = VisualThresholds()
    # Clear sharp human face passes
    res_ok = count_foreground_faces(
        sharp_frame,
        _ClearFaceStub(),  # type: ignore[arg-type]
        min_face_height_ratio=th.obj_min_face_height_ratio,
        max_face_height_ratio=th.obj_max_face_height_ratio,
        min_face_score=th.obj_min_face_score,
        min_face_sharpness=th.obj_min_face_sharpness,
    )
    assert sum(1 for b in res_ok if b.is_foreground) == 1

    # Blurry face rejected
    res_blur = count_foreground_faces(
        blurry_frame,
        _ClearFaceStub(),  # type: ignore[arg-type]
        min_face_height_ratio=th.obj_min_face_height_ratio,
        max_face_height_ratio=th.obj_max_face_height_ratio,
        min_face_score=th.obj_min_face_score,
        min_face_sharpness=th.obj_min_face_sharpness,
    )
    assert sum(1 for b in res_blur if b.is_foreground) == 0

    # Too-small face rejected for object_interaction
    res_small = count_foreground_faces(
        sharp_frame,
        _SmallFaceStub(),  # type: ignore[arg-type]
        min_face_height_ratio=th.obj_min_face_height_ratio,
        max_face_height_ratio=th.obj_max_face_height_ratio,
        min_face_score=th.obj_min_face_score,
        min_face_sharpness=th.obj_min_face_sharpness,
    )
    assert sum(1 for b in res_small if b.is_foreground) == 0

    # Oversized food/pancake pareidolia rejected
    res_pan = count_foreground_faces(
        sharp_frame,
        _PancakeStub(),  # type: ignore[arg-type]
        min_face_height_ratio=th.obj_min_face_height_ratio,
        max_face_height_ratio=th.obj_max_face_height_ratio,
        min_face_score=th.obj_min_face_score,
        min_face_sharpness=th.obj_min_face_sharpness,
    )
    assert sum(1 for b in res_pan if b.is_foreground) == 0


def test_measure_face_motion_catches_ken_burns_static_illustration():
    from youtube_channel_discoverer.visual_qc import measure_face_motion

    # Textured static portrait warped with a slow smooth Ken Burns zoom (~1.5%/sec)
    canvas = _textured_bg(w=640, h=360, seed=77)
    cv2.rectangle(canvas, (220, 90), (340, 220), (200, 175, 160), -1)
    cv2.rectangle(canvas, (245, 125), (270, 145), (40, 40, 45), -1)
    cv2.rectangle(canvas, (290, 125), (315, 145), (40, 40, 45), -1)
    cv2.rectangle(canvas, (255, 175), (305, 190), (140, 75, 75), -1)

    frames_kb = []
    fg_map = {}
    for i in range(60):
        # Smooth crop shrinkage + tiny pan simulating slow Ken Burns on a frozen AI illustration
        zoom = 1.0 + 0.0018 * i
        cw, ch = int(round(480 / zoom)), int(round(270 / zoom))
        x0 = 40 + int(round(i * 0.25))
        y0 = 25 + int(round(i * 0.12))
        crop = cv2.resize(canvas[y0 : y0 + ch, x0 : x0 + cw], (480, 270), interpolation=cv2.INTER_LINEAR)
        frames_kb.append(crop)
        if i % 5 == 0:
            fx = (220 - x0) * (480.0 / cw)
            fy = (90 - y0) * (270.0 / ch)
            fw = 120 * (480.0 / cw)
            fh = 130 * (270.0 / ch)
            fg_map[i] = [(fx, fy, fw, fh)]

    mad, act, is_static = measure_face_motion(frames_kb, fg_map)
    assert is_static is True, f"Ken Burns static illustration slipped through: mad={mad:.3f}, act={act:.4f}"
    assert mad < 1.6

