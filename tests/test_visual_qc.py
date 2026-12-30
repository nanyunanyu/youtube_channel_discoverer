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
