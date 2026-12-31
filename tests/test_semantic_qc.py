from __future__ import annotations

import numpy as np
import pytest

from youtube_channel_discoverer.semantic_qc import (
    AggregateSemanticResult,
    FrameSemanticResult,
    SemanticThresholds,
    _hand_crop_from_keypoints,
    _wrist_overlaps_obj_box,
    aggregate_semantic_results,
)
from youtube_channel_discoverer.thumb_screen import evaluate_thumb_counts
from youtube_channel_discoverer.visual_qc import VisualThresholds, analyze_continuous_window


def test_hand_crop_and_wrist_overlap_geometry():
    # 640x360 frame with visible right shoulder (6), elbow (8), wrist (10)
    kps_xy = np.zeros((17, 2), dtype=np.float32)
    kps_cf = np.zeros((17,), dtype=np.float32)
    kps_xy[5], kps_cf[5] = (240.0, 120.0), 0.9
    kps_xy[6], kps_cf[6] = (380.0, 120.0), 0.9
    kps_xy[8], kps_cf[8] = (410.0, 200.0), 0.9
    kps_xy[10], kps_cf[10] = (340.0, 230.0), 0.92

    reg = _hand_crop_from_keypoints(
        (360, 640),
        kps_xy,
        kps_cf,
        side="right",
        wrist_idx=10,
        elbow_idx=8,
        shoulder_idx=6,
        other_shoulder_idx=5,
        thresholds=SemanticThresholds(),
    )
    assert reg is not None
    x0, y0, x1, y1 = reg.crop_box
    assert 0 <= x0 < x1 <= 640
    assert 0 <= y0 < y1 <= 360
    # Crop should extend slightly forward from elbow->wrist along x<340
    cx = (x0 + x1) * 0.5
    assert cx < 340.0

    # Object overlapping wrist passes; distant table object does not
    assert _wrist_overlaps_obj_box(reg.wrist_xy, reg.crop_box, (300.0, 200.0, 355.0, 260.0)) is True
    assert _wrist_overlaps_obj_box(reg.wrist_xy, reg.crop_box, (20.0, 20.0, 90.0, 90.0)) is False

    # Low-confidence wrist returns None
    kps_cf[10] = 0.1
    assert (
        _hand_crop_from_keypoints(
            (360, 640),
            kps_xy,
            kps_cf,
            side="right",
            wrist_idx=10,
            elbow_idx=8,
            shoulder_idx=6,
            other_shoulder_idx=5,
            thresholds=SemanticThresholds(),
        )
        is None
    )


def test_aggregate_semantic_results_ai_and_hand_object():
    ai_frames = [
        FrameSemanticResult(ai_frame_prob=0.82, ai_face_prob=0.78, ai_suspected=True),
        FrameSemanticResult(ai_frame_prob=0.75, ai_face_prob=0.80, ai_suspected=True),
        FrameSemanticResult(ai_frame_prob=0.22, ai_face_prob=0.18, ai_suspected=False),
    ]
    agg_ai = aggregate_semantic_results(ai_frames, target_kind="conversation", is_thumb_screen=False)
    assert agg_ai.ai_illustration_suspected is True
    assert agg_ai.ai_suspected_ratio == pytest.approx(2.0 / 3.0)
    assert agg_ai.holding_object_ok is True  # conversation ignores holding check

    obj_fail = [
        FrameSemanticResult(ai_frame_prob=0.15, hands_visible=True, hand_hold_prob=0.20, person_hold_prob=0.18, holding_object=False),
        FrameSemanticResult(ai_frame_prob=0.18, hands_visible=True, hand_hold_prob=0.25, person_hold_prob=0.20, holding_object=False),
        FrameSemanticResult(ai_frame_prob=0.20, hands_visible=False, person_hold_prob=0.15, holding_object=False),
    ]
    agg_noobj = aggregate_semantic_results(obj_fail, target_kind="object_interaction", is_thumb_screen=False)
    assert agg_noobj.ai_illustration_suspected is False
    assert agg_noobj.holding_object_ok is False
    assert agg_noobj.no_hand_object_suspected is True

    obj_pass = [
        FrameSemanticResult(ai_frame_prob=0.12, hands_visible=True, hand_hold_prob=0.78, person_hold_prob=0.80, holding_object=True, coco_held_labels=["knife"]),
        FrameSemanticResult(ai_frame_prob=0.14, hands_visible=True, hand_hold_prob=0.70, person_hold_prob=0.65, holding_object=True, coco_held_labels=["bowl"]),
        FrameSemanticResult(ai_frame_prob=0.16, hands_visible=False, person_hold_prob=0.35, holding_object=False),
    ]
    agg_ok = aggregate_semantic_results(obj_pass, target_kind="object_interaction", is_thumb_screen=False)
    assert agg_ok.holding_object_ok is True
    assert agg_ok.no_hand_object_suspected is False
    assert agg_ok.coco_held_labels == ["knife", "bowl"]


def test_thumb_screen_semantic_integration():
    sem_ai = AggregateSemanticResult(
        sample_count=6,
        ai_frame_prob_max=0.88,
        ai_face_prob_max=0.91,
        ai_suspected_ratio=0.67,
        ai_illustration_suspected=True,
    )
    st_ai, note_ai = evaluate_thumb_counts([2, 2, 2, 2, 2, 2], "conversation", semantic=sem_ai)
    assert st_ai == "fail"
    assert "AI插画" in note_ai

    sem_ai_mid = AggregateSemanticResult(
        sample_count=6,
        ai_frame_prob_max=0.70,
        ai_suspected_ratio=0.33,
        ai_illustration_suspected=False,
    )
    st_mid, note_mid = evaluate_thumb_counts([2, 2, 2, 2, 2, 2], "conversation", semantic=sem_ai_mid)
    assert st_mid == "borderline"
    assert "疑似AI插画" in note_mid

    sem_noobj = AggregateSemanticResult(
        sample_count=6,
        holding_object_ratio=0.0,
        hand_hold_prob_mean=0.18,
        person_hold_prob_mean=0.20,
        no_hand_object_suspected=True,
        holding_object_ok=False,
    )
    st_noobj, note_noobj = evaluate_thumb_counts([1, 1, 1, 1, 1, 1], "object_interaction", semantic=sem_noobj)
    assert st_noobj == "fail"
    assert "未见手持物品" in note_noobj

    sem_obj_border = AggregateSemanticResult(
        sample_count=6,
        holding_object_ratio=0.33,
        hand_hold_prob_mean=0.48,
        person_hold_prob_mean=0.49,
        coco_held_labels=["cup"],
    )
    st_ob, note_ob = evaluate_thumb_counts([1, 1, 1, 1, 1, 1], "object_interaction", semantic=sem_obj_border)
    assert st_ob == "borderline"
    assert "手持偏少" in note_ob

    sem_obj_ok = AggregateSemanticResult(
        sample_count=6,
        holding_object_ratio=0.83,
        hand_hold_prob_mean=0.81,
        person_hold_prob_mean=0.76,
        coco_held_labels=["knife"],
    )
    st_ok, note_ok = evaluate_thumb_counts([1, 1, 1, 1, 1, 1], "object_interaction", semantic=sem_obj_ok)
    assert st_ok == "pass"
    assert "knife" in note_ok


def test_analyze_continuous_window_rejects_ai_and_no_hand_object():
    import cv2

    base = np.full((270, 480, 3), (75, 95, 115), dtype=np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(40):
        x, y = int(rng.integers(10, 440)), int(rng.integers(10, 190))
        cv2.rectangle(base, (x, y), (x + 24, y + 20), tuple(int(c) for c in rng.integers(40, 230, 3)), -1)

    frames = []
    for i in range(60):
        f = base.copy()
        shift = int(5 * np.sin(i * 0.45))
        cv2.rectangle(f, (200 + shift, 70), (260 + shift, 145), (180, 150, 130), -1)
        frames.append(f)
    times = [i / 10.0 for i in range(60)]

    class _OneFaceStub:
        def detect(self, _frame):
            return [(200.0, 70.0, 60.0, 75.0, 0.96)]

    class _FakeAI:
        def analyze_frames(self, frames, **kwargs):
            return [
                FrameSemanticResult(ai_frame_prob=0.90, ai_face_prob=0.85, ai_suspected=True)
                for _ in frames
            ]

    class _FakeEmptyHand:
        def analyze_frames(self, frames, **kwargs):
            return [
                FrameSemanticResult(
                    ai_frame_prob=0.10,
                    ai_suspected=False,
                    hands_visible=True,
                    hand_count=2,
                    hand_hold_prob=0.15,
                    person_hold_prob=0.18,
                    combined_hold_score=0.16,
                    holding_object=False,
                )
                for _ in frames
            ]

    class _FakeHolding:
        def analyze_frames(self, frames, **kwargs):
            return [
                FrameSemanticResult(
                    ai_frame_prob=0.10,
                    ai_suspected=False,
                    hands_visible=True,
                    hand_count=1,
                    hand_hold_prob=0.82,
                    person_hold_prob=0.79,
                    combined_hold_score=0.88,
                    holding_object=True,
                    coco_held_labels=["bottle"],
                )
                for _ in frames
            ]

    w_ai = analyze_continuous_window(
        frames, times, target_kind="object_interaction", detector=_OneFaceStub(), semantic_analyzer=_FakeAI()  # type: ignore[arg-type]
    )
    assert w_ai.clean_segments_count == 0
    assert w_ai.uncut_segments[0].ai_illustration_suspected is True
    assert w_ai.best_frame_label.startswith("AI ")

    w_empty = analyze_continuous_window(
        frames, times, target_kind="object_interaction", detector=_OneFaceStub(), semantic_analyzer=_FakeEmptyHand()  # type: ignore[arg-type]
    )
    assert w_empty.clean_segments_count == 0
    assert w_empty.uncut_segments[0].no_hand_object_suspected is True
    assert w_empty.best_frame_label.startswith("NOOBJ ")

    w_ok = analyze_continuous_window(
        frames, times, target_kind="object_interaction", detector=_OneFaceStub(), semantic_analyzer=_FakeHolding()  # type: ignore[arg-type]
    )
    assert w_ok.clean_segments_count == 1
    assert w_ok.uncut_segments[0].coco_held_labels == ["bottle"]
    assert w_ok.best_frame_label.startswith("OK ")

    # Also verify conversation does NOT require held object
    w_conv_ok = analyze_continuous_window(
        frames,
        times,
        target_kind="conversation",
        detector=_OneFaceStub(),  # type: ignore[arg-type]
        semantic_analyzer=_FakeEmptyHand(),
        thresholds=VisualThresholds(conv_min_ge2_ratio=0.0),
    )
    assert w_conv_ok.uncut_segments[0].no_hand_object_suspected is False
