"""Unit tests for category-isolated face banks, outfit/bg clustering, and 15s/60s duration quotas."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from youtube_channel_discoverer.face_bank_db import FaceBankDB
from youtube_channel_discoverer.face_bank_engine import (
    FaceBankPolicy,
    export_bank_reports,
    resolve_and_admit,
    review_track,
    vec_cosine,
)
from youtube_channel_discoverer.face_bank_extract import (
    extract_background_descriptor,
    extract_outfit_descriptor,
)


def _unit_vec(seed: int, dim: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype("<f4")
    return (v / np.linalg.norm(v)).astype("<f4")


def _perturbed(base: np.ndarray, seed: int, noise: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base + noise * rng.standard_normal(base.shape).astype("<f4")
    return (v / np.linalg.norm(v)).astype("<f4")


def _add_synthetic_clip(
    db: FaceBankDB,
    clip_id: str,
    *,
    video_id: str,
    duration_sec: float,
    tracks: list[dict],
) -> None:
    payload = []
    for t in tracks:
        face_v = t["face_vec"]
        templates = [
            (float(t.get("start_sec", 0.0)) + 0.5, 0.9, _perturbed(face_v, int(t.get("seed", 1)) * 10 + 1, 0.03)),
            (float(t.get("start_sec", 0.0)) + 1.5, 0.9, _perturbed(face_v, int(t.get("seed", 1)) * 10 + 2, 0.03)),
            (float(t.get("start_sec", 0.0)) + 2.5, 0.9, _perturbed(face_v, int(t.get("seed", 1)) * 10 + 3, 0.03)),
        ]
        payload.append(
            {
                "start_sec": float(t.get("start_sec", 0.0)),
                "end_sec": float(t.get("end_sec", duration_sec)),
                "observed_frames": 10,
                "templates": templates,
                "outfit_vec": t.get("outfit_vec"),
                "outfit_conf": float(t.get("outfit_conf", 0.9)),
                "bg_vec": t.get("bg_vec"),
                "bg_conf": float(t.get("bg_conf", 0.7)),
            }
        )
    db.save_extracted_clip(
        clip_id=clip_id,
        meta={"video_id": video_id, "channel_title": f"Ch_{video_id}", "path": f"/tmp/{clip_id}.mp4"},
        fingerprint=f"fp_{clip_id}",
        duration_sec=duration_sec,
        model_version="test-model-v1",
        tracks_payload=payload,
    )


def test_namespace_isolation_strict(tmp_path: Path) -> None:
    conv_path = tmp_path / "face_bank_conversation.sqlite3"
    obj_path = tmp_path / "face_bank_object_interaction.sqlite3"
    face_a = _unit_vec(101)
    bg_1 = _unit_vec(201, 64)
    outfit_1 = _unit_vec(301, 64)

    with FaceBankDB(conv_path, "conversation") as cdb:
        _add_synthetic_clip(
            cdb,
            "c1",
            video_id="vid_1",
            duration_sec=12.0,
            tracks=[{"face_vec": face_a, "bg_vec": bg_1, "outfit_vec": outfit_1, "seed": 1}],
        )
        c_stats = resolve_and_admit(cdb)
        c_person = cdb.conn.execute("SELECT person_id FROM people").fetchone()["person_id"]
        assert c_person.startswith("conv_p_")
        assert c_stats["people_count"] == 1
        assert c_stats["clips"]["admitted"] == 1

    # Opening conversation DB as object_interaction MUST raise ValueError
    with pytest.raises(ValueError, match="隔离冲突"):
        FaceBankDB(conv_path, "object_interaction")

    # Same face in object_interaction bank gets an independent obj_p_ ID and fresh 15s/60s quota
    with FaceBankDB(obj_path, "object_interaction") as odb:
        _add_synthetic_clip(
            odb,
            "o1",
            video_id="vid_1",
            duration_sec=12.0,
            tracks=[{"face_vec": face_a, "bg_vec": bg_1, "outfit_vec": outfit_1, "seed": 2}],
        )
        o_stats = resolve_and_admit(odb)
        o_person = odb.conn.execute("SELECT person_id FROM people").fetchone()["person_id"]
        assert o_person.startswith("obj_p_")
        assert o_person != c_person
        assert o_stats["people_count"] == 1
        assert o_stats["clips"]["admitted"] == 1


def test_multiperson_cross_video_same_person_and_15s_cap(tmp_path: Path) -> None:
    """A talks with B in vid1 (12s), then A talks with C in vid2 (12s, same bg+outfit) -> A merges & hits >15s cap."""
    db_path = tmp_path / "face_bank_conversation.sqlite3"
    face_a = _unit_vec(11)
    face_b = _unit_vec(22)
    face_c = _unit_vec(33)
    bg_studio = _unit_vec(44, 64)
    outfit_a = _unit_vec(55, 64)
    outfit_b = _unit_vec(66, 64)
    outfit_c = _unit_vec(77, 64)

    with FaceBankDB(db_path, "conversation") as db:
        _add_synthetic_clip(
            db,
            "clip_ab",
            video_id="vid_ab",
            duration_sec=12.0,
            tracks=[
                {"face_vec": face_a, "bg_vec": bg_studio, "outfit_vec": outfit_a, "seed": 1},
                {"face_vec": face_b, "bg_vec": bg_studio, "outfit_vec": outfit_b, "seed": 2},
            ],
        )
        _add_synthetic_clip(
            db,
            "clip_ac",
            video_id="vid_ac",
            duration_sec=12.0,
            tracks=[
                {"face_vec": _perturbed(face_a, 9, 0.04), "bg_vec": _perturbed(bg_studio, 10, 0.05), "outfit_vec": _perturbed(outfit_a, 11, 0.05), "seed": 3},
                {"face_vec": face_c, "bg_vec": bg_studio, "outfit_vec": outfit_c, "seed": 4},
            ],
        )
        stats = resolve_and_admit(db)
        assert stats["people_count"] == 3  # A, B, C (A merged across clip_ab and clip_ac!)
        c1 = db.get_clip("clip_ab")
        c2 = db.get_clip("clip_ac")
        assert c1["admission_status"] == "admitted"
        assert c2["admission_status"] == "quota_exceeded"
        assert pytest.approx(c2["max_allowed_sec"], abs=0.01) == 3.0

        # Rule 3.A: rejected clip_ac must NOT add to C's or A's admitted duration
        pids = {
            r["person_id"]: float(r["total_admitted_sec"])
            for r in db.conn.execute("SELECT person_id, total_admitted_sec FROM people").fetchall()
        }
        assert sorted(pids.values()) == [0.0, 12.0, 12.0]

        # Now add a 3.0s clip of A+C in the same studio/outfit -> fits exact remaining 3.0s!
        _add_synthetic_clip(
            db,
            "clip_ac_short",
            video_id="vid_ac2",
            duration_sec=3.0,
            tracks=[
                {"face_vec": _perturbed(face_a, 12, 0.04), "bg_vec": _perturbed(bg_studio, 13, 0.05), "outfit_vec": _perturbed(outfit_a, 14, 0.05), "seed": 5},
                {"face_vec": _perturbed(face_c, 15, 0.04), "bg_vec": bg_studio, "outfit_vec": outfit_c, "seed": 6},
            ],
        )
        resolve_and_admit(db)
        c3 = db.get_clip("clip_ac_short")
        assert c3["admission_status"] == "admitted"
        pids2 = sorted(
            float(r["total_admitted_sec"])
            for r in db.conn.execute("SELECT total_admitted_sec FROM people").fetchall()
        )
        assert pids2 == [3.0, 12.0, 15.0]


def test_rule_1a_outfit_or_bg_change_and_60s_total_cap(tmp_path: Path) -> None:
    """Changing outfit OR background opens a new <=15s cluster, until 60s total cap stops admission."""
    db_path = tmp_path / "face_bank_object_interaction.sqlite3"
    face_a = _unit_vec(501)
    bg_same = _unit_vec(601, 64)
    outfit_same = _unit_vec(701, 64)

    with FaceBankDB(db_path, "object_interaction") as db:
        # 1. Baseline (bg_same, outfit_same) -> 12s
        _add_synthetic_clip(
            db, "clip_1", video_id="v1", duration_sec=12.0,
            tracks=[{"face_vec": face_a, "bg_vec": bg_same, "outfit_vec": outfit_same, "seed": 1}],
        )
        # 2. Same bg, DIFFERENT outfit -> new cluster under Rule 1.A (total 24s)
        _add_synthetic_clip(
            db, "clip_2", video_id="v2", duration_sec=12.0,
            tracks=[{"face_vec": face_a, "bg_vec": bg_same, "outfit_vec": _unit_vec(702, 64), "seed": 2}],
        )
        # 3. DIFFERENT bg, same outfit -> new cluster under Rule 1.A (total 36s)
        _add_synthetic_clip(
            db, "clip_3", video_id="v3", duration_sec=12.0,
            tracks=[{"face_vec": face_a, "bg_vec": _unit_vec(603, 64), "outfit_vec": outfit_same, "seed": 3}],
        )
        # 4 & 5. Different bg & outfit -> 48s, 60s
        _add_synthetic_clip(
            db, "clip_4", video_id="v4", duration_sec=12.0,
            tracks=[{"face_vec": face_a, "bg_vec": _unit_vec(604, 64), "outfit_vec": _unit_vec(704, 64), "seed": 4}],
        )
        _add_synthetic_clip(
            db, "clip_5", video_id="v5", duration_sec=12.0,
            tracks=[{"face_vec": face_a, "bg_vec": _unit_vec(605, 64), "outfit_vec": _unit_vec(705, 64), "seed": 5}],
        )
        # 6. Brand new bg & outfit, 8s -> exceeds 60s total cap!
        _add_synthetic_clip(
            db, "clip_6", video_id="v6", duration_sec=8.0,
            tracks=[{"face_vec": face_a, "bg_vec": _unit_vec(606, 64), "outfit_vec": _unit_vec(706, 64), "seed": 6}],
        )

        stats = resolve_and_admit(db)
        assert stats["people_count"] == 1
        assert stats["scene_clusters_count"] == 5
        assert stats["clips"]["admitted"] == 5
        assert stats["clips"]["quota_exceeded"] == 1
        assert pytest.approx(stats["max_person_admitted_sec"], abs=0.01) == 60.0
        assert pytest.approx(stats["max_cluster_admitted_sec"], abs=0.01) == 12.0
        c6 = db.get_clip("clip_6")
        assert c6["admission_status"] == "quota_exceeded"
        assert pytest.approx(c6["max_allowed_sec"], abs=0.01) == 0.0
        assert "总时长上限60s" in c6["quota_detail"]


def test_same_clip_overlap_prevents_merge_and_manual_review_recomputes(tmp_path: Path) -> None:
    db_path = tmp_path / "face_bank_conversation.sqlite3"
    face_twin = _unit_vec(901)
    bg = _unit_vec(902, 64)
    outfit = _unit_vec(903, 64)

    with FaceBankDB(db_path, "conversation") as db:
        # Two simultaneous tracks in the same clip with near-identical embeddings -> overlap conflict!
        _add_synthetic_clip(
            db,
            "clip_overlap",
            video_id="vid_ov",
            duration_sec=10.0,
            tracks=[
                {"face_vec": face_twin, "bg_vec": bg, "outfit_vec": outfit, "start_sec": 0.0, "end_sec": 10.0, "seed": 1},
                {"face_vec": _perturbed(face_twin, 2, 0.02), "bg_vec": bg, "outfit_vec": outfit, "start_sec": 0.0, "end_sec": 10.0, "seed": 2},
            ],
        )
        resolve_and_admit(db)
        clip = db.get_clip("clip_overlap")
        assert clip["admission_status"] == "pending_review"
        rows = db.conn.execute("SELECT track_id, match_state, person_id FROM tracks ORDER BY track_id").fetchall()
        states = sorted(r["match_state"] for r in rows)
        assert states == ["new", "pending"]

        new_row = next(r for r in rows if r["match_state"] == "new")
        pend_row = next(r for r in rows if r["match_state"] == "pending")

        # Attempting to force-merge overlapping track into same person MUST raise ValueError
        with pytest.raises(ValueError, match="时间重叠冲突"):
            review_track(db, pend_row["track_id"], person_id=new_row["person_id"])

        # Human confirms pend_row as a distinct new person -> clip becomes admitted!
        stats = review_track(db, pend_row["track_id"], new_person=True)
        assert stats["people_count"] == 2
        assert db.get_clip("clip_overlap")["admission_status"] == "admitted"

        # Reports export works cleanly
        reports = export_bank_reports(db, tmp_path / "reports", policy=FaceBankPolicy())
        for p in reports.values():
            assert p.is_file()


def test_outfit_and_background_descriptors_separate_scenes() -> None:
    def _synth_frame(bg_bgr: tuple[int, int, int], shirt_bgr: tuple[int, int, int], subtitle_bgr: tuple[int, int, int]) -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:, :] = bg_bgr
        # Add wall texture stripes in background
        for x in range(20, 640, 60):
            cv2.line(img, (x, 0), (x, 290), (min(255, bg_bgr[0] + 25), bg_bgr[1], bg_bgr[2]), 2)
        # Torso below face box (280, 60, 80, 80) -> y in [152..280], x in [236..404]
        cv2.rectangle(img, (230, 145), (410, 295), shirt_bgr, -1)
        # Face region
        cv2.rectangle(img, (280, 60), (360, 140), (180, 195, 225), -1)
        # Bottom subtitle strip (bottom 18% -> y >= 295) should be ignored!
        cv2.rectangle(img, (40, 305), (600, 355), subtitle_bgr, -1)
        return img

    face_box = (280.0, 60.0, 80.0, 80.0)
    f_base = _synth_frame((45, 95, 160), (20, 40, 190), (255, 255, 255))
    f_same_diff_sub = _synth_frame((45, 95, 160), (20, 40, 190), (0, 220, 255))
    f_diff_shirt = _synth_frame((45, 95, 160), (180, 190, 30), (255, 255, 255))
    f_diff_bg = _synth_frame((180, 50, 40), (20, 40, 190), (255, 255, 255))

    o_base, oc = extract_outfit_descriptor(f_base, face_box, [face_box])
    o_same, _ = extract_outfit_descriptor(f_same_diff_sub, face_box, [face_box])
    o_diff, _ = extract_outfit_descriptor(f_diff_shirt, face_box, [face_box])
    assert oc > 0.8
    assert vec_cosine(o_base, o_same) > 0.99
    assert vec_cosine(o_base, o_diff) < 0.55

    b_base, bc = extract_background_descriptor(f_base, [face_box])
    b_same, _ = extract_background_descriptor(f_same_diff_sub, [face_box])
    b_diff_shirt, _ = extract_background_descriptor(f_diff_shirt, [face_box])
    b_diff_bg, _ = extract_background_descriptor(f_diff_bg, [face_box])
    assert bc > 0.4
    assert vec_cosine(b_base, b_same) > 0.99
    assert vec_cosine(b_base, b_diff_shirt) > 0.95  # Shirt masked out of background!
    assert vec_cosine(b_base, b_diff_bg) < 0.55


def test_same_clip_broken_track_auto_merges_and_counts_once(tmp_path: Path) -> None:
    """When one person's track breaks mid-clip without overlapping, tracks merge and clip duration counts ONCE."""
    db_path = tmp_path / "face_bank_object_interaction.sqlite3"
    face_a = _unit_vec(1201)
    bg = _unit_vec(1202, 64)
    outfit = _unit_vec(1203, 64)

    with FaceBankDB(db_path, "object_interaction") as db:
        _add_synthetic_clip(
            db,
            "clip_broken",
            video_id="vid_bk",
            duration_sec=12.0,
            tracks=[
                {"face_vec": face_a, "bg_vec": bg, "outfit_vec": outfit, "start_sec": 0.0, "end_sec": 7.54, "seed": 1},
                {"face_vec": _perturbed(face_a, 2, 0.03), "bg_vec": bg, "outfit_vec": outfit, "start_sec": 7.73, "end_sec": 12.0, "seed": 2},
            ],
        )
        stats = resolve_and_admit(db)
        assert stats["people_count"] == 1
        assert stats["clips"]["admitted"] == 1
        assert stats["tracks"]["new"] == 1
        assert stats["tracks"]["auto"] == 1
        assert pytest.approx(stats["max_person_admitted_sec"], abs=0.01) == 12.0
        assert pytest.approx(stats["max_cluster_admitted_sec"], abs=0.01) == 12.0

