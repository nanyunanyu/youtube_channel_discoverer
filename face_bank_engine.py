"""Category-isolated face matching, outfit+background clustering, and duration quota engine.

Rules enforced per isolated category bank (`conversation` vs `object_interaction`):
- 1.A: Same person + same background AND same outfit share a `<= 15.0s` cluster cap.
       Changing either background OR outfit opens a new `<= 15.0s` cluster slot.
- 2.A: Completely separate SQLite files (`face_bank_conversation.sqlite3` vs
       `face_bank_object_interaction.sqlite3`) and disjoint person ID prefixes.
- 3.A: Full clip duration counts toward every foreground person present in the clip.
       If any person would exceed 15s (same cluster) or 60s (person total), the entire
       clip is marked `quota_exceeded` (not added to admitted ledger) and reports
       `max_allowed_sec` for trimming.
- 4.A: 3-tier matching (`>= 0.60` & margin `>= 0.08` -> auto; `0.35..0.60` or low margin ->
       pending review; `< 0.35` -> new person), with same-clip time-overlap conflict check.
- 5.A: Pure local CV appearance descriptors with `scene_uncertain` flag & thumbnails.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Optional, Sequence
import uuid

import cv2
import numpy as np

from . import PACKAGE_DIR
from .face_bank_db import (
    VALID_NAMESPACES,
    FaceBankDB,
    default_face_bank_path,
    default_face_thumbs_dir,
    utc_now_iso,
)
from .face_bank_extract import (
    DEFAULT_RECOGNIZER,
    ClipFaceExtractor,
    file_digest,
)


@dataclass
class FaceBankPolicy:
    auto_threshold: float = 0.60
    auto_margin: float = 0.08
    review_floor: float = 0.35
    min_templates: int = 2
    bg_same_thresh: float = 0.78
    outfit_same_thresh: float = 0.75
    same_video_bg_thresh: float = 0.62
    same_video_outfit_thresh: float = 0.60
    bg_uncertain_low: float = 0.65
    outfit_uncertain_low: float = 0.62
    min_bg_conf_certain: float = 0.15
    min_outfit_conf_certain: float = 0.25
    max_cluster_sec: float = 15.0
    max_person_sec: float = 60.0


def face_similarity(query_mat: np.ndarray, ref_mat: np.ndarray) -> float:
    """Bidirectional median max cosine similarity between two sets of L2-normalized face templates."""
    if query_mat.size == 0 or ref_mat.size == 0:
        return -1.0
    if query_mat.ndim != 2 or ref_mat.ndim != 2 or query_mat.shape[1] != ref_mat.shape[1]:
        return -1.0
    scores = query_mat @ ref_mat.T
    return float(min(np.median(scores.max(axis=1)), np.median(scores.max(axis=0))))


def vec_cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None or a.size == 0 or b.size == 0 or a.shape != b.shape:
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if not math.isfinite(na) or not math.isfinite(nb) or na <= 1e-8 or nb <= 1e-8:
        return None
    return float(np.dot(a, b) / (na * nb))


def make_clip_id(meta: Mapping[str, Any]) -> str:
    explicit = str(meta.get("clip_id") or "").strip()
    if explicit:
        return explicit
    vid = str(meta.get("video_id") or "").strip()
    start = float(meta.get("section_start_sec") or 0.0)
    end = float(meta.get("section_end_sec") or 0.0)
    if vid:
        return f"{vid}_{int(round(start * 10))}_{int(round(end * 10))}"
    raw_path = str(meta.get("abs_path") or meta.get("path") or "")
    return Path(raw_path).stem or uuid.uuid4().hex[:12]


def _save_jpeg(path: Path, image: Optional[np.ndarray]) -> str:
    if image is None or image.size == 0:
        return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return str(path) if ok else ""


def scan_clip_into_bank(
    db: FaceBankDB,
    extractor: ClipFaceExtractor,
    clip_meta: Mapping[str, Any],
    *,
    thumbs_dir: Optional[Path] = None,
) -> str:
    """Extract foreground faces + outfit/bg descriptors for one clip and store into the isolated DB."""
    clip_id = make_clip_id(clip_meta)
    video_path = Path(str(clip_meta.get("abs_path") or clip_meta.get("path") or "")).expanduser()
    meta_norm = dict(clip_meta)
    meta_norm["path"] = str(video_path)
    if "id" in clip_meta and "sample_clip_db_id" not in meta_norm:
        meta_norm["sample_clip_db_id"] = int(clip_meta["id"] or 0)

    if not video_path.is_file():
        return db.save_extracted_clip(
            clip_id=clip_id,
            meta=meta_norm,
            fingerprint="",
            duration_sec=float(clip_meta.get("duration_sec") or 0.0),
            model_version=extractor.version,
            tracks_payload=[],
            error=f"切片文件不存在: {video_path}",
        )

    fingerprint = file_digest(video_path)
    existing = db.get_clip(clip_id)
    if existing and existing["extract_status"] != "failed":
        if existing["fingerprint"] != fingerprint:
            raise ValueError(f"clip_id {clip_id} 对应的文件内容已变化")
        return "skipped"

    db.ensure_model(extractor.version)
    try:
        extraction = extractor.run(video_path)
    except Exception as exc:
        return db.save_extracted_clip(
            clip_id=clip_id,
            meta=meta_norm,
            fingerprint=fingerprint,
            duration_sec=float(clip_meta.get("duration_sec") or 0.0),
            model_version=extractor.version,
            tracks_payload=[],
            error=str(exc),
        )

    eff_duration = float(clip_meta.get("duration_sec") or 0.0)
    if eff_duration <= 0.0:
        eff_duration = float(extraction.duration)

    safe_clip = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in clip_id)[:80]
    tracks_payload: list[dict[str, Any]] = []
    # Pad end_sec by at most one frame (<= 0.25 * sample_step) so simultaneous detections
    # still overlap (>0.001s) while broken tracks resuming on the very next sampled frame do not.
    end_pad = min(0.04, 0.25 * float(extraction.sample_step))
    for idx, tr in enumerate(extraction.tracks, start=1):
        if not tr.observations:
            continue
        start_sec = float(tr.observations[0].time)
        end_sec = float(tr.observations[-1].time + end_pad)
        outfit_vec, outfit_conf = tr.aggregate_outfit()
        bg_vec, bg_conf = tr.aggregate_background()
        best_obs = tr.best_observation()
        face_thumb = ""
        scene_thumb = ""
        if thumbs_dir is not None and best_obs is not None:
            face_thumb = _save_jpeg(thumbs_dir / "faces" / f"{safe_clip}_t{idx:02d}.jpg", best_obs.face_crop)
            scene_thumb = _save_jpeg(thumbs_dir / "scenes" / f"{safe_clip}_t{idx:02d}.jpg", best_obs.scene_thumb)
        templates = [(obs.time, obs.quality, obs.vector) for obs in tr.templates if obs.vector is not None]
        tracks_payload.append(
            {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "observed_frames": len(tr.observations),
                "templates": templates,
                "outfit_vec": outfit_vec,
                "outfit_conf": outfit_conf,
                "bg_vec": bg_vec,
                "bg_conf": bg_conf,
                "face_thumb": face_thumb,
                "scene_thumb": scene_thumb,
            }
        )

    return db.save_extracted_clip(
        clip_id=clip_id,
        meta=meta_norm,
        fingerprint=fingerprint,
        duration_sec=eff_duration,
        model_version=extractor.version,
        tracks_payload=tracks_payload,
    )


def _match_scene_cluster(
    *,
    rep_track: Mapping[str, Any],
    clip_video_id: str,
    existing_clusters: Sequence[Mapping[str, Any]],
    policy: FaceBankPolicy,
) -> tuple[Optional[dict[str, Any]], Optional[float], Optional[float], bool]:
    """Match a person's track against their existing scene/outfit clusters under Rule 1.A.

    Returns (matched_cluster_or_None, best_bg_sim, best_outfit_sim, scene_uncertain).
    Rule 1.A: same cluster iff BOTH same background AND same outfit.
    """
    if not existing_clusters:
        return None, None, None, False

    t_bg = rep_track.get("bg_arr")
    t_outfit = rep_track.get("outfit_arr")
    t_bg_conf = float(rep_track.get("bg_conf") or 0.0)
    t_outfit_conf = float(rep_track.get("outfit_conf") or 0.0)

    best_match: Optional[dict[str, Any]] = None
    best_match_score = -1.0
    best_match_bg: Optional[float] = None
    best_match_outfit: Optional[float] = None
    best_match_uncertain = False

    best_any_bg: Optional[float] = None
    best_any_outfit: Optional[float] = None
    any_borderline = False

    for cl in existing_clusters:
        c_bg = cl.get("bg_arr")
        c_outfit = cl.get("outfit_arr")
        bg_sim = vec_cosine(t_bg, c_bg)
        outfit_sim = vec_cosine(t_outfit, c_outfit)
        same_video = bool(clip_video_id and cl.get("rep_video_id") and clip_video_id == cl.get("rep_video_id"))

        if bg_sim is not None and (best_any_bg is None or bg_sim > best_any_bg):
            best_any_bg = bg_sim
        if outfit_sim is not None and (best_any_outfit is None or outfit_sim > best_any_outfit):
            best_any_outfit = outfit_sim

        bg_th = policy.same_video_bg_thresh if same_video else policy.bg_same_thresh
        outfit_th = policy.same_video_outfit_thresh if same_video else policy.outfit_same_thresh

        uncertain = False
        if t_bg_conf < policy.min_bg_conf_certain or t_outfit_conf < policy.min_outfit_conf_certain:
            uncertain = True

        if bg_sim is not None and outfit_sim is not None:
            same_bg = bg_sim >= bg_th
            same_outfit = outfit_sim >= outfit_th
            matched = same_bg and same_outfit
            if not matched:
                if (same_outfit and policy.bg_uncertain_low <= bg_sim < bg_th) or (
                    same_bg and policy.outfit_uncertain_low <= outfit_sim < outfit_th
                ):
                    any_borderline = True
        elif bg_sim is not None and outfit_sim is None:
            # Torso out-of-frame: be conservative when background already matches (or same video)
            same_bg = bg_sim >= bg_th
            matched = same_bg
            if same_bg or same_video:
                uncertain = True
                any_borderline = True
        elif bg_sim is None and outfit_sim is not None:
            # Tight crop with occluded background: be conservative when outfit already matches
            same_outfit = outfit_sim >= outfit_th
            matched = same_outfit
            if same_outfit or same_video:
                uncertain = True
                any_borderline = True
        else:
            # Neither descriptor available: rely on video_id fallback
            matched = same_video
            uncertain = True
            any_borderline = True

        if matched:
            combined = (bg_sim if bg_sim is not None else 0.72) + (outfit_sim if outfit_sim is not None else 0.72)
            if combined > best_match_score:
                best_match_score = combined
                best_match = dict(cl)
                best_match_bg = bg_sim
                best_match_outfit = outfit_sim
                best_match_uncertain = uncertain

    if best_match is not None:
        return best_match, best_match_bg, best_match_outfit, best_match_uncertain
    return None, best_any_bg, best_any_outfit, any_borderline


def resolve_and_admit(db: FaceBankDB, policy: Optional[FaceBankPolicy] = None) -> dict[str, Any]:
    """Run identity resolution on unprocessed/pending tracks and replay the deterministic quota ledger."""
    pol = policy or FaceBankPolicy()
    now = utc_now_iso()

    with db.conn:
        all_tracks = db.load_all_tracks_with_vectors()
        anchored: list[dict[str, Any]] = [
            t
            for t in all_tracks
            if t["match_state"] in ("new", "manual", "auto")
            and t.get("person_id")
            and t["matrix"].shape[0] >= pol.min_templates
        ]

        # Step 1: Identity resolution in chronological clip order
        for tr in all_tracks:
            if tr["match_state"] not in ("unprocessed", "pending"):
                continue
            tid = tr["track_id"]
            if tr["template_count"] < pol.min_templates or tr["matrix"].shape[0] < pol.min_templates:
                db.record_track_decision(
                    tid,
                    match_state="unusable",
                    person_id=None,
                    match_reason=f"templates<{pol.min_templates}",
                )
                tr["match_state"] = "unusable"
                tr["person_id"] = None
                continue

            # Compare against all currently anchored tracks, keeping best score per person_id
            per_person: dict[str, dict[str, Any]] = {}
            for ref in anchored:
                if ref["track_id"] == tid:
                    continue
                pid = str(ref["person_id"])
                score = face_similarity(tr["matrix"], ref["matrix"])
                prev = per_person.get(pid)
                if prev is None or score > prev["score"]:
                    per_person[pid] = {
                        "person_id": pid,
                        "ref_track_id": ref["track_id"],
                        "score": score,
                    }

            ranked = sorted(per_person.values(), key=lambda x: x["score"], reverse=True)
            for item in ranked:
                item["conflict"] = db.has_time_overlap_conflict(
                    tr["clip_id"], tid, item["person_id"], tr["start_sec"], tr["end_sec"]
                )

            db.conn.execute("DELETE FROM candidates WHERE query_track_id = ?", (tid,))
            db.conn.executemany(
                """
                INSERT INTO candidates(query_track_id, reference_track_id, reference_person_id, rank, score, conflict)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (tid, item["ref_track_id"], item["person_id"], rank_i, float(item["score"]), 1 if item["conflict"] else 0)
                    for rank_i, item in enumerate(ranked[:5], start=1)
                ],
            )

            conflicting = [c for c in ranked if c["conflict"]]
            non_conflicting = [c for c in ranked if not c["conflict"]]

            if conflicting and conflicting[0]["score"] >= pol.auto_threshold:
                best_c = conflicting[0]
                db.record_track_decision(
                    tid,
                    match_state="pending",
                    person_id=None,
                    match_reason=f"same_clip_overlap_high_sim:{best_c['score']:.3f}",
                    evidence_track_id=best_c["ref_track_id"],
                    match_score=float(best_c["score"]),
                )
                tr["match_state"] = "pending"
                tr["person_id"] = None
            elif not non_conflicting or non_conflicting[0]["score"] < pol.review_floor:
                new_pid = db.new_person_id()
                top_s = float(non_conflicting[0]["score"]) if non_conflicting else None
                db.record_track_decision(
                    tid,
                    match_state="new",
                    person_id=new_pid,
                    match_reason="new_person_below_floor",
                    evidence_track_id=None,
                    match_score=top_s,
                )
                tr["match_state"] = "new"
                tr["person_id"] = new_pid
                anchored.append(tr)
            else:
                best = non_conflicting[0]
                runner_up = float(non_conflicting[1]["score"]) if len(non_conflicting) > 1 else 0.0
                margin = float(best["score"]) - runner_up
                if best["score"] >= pol.auto_threshold and margin >= pol.auto_margin:
                    db.record_track_decision(
                        tid,
                        match_state="auto",
                        person_id=best["person_id"],
                        match_reason=f"auto_merge:score={best['score']:.3f},margin={margin:.3f}",
                        evidence_track_id=best["ref_track_id"],
                        match_score=float(best["score"]),
                    )
                    tr["match_state"] = "auto"
                    tr["person_id"] = best["person_id"]
                    anchored.append(tr)
                else:
                    db.record_track_decision(
                        tid,
                        match_state="pending",
                        person_id=None,
                        match_reason=f"pending_gray_zone:score={best['score']:.3f},margin={margin:.3f}",
                        evidence_track_id=best["ref_track_id"],
                        match_score=float(best["score"]),
                    )
                    tr["match_state"] = "pending"
                    tr["person_id"] = None

        # Step 2: Reset & replay scene_clusters + people quota ledger deterministically
        db.conn.execute("UPDATE tracks SET cluster_id = NULL, bg_sim = NULL, outfit_sim = NULL, scene_uncertain = 0")
        db.conn.execute("DELETE FROM scene_clusters")
        db.conn.execute(
            "UPDATE people SET total_admitted_sec = 0.0, cluster_count = 0, clip_count = 0, rep_face_thumb = ''"
        )
        db.conn.execute(
            "DELETE FROM people WHERE person_id NOT IN (SELECT DISTINCT person_id FROM tracks WHERE person_id IS NOT NULL)"
        )

        tracks_by_clip: dict[str, list[dict[str, Any]]] = {}
        person_rep_thumb: dict[str, str] = {}
        for tr in all_tracks:
            tracks_by_clip.setdefault(tr["clip_id"], []).append(tr)
            pid = tr.get("person_id")
            if pid and tr.get("face_thumb") and pid not in person_rep_thumb:
                person_rep_thumb[str(pid)] = str(tr["face_thumb"])

        clip_rows = db.conn.execute("SELECT * FROM clips ORDER BY rowid ASC").fetchall()

        clusters_by_person: dict[str, list[dict[str, Any]]] = {}
        person_total_sec: dict[str, float] = {}
        person_clip_count: dict[str, int] = {}

        for crow in clip_rows:
            clip = dict(crow)
            cid = str(clip["clip_id"])
            dur = float(clip["duration_sec"] or 0.0)
            if clip["extract_status"] == "failed":
                db.conn.execute(
                    "UPDATE clips SET admission_status = 'failed', max_allowed_sec = 0.0, quota_detail = ? WHERE clip_id = ?",
                    (str(clip.get("error") or "提取失败"), cid),
                )
                continue

            ctracks = tracks_by_clip.get(cid, [])
            usable = [t for t in ctracks if t["match_state"] != "unusable"]
            if not usable:
                db.conn.execute(
                    "UPDATE clips SET admission_status = 'no_face', max_allowed_sec = 0.0, quota_detail = '未检测到可用前景人脸轨迹' WHERE clip_id = ?",
                    (cid,),
                )
                continue

            pending_ts = [t for t in usable if t["match_state"] in ("pending", "unprocessed") or not t.get("person_id")]
            if pending_ts:
                detail = f"{len(pending_ts)} 条前景人脸轨迹待人工复核"
                db.conn.execute(
                    "UPDATE clips SET admission_status = 'pending_review', max_allowed_sec = 0.0, quota_detail = ? WHERE clip_id = ?",
                    (detail, cid),
                )
                continue

            # Deduplicate same person appearing as multiple non-overlapping tracks within the same clip
            by_person: dict[str, list[dict[str, Any]]] = {}
            for t in usable:
                by_person.setdefault(str(t["person_id"]), []).append(t)

            per_person_plans: list[dict[str, Any]] = []
            for pid in sorted(by_person.keys()):
                pts = by_person[pid]
                rep_t = max(
                    pts,
                    key=lambda x: (
                        int(x["template_count"]),
                        float(x.get("bg_conf") or 0.0) + float(x.get("outfit_conf") or 0.0),
                        int(x["observed_frames"]),
                    ),
                )
                p_clusters = clusters_by_person.get(pid, [])
                matched_cl, bg_sim, outfit_sim, uncertain = _match_scene_cluster(
                    rep_track=rep_t,
                    clip_video_id=str(clip.get("video_id") or ""),
                    existing_clusters=p_clusters,
                    policy=pol,
                )
                used_total = float(person_total_sec.get(pid, 0.0))
                rem_person = max(0.0, pol.max_person_sec - used_total)
                if matched_cl is not None:
                    used_cl = float(matched_cl["admitted_sec"])
                    rem_cluster = max(0.0, pol.max_cluster_sec - used_cl)
                    if rem_cluster <= rem_person:
                        reason_tag = f"同人同背景同服装上限{pol.max_cluster_sec:g}s(已用{used_cl:.2f}s)"
                    else:
                        reason_tag = f"同人总时长上限{pol.max_person_sec:g}s(已用{used_total:.2f}s)"
                else:
                    rem_cluster = pol.max_cluster_sec
                    if rem_cluster <= rem_person:
                        reason_tag = f"单场景上限{pol.max_cluster_sec:g}s"
                    else:
                        reason_tag = f"同人总时长上限{pol.max_person_sec:g}s(已用{used_total:.2f}s)"

                allowed = min(rem_cluster, rem_person)
                per_person_plans.append(
                    {
                        "person_id": pid,
                        "tracks": pts,
                        "rep_track": rep_t,
                        "matched_cluster": matched_cl,
                        "bg_sim": bg_sim,
                        "outfit_sim": outfit_sim,
                        "scene_uncertain": 1 if uncertain else 0,
                        "allowed_sec": allowed,
                        "reason_tag": reason_tag,
                    }
                )

            clip_max_allowed = min(plan["allowed_sec"] for plan in per_person_plans)
            if dur <= clip_max_allowed + 1e-6:
                # Admit clip and charge full clip duration to every foreground person (Rule 3.A)
                for plan in per_person_plans:
                    pid = plan["person_id"]
                    cl = plan["matched_cluster"]
                    if cl is None:
                        cl_idx = len(clusters_by_person.get(pid, [])) + 1
                        cl_id = f"sc_{uuid.uuid5(uuid.NAMESPACE_URL, f'cluster:{db.namespace}:{pid}:{cid}:{cl_idx}').hex[:12]}"
                        rep_t = plan["rep_track"]
                        cl = {
                            "cluster_id": cl_id,
                            "person_id": pid,
                            "rep_video_id": str(clip.get("video_id") or ""),
                            "rep_clip_id": cid,
                            "bg_arr": rep_t.get("bg_arr"),
                            "bg_vec": rep_t.get("bg_vec"),
                            "bg_conf": float(rep_t.get("bg_conf") or 0.0),
                            "outfit_arr": rep_t.get("outfit_arr"),
                            "outfit_vec": rep_t.get("outfit_vec"),
                            "outfit_conf": float(rep_t.get("outfit_conf") or 0.0),
                            "admitted_sec": 0.0,
                            "clip_count": 0,
                            "rep_scene_thumb": str(rep_t.get("scene_thumb") or ""),
                        }
                        db.conn.execute(
                            """
                            INSERT INTO scene_clusters(
                              cluster_id, person_id, rep_video_id, rep_clip_id,
                              bg_vec, bg_conf, outfit_vec, outfit_conf,
                              admitted_sec, clip_count, rep_scene_thumb, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0, ?, ?, ?)
                            """,
                            (
                                cl_id,
                                pid,
                                cl["rep_video_id"],
                                cid,
                                cl["bg_vec"],
                                cl["bg_conf"],
                                cl["outfit_vec"],
                                cl["outfit_conf"],
                                cl["rep_scene_thumb"],
                                now,
                                now,
                            ),
                        )
                        clusters_by_person.setdefault(pid, []).append(cl)
                    else:
                        # Mutate the canonical cluster dict inside clusters_by_person
                        for cand_cl in clusters_by_person.get(pid, []):
                            if cand_cl["cluster_id"] == cl["cluster_id"]:
                                cl = cand_cl
                                break

                    cl["admitted_sec"] = round(float(cl["admitted_sec"]) + dur, 4)
                    cl["clip_count"] = int(cl["clip_count"]) + 1
                    person_total_sec[pid] = round(float(person_total_sec.get(pid, 0.0)) + dur, 4)
                    person_clip_count[pid] = int(person_clip_count.get(pid, 0)) + 1

                    for t in plan["tracks"]:
                        db.conn.execute(
                            """
                            UPDATE tracks SET
                              cluster_id = ?, bg_sim = ?, outfit_sim = ?, scene_uncertain = ?
                            WHERE track_id = ?
                            """,
                            (
                                cl["cluster_id"],
                                None if plan["bg_sim"] is None else round(float(plan["bg_sim"]), 4),
                                None if plan["outfit_sim"] is None else round(float(plan["outfit_sim"]), 4),
                                int(plan["scene_uncertain"]),
                                t["track_id"],
                            ),
                        )

                db.conn.execute(
                    """
                    UPDATE clips SET
                      admission_status = 'admitted', max_allowed_sec = ?, quota_detail = ''
                    WHERE clip_id = ?
                    """,
                    (round(float(clip_max_allowed), 2), cid),
                )
            else:
                # Reject entire clip as quota_exceeded without adding to admitted ledger
                exceed_notes: list[str] = []
                for plan in per_person_plans:
                    matched_cid = plan["matched_cluster"]["cluster_id"] if plan["matched_cluster"] else None
                    for t in plan["tracks"]:
                        db.conn.execute(
                            """
                            UPDATE tracks SET
                              cluster_id = ?, bg_sim = ?, outfit_sim = ?, scene_uncertain = ?
                            WHERE track_id = ?
                            """,
                            (
                                matched_cid,
                                None if plan["bg_sim"] is None else round(float(plan["bg_sim"]), 4),
                                None if plan["outfit_sim"] is None else round(float(plan["outfit_sim"]), 4),
                                int(plan["scene_uncertain"]),
                                t["track_id"],
                            ),
                        )
                    if dur > plan["allowed_sec"] + 1e-6:
                        exceed_notes.append(
                            f"{plan['person_id']}: 切片{dur:.2f}s > 允许{plan['allowed_sec']:.2f}s ({plan['reason_tag']})"
                        )
                db.conn.execute(
                    """
                    UPDATE clips SET
                      admission_status = 'quota_exceeded', max_allowed_sec = ?, quota_detail = ?
                    WHERE clip_id = ?
                    """,
                    (round(float(clip_max_allowed), 2), "; ".join(exceed_notes), cid),
                )

        # Flush scene_clusters and people summary aggregates
        for pid, cl_list in clusters_by_person.items():
            for cl in cl_list:
                db.conn.execute(
                    "UPDATE scene_clusters SET admitted_sec = ?, clip_count = ?, updated_at = ? WHERE cluster_id = ?",
                    (round(float(cl["admitted_sec"]), 3), int(cl["clip_count"]), now, cl["cluster_id"]),
                )

        all_people = [str(r["person_id"]) for r in db.conn.execute("SELECT person_id FROM people").fetchall()]
        for pid in all_people:
            db.conn.execute(
                """
                UPDATE people SET
                  total_admitted_sec = ?,
                  cluster_count = ?,
                  clip_count = ?,
                  rep_face_thumb = ?,
                  updated_at = ?
                WHERE person_id = ?
                """,
                (
                    round(float(person_total_sec.get(pid, 0.0)), 3),
                    len(clusters_by_person.get(pid, [])),
                    int(person_clip_count.get(pid, 0)),
                    person_rep_thumb.get(pid, ""),
                    now,
                    pid,
                ),
            )

    return db.stats()


def review_track(
    db: FaceBankDB,
    track_id: str,
    *,
    person_id: Optional[str] = None,
    new_person: bool = False,
    reset: bool = False,
    policy: Optional[FaceBankPolicy] = None,
) -> dict[str, Any]:
    """Reversible human override for a track's person assignment, followed by full ledger recompute."""
    choices = int(bool(person_id)) + int(bool(new_person)) + int(bool(reset))
    if choices != 1:
        raise ValueError("必须且只能指定 person_id、new_person 或 reset 之一")

    with db.conn:
        row = db.conn.execute("SELECT * FROM tracks WHERE track_id = ?", (track_id,)).fetchone()
        if not row:
            raise ValueError(f"找不到轨迹: {track_id}")
        tr = dict(row)

        if person_id:
            exists = db.conn.execute("SELECT 1 FROM people WHERE person_id = ?", (person_id,)).fetchone()
            if not exists:
                raise ValueError(f"当前隔离库({db.namespace})中不存在人物 ID: {person_id}")
            if db.has_time_overlap_conflict(tr["clip_id"], track_id, person_id, tr["start_sec"], tr["end_sec"]):
                raise ValueError(f"时间重叠冲突：同一切片内 {person_id} 已有与 {track_id} 重叠的轨迹，禁止合并")
            db.record_track_decision(
                track_id,
                match_state="manual",
                person_id=person_id,
                match_reason="manual_assign",
                evidence_track_id=None,
                match_score=None,
            )
        elif new_person:
            pid = db.new_person_id()
            db.record_track_decision(
                track_id,
                match_state="manual",
                person_id=pid,
                match_reason="manual_new_person",
                evidence_track_id=None,
                match_score=None,
            )
        elif reset:
            db.record_track_decision(
                track_id,
                match_state="unprocessed",
                person_id=None,
                match_reason="manual_reset",
                evidence_track_id=None,
                match_score=None,
            )

        # Invalidate downstream auto-matched tracks that depended on this track (BFS) + all pending tracks
        queue = [track_id]
        visited = {track_id}
        while queue:
            cur = queue.pop(0)
            deps = db.conn.execute(
                "SELECT track_id FROM tracks WHERE evidence_track_id = ? AND match_state = 'auto'",
                (cur,),
            ).fetchall()
            for d in deps:
                dtid = str(d["track_id"])
                if dtid not in visited:
                    visited.add(dtid)
                    queue.append(dtid)
                    db.record_track_decision(
                        dtid,
                        match_state="unprocessed",
                        person_id=None,
                        match_reason="invalidated_by_upstream_review",
                        evidence_track_id=None,
                        match_score=None,
                    )

    return resolve_and_admit(db, policy=policy)


def export_bank_reports(
    db: FaceBankDB,
    out_dir: Path,
    *,
    policy: Optional[FaceBankPolicy] = None,
) -> dict[str, Path]:
    """Export UTF-8 BOM CSV reports + summary.json for one isolated face bank."""
    pol = policy or FaceBankPolicy()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. people_quota.csv
    people_csv = out_path / "people_quota.csv"
    p_rows = db.conn.execute(
        """
        SELECT p.*,
               COALESCE((SELECT MAX(sc.admitted_sec) FROM scene_clusters sc WHERE sc.person_id = p.person_id), 0.0) AS max_cluster_sec,
               COALESCE((SELECT GROUP_CONCAT(DISTINCT c.channel_title)
                         FROM tracks t JOIN clips c ON c.clip_id = t.clip_id
                         WHERE t.person_id = p.person_id), '') AS channels
        FROM people p
        ORDER BY p.total_admitted_sec DESC, p.person_id ASC
        """
    ).fetchall()
    with people_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "person_id",
                "namespace",
                "total_admitted_sec",
                "remaining_total_sec",
                "cluster_count",
                "clip_count",
                "max_cluster_sec",
                "channels",
                "rep_face_thumb",
            ]
        )
        for r in p_rows:
            tot = float(r["total_admitted_sec"] or 0.0)
            w.writerow(
                [
                    r["person_id"],
                    db.namespace,
                    f"{tot:.2f}",
                    f"{max(0.0, pol.max_person_sec - tot):.2f}",
                    int(r["cluster_count"] or 0),
                    int(r["clip_count"] or 0),
                    f"{float(r['max_cluster_sec'] or 0.0):.2f}",
                    r["channels"] or "",
                    r["rep_face_thumb"] or "",
                ]
            )

    # 2. clips_admission.csv
    clips_csv = out_path / "clips_admission.csv"
    c_rows = db.conn.execute(
        """
        SELECT c.*,
               (SELECT COUNT(DISTINCT t.person_id) FROM tracks t
                WHERE t.clip_id = c.clip_id AND t.person_id IS NOT NULL) AS person_count,
               (SELECT GROUP_CONCAT(DISTINCT t.person_id) FROM tracks t
                WHERE t.clip_id = c.clip_id AND t.person_id IS NOT NULL) AS person_ids,
               (SELECT GROUP_CONCAT(DISTINCT t.cluster_id) FROM tracks t
                WHERE t.clip_id = c.clip_id AND t.cluster_id IS NOT NULL) AS cluster_ids,
               (SELECT COALESCE(MAX(t.scene_uncertain), 0) FROM tracks t
                WHERE t.clip_id = c.clip_id) AS scene_uncertain
        FROM clips c
        ORDER BY c.rowid ASC
        """
    ).fetchall()
    with clips_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "clip_id",
                "namespace",
                "batch_name",
                "channel_title",
                "video_id",
                "language",
                "duration_sec",
                "admission_status",
                "max_allowed_sec",
                "person_count",
                "person_ids",
                "cluster_ids",
                "scene_uncertain",
                "quota_detail",
                "path",
            ]
        )
        for r in c_rows:
            w.writerow(
                [
                    r["clip_id"],
                    db.namespace,
                    r["batch_name"],
                    r["channel_title"],
                    r["video_id"],
                    r["language"],
                    f"{float(r['duration_sec'] or 0.0):.2f}",
                    r["admission_status"],
                    f"{float(r['max_allowed_sec'] or 0.0):.2f}",
                    int(r["person_count"] or 0),
                    r["person_ids"] or "",
                    r["cluster_ids"] or "",
                    int(r["scene_uncertain"] or 0),
                    r["quota_detail"] or "",
                    r["path"],
                ]
            )

    # 3. face_review.csv (pending identity + scene_uncertain)
    review_csv = out_path / "face_review.csv"
    r_rows = db.conn.execute(
        """
        SELECT t.*, c.channel_title, c.video_id,
               (SELECT cand.reference_person_id FROM candidates cand
                WHERE cand.query_track_id = t.track_id ORDER BY cand.rank ASC LIMIT 1) AS top_cand_person,
               (SELECT cand.score FROM candidates cand
                WHERE cand.query_track_id = t.track_id ORDER BY cand.rank ASC LIMIT 1) AS top_cand_score
        FROM tracks t
        JOIN clips c ON c.clip_id = t.clip_id
        WHERE t.match_state = 'pending' OR t.scene_uncertain = 1
        ORDER BY (CASE WHEN t.match_state = 'pending' THEN 0 ELSE 1 END), c.rowid ASC, t.start_sec ASC
        """
    ).fetchall()
    with review_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "track_id",
                "clip_id",
                "channel_title",
                "video_id",
                "review_type",
                "match_state",
                "person_id",
                "top_candidate_person",
                "top_candidate_score",
                "bg_sim",
                "outfit_sim",
                "match_reason",
                "face_thumb",
                "scene_thumb",
            ]
        )
        for r in r_rows:
            rtype = "identity_pending" if r["match_state"] == "pending" else "scene_uncertain"
            w.writerow(
                [
                    r["track_id"],
                    r["clip_id"],
                    r["channel_title"],
                    r["video_id"],
                    rtype,
                    r["match_state"],
                    r["person_id"] or "",
                    r["top_cand_person"] or "",
                    "" if r["top_cand_score"] is None else f"{float(r['top_cand_score']):.3f}",
                    "" if r["bg_sim"] is None else f"{float(r['bg_sim']):.3f}",
                    "" if r["outfit_sim"] is None else f"{float(r['outfit_sim']):.3f}",
                    r["match_reason"] or "",
                    r["face_thumb"] or "",
                    r["scene_thumb"] or "",
                ]
            )

    # 4. summary.json
    summary_json = out_path / "summary.json"
    stats = db.stats()
    stats["policy"] = asdict(pol)
    stats["pending_review_tracks"] = sum(1 for r in r_rows if r["match_state"] == "pending")
    stats["scene_uncertain_tracks"] = sum(1 for r in r_rows if int(r["scene_uncertain"] or 0) == 1)
    stats["quota_exceeded_clips"] = [
        {"clip_id": r["clip_id"], "channel_title": r["channel_title"], "duration_sec": r["duration_sec"], "max_allowed_sec": r["max_allowed_sec"], "quota_detail": r["quota_detail"]}
        for r in c_rows
        if r["admission_status"] == "quota_exceeded"
    ]
    summary_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "people_quota_csv": people_csv,
        "clips_admission_csv": clips_csv,
        "face_review_csv": review_csv,
        "summary_json": summary_json,
    }


def read_sample_clips_readonly(
    discovery_db_path: Path,
    *,
    category: str = "",
    batch_name: str = "",
) -> list[dict[str, Any]]:
    """Read ingested clips from discovery.db strictly in read-only mode."""
    p = Path(discovery_db_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"找不到 discovery.db: {p}")
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        clauses = ["1=1"]
        args: list[Any] = []
        if category:
            clauses.append("category = ?")
            args.append(category)
        if batch_name:
            clauses.append("batch_name = ?")
            args.append(batch_name)
        rows = conn.execute(
            f"SELECT * FROM sample_clips WHERE {' AND '.join(clauses)} ORDER BY category ASC, id ASC",
            args,
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def scan_from_discovery_db(
    discovery_db_path: Optional[Path] = None,
    *,
    batch_name: str = "",
    category: str = "",
    recognizer: str = DEFAULT_RECOGNIZER,
    sample_fps: float = 4.0,
    policy: Optional[FaceBankPolicy] = None,
    data_dir: Optional[Path] = None,
    reports_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Scan sample_clips from discovery.db into physically isolated per-category face banks."""
    base_data = Path(data_dir) if data_dir is not None else (PACKAGE_DIR / "data")
    disc_path = Path(discovery_db_path) if discovery_db_path is not None else (base_data / "discovery.db")
    rep_root = Path(reports_root) if reports_root is not None else (base_data / "face_bank_reports")
    pol = policy or FaceBankPolicy()

    if category and category not in VALID_NAMESPACES:
        raise ValueError(f"不支持的类别: {category}（仅支持 {VALID_NAMESPACES}）")

    clips = read_sample_clips_readonly(disc_path, category=category, batch_name=batch_name)
    by_cat: dict[str, list[dict[str, Any]]] = {ns: [] for ns in VALID_NAMESPACES}
    skipped_unknown = 0
    for c in clips:
        cat = str(c.get("category") or "").strip()
        if cat in by_cat:
            by_cat[cat].append(c)
        else:
            skipped_unknown += 1

    extractor = ClipFaceExtractor(sample_fps=sample_fps, recognizer=recognizer)
    namespaces_to_run = [category] if category else list(VALID_NAMESPACES)
    results: dict[str, Any] = {"recognizer": recognizer, "model_version": extractor.version, "skipped_unknown_category": skipped_unknown, "banks": {}}

    for ns in namespaces_to_run:
        db_path = default_face_bank_path(ns, data_dir=base_data)
        thumbs_dir = default_face_thumbs_dir(ns, data_dir=base_data)
        counts: dict[str, int] = {"processed": 0, "skipped": 0, "no_face": 0, "failed": 0}
        with FaceBankDB(db_path, ns) as bank:
            for clip_row in by_cat.get(ns, []):
                st = scan_clip_into_bank(bank, extractor, clip_row, thumbs_dir=thumbs_dir)
                counts[st] = counts.get(st, 0) + 1
            stats = resolve_and_admit(bank, policy=pol)
            reports = export_bank_reports(bank, rep_root / ns, policy=pol)
        results["banks"][ns] = {
            "scan_counts": counts,
            "stats": stats,
            "reports": {k: str(v) for k, v in reports.items()},
        }
    return results
