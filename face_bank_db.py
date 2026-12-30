"""Physically isolated SQLite face & quota bank (one DB file per category namespace).

Strict isolation invariant:
- `conversation` uses `face_bank_conversation.sqlite3` (person prefix `conv_p_...`)
- `object_interaction` uses `face_bank_object_interaction.sqlite3` (person prefix `obj_p_...`)
Opening a DB with the wrong namespace raises ValueError immediately.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Optional
import uuid

import numpy as np

from . import PACKAGE_DIR

VALID_NAMESPACES = ("conversation", "object_interaction")
NAMESPACE_PREFIX = {
    "conversation": "conv_p_",
    "object_interaction": "obj_p_",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clips (
  clip_id TEXT PRIMARY KEY,
  sample_clip_db_id INTEGER NOT NULL DEFAULT 0,
  batch_name TEXT NOT NULL DEFAULT '',
  channel_key TEXT NOT NULL DEFAULT '',
  channel_title TEXT NOT NULL DEFAULT '',
  video_id TEXT NOT NULL DEFAULT '',
  language TEXT NOT NULL DEFAULT '',
  path TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  duration_sec REAL NOT NULL DEFAULT 0.0,
  extract_status TEXT NOT NULL DEFAULT 'pending',
  admission_status TEXT NOT NULL DEFAULT 'pending'
    CHECK (admission_status IN ('pending', 'admitted', 'quota_exceeded', 'pending_review', 'no_face', 'failed')),
  max_allowed_sec REAL NOT NULL DEFAULT 0.0,
  quota_detail TEXT NOT NULL DEFAULT '',
  error TEXT NOT NULL DEFAULT '',
  scanned_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(admission_status);
CREATE INDEX IF NOT EXISTS idx_clips_video ON clips(video_id);

CREATE TABLE IF NOT EXISTS people (
  person_id TEXT PRIMARY KEY,
  total_admitted_sec REAL NOT NULL DEFAULT 0.0,
  cluster_count INTEGER NOT NULL DEFAULT 0,
  clip_count INTEGER NOT NULL DEFAULT 0,
  rep_face_thumb TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scene_clusters (
  cluster_id TEXT PRIMARY KEY,
  person_id TEXT NOT NULL REFERENCES people(person_id) ON DELETE CASCADE,
  rep_video_id TEXT NOT NULL DEFAULT '',
  rep_clip_id TEXT NOT NULL DEFAULT '',
  bg_vec BLOB,
  bg_conf REAL NOT NULL DEFAULT 0.0,
  outfit_vec BLOB,
  outfit_conf REAL NOT NULL DEFAULT 0.0,
  admitted_sec REAL NOT NULL DEFAULT 0.0,
  clip_count INTEGER NOT NULL DEFAULT 0,
  rep_scene_thumb TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clusters_person ON scene_clusters(person_id);

CREATE TABLE IF NOT EXISTS tracks (
  track_id TEXT PRIMARY KEY,
  clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
  start_sec REAL NOT NULL,
  end_sec REAL NOT NULL,
  observed_frames INTEGER NOT NULL DEFAULT 0,
  template_count INTEGER NOT NULL DEFAULT 0,
  model TEXT NOT NULL DEFAULT '',
  person_id TEXT REFERENCES people(person_id),
  cluster_id TEXT REFERENCES scene_clusters(cluster_id),
  match_state TEXT NOT NULL DEFAULT 'unprocessed'
    CHECK (match_state IN ('unprocessed', 'new', 'auto', 'manual', 'pending', 'unusable')),
  evidence_track_id TEXT REFERENCES tracks(track_id) ON DELETE SET NULL,
  match_score REAL,
  match_reason TEXT NOT NULL DEFAULT '',
  outfit_vec BLOB,
  outfit_conf REAL NOT NULL DEFAULT 0.0,
  bg_vec BLOB,
  bg_conf REAL NOT NULL DEFAULT 0.0,
  bg_sim REAL,
  outfit_sim REAL,
  scene_uncertain INTEGER NOT NULL DEFAULT 0,
  face_thumb TEXT NOT NULL DEFAULT '',
  scene_thumb TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_tracks_clip ON tracks(clip_id, start_sec);
CREATE INDEX IF NOT EXISTS idx_tracks_person ON tracks(person_id, match_state);

CREATE TABLE IF NOT EXISTS vectors (
  track_id TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
  time REAL NOT NULL,
  quality REAL NOT NULL,
  vector BLOB NOT NULL,
  PRIMARY KEY (track_id, time)
);

CREATE TABLE IF NOT EXISTS candidates (
  query_track_id TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
  reference_track_id TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
  reference_person_id TEXT NOT NULL,
  rank INTEGER NOT NULL,
  score REAL NOT NULL,
  conflict INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (query_track_id, reference_track_id)
);

CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  track_id TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
  created_at TEXT NOT NULL,
  previous_json TEXT NOT NULL,
  updated_json TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_face_bank_path(namespace: str, *, data_dir: Optional[Path] = None) -> Path:
    if namespace not in VALID_NAMESPACES:
        raise ValueError(f"不支持的隔离命名空间: {namespace}（仅支持 {VALID_NAMESPACES}）")
    root = Path(data_dir) if data_dir is not None else (PACKAGE_DIR / "data")
    return root / f"face_bank_{namespace}.sqlite3"


def default_face_thumbs_dir(namespace: str, *, data_dir: Optional[Path] = None) -> Path:
    if namespace not in VALID_NAMESPACES:
        raise ValueError(f"不支持的隔离命名空间: {namespace}")
    root = Path(data_dir) if data_dir is not None else (PACKAGE_DIR / "data")
    return root / "face_bank_thumbs" / namespace


def _vec_to_blob(vec: Optional[np.ndarray]) -> Optional[bytes]:
    if vec is None or vec.size == 0:
        return None
    return np.asarray(vec, dtype="<f4").tobytes()


def blob_to_vec(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.frombuffer(blob, dtype="<f4")


class FaceBankDB:
    """Isolated face & quota store locked to a single namespace (conversation OR object_interaction)."""

    def __init__(self, db_path: Path, namespace: str) -> None:
        if namespace not in VALID_NAMESPACES:
            raise ValueError(f"不支持的人脸库类别: {namespace}")
        self.db_path = Path(db_path)
        self.namespace = namespace
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        with self.conn:
            self.conn.executescript(_SCHEMA)
            self.conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES ('namespace', ?)", (namespace,))
            stored = self.conn.execute("SELECT value FROM settings WHERE key = 'namespace'").fetchone()["value"]
            if stored != namespace:
                raise ValueError(f"人脸库命名空间隔离冲突：库为 {stored}，禁止以 {namespace} 打开")

    def __enter__(self) -> "FaceBankDB":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def get_setting(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def ensure_model(self, version: str) -> None:
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES ('model', ?)", (version,))
            cur = self.get_setting("model")
            if cur != version:
                raise ValueError(f"人脸识别模型版本不一致：库={cur}，当前={version}")

    def get_clip(self, clip_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM clips WHERE clip_id = ?", (clip_id,)).fetchone()
        return dict(row) if row else None

    def new_person_id(self) -> str:
        prefix = NAMESPACE_PREFIX[self.namespace]
        pid = f"{prefix}{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        self.conn.execute(
            "INSERT INTO people(person_id, created_at, updated_at) VALUES (?, ?, ?)",
            (pid, now, now),
        )
        return pid

    def new_cluster(
        self,
        *,
        person_id: str,
        rep_video_id: str,
        rep_clip_id: str,
        bg_vec: Optional[np.ndarray],
        bg_conf: float,
        outfit_vec: Optional[np.ndarray],
        outfit_conf: float,
        rep_scene_thumb: str = "",
    ) -> str:
        cid = f"sc_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO scene_clusters(
              cluster_id, person_id, rep_video_id, rep_clip_id,
              bg_vec, bg_conf, outfit_vec, outfit_conf,
              admitted_sec, clip_count, rep_scene_thumb, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0, ?, ?, ?)
            """,
            (
                cid,
                person_id,
                rep_video_id,
                rep_clip_id,
                _vec_to_blob(bg_vec),
                float(bg_conf),
                _vec_to_blob(outfit_vec),
                float(outfit_conf),
                rep_scene_thumb,
                now,
                now,
            ),
        )
        return cid

    def save_extracted_clip(
        self,
        *,
        clip_id: str,
        meta: Mapping[str, Any],
        fingerprint: str,
        duration_sec: float,
        model_version: str,
        tracks_payload: list[dict[str, Any]],
        error: str = "",
    ) -> str:
        now = utc_now_iso()
        if error:
            ex_status, adm_status = "failed", "failed"
        elif any(t.get("templates") for t in tracks_payload):
            ex_status, adm_status = "processed", "pending"
        else:
            ex_status, adm_status = "no_face", "no_face"

        with self.conn:
            existing = self.get_clip(clip_id)
            if existing and existing["extract_status"] != "failed":
                if existing["fingerprint"] != fingerprint:
                    raise ValueError(f"clip_id {clip_id} 对应的文件内容已变化")
                return "skipped"
            if existing:
                self.conn.execute("DELETE FROM clips WHERE clip_id = ?", (clip_id,))
            self.conn.execute(
                """
                INSERT INTO clips(
                  clip_id, sample_clip_db_id, batch_name, channel_key, channel_title,
                  video_id, language, path, fingerprint, duration_sec,
                  extract_status, admission_status, error, scanned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip_id,
                    int(meta.get("sample_clip_db_id") or 0),
                    str(meta.get("batch_name") or ""),
                    str(meta.get("channel_key") or ""),
                    str(meta.get("channel_title") or ""),
                    str(meta.get("video_id") or ""),
                    str(meta.get("language") or ""),
                    str(meta.get("path") or ""),
                    fingerprint,
                    float(duration_sec or 0.0),
                    ex_status,
                    adm_status,
                    error[:300],
                    now,
                ),
            )
            for idx, tr in enumerate(tracks_payload, start=1):
                track_id = uuid.uuid5(uuid.NAMESPACE_URL, f"facebank:{self.namespace}:{clip_id}:{idx}").hex[:20]
                templates = tr.get("templates") or []
                self.conn.execute(
                    """
                    INSERT INTO tracks(
                      track_id, clip_id, start_sec, end_sec, observed_frames, template_count,
                      model, match_state, outfit_vec, outfit_conf, bg_vec, bg_conf,
                      face_thumb, scene_thumb
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'unprocessed', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track_id,
                        clip_id,
                        float(tr["start_sec"]),
                        float(tr["end_sec"]),
                        int(tr["observed_frames"]),
                        len(templates),
                        model_version,
                        _vec_to_blob(tr.get("outfit_vec")),
                        float(tr.get("outfit_conf") or 0.0),
                        _vec_to_blob(tr.get("bg_vec")),
                        float(tr.get("bg_conf") or 0.0),
                        str(tr.get("face_thumb") or ""),
                        str(tr.get("scene_thumb") or ""),
                    ),
                )
                self.conn.executemany(
                    "INSERT INTO vectors(track_id, time, quality, vector) VALUES (?, ?, ?, ?)",
                    [(track_id, float(t_sec), float(q), _vec_to_blob(v)) for t_sec, q, v in templates],
                )
        return ex_status

    def load_all_tracks_with_vectors(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT t.*, c.video_id, c.duration_sec AS clip_duration_sec,
                   c.channel_title, c.channel_key, c.path AS clip_path, c.admission_status
            FROM tracks t
            JOIN clips c ON c.clip_id = t.clip_id
            ORDER BY c.rowid ASC, t.start_sec ASC, t.track_id ASC
            """
        ).fetchall()
        vec_rows = self.conn.execute("SELECT track_id, vector FROM vectors ORDER BY track_id, time").fetchall()
        vmap: dict[str, list[np.ndarray]] = {}
        for vr in vec_rows:
            arr = blob_to_vec(vr["vector"])
            if arr is not None:
                vmap.setdefault(vr["track_id"], []).append(arr)
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            vs = vmap.get(item["track_id"], [])
            item["matrix"] = np.stack(vs, axis=0) if vs else np.empty((0, 0), dtype="<f4")
            item["outfit_arr"] = blob_to_vec(item.get("outfit_vec"))
            item["bg_arr"] = blob_to_vec(item.get("bg_vec"))
            out.append(item)
        return out

    def has_time_overlap_conflict(self, clip_id: str, track_id: str, person_id: str, start_sec: float, end_sec: float) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM tracks
            WHERE clip_id = ? AND person_id = ? AND track_id != ?
              AND MIN(end_sec, ?) - MAX(start_sec, ?) > 0.001
            LIMIT 1
            """,
            (clip_id, person_id, track_id, float(end_sec), float(start_sec)),
        ).fetchone()
        return row is not None

    def record_track_decision(
        self,
        track_id: str,
        *,
        match_state: str,
        person_id: Optional[str],
        match_reason: str,
        evidence_track_id: Optional[str] = None,
        match_score: Optional[float] = None,
    ) -> None:
        prev = self.conn.execute(
            "SELECT match_state, person_id, evidence_track_id, match_score, match_reason FROM tracks WHERE track_id = ?",
            (track_id,),
        ).fetchone()
        if not prev:
            raise ValueError(f"未知轨迹: {track_id}")
        updated = {
            "match_state": match_state,
            "person_id": person_id,
            "evidence_track_id": evidence_track_id,
            "match_score": match_score,
            "match_reason": match_reason,
        }
        if dict(prev) == updated:
            return
        self.conn.execute(
            """
            UPDATE tracks SET
              match_state = ?, person_id = ?, evidence_track_id = ?, match_score = ?, match_reason = ?
            WHERE track_id = ?
            """,
            (match_state, person_id, evidence_track_id, match_score, match_reason, track_id),
        )
        self.conn.execute(
            "INSERT INTO decisions(track_id, created_at, previous_json, updated_json) VALUES (?, ?, ?, ?)",
            (track_id, utc_now_iso(), json.dumps(dict(prev), ensure_ascii=False), json.dumps(updated, ensure_ascii=False)),
        )

    def stats(self) -> dict[str, Any]:
        c_rows = self.conn.execute("SELECT admission_status, COUNT(*) AS cnt FROM clips GROUP BY admission_status").fetchall()
        t_rows = self.conn.execute("SELECT match_state, COUNT(*) AS cnt FROM tracks GROUP BY match_state").fetchall()
        p_cnt = self.conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]
        sc_cnt = self.conn.execute("SELECT COUNT(*) FROM scene_clusters").fetchone()[0]
        admitted_sec = self.conn.execute("SELECT COALESCE(SUM(duration_sec), 0) FROM clips WHERE admission_status = 'admitted'").fetchone()[0]
        max_person_sec = self.conn.execute("SELECT COALESCE(MAX(total_admitted_sec), 0) FROM people").fetchone()[0]
        max_cluster_sec = self.conn.execute("SELECT COALESCE(MAX(admitted_sec), 0) FROM scene_clusters").fetchone()[0]
        return {
            "namespace": self.namespace,
            "db_path": str(self.db_path),
            "model": self.get_setting("model"),
            "clips": {r["admission_status"]: int(r["cnt"]) for r in c_rows},
            "tracks": {r["match_state"]: int(r["cnt"]) for r in t_rows},
            "people_count": int(p_cnt),
            "scene_clusters_count": int(sc_cnt),
            "total_admitted_clip_sec": round(float(admitted_sec), 2),
            "max_person_admitted_sec": round(float(max_person_sec), 2),
            "max_cluster_admitted_sec": round(float(max_cluster_sec), 2),
        }
