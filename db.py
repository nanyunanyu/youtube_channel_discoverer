"""SQLite persistence layer for channel discovery graph, candidates, and checkpoints."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import unquote

from youtube_link_saver.models import CHANNEL_ID_RE, normalize_channel_id, normalize_handle

_SCHEMA = """
CREATE TABLE IF NOT EXISTS seeds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  seed_type TEXT NOT NULL,
  resource_type TEXT NOT NULL,
  resource_id TEXT NOT NULL,
  canonical_url TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  content_kind TEXT NOT NULL DEFAULT '',
  language TEXT NOT NULL DEFAULT '',
  notes TEXT NOT NULL DEFAULT '',
  added_at TEXT NOT NULL,
  UNIQUE (seed_type, resource_type, resource_id)
);

CREATE TABLE IF NOT EXISTS channels (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  canonical_key TEXT NOT NULL UNIQUE,
  channel_id TEXT NOT NULL DEFAULT '',
  handle TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  canonical_url TEXT NOT NULL DEFAULT '',
  description TEXT NOT NULL DEFAULT '',
  subscriber_count INTEGER NOT NULL DEFAULT 0,
  subscriber_text TEXT NOT NULL DEFAULT '',
  video_count_est INTEGER NOT NULL DEFAULT 0,
  sample_titles_json TEXT NOT NULL DEFAULT '[]',
  sample_videos_json TEXT NOT NULL DEFAULT '[]',
  recent_median_dur_sec REAL NOT NULL DEFAULT 0.0,
  min_depth INTEGER NOT NULL DEFAULT 99,
  discovered_from_count INTEGER NOT NULL DEFAULT 0,
  content_kind_hint TEXT NOT NULL DEFAULT '',
  language_hint TEXT NOT NULL DEFAULT '',
  content_kind_guess TEXT NOT NULL DEFAULT '',
  language_guess TEXT NOT NULL DEFAULT '',
  language_confidence REAL NOT NULL DEFAULT 0.0,
  mixed_zh_en INTEGER NOT NULL DEFAULT 0,
  relevance_score REAL NOT NULL DEFAULT 0.0,
  score_breakdown_json TEXT NOT NULL DEFAULT '{}',
  enrich_status TEXT NOT NULL DEFAULT 'pending' CHECK (enrich_status IN ('pending', 'done', 'failed', 'skipped')),
  spec_check_status TEXT NOT NULL DEFAULT 'unknown' CHECK (spec_check_status IN ('unknown', 'pass', 'fail', 'error')),
  max_height_seen INTEGER NOT NULL DEFAULT 0,
  max_fps_seen REAL NOT NULL DEFAULT 0.0,
  has_audio_seen INTEGER NOT NULL DEFAULT 0,
  spec_probe_detail TEXT NOT NULL DEFAULT '',
  state TEXT NOT NULL DEFAULT 'candidate' CHECK (state IN ('candidate', 'pending_review', 'approved', 'rejected', 'skipped', 'synced')),
  is_seed INTEGER NOT NULL DEFAULT 0,
  in_links_db INTEGER NOT NULL DEFAULT 0,
  links_db_status TEXT NOT NULL DEFAULT '',
  synced_status TEXT NOT NULL DEFAULT '',
  reject_reason TEXT NOT NULL DEFAULT '',
  last_error TEXT NOT NULL DEFAULT '',
  videos_expanded_count INTEGER NOT NULL DEFAULT 0,
  first_seen_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  enriched_at TEXT NOT NULL DEFAULT '',
  probed_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_channels_state ON channels(state);
CREATE INDEX IF NOT EXISTS idx_channels_enrich ON channels(enrich_status, spec_check_status);
CREATE INDEX IF NOT EXISTS idx_channels_score ON channels(relevance_score DESC);
CREATE INDEX IF NOT EXISTS idx_channels_kind_lang ON channels(content_kind_guess, language_guess);
CREATE INDEX IF NOT EXISTS idx_channels_cid ON channels(channel_id) WHERE channel_id != '';
CREATE INDEX IF NOT EXISTS idx_channels_handle ON channels(lower(handle)) WHERE handle != '';

CREATE TABLE IF NOT EXISTS videos (
  video_id TEXT PRIMARY KEY,
  channel_key TEXT NOT NULL DEFAULT '',
  channel_id TEXT NOT NULL DEFAULT '',
  channel_handle TEXT NOT NULL DEFAULT '',
  channel_title TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  duration_sec REAL NOT NULL DEFAULT 0.0,
  views_text TEXT NOT NULL DEFAULT '',
  depth INTEGER NOT NULL DEFAULT 0,
  priority REAL NOT NULL DEFAULT 0.0,
  content_kind_hint TEXT NOT NULL DEFAULT '',
  language_hint TEXT NOT NULL DEFAULT '',
  source_type TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'failed', 'skipped')),
  related_count INTEGER NOT NULL DEFAULT 0,
  new_channels_found INTEGER NOT NULL DEFAULT 0,
  error TEXT NOT NULL DEFAULT '',
  added_at TEXT NOT NULL,
  fetched_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_videos_queue ON videos(status, priority DESC, depth ASC, added_at ASC);
CREATE INDEX IF NOT EXISTS idx_videos_channel ON videos(channel_key, status);

CREATE TABLE IF NOT EXISTS edges (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  from_video_id TEXT NOT NULL,
  from_channel_key TEXT NOT NULL DEFAULT '',
  to_video_id TEXT NOT NULL,
  to_channel_key TEXT NOT NULL,
  rank INTEGER NOT NULL DEFAULT 0,
  discovered_at TEXT NOT NULL,
  UNIQUE (from_video_id, to_video_id)
);
CREATE INDEX IF NOT EXISTS idx_edges_to_ch ON edges(to_channel_key);
CREATE INDEX IF NOT EXISTS idx_edges_from_ch ON edges(from_channel_key);

CREATE TABLE IF NOT EXISTS keyword_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  query TEXT NOT NULL,
  content_kind TEXT NOT NULL DEFAULT '',
  language TEXT NOT NULL DEFAULT '',
  result_count INTEGER NOT NULL DEFAULT 0,
  new_videos INTEGER NOT NULL DEFAULT 0,
  new_channels INTEGER NOT NULL DEFAULT 0,
  ran_at TEXT NOT NULL,
  UNIQUE (query, content_kind, language)
);

CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  command TEXT NOT NULL,
  params_json TEXT NOT NULL DEFAULT '{}',
  summary_json TEXT NOT NULL DEFAULT '{}',
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS sample_clips (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  channel_key TEXT NOT NULL,
  channel_id TEXT NOT NULL DEFAULT '',
  channel_title TEXT NOT NULL DEFAULT '',
  channel_url TEXT NOT NULL DEFAULT '',
  category TEXT NOT NULL DEFAULT '',
  language TEXT NOT NULL DEFAULT '',
  video_id TEXT NOT NULL,
  video_url TEXT NOT NULL DEFAULT '',
  section_start_sec REAL NOT NULL DEFAULT 0.0,
  section_end_sec REAL NOT NULL DEFAULT 0.0,
  duration_sec REAL NOT NULL DEFAULT 0.0,
  width INTEGER NOT NULL DEFAULT 0,
  height INTEGER NOT NULL DEFAULT 0,
  fps REAL NOT NULL DEFAULT 0.0,
  has_audio INTEGER NOT NULL DEFAULT 0,
  vcodec TEXT NOT NULL DEFAULT '',
  acodec TEXT NOT NULL DEFAULT '',
  size_mb REAL NOT NULL DEFAULT 0.0,
  static_score REAL NOT NULL DEFAULT 0.0,
  face_p50 REAL NOT NULL DEFAULT 0.0,
  rel_path TEXT NOT NULL DEFAULT '',
  abs_path TEXT NOT NULL DEFAULT '',
  batch_name TEXT NOT NULL DEFAULT '',
  recorded_at TEXT NOT NULL,
  UNIQUE (video_id, section_start_sec, section_end_sec)
);
CREATE INDEX IF NOT EXISTS idx_sample_clips_channel ON sample_clips(channel_key);
CREATE INDEX IF NOT EXISTS idx_sample_clips_category ON sample_clips(category, language);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_channel_key(*, channel_id: str = "", handle: str = "", fallback: str = "") -> str:
    cid = normalize_channel_id(channel_id)
    if cid:
        return cid
    h = normalize_handle(handle)
    if h:
        return f"@{h}"
    fb = str(fallback or "").strip()
    if fb.startswith(("c:", "user:")):
        return fb
    if CHANNEL_ID_RE.match(fb):
        return fb
    if fb.startswith("@"):
        return f"@{normalize_handle(fb)}"
    return fb


def channel_canonical_url(*, channel_id: str = "", handle: str = "", canonical_key: str = "") -> str:
    cid = normalize_channel_id(channel_id) or (canonical_key if CHANNEL_ID_RE.match(canonical_key) else "")
    if cid:
        return f"https://www.youtube.com/channel/{cid}"
    h = normalize_handle(handle)
    if h:
        return f"https://www.youtube.com/@{h}"
    if canonical_key.startswith("@"):
        return f"https://www.youtube.com/{canonical_key}"
    if canonical_key.startswith("c:"):
        return f"https://www.youtube.com/c/{canonical_key[2:]}"
    if canonical_key.startswith("user:"):
        return f"https://www.youtube.com/user/{canonical_key[5:]}"
    return ""


def extract_handle_from_base_url(base_url: str) -> str:
    raw = unquote(str(base_url or "")).strip()
    if not raw:
        return ""
    if raw.startswith("http"):
        for marker in ("youtube.com/",):
            if marker in raw:
                raw = "/" + raw.split(marker, 1)[1]
                break
    parts = [p for p in raw.split("/") if p]
    if parts and parts[0].startswith("@"):
        return normalize_handle(parts[0])
    return ""


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    if row is None:
        return None
    return {k: row[k] for k in row.keys()}


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class DiscoveryDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=30000;")
        with self._lock:
            self.conn.executescript(_SCHEMA)
            self._ensure_visual_columns()
            self.conn.commit()

    def _ensure_visual_columns(self) -> None:
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(channels)")}
        additions = [
            ("visual_status", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("visual_score", "REAL NOT NULL DEFAULT 0.0"),
            ("clean_segments_count", "INTEGER NOT NULL DEFAULT 0"),
            ("clean_seconds_total", "REAL NOT NULL DEFAULT 0.0"),
            ("sampled_seconds_total", "REAL NOT NULL DEFAULT 0.0"),
            ("avg_static_score", "REAL NOT NULL DEFAULT 0.0"),
            ("cut_count", "INTEGER NOT NULL DEFAULT 0"),
            ("face_summary_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("visual_thumbs_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("visual_details_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("visual_note", "TEXT NOT NULL DEFAULT ''"),
            ("visual_checked_at", "TEXT NOT NULL DEFAULT ''"),
            ("thumb_screen_status", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("thumb_face_summary_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("thumb_screen_note", "TEXT NOT NULL DEFAULT ''"),
            ("thumb_checked_at", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col, ddl in additions:
            if col not in cols:
                self.conn.execute(f"ALTER TABLE channels ADD COLUMN {col} {ddl}")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_channels_visual ON channels(visual_status, visual_score DESC)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_channels_thumb ON channels(thumb_screen_status)")

    def __enter__(self) -> "DiscoveryDB":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ── Seeds ──────────────────────────────────────────────────────────────

    def add_seed(
        self,
        *,
        seed_type: str,
        resource_type: str,
        resource_id: str,
        canonical_url: str = "",
        title: str = "",
        content_kind: str = "",
        language: str = "",
        notes: str = "",
    ) -> bool:
        now = utc_now_iso()
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO seeds(
                  seed_type, resource_type, resource_id, canonical_url,
                  title, content_kind, language, notes, added_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (seed_type, resource_type, resource_id, canonical_url, title, content_kind, language, notes, now),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def list_seeds(self, seed_type: str = "") -> list[dict[str, Any]]:
        with self._lock:
            if seed_type:
                rows = self.conn.execute("SELECT * FROM seeds WHERE seed_type = ? ORDER BY id", (seed_type,)).fetchall()
            else:
                rows = self.conn.execute("SELECT * FROM seeds ORDER BY id").fetchall()
        return [_row_to_dict(r) or {} for r in rows]

    # ── Channels ───────────────────────────────────────────────────────────

    def find_channel(self, *, channel_id: str = "", handle: str = "", canonical_key: str = "") -> Optional[dict[str, Any]]:
        cid = normalize_channel_id(channel_id)
        h = normalize_handle(handle)
        key = canonical_key.strip()
        with self._lock:
            if cid:
                row = self.conn.execute(
                    "SELECT * FROM channels WHERE canonical_key = ? OR channel_id = ?",
                    (cid, cid),
                ).fetchone()
                if row:
                    return _row_to_dict(row)
            if key:
                row = self.conn.execute(
                    "SELECT * FROM channels WHERE lower(canonical_key) = lower(?)",
                    (key,),
                ).fetchone()
                if row:
                    return _row_to_dict(row)
            if h:
                row = self.conn.execute(
                    "SELECT * FROM channels WHERE lower(canonical_key) = lower(?) OR lower(handle) = lower(?)",
                    (f"@{h}", h),
                ).fetchone()
                if row:
                    return _row_to_dict(row)
        return None

    def _merge_channel_keys(self, old_key: str, new_key: str) -> None:
        if not old_key or not new_key or old_key == new_key:
            return
        self.conn.execute(
            "UPDATE videos SET channel_key = ?, channel_id = CASE WHEN channel_id = '' AND ? LIKE 'UC%' THEN ? ELSE channel_id END WHERE channel_key = ?",
            (new_key, new_key, new_key, old_key),
        )
        self.conn.execute("UPDATE edges SET from_channel_key = ? WHERE from_channel_key = ?", (new_key, old_key))
        self.conn.execute("UPDATE edges SET to_channel_key = ? WHERE to_channel_key = ?", (new_key, old_key))

    def upsert_channel(
        self,
        *,
        channel_id: str = "",
        handle: str = "",
        fallback_key: str = "",
        title: str = "",
        canonical_url: str = "",
        description: str = "",
        subscriber_count: int = 0,
        subscriber_text: str = "",
        video_count_est: int = 0,
        depth: Optional[int] = None,
        content_kind_hint: str = "",
        language_hint: str = "",
        is_seed: Optional[bool] = None,
        in_links_db: Optional[bool] = None,
        links_db_status: str = "",
        state_if_new: str = "candidate",
    ) -> tuple[dict[str, Any], bool]:
        """Insert or update a channel, safely upgrading @handle keys to UC... IDs."""
        cid = normalize_channel_id(channel_id)
        h = normalize_handle(handle)
        desired_key = make_channel_key(channel_id=cid, handle=h, fallback=fallback_key)
        if not desired_key:
            raise ValueError("channel_id, handle, or fallback_key required")
        eff_url = canonical_url or channel_canonical_url(channel_id=cid, handle=h, canonical_key=desired_key)
        now = utc_now_iso()

        with self._lock:
            existing_by_cid = self.find_channel(channel_id=cid) if cid else None
            existing_by_handle = self.find_channel(handle=h) if h else None
            existing_by_key = self.find_channel(canonical_key=desired_key) if not (cid or h) else None
            existing = existing_by_cid or existing_by_handle or existing_by_key

            if existing is None:
                self.conn.execute(
                    """
                    INSERT INTO channels(
                      canonical_key, channel_id, handle, title, canonical_url, description,
                      subscriber_count, subscriber_text, video_count_est, min_depth,
                      content_kind_hint, language_hint, is_seed, in_links_db, links_db_status,
                      state, first_seen_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        desired_key,
                        cid,
                        h,
                        title.strip(),
                        eff_url,
                        description.strip(),
                        max(0, int(subscriber_count or 0)),
                        subscriber_text.strip(),
                        max(0, int(video_count_est or 0)),
                        int(depth) if depth is not None else 99,
                        content_kind_hint,
                        language_hint,
                        1 if is_seed else 0,
                        1 if in_links_db else 0,
                        links_db_status,
                        state_if_new,
                        now,
                        now,
                    ),
                )
                self.conn.commit()
                row = self.conn.execute("SELECT * FROM channels WHERE canonical_key = ?", (desired_key,)).fetchone()
                return _row_to_dict(row) or {}, True

            target_id = existing["id"]
            old_key = existing["canonical_key"]
            new_key = cid if cid else old_key

            # If both a UC row and a @handle row exist, fold the @handle row into the UC row.
            if existing_by_cid and existing_by_handle and existing_by_cid["id"] != existing_by_handle["id"]:
                dup = existing_by_handle
                self._merge_channel_keys(dup["canonical_key"], existing_by_cid["canonical_key"])
                self.conn.execute(
                    """
                    UPDATE channels SET
                      handle = CASE WHEN handle = '' THEN ? ELSE handle END,
                      title = CASE WHEN title = '' THEN ? ELSE title END,
                      min_depth = MIN(min_depth, ?),
                      is_seed = MAX(is_seed, ?),
                      in_links_db = MAX(in_links_db, ?),
                      links_db_status = CASE WHEN links_db_status = '' THEN ? ELSE links_db_status END,
                      content_kind_hint = CASE WHEN content_kind_hint = '' THEN ? ELSE content_kind_hint END,
                      language_hint = CASE WHEN language_hint = '' THEN ? ELSE language_hint END
                    WHERE id = ?
                    """,
                    (
                        dup["handle"],
                        dup["title"],
                        dup["min_depth"],
                        dup["is_seed"],
                        dup["in_links_db"],
                        dup["links_db_status"],
                        dup["content_kind_hint"],
                        dup["language_hint"],
                        target_id,
                    ),
                )
                self.conn.execute("DELETE FROM channels WHERE id = ?", (dup["id"],))
            elif old_key != new_key:
                self._merge_channel_keys(old_key, new_key)

            new_depth = min(int(existing["min_depth"]), int(depth)) if depth is not None else int(existing["min_depth"])
            new_url = eff_url if cid and CHANNEL_ID_RE.match(cid) else (existing["canonical_url"] or eff_url)
            self.conn.execute(
                """
                UPDATE channels SET
                  canonical_key = ?,
                  channel_id = CASE WHEN ? != '' THEN ? ELSE channel_id END,
                  handle = CASE WHEN ? != '' THEN ? ELSE handle END,
                  title = CASE WHEN ? != '' THEN ? ELSE title END,
                  canonical_url = ?,
                  description = CASE WHEN ? != '' THEN ? ELSE description END,
                  subscriber_count = CASE WHEN ? > 0 THEN ? ELSE subscriber_count END,
                  subscriber_text = CASE WHEN ? != '' THEN ? ELSE subscriber_text END,
                  video_count_est = CASE WHEN ? > 0 THEN ? ELSE video_count_est END,
                  min_depth = ?,
                  content_kind_hint = CASE WHEN content_kind_hint = '' AND ? != '' THEN ? ELSE content_kind_hint END,
                  language_hint = CASE WHEN language_hint = '' AND ? != '' THEN ? ELSE language_hint END,
                  is_seed = CASE WHEN ? IS NOT NULL THEN MAX(is_seed, ?) ELSE is_seed END,
                  in_links_db = CASE WHEN ? IS NOT NULL THEN MAX(in_links_db, ?) ELSE in_links_db END,
                  links_db_status = CASE WHEN ? != '' THEN ? ELSE links_db_status END,
                  updated_at = ?
                WHERE id = ?
                """,
                (
                    new_key,
                    cid, cid,
                    h, h,
                    title.strip(), title.strip(),
                    new_url,
                    description.strip(), description.strip(),
                    max(0, int(subscriber_count or 0)), max(0, int(subscriber_count or 0)),
                    subscriber_text.strip(), subscriber_text.strip(),
                    max(0, int(video_count_est or 0)), max(0, int(video_count_est or 0)),
                    new_depth,
                    content_kind_hint, content_kind_hint,
                    language_hint, language_hint,
                    None if is_seed is None else (1 if is_seed else 0),
                    1 if is_seed else 0,
                    None if in_links_db is None else (1 if in_links_db else 0),
                    1 if in_links_db else 0,
                    links_db_status, links_db_status,
                    now,
                    target_id,
                ),
            )
            self.conn.commit()
            row = self.conn.execute("SELECT * FROM channels WHERE id = ?", (target_id,)).fetchone()
            return _row_to_dict(row) or {}, False

    def save_channel_enrichment(
        self,
        canonical_key: str,
        *,
        title: str = "",
        channel_id: str = "",
        handle: str = "",
        description: str = "",
        subscriber_count: int = 0,
        video_count_est: int = 0,
        sample_videos: Sequence[Mapping[str, Any]] = (),
        recent_median_dur_sec: float = 0.0,
        content_kind_guess: str = "",
        language_guess: str = "",
        language_confidence: float = 0.0,
        mixed_zh_en: bool = False,
        relevance_score: float = 0.0,
        score_breakdown: Optional[Mapping[str, Any]] = None,
        passed_tier1: bool = False,
        reject_reason: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        sample_titles = [str(v.get("title") or "").strip() for v in sample_videos if str(v.get("title") or "").strip()]
        with self._lock:
            row = self.find_channel(channel_id=channel_id, handle=handle, canonical_key=canonical_key)
            if row is None:
                row, _ = self.upsert_channel(channel_id=channel_id, handle=handle, fallback_key=canonical_key, title=title)
            if channel_id and row["canonical_key"] != channel_id and not row["channel_id"]:
                row, _ = self.upsert_channel(channel_id=channel_id, handle=handle or row["handle"], title=title or row["title"])
            cur_state = row["state"]
            # Do not overwrite explicit human decisions or links.db sync state
            if cur_state in {"approved", "rejected", "skipped", "synced"}:
                new_state = cur_state
            elif row.get("links_db_status") == "excluded":
                new_state = "rejected"
                reject_reason = reject_reason or "已在 links.db 黑名单中排除"
            elif passed_tier1:
                new_state = "pending_review"
            else:
                new_state = "rejected"

            self.conn.execute(
                """
                UPDATE channels SET
                  title = CASE WHEN ? != '' THEN ? ELSE title END,
                  description = CASE WHEN ? != '' THEN ? ELSE description END,
                  subscriber_count = CASE WHEN ? > 0 THEN ? ELSE subscriber_count END,
                  video_count_est = CASE WHEN ? > 0 THEN ? ELSE video_count_est END,
                  sample_titles_json = ?,
                  sample_videos_json = ?,
                  recent_median_dur_sec = ?,
                  content_kind_guess = ?,
                  language_guess = ?,
                  language_confidence = ?,
                  mixed_zh_en = ?,
                  relevance_score = ?,
                  score_breakdown_json = ?,
                  enrich_status = 'done',
                  state = ?,
                  reject_reason = CASE WHEN ? IN ('approved', 'synced') THEN '' ELSE ? END,
                  last_error = '',
                  enriched_at = ?,
                  updated_at = ?
                WHERE id = ?
                """,
                (
                    title.strip(), title.strip(),
                    description.strip(), description.strip(),
                    max(0, int(subscriber_count or 0)), max(0, int(subscriber_count or 0)),
                    max(0, int(video_count_est or 0)), max(0, int(video_count_est or 0)),
                    json.dumps(sample_titles[:25], ensure_ascii=False),
                    json.dumps(list(sample_videos)[:25], ensure_ascii=False),
                    float(recent_median_dur_sec or 0.0),
                    content_kind_guess,
                    language_guess,
                    float(language_confidence or 0.0),
                    1 if mixed_zh_en else 0,
                    float(relevance_score or 0.0),
                    json.dumps(dict(score_breakdown or {}), ensure_ascii=False),
                    new_state,
                    new_state,
                    reject_reason,
                    now,
                    now,
                    row["id"],
                ),
            )
            self.conn.commit()
            fresh = self.conn.execute("SELECT * FROM channels WHERE id = ?", (row["id"],)).fetchone()
            return _row_to_dict(fresh) or {}

    def mark_channel_enrich_failed(self, canonical_key: str, error: str, *, permanent: bool = False) -> None:
        now = utc_now_iso()
        with self._lock:
            status = "skipped" if permanent else "failed"
            self.conn.execute(
                """
                UPDATE channels SET
                  enrich_status = ?,
                  last_error = ?,
                  reject_reason = CASE WHEN ? AND reject_reason = '' THEN ? ELSE reject_reason END,
                  state = CASE WHEN ? AND state = 'candidate' THEN 'skipped' ELSE state END,
                  updated_at = ?
                WHERE canonical_key = ?
                """,
                (status, error[:300], 1 if permanent else 0, error[:160], 1 if permanent else 0, now, canonical_key),
            )
            self.conn.commit()

    def save_channel_spec_probe(
        self,
        canonical_key: str,
        *,
        spec_check_status: str,
        max_height: int = 0,
        max_fps: float = 0.0,
        has_audio: bool = False,
        detail: str = "",
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            row = self.conn.execute("SELECT id, state FROM channels WHERE canonical_key = ?", (canonical_key,)).fetchone()
            if not row:
                return
            state_sql = ""
            params: list[Any] = [
                spec_check_status,
                int(max_height or 0),
                float(max_fps or 0.0),
                1 if has_audio else 0,
                detail[:400],
                now,
                now,
            ]
            if spec_check_status == "fail" and row["state"] in {"candidate", "pending_review"}:
                state_sql = ", state = 'rejected', reject_reason = ?"
                params.append(f"规格不达标: {detail[:180]}")
            params.append(row["id"])
            self.conn.execute(
                f"""
                UPDATE channels SET
                  spec_check_status = ?,
                  max_height_seen = ?,
                  max_fps_seen = ?,
                  has_audio_seen = ?,
                  spec_probe_detail = ?,
                  probed_at = ?,
                  updated_at = ?
                  {state_sql}
                WHERE id = ?
                """,
                params,
            )
            self.conn.commit()

    def save_channel_visual(
        self,
        canonical_key: str,
        *,
        visual_status: str,
        visual_score: float = 0.0,
        clean_segments_count: int = 0,
        clean_seconds_total: float = 0.0,
        sampled_seconds_total: float = 0.0,
        avg_static_score: float = 0.0,
        cut_count: int = 0,
        face_summary: Optional[Mapping[str, Any]] = None,
        thumbs: Sequence[str] = (),
        details: Sequence[Mapping[str, Any]] = (),
        note: str = "",
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self.conn.execute(
                """
                UPDATE channels SET
                  visual_status = ?,
                  visual_score = ?,
                  clean_segments_count = ?,
                  clean_seconds_total = ?,
                  sampled_seconds_total = ?,
                  avg_static_score = ?,
                  cut_count = ?,
                  face_summary_json = ?,
                  visual_thumbs_json = ?,
                  visual_details_json = ?,
                  visual_note = ?,
                  visual_checked_at = ?,
                  updated_at = ?
                WHERE canonical_key = ?
                """,
                (
                    visual_status,
                    float(visual_score or 0.0),
                    int(clean_segments_count or 0),
                    float(clean_seconds_total or 0.0),
                    float(sampled_seconds_total or 0.0),
                    float(avg_static_score or 0.0),
                    int(cut_count or 0),
                    json.dumps(dict(face_summary or {}), ensure_ascii=False),
                    json.dumps(list(thumbs), ensure_ascii=False),
                    json.dumps(list(details), ensure_ascii=False),
                    note[:400],
                    now,
                    now,
                    canonical_key,
                ),
            )
            self.conn.commit()

    def save_channel_thumb_screen(
        self,
        canonical_key: str,
        *,
        status: str,
        face_summary: Optional[Mapping[str, Any]] = None,
        note: str = "",
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self.conn.execute(
                """
                UPDATE channels SET
                  thumb_screen_status = ?,
                  thumb_face_summary_json = ?,
                  thumb_screen_note = ?,
                  thumb_checked_at = ?,
                  updated_at = ?
                WHERE canonical_key = ?
                """,
                (status, json.dumps(dict(face_summary or {}), ensure_ascii=False), note[:300], now, now, canonical_key),
            )
            self.conn.commit()

    def list_channels_for_thumb_screen(
        self,
        *,
        limit: int = 200,
        force: bool = False,
        content_kind: str = "",
        language: str = "",
        only_pending_review: bool = True,
    ) -> list[dict[str, Any]]:
        clauses = ["in_links_db = 0", "enrich_status = 'done'"]
        args: list[Any] = []
        if only_pending_review:
            clauses.append("state IN ('pending_review', 'approved', 'candidate')")
        if not force:
            clauses.append("thumb_screen_status IN ('unknown', '')")
            clauses.append("visual_status IN ('unknown', '')")
        if content_kind:
            clauses.append("content_kind_guess = ?")
            args.append(content_kind)
        if language:
            clauses.append("language_guess = ?")
            args.append(language)
        args.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT * FROM channels
                WHERE {' AND '.join(clauses)}
                ORDER BY relevance_score DESC, discovered_from_count DESC, id ASC
                LIMIT ?
                """,
                args,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = _row_to_dict(row) or {}
            item["sample_videos"] = json.loads(item.get("sample_videos_json") or "[]")
            out.append(item)
        return out

    def list_channels_for_visual_check(
        self,
        *,
        limit: int = 20,
        only_spec_pass: bool = True,
        skip_thumb_fail: bool = True,
        require_thumb_pass: bool = False,
        force: bool = False,
        content_kind: str = "",
        language: str = "",
        keys: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        clauses = ["in_links_db = 0"]
        args: list[Any] = []
        if keys:
            placeholders = ",".join("?" for _ in keys)
            clauses.append(f"canonical_key IN ({placeholders})")
            args.extend(list(keys))
        else:
            if only_spec_pass:
                clauses.append("spec_check_status = 'pass'")
            if require_thumb_pass:
                clauses.append("thumb_screen_status = 'pass'")
            elif skip_thumb_fail:
                clauses.append("thumb_screen_status != 'fail'")
            if not force:
                clauses.append("visual_status IN ('unknown', '')")
            clauses.append("state IN ('pending_review', 'approved', 'candidate')")
        if content_kind:
            clauses.append("content_kind_guess = ?")
            args.append(content_kind)
        if language:
            clauses.append("language_guess = ?")
            args.append(language)
        args.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT * FROM channels
                WHERE {' AND '.join(clauses)}
                ORDER BY (CASE thumb_screen_status WHEN 'pass' THEN 0 WHEN 'borderline' THEN 1 ELSE 2 END),
                         relevance_score DESC, discovered_from_count DESC, id ASC
                LIMIT ?
                """,
                args,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = _row_to_dict(row) or {}
            item["sample_videos"] = json.loads(item.get("sample_videos_json") or "[]")
            out.append(item)
        return out

    def set_channel_review(
        self,
        canonical_key: str,
        *,
        state: str,
        content_kind: str = "",
        language: str = "",
        reject_reason: str = "",
        is_seed: Optional[bool] = None,
        synced_status: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        now = utc_now_iso()
        with self._lock:
            row = self.find_channel(canonical_key=canonical_key)
            if not row:
                return None
            self.conn.execute(
                """
                UPDATE channels SET
                  state = ?,
                  content_kind_guess = CASE WHEN ? != '' THEN ? ELSE content_kind_guess END,
                  language_guess = CASE WHEN ? != '' THEN ? ELSE language_guess END,
                  reject_reason = ?,
                  is_seed = CASE WHEN ? IS NOT NULL THEN ? ELSE is_seed END,
                  synced_status = CASE WHEN ? IS NOT NULL THEN ? ELSE synced_status END,
                  updated_at = ?
                WHERE id = ?
                """,
                (
                    state,
                    content_kind, content_kind,
                    language, language,
                    reject_reason,
                    None if is_seed is None else (1 if is_seed else 0),
                    1 if is_seed else 0,
                    synced_status,
                    synced_status or "",
                    now,
                    row["id"],
                ),
            )
            self.conn.commit()
            fresh = self.conn.execute("SELECT * FROM channels WHERE id = ?", (row["id"],)).fetchone()
            return _row_to_dict(fresh)

    # ── Videos & Edges ─────────────────────────────────────────────────────

    def enqueue_video(
        self,
        *,
        video_id: str,
        channel_key: str = "",
        channel_id: str = "",
        channel_handle: str = "",
        channel_title: str = "",
        title: str = "",
        duration_sec: float = 0.0,
        views_text: str = "",
        depth: int = 0,
        priority: float = 0.0,
        content_kind_hint: str = "",
        language_hint: str = "",
        source_type: str = "",
    ) -> bool:
        vid = str(video_id or "").strip()
        if not vid:
            return False
        ckey = channel_key or make_channel_key(channel_id=channel_id, handle=channel_handle)
        now = utc_now_iso()
        with self._lock:
            existing = self.conn.execute("SELECT video_id, priority, depth FROM videos WHERE video_id = ?", (vid,)).fetchone()
            if existing:
                if priority > existing["priority"] or depth < existing["depth"]:
                    self.conn.execute(
                        "UPDATE videos SET priority = MAX(priority, ?), depth = MIN(depth, ?), content_kind_hint = CASE WHEN content_kind_hint = '' THEN ? ELSE content_kind_hint END, language_hint = CASE WHEN language_hint = '' THEN ? ELSE language_hint END WHERE video_id = ?",
                        (priority, depth, content_kind_hint, language_hint, vid),
                    )
                    self.conn.commit()
                return False
            self.conn.execute(
                """
                INSERT INTO videos(
                  video_id, channel_key, channel_id, channel_handle, channel_title,
                  title, duration_sec, views_text, depth, priority,
                  content_kind_hint, language_hint, source_type, status, added_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    vid, ckey, channel_id, normalize_handle(channel_handle), channel_title,
                    title, float(duration_sec or 0.0), views_text, int(depth), float(priority),
                    content_kind_hint, language_hint, source_type, now,
                ),
            )
            self.conn.commit()
            return True

    def add_edge(
        self,
        *,
        from_video_id: str,
        from_channel_key: str,
        to_video_id: str,
        to_channel_key: str,
        rank: int = 0,
    ) -> bool:
        now = utc_now_iso()
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO edges(from_video_id, from_channel_key, to_video_id, to_channel_key, rank, discovered_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (from_video_id, from_channel_key, to_video_id, to_channel_key, int(rank), now),
            )
            inserted = cur.rowcount > 0
            if inserted and to_channel_key:
                cnt_row = self.conn.execute(
                    """
                    SELECT COUNT(DISTINCT CASE WHEN from_channel_key != '' THEN from_channel_key ELSE from_video_id END) AS cnt
                    FROM edges
                    WHERE to_channel_key = ? AND from_channel_key != to_channel_key
                    """,
                    (to_channel_key,),
                ).fetchone()
                cnt = int(cnt_row["cnt"] or 0) if cnt_row else 0
                self.conn.execute(
                    "UPDATE channels SET discovered_from_count = MAX(discovered_from_count, ?) WHERE canonical_key = ?",
                    (cnt, to_channel_key),
                )
            self.conn.commit()
            return inserted

    def next_pending_video(
        self,
        *,
        max_depth: int = 3,
        max_videos_per_channel: int = 4,
        content_kind: str = "",
        language: str = "",
    ) -> Optional[dict[str, Any]]:
        clauses = [
            "v.status = 'pending'",
            "v.depth <= ?",
            "(v.channel_key = '' OR COALESCE(c.videos_expanded_count, 0) < ?)",
            "(v.channel_key = '' OR COALESCE(c.links_db_status, '') != 'excluded')",
        ]
        args: list[Any] = [int(max_depth), int(max_videos_per_channel)]
        if content_kind:
            clauses.append("v.content_kind_hint = ?")
            args.append(content_kind)
        if language:
            clauses.append("v.language_hint = ?")
            args.append(language)
        sql = f"""
            SELECT v.*
            FROM videos v
            LEFT JOIN channels c ON c.canonical_key = v.channel_key
            WHERE {' AND '.join(clauses)}
            ORDER BY v.priority DESC, v.depth ASC, v.added_at ASC
            LIMIT 1
        """
        with self._lock:
            row = self.conn.execute(sql, args).fetchone()
        return _row_to_dict(row)

    def mark_video_done(self, video_id: str, *, channel_key: str = "", related_count: int = 0, new_channels_found: int = 0) -> None:
        now = utc_now_iso()
        with self._lock:
            self.conn.execute(
                """
                UPDATE videos SET
                  status = 'done',
                  channel_key = CASE WHEN channel_key = '' AND ? != '' THEN ? ELSE channel_key END,
                  related_count = ?,
                  new_channels_found = ?,
                  error = '',
                  fetched_at = ?
                WHERE video_id = ?
                """,
                (channel_key, channel_key, int(related_count), int(new_channels_found), now, video_id),
            )
            eff_key = channel_key
            if not eff_key:
                row = self.conn.execute("SELECT channel_key FROM videos WHERE video_id = ?", (video_id,)).fetchone()
                eff_key = str(row["channel_key"] or "") if row else ""
            if eff_key:
                self.conn.execute(
                    "UPDATE channels SET videos_expanded_count = videos_expanded_count + 1, updated_at = ? WHERE canonical_key = ?",
                    (now, eff_key),
                )
            self.conn.commit()

    def mark_video_failed(self, video_id: str, error: str, *, skip: bool = False) -> None:
        now = utc_now_iso()
        with self._lock:
            self.conn.execute(
                "UPDATE videos SET status = ?, error = ?, fetched_at = ? WHERE video_id = ?",
                ("skipped" if skip else "failed", error[:300], now, video_id),
            )
            self.conn.commit()

    def list_channels_to_enrich(self, *, limit: int = 20, content_kind: str = "", language: str = "") -> list[dict[str, Any]]:
        clauses = [
            "enrich_status = 'pending'",
            "links_db_status != 'excluded'",
            "in_links_db = 0",
        ]
        args: list[Any] = []
        if content_kind:
            clauses.append("content_kind_hint = ?")
            args.append(content_kind)
        if language:
            clauses.append("language_hint = ?")
            args.append(language)
        args.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT * FROM channels
                WHERE {' AND '.join(clauses)}
                ORDER BY discovered_from_count DESC, min_depth ASC, first_seen_at ASC
                LIMIT ?
                """,
                args,
            ).fetchall()
        return [_row_to_dict(r) or {} for r in rows]

    def list_channels_to_probe(self, *, limit: int = 20, content_kind: str = "", language: str = "") -> list[dict[str, Any]]:
        clauses = [
            "enrich_status = 'done'",
            "spec_check_status = 'unknown'",
            "state = 'pending_review'",
            "in_links_db = 0",
        ]
        args: list[Any] = []
        if content_kind:
            clauses.append("content_kind_guess = ?")
            args.append(content_kind)
        if language:
            clauses.append("language_guess = ?")
            args.append(language)
        args.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT * FROM channels
                WHERE {' AND '.join(clauses)}
                ORDER BY relevance_score DESC, discovered_from_count DESC, id ASC
                LIMIT ?
                """,
                args,
            ).fetchall()
        return [_row_to_dict(r) or {} for r in rows]

    def upsert_sample_clip(
        self,
        *,
        channel_key: str,
        channel_id: str = "",
        channel_title: str = "",
        channel_url: str = "",
        category: str = "",
        language: str = "",
        video_id: str,
        video_url: str = "",
        section_start_sec: float = 0.0,
        section_end_sec: float = 0.0,
        duration_sec: float = 0.0,
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
        has_audio: bool = False,
        vcodec: str = "",
        acodec: str = "",
        size_mb: float = 0.0,
        static_score: float = 0.0,
        face_p50: float = 0.0,
        rel_path: str = "",
        abs_path: str = "",
        batch_name: str = "",
    ) -> bool:
        now = utc_now_iso()
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO sample_clips(
                  channel_key, channel_id, channel_title, channel_url,
                  category, language, video_id, video_url,
                  section_start_sec, section_end_sec, duration_sec,
                  width, height, fps, has_audio, vcodec, acodec, size_mb,
                  static_score, face_p50, rel_path, abs_path, batch_name, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id, section_start_sec, section_end_sec) DO UPDATE SET
                  channel_key = excluded.channel_key,
                  channel_id = excluded.channel_id,
                  channel_title = excluded.channel_title,
                  channel_url = excluded.channel_url,
                  category = excluded.category,
                  language = excluded.language,
                  video_url = excluded.video_url,
                  duration_sec = excluded.duration_sec,
                  width = excluded.width,
                  height = excluded.height,
                  fps = excluded.fps,
                  has_audio = excluded.has_audio,
                  vcodec = excluded.vcodec,
                  acodec = excluded.acodec,
                  size_mb = excluded.size_mb,
                  static_score = excluded.static_score,
                  face_p50 = excluded.face_p50,
                  rel_path = excluded.rel_path,
                  abs_path = excluded.abs_path,
                  batch_name = excluded.batch_name,
                  recorded_at = excluded.recorded_at
                """,
                (
                    channel_key,
                    channel_id,
                    channel_title,
                    channel_url,
                    category,
                    language,
                    video_id,
                    video_url,
                    float(section_start_sec or 0.0),
                    float(section_end_sec or 0.0),
                    float(duration_sec or 0.0),
                    int(width or 0),
                    int(height or 0),
                    float(fps or 0.0),
                    1 if has_audio else 0,
                    vcodec,
                    acodec,
                    float(size_mb or 0.0),
                    float(static_score or 0.0),
                    float(face_p50 or 0.0),
                    rel_path,
                    abs_path,
                    batch_name,
                    now,
                ),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def import_sample_clips_manifest(self, manifest_path: Path, *, batch_name: str = "") -> int:
        mpath = Path(manifest_path).resolve()
        root = mpath.parent
        items = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError("manifest JSON must be a list")
        eff_batch = batch_name or root.name
        imported = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            vid = str(item.get("video_id") or "").strip()
            if not vid:
                continue
            rel = str(item.get("filename") or item.get("rel_path") or "").strip()
            abs_p = str((root / rel).resolve()) if rel else str(item.get("abs_path") or "")
            cid = str(item.get("channel_id") or "").strip()
            ckey = make_channel_key(channel_id=cid, fallback=str(item.get("channel_url") or ""))
            self.upsert_sample_clip(
                channel_key=ckey,
                channel_id=cid,
                channel_title=str(item.get("channel_title") or ""),
                channel_url=str(item.get("channel_url") or ""),
                category=str(item.get("category") or ""),
                language=str(item.get("language") or ""),
                video_id=vid,
                video_url=str(item.get("video_url") or f"https://www.youtube.com/watch?v={vid}"),
                section_start_sec=float(item.get("section_start_sec") or 0.0),
                section_end_sec=float(item.get("section_end_sec") or 0.0),
                duration_sec=float(item.get("duration_sec") or 0.0),
                width=int(item.get("width") or 0),
                height=int(item.get("height") or 0),
                fps=float(item.get("fps") or 0.0),
                has_audio=bool(item.get("has_audio")),
                vcodec=str(item.get("vcodec") or ""),
                acodec=str(item.get("acodec") or ""),
                size_mb=float(item.get("size_mb") or 0.0),
                static_score=float(item.get("static_score") or 0.0),
                face_p50=float(item.get("face_p50") or 0.0),
                rel_path=rel,
                abs_path=abs_p,
                batch_name=eff_batch,
            )
            imported += 1
        return imported

    def list_sample_clips(self, *, category: str = "", batch_name: str = "") -> list[dict[str, Any]]:
        clauses = ["1=1"]
        args: list[Any] = []
        if category:
            clauses.append("category = ?")
            args.append(category)
        if batch_name:
            clauses.append("batch_name = ?")
            args.append(batch_name)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT * FROM sample_clips WHERE {' AND '.join(clauses)} ORDER BY category, id",
                args,
            ).fetchall()
        return [_row_to_dict(r) or {} for r in rows]

    # ── Keywords & Runs ────────────────────────────────────────────────────

    def has_keyword_run(self, query: str, content_kind: str, language: str) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM keyword_runs WHERE query = ? AND content_kind = ? AND language = ?",
                (query, content_kind, language),
            ).fetchone()
        return row is not None

    def record_keyword_run(self, *, query: str, content_kind: str, language: str, result_count: int, new_videos: int, new_channels: int) -> None:
        now = utc_now_iso()
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO keyword_runs(query, content_kind, language, result_count, new_videos, new_channels, ran_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(query, content_kind, language) DO UPDATE SET
                  result_count = excluded.result_count,
                  new_videos = new_videos + excluded.new_videos,
                  new_channels = new_channels + excluded.new_channels,
                  ran_at = excluded.ran_at
                """,
                (query, content_kind, language, int(result_count), int(new_videos), int(new_channels), now),
            )
            self.conn.commit()

    def start_run(self, command: str, params: Mapping[str, Any]) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO runs(command, params_json, started_at) VALUES (?, ?, ?)",
                (command, json.dumps(dict(params), ensure_ascii=False), utc_now_iso()),
            )
            self.conn.commit()
            return int(cur.lastrowid or 0)

    def finish_run(self, run_id: int, summary: Mapping[str, Any]) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE runs SET summary_json = ?, finished_at = ? WHERE id = ?",
                (json.dumps(dict(summary), ensure_ascii=False), utc_now_iso(), run_id),
            )
            self.conn.commit()

    # ── Query / Review / Stats ─────────────────────────────────────────────

    def _build_channel_where(
        self,
        *,
        state: str = "",
        content_kind: str = "",
        language: str = "",
        spec_status: str = "",
        visual_status: str = "",
        thumb_status: str = "",
        quality_tier: str = "",
        min_score: float = 0.0,
        min_cooccur: int = 0,
        exclude_links_db: bool = False,
        only_links_db: bool = False,
        query: str = "",
    ) -> tuple[str, list[Any]]:
        clauses = ["1=1"]
        args: list[Any] = []
        if only_links_db:
            clauses.append("in_links_db = 1")
        elif exclude_links_db:
            clauses.append("in_links_db = 0")
        if state:
            clauses.append("state = ?")
            args.append(state)
        if content_kind:
            clauses.append("content_kind_guess = ?")
            args.append(content_kind)
        if language:
            clauses.append("language_guess = ?")
            args.append(language)
        if spec_status == "unknown":
            clauses.append("spec_check_status IN ('unknown', '')")
        elif spec_status:
            clauses.append("spec_check_status = ?")
            args.append(spec_status)
        if visual_status == "unknown":
            clauses.append("visual_status IN ('unknown', '')")
        elif visual_status:
            clauses.append("visual_status = ?")
            args.append(visual_status)
        if thumb_status == "unknown":
            clauses.append("thumb_screen_status IN ('unknown', '')")
        elif thumb_status:
            clauses.append("thumb_screen_status = ?")
            args.append(thumb_status)
        priority_expr = "(visual_status = 'pass' OR (thumb_screen_status = 'pass' AND visual_status != 'fail'))"
        if quality_tier == "priority":
            clauses.append(priority_expr)
        elif quality_tier == "borderline":
            clauses.append(
                f"(NOT {priority_expr} AND "
                "(visual_status = 'borderline' OR (thumb_screen_status = 'borderline' AND visual_status IN ('unknown', '', 'error'))))"
            )
        elif quality_tier == "fail":
            clauses.append("(visual_status = 'fail' OR (thumb_screen_status = 'fail' AND visual_status NOT IN ('pass', 'borderline')))")
        elif quality_tier == "unchecked":
            clauses.append("(visual_status IN ('unknown', '', 'error') AND thumb_screen_status IN ('unknown', '', 'error'))")
        if min_score > 0:
            clauses.append("relevance_score >= ?")
            args.append(float(min_score))
        if min_cooccur > 0:
            clauses.append("discovered_from_count >= ?")
            args.append(int(min_cooccur))
        q = str(query or "").strip()
        if q:
            like = f"%{_escape_like(q.lower())}%"
            clauses.append(
                "("
                "lower(title) LIKE ? ESCAPE '\\' "
                "OR lower(handle) LIKE ? ESCAPE '\\' "
                "OR lower(channel_id) LIKE ? ESCAPE '\\' "
                "OR lower(canonical_key) LIKE ? ESCAPE '\\' "
                "OR lower(sample_titles_json) LIKE ? ESCAPE '\\'"
                ")"
            )
            args.extend([like, like, like, like, like])
        return " AND ".join(clauses), args

    def list_channels(
        self,
        *,
        state: str = "",
        content_kind: str = "",
        language: str = "",
        spec_status: str = "",
        visual_status: str = "",
        thumb_status: str = "",
        quality_tier: str = "",
        min_score: float = 0.0,
        min_cooccur: int = 0,
        exclude_links_db: bool = False,
        only_links_db: bool = False,
        query: str = "",
        limit: Optional[int] = 200,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        where, args = self._build_channel_where(
            state=state,
            content_kind=content_kind,
            language=language,
            spec_status=spec_status,
            visual_status=visual_status,
            thumb_status=thumb_status,
            quality_tier=quality_tier,
            min_score=min_score,
            min_cooccur=min_cooccur,
            exclude_links_db=exclude_links_db,
            only_links_db=only_links_db,
            query=query,
        )
        sql = (
            f"SELECT * FROM channels WHERE {where} "
            "ORDER BY (CASE visual_status WHEN 'pass' THEN 0 WHEN 'borderline' THEN 1 WHEN 'unknown' THEN 2 WHEN '' THEN 2 ELSE 3 END), "
            "(CASE thumb_screen_status WHEN 'pass' THEN 0 WHEN 'borderline' THEN 1 WHEN 'unknown' THEN 2 WHEN '' THEN 2 ELSE 3 END), "
            "(CASE WHEN spec_check_status='pass' THEN 0 ELSE 1 END), "
            "visual_score DESC, relevance_score DESC, discovered_from_count DESC, id DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            args.append(max(1, min(int(limit), 10000)))
            if offset > 0:
                sql += " OFFSET ?"
                args.append(max(0, int(offset)))
        with self._lock:
            rows = self.conn.execute(sql, args).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = _row_to_dict(row) or {}
            item["sample_videos"] = json.loads(item.get("sample_videos_json") or "[]")
            item["sample_titles"] = json.loads(item.get("sample_titles_json") or "[]")
            item["score_breakdown"] = json.loads(item.get("score_breakdown_json") or "{}")
            item["face_summary"] = json.loads(item.get("face_summary_json") or "{}")
            item["thumb_face_summary"] = json.loads(item.get("thumb_face_summary_json") or "{}")
            item["visual_thumbs"] = json.loads(item.get("visual_thumbs_json") or "[]")
            raw_vdet = json.loads(item.get("visual_details_json") or "[]")
            item["visual_windows"] = [
                {
                    "video_id": str(w.get("video_id") or ""),
                    "offset_sec": float(w.get("offset_sec") or 0.0),
                    "dur_sec": float(w.get("dur_sec") or 0.0),
                    "cuts": int(w.get("cuts") or 0),
                    "clean_cnt": int(w.get("clean_cnt") or 0),
                    "clean_sec": float(w.get("clean_sec") or 0.0),
                }
                for w in (raw_vdet if isinstance(raw_vdet, list) else [])
                if isinstance(w, dict)
            ]
            out.append(item)
        return out

    def count_channels(self, **filters: Any) -> int:
        where, args = self._build_channel_where(**filters)
        with self._lock:
            row = self.conn.execute(f"SELECT COUNT(*) AS cnt FROM channels WHERE {where}", args).fetchone()
        return int(row["cnt"] or 0) if row else 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            ch_row = self.conn.execute(
                """
                SELECT
                  COUNT(*) AS total,
                  SUM(CASE WHEN in_links_db = 1 THEN 1 ELSE 0 END) AS from_links_db,
                  SUM(CASE WHEN in_links_db = 0 THEN 1 ELSE 0 END) AS discovered,
                  SUM(CASE WHEN in_links_db = 0 AND enrich_status = 'pending' THEN 1 ELSE 0 END) AS enrich_pending,
                  SUM(CASE WHEN in_links_db = 0 AND enrich_status = 'done' THEN 1 ELSE 0 END) AS enriched,
                  SUM(CASE WHEN in_links_db = 0 AND state = 'pending_review' AND spec_check_status = 'pass' THEN 1 ELSE 0 END) AS qualified_pending,
                  SUM(CASE WHEN in_links_db = 0 AND spec_check_status = 'pass' AND state IN ('pending_review', 'approved', 'synced') THEN 1 ELSE 0 END) AS qualified_total,
                  SUM(CASE WHEN state = 'pending_review' THEN 1 ELSE 0 END) AS pending_review,
                  SUM(CASE WHEN in_links_db = 0 AND state = 'pending_review' THEN 1 ELSE 0 END) AS pending_review_discovered,
                  SUM(CASE WHEN in_links_db = 0 AND state = 'pending_review' AND (visual_status = 'pass' OR (thumb_screen_status = 'pass' AND visual_status != 'fail')) THEN 1 ELSE 0 END) AS priority_pending,
                  SUM(CASE WHEN in_links_db = 0 AND state = 'pending_review' AND NOT (visual_status = 'pass' OR (thumb_screen_status = 'pass' AND visual_status != 'fail')) AND (visual_status = 'borderline' OR (thumb_screen_status = 'borderline' AND visual_status IN ('unknown', '', 'error'))) THEN 1 ELSE 0 END) AS borderline_pending,
                  SUM(CASE WHEN state = 'approved' THEN 1 ELSE 0 END) AS approved,
                  SUM(CASE WHEN state = 'synced' THEN 1 ELSE 0 END) AS synced,
                  SUM(CASE WHEN state = 'rejected' THEN 1 ELSE 0 END) AS rejected,
                  SUM(CASE WHEN state = 'skipped' THEN 1 ELSE 0 END) AS skipped,
                  SUM(CASE WHEN spec_check_status = 'fail' THEN 1 ELSE 0 END) AS spec_fail,
                  SUM(CASE WHEN in_links_db = 0 AND visual_status = 'pass' THEN 1 ELSE 0 END) AS visual_pass,
                  SUM(CASE WHEN in_links_db = 0 AND state = 'pending_review' AND visual_status = 'pass' THEN 1 ELSE 0 END) AS visual_pass_pending,
                  SUM(CASE WHEN in_links_db = 0 AND visual_status = 'borderline' THEN 1 ELSE 0 END) AS visual_borderline,
                  SUM(CASE WHEN in_links_db = 0 AND visual_status = 'fail' THEN 1 ELSE 0 END) AS visual_fail,
                  SUM(CASE WHEN in_links_db = 0 AND visual_status = 'error' THEN 1 ELSE 0 END) AS visual_error,
                  SUM(CASE WHEN in_links_db = 0 AND thumb_screen_status = 'pass' THEN 1 ELSE 0 END) AS thumb_pass,
                  SUM(CASE WHEN in_links_db = 0 AND thumb_screen_status = 'borderline' THEN 1 ELSE 0 END) AS thumb_borderline,
                  SUM(CASE WHEN in_links_db = 0 AND thumb_screen_status = 'fail' THEN 1 ELSE 0 END) AS thumb_fail
                FROM channels
                """
            ).fetchone()
            vid_row = self.conn.execute(
                """
                SELECT
                  COUNT(*) AS total,
                  SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
                  SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done,
                  SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed
                FROM videos
                """
            ).fetchone()
            quad_rows = self.conn.execute(
                """
                SELECT content_kind_guess AS kind, language_guess AS lang, COUNT(*) AS cnt
                FROM channels
                WHERE in_links_db = 0 AND spec_check_status = 'pass' AND state IN ('pending_review', 'approved', 'synced')
                GROUP BY content_kind_guess, language_guess
                ORDER BY cnt DESC
                """
            ).fetchall()
            priority_quad_rows = self.conn.execute(
                """
                SELECT content_kind_guess AS kind, language_guess AS lang, COUNT(*) AS cnt
                FROM channels
                WHERE in_links_db = 0
                  AND state IN ('pending_review', 'approved', 'synced')
                  AND (visual_status = 'pass' OR (thumb_screen_status = 'pass' AND visual_status != 'fail'))
                GROUP BY content_kind_guess, language_guess
                ORDER BY cnt DESC
                """
            ).fetchall()
            edge_cnt = self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
            seed_cnt = self.conn.execute("SELECT COUNT(*) FROM seeds").fetchone()[0]
            sample_clip_cnt = self.conn.execute("SELECT COUNT(*) FROM sample_clips").fetchone()[0]
            top_sources = self.conn.execute(
                """
                SELECT e.from_channel_key AS source_key,
                       COALESCE(c.title, e.from_channel_key) AS source_title,
                       COUNT(DISTINCT e.to_channel_key) AS discovered_channels
                FROM edges e
                LEFT JOIN channels c ON c.canonical_key = e.from_channel_key
                WHERE e.from_channel_key != '' AND e.from_channel_key != e.to_channel_key
                GROUP BY e.from_channel_key
                ORDER BY discovered_channels DESC
                LIMIT 10
                """
            ).fetchall()
        n = lambda r, k: int(r[k] or 0) if r else 0
        by_kind_lang: dict[str, dict[str, int]] = {}
        for r in quad_rows:
            k = r["kind"] or "unknown"
            l = r["lang"] or "unknown"
            by_kind_lang.setdefault(k, {})[l] = int(r["cnt"] or 0)
        priority_by_kind_lang: dict[str, dict[str, int]] = {}
        for r in priority_quad_rows:
            k = r["kind"] or "unknown"
            l = r["lang"] or "unknown"
            priority_by_kind_lang.setdefault(k, {})[l] = int(r["cnt"] or 0)
        return {
            "seeds": int(seed_cnt or 0),
            "edges": int(edge_cnt or 0),
            "sample_clips": int(sample_clip_cnt or 0),
            "channels": {
                "total": n(ch_row, "total"),
                "from_links_db": n(ch_row, "from_links_db"),
                "discovered": n(ch_row, "discovered"),
                "enrich_pending": n(ch_row, "enrich_pending"),
                "enriched": n(ch_row, "enriched"),
                "qualified_pending": n(ch_row, "qualified_pending"),
                "qualified_total": n(ch_row, "qualified_total"),
                "pending_review": n(ch_row, "pending_review"),
                "pending_review_discovered": n(ch_row, "pending_review_discovered"),
                "priority_pending": n(ch_row, "priority_pending"),
                "borderline_pending": n(ch_row, "borderline_pending"),
                "approved": n(ch_row, "approved"),
                "synced": n(ch_row, "synced"),
                "rejected": n(ch_row, "rejected"),
                "skipped": n(ch_row, "skipped"),
                "spec_fail": n(ch_row, "spec_fail"),
                "visual_pass": n(ch_row, "visual_pass"),
                "visual_pass_pending": n(ch_row, "visual_pass_pending"),
                "visual_borderline": n(ch_row, "visual_borderline"),
                "visual_fail": n(ch_row, "visual_fail"),
                "visual_error": n(ch_row, "visual_error"),
                "thumb_pass": n(ch_row, "thumb_pass"),
                "thumb_borderline": n(ch_row, "thumb_borderline"),
                "thumb_fail": n(ch_row, "thumb_fail"),
            },
            "videos": {
                "total": n(vid_row, "total"),
                "pending": n(vid_row, "pending"),
                "done": n(vid_row, "done"),
                "failed": n(vid_row, "failed"),
            },
            "qualified_by_kind_lang": by_kind_lang,
            "priority_by_kind_lang": priority_by_kind_lang,
            "top_sources": [_row_to_dict(r) or {} for r in top_sources],
        }
