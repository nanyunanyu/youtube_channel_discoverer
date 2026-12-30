"""Read-only seed importers (links.db/xlsx/md), optional 8767 HTTP sync, and CSV/JSON export."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

import requests

from youtube_link_saver.models import (
    normalize_content_kind,
    normalize_language,
    parse_resource,
)

from .config import (
    CONTENT_KIND_LABELS,
    LANGUAGE_LABELS,
    LINK_SAVER_SYNC_LANGUAGES,
)
from .db import DiscoveryDB


def load_links_db_records(links_db_path: Path) -> list[dict[str, Any]]:
    """Open youtube_link_saver links.db strictly read-only."""
    path = Path(links_db_path).resolve()
    if not path.is_file():
        return []
    uri = f"file:{quote(str(path))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM saved_links ORDER BY id ASC").fetchall()
        return [{k: r[k] for k in r.keys()} for r in rows]
    finally:
        conn.close()


def load_source_xlsx(xlsx_path: Path) -> list[dict[str, Any]]:
    path = Path(xlsx_path)
    if not path.is_file():
        return []
    try:
        import openpyxl
    except ImportError:
        return []
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    out: list[dict[str, Any]] = []
    try:
        for name in wb.sheetnames:
            ws = wb[name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(c or "").strip().lower() for c in rows[0]]
            for row in rows[1:]:
                if not row:
                    continue
                rec = {headers[i]: (row[i] if i < len(row) else "") for i in range(len(headers))}
                url = str(rec.get("url") or "").strip()
                if not url:
                    continue
                ident = parse_resource(url)
                if ident is None:
                    continue
                out.append(
                    {
                        "resource_type": ident.resource_type,
                        "resource_id": ident.resource_id,
                        "canonical_url": ident.canonical_url,
                        "content_kind": normalize_content_kind(rec.get("category") or ""),
                        "language": normalize_language(rec.get("language") or ""),
                    }
                )
    finally:
        wb.close()
    return out


def load_keywords_md(md_path: Path) -> list[dict[str, str]]:
    path = Path(md_path)
    if not path.is_file():
        return []
    cur_kind = ""
    out: list[dict[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("---") or line.startswith("# "):
            continue
        if line.startswith("##"):
            heading = line.lstrip("#").strip()
            if "多人对话" in heading or "conversation" in heading.lower():
                cur_kind = "conversation"
            elif "物体交互" in heading or "object" in heading.lower():
                cur_kind = "object_interaction"
            continue
        kw = line.lstrip("-* ").strip()
        if not kw:
            continue
        lang = "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in kw) else "en"
        out.append({"query": kw, "content_kind": cur_kind or "conversation", "language": lang})
    return out


def check_link_saver_health(base_url: str, *, timeout: float = 3.0) -> tuple[bool, str]:
    url = f"{base_url.rstrip('/')}/health"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            return True, "ok"
        return False, f"HTTP {resp.status_code}"
    except requests.RequestException as exc:
        return False, str(exc)


def sync_channels_to_link_saver(
    db: DiscoveryDB,
    base_url: str,
    *,
    states: Sequence[str] = ("approved", "rejected"),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Push approved (zh/en only, since 8767 schema allows zh/en) and rejected (any lang) channels."""
    ok, reason = check_link_saver_health(base_url)
    if not ok and not dry_run:
        raise RuntimeError(f"无法连接 youtube_link_saver ({base_url}): {reason}")

    summary: dict[str, Any] = {
        "saved_synced": 0,
        "excluded_synced": 0,
        "skipped_unsupported_lang": 0,
        "errors": [],
    }
    endpoint = f"{base_url.rstrip('/')}/api/save"

    for state in states:
        channels = db.list_channels(state=state, exclude_links_db=True, limit=None)
        for ch in channels:
            if ch.get("synced_status") == ("saved" if state == "approved" else "excluded"):
                continue
            url = ch.get("canonical_url") or ""
            if not url:
                continue
            if state == "approved":
                lang = str(ch.get("language_guess") or "")
                kind = str(ch.get("content_kind_guess") or "")
                if lang not in LINK_SAVER_SYNC_LANGUAGES:
                    summary["skipped_unsupported_lang"] += 1
                    continue
                if kind not in {"conversation", "object_interaction"}:
                    summary["errors"].append(f"{ch['canonical_key']}: 缺少有效内容类型")
                    continue
                payload = {
                    "url": url,
                    "resource_type": "channel",
                    "channel_id": ch.get("channel_id") or "",
                    "channel_handle": ch.get("handle") or "",
                    "title": ch.get("title") or ch.get("canonical_key") or "",
                    "content_kind": kind,
                    "language": lang,
                    "status": "saved",
                }
                if dry_run:
                    summary["saved_synced"] += 1
                    continue
                try:
                    resp = requests.post(endpoint, json=payload, timeout=10)
                    if resp.status_code >= 300:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")
                    db.set_channel_review(ch["canonical_key"], state="synced", synced_status="saved")
                    summary["saved_synced"] += 1
                except Exception as exc:
                    summary["errors"].append(f"{ch['canonical_key']}: {exc}")
            elif state == "rejected":
                # Only sync human-rejected (or explicitly marked) items to 8767 blacklist
                # so auto-rejected low-score noise doesn't bloat the manual blacklist.
                if str(ch.get("reject_reason") or "").startswith(("相关性分不足", "视频数过少", "规格不达标", "疑似Shorts", "命中硬负向", "疑似新闻台")):
                    continue
                payload = {
                    "url": url,
                    "resource_type": "channel",
                    "channel_id": ch.get("channel_id") or "",
                    "channel_handle": ch.get("handle") or "",
                    "title": ch.get("title") or ch.get("canonical_key") or "",
                    "status": "excluded",
                }
                if dry_run:
                    summary["excluded_synced"] += 1
                    continue
                try:
                    resp = requests.post(endpoint, json=payload, timeout=10)
                    if resp.status_code >= 300:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")
                    db.set_channel_review(ch["canonical_key"], state="rejected", synced_status="excluded")
                    summary["excluded_synced"] += 1
                except Exception as exc:
                    summary["errors"].append(f"{ch['canonical_key']}: {exc}")
    return summary


def export_candidates_csv_bytes(
    db: DiscoveryDB,
    *,
    state: str = "",
    content_kind: str = "",
    language: str = "",
    spec_status: str = "",
    visual_status: str = "",
    min_score: float = 0.0,
    min_cooccur: int = 0,
    exclude_links_db: bool = True,
    query: str = "",
) -> bytes:
    rows = db.list_channels(
        state=state,
        content_kind=content_kind,
        language=language,
        spec_status=spec_status,
        visual_status=visual_status,
        min_score=min_score,
        min_cooccur=min_cooccur,
        exclude_links_db=exclude_links_db,
        query=query,
        limit=None,
    )
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow(
        [
            "状态",
            "同步状态",
            "频道ID",
            "Handle",
            "频道名",
            "链接",
            "推断类型",
            "推断语种",
            "语种置信度",
            "中英混排",
            "相关性分",
            "规格检测",
            "最高短边分辨率",
            "最高FPS",
            "有音轨",
            "规格详情",
            "视觉结果",
            "视觉分",
            "达标段数(≥5s)",
            "达标秒数",
            "采样秒数",
            "均稳分",
            "切镜数",
            "前景人数P50",
            "≥2人占比",
            "=1人占比",
            "0人占比",
            "视觉说明",
            "3帧预筛",
            "3帧说明",
            "共现源数",
            "最小深度",
            "估算视频数",
            "中位时长秒",
            "订阅数",
            "样本视频链接",
            "样本标题",
            "拒绝原因",
            "发现时间",
        ]
    )
    for ch in rows:
        samples = ch.get("sample_videos") or []
        sample_urls = " | ".join(f"https://www.youtube.com/watch?v={v.get('video_id')}" for v in samples[:3] if v.get("video_id"))
        sample_titles = " | ".join(str(v.get("title") or "") for v in samples[:3] if v.get("title"))
        writer.writerow(
            [
                ch.get("state") or "",
                ch.get("synced_status") or "",
                ch.get("channel_id") or "",
                ch.get("handle") or "",
                ch.get("title") or "",
                ch.get("canonical_url") or "",
                CONTENT_KIND_LABELS.get(ch.get("content_kind_guess") or "", ch.get("content_kind_guess") or ""),
                LANGUAGE_LABELS.get(ch.get("language_guess") or "", ch.get("language_guess") or ""),
                ch.get("language_confidence") or 0,
                "是" if ch.get("mixed_zh_en") else "否",
                ch.get("relevance_score") or 0,
                ch.get("spec_check_status") or "",
                ch.get("max_height_seen") or 0,
                ch.get("max_fps_seen") or 0,
                "是" if ch.get("has_audio_seen") else "否",
                ch.get("spec_probe_detail") or "",
                ch.get("visual_status") or "unknown",
                ch.get("visual_score") or 0,
                ch.get("clean_segments_count") or 0,
                round(float(ch.get("clean_seconds_total") or 0.0), 1),
                round(float(ch.get("sampled_seconds_total") or 0.0), 1),
                ch.get("avg_static_score") or 0,
                ch.get("cut_count") or 0,
                (ch.get("face_summary") or {}).get("p50", ""),
                (ch.get("face_summary") or {}).get("ratio_ge2", ""),
                (ch.get("face_summary") or {}).get("ratio_eq1", ""),
                (ch.get("face_summary") or {}).get("ratio_eq0", ""),
                ch.get("visual_note") or "",
                ch.get("thumb_screen_status") or "unknown",
                ch.get("thumb_screen_note") or "",
                ch.get("discovered_from_count") or 0,
                ch.get("min_depth") if ch.get("min_depth") != 99 else "",
                ch.get("video_count_est") or 0,
                round(float(ch.get("recent_median_dur_sec") or 0.0), 1),
                ch.get("subscriber_count") or 0,
                sample_urls,
                sample_titles,
                ch.get("reject_reason") or "",
                ch.get("first_seen_at") or "",
            ]
        )
    return buf.getvalue().encode("utf-8")


def export_candidates_json(db: DiscoveryDB, path: Path, **filters: Any) -> Path:
    rows = db.list_channels(limit=None, **filters)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"stats": db.stats(), "items": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest
