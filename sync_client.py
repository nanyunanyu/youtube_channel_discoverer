"""Read-only seed importers (links.db/xlsx/md), optional 8767 HTTP sync, and CSV/JSON export."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote, unquote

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
    thumb_status: str = "",
    quality_tier: str = "",
    min_score: float = 0.0,
    min_cooccur: int = 0,
    exclude_links_db: bool = True,
    only_links_db: bool = False,
    query: str = "",
) -> bytes:
    rows = db.list_channels(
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


def _norm_channel_url(url: str) -> str:
    u = unquote(str(url or "").strip()).rstrip("/")
    if u.endswith("/videos"):
        u = u[:-7]
    return u.lower()


def _make_channel_videos_url(ch: Mapping[str, Any]) -> str:
    h = str(ch.get("handle") or "").strip().lstrip("@")
    cid = str(ch.get("channel_id") or "").strip()
    if h:
        return f"https://www.youtube.com/@{h}/videos"
    if cid.startswith("UC"):
        return f"https://www.youtube.com/channel/{cid}/videos"
    base = str(ch.get("canonical_url") or "").strip().rstrip("/")
    if base and not base.endswith("/videos"):
        base += "/videos"
    return base


def _classify_object_niche(kind: str, title: str, sample_titles: Sequence[str], description: str) -> str:
    if kind != "object_interaction":
        return ""
    txt = f"{title} {' '.join(str(t) for t in sample_titles)} {description[:300]}".lower()
    if any(k in txt for k in ("gun", "rifle", "pistol", "firearm", "shotgun", "airsoft", "glock", "revolver", "tactical", "ammo", "gunsmith", "枪", "槍", "エアガン", "モデルガン", "waffen")):
        return "枪械把玩"
    if any(k in txt for k in ("guitar", "piano", "violin", "cello", "sax", "drum", "bass", "flute", "ukulele", "guzheng", "pipa", "erhu", "吉他", "钢琴", "鋼琴", "小提琴", "古筝", "古箏", "二胡", "琵琶", "萨克斯", "架子鼓", "ギター", "ピアノ", "バイオリン", "guitare", "gitarre", "klavier")):
        return "单人乐器"
    if any(k in txt for k in ("cook", "kitchen", "recipe", "chef", "bake", "baking", "bread", "做饭", "做飯", "厨房", "廚房", "美食", "料理", "烘焙", "菜", "レシピ", "cuisine", "kochen", "rezept")):
        return "做饭烹饪"
    return ""


def apply_screen_decisions(
    db: DiscoveryDB,
    records: Sequence[Mapping[str, Any]],
    *,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    """Write screening decisions (通过/边缘待复核/已剔除) safely back to discovery.db.

    Preserves existing manual approved/rejected/synced/skipped states unless force=True.
    """
    import re

    stats = {
        "total": 0,
        "approved": 0,
        "borderline": 0,
        "rejected": 0,
        "skipped_manual": 0,
        "not_found": 0,
    }
    pass_tokens = {"通过", "pass", "approved", "pass_sidx"}
    bord_tokens = {"边缘待复核", "边缘", "borderline"}
    rej_tokens = {"已剔除", "驳回", "reject", "rejected", "fail"}

    for rec in records:
        stats["total"] += 1
        row = None
        db_id = rec.get("db_id") or rec.get("库内ID") or rec.get("id")
        if db_id is not None and str(db_id).strip().isdigit():
            raw = db.conn.execute("SELECT * FROM channels WHERE id = ?", (int(str(db_id).strip()),)).fetchone()
            row = dict(raw) if raw else None
        if not row:
            cid = str(rec.get("channel_id") or "").strip()
            ckey = str(rec.get("canonical_key") or "").strip()
            if cid:
                row = db.find_channel(channel_id=cid) or db.find_channel(canonical_key=cid)
            if not row and ckey:
                row = db.find_channel(canonical_key=ckey)
        if not row:
            stats["not_found"] += 1
            continue

        cur_state = str(row.get("state") or "")
        if not force and cur_state not in {"candidate", "pending_review"}:
            stats["skipped_manual"] += 1
            continue

        verdict = str(rec.get("最终结论") or rec.get("verdict") or rec.get("status") or "").strip().lower()
        note = str(rec.get("sidx详情") or rec.get("visual_note") or rec.get("note") or rec.get("reason") or "").strip()
        sidx_lbl = str(rec.get("sidx结果") or rec.get("sidx_status") or "").strip()
        spec_str = str(rec.get("规格") or "").strip()
        ckey = str(row["canonical_key"])

        max_h = int(rec.get("max_height") or 0)
        max_fps = float(rec.get("max_fps") or 0.0)
        has_audio = bool(rec.get("has_audio")) if "has_audio" in rec else ("+音轨" in spec_str)
        if not max_h and spec_str:
            mh = re.search(r"(\d{3,4})p", spec_str)
            mf = re.search(r"@(\d+(?:\.\d+)?)", spec_str)
            if mh:
                max_h = int(mh.group(1))
            if mf:
                max_fps = float(mf.group(1))

        if verdict in pass_tokens:
            stats["approved"] += 1
            if not dry_run:
                if max_h > 0:
                    sp_stat = "pass" if (max_h >= 1080 and max_fps >= 23.9 and has_audio) else "fail"
                    db.save_channel_spec_probe(
                        ckey,
                        spec_check_status=sp_stat,
                        max_height=max_h,
                        max_fps=max_fps,
                        has_audio=has_audio,
                        detail=spec_str,
                    )
                db.save_channel_visual(
                    ckey,
                    visual_status="pass",
                    visual_score=float(rec.get("visual_score") or 90.0),
                    clean_segments_count=int(rec.get("clean_segments_count") or 1),
                    clean_seconds_total=float(rec.get("clean_seconds_total") or 5.0),
                    note=note,
                )
                db.set_channel_review(ckey, state="approved", reject_reason="")
        elif verdict in bord_tokens:
            stats["borderline"] += 1
            if not dry_run:
                if max_h > 0:
                    sp_stat = "pass" if (max_h >= 1080 and max_fps >= 23.9 and has_audio) else "fail"
                    db.save_channel_spec_probe(
                        ckey,
                        spec_check_status=sp_stat,
                        max_height=max_h,
                        max_fps=max_fps,
                        has_audio=has_audio,
                        detail=spec_str,
                    )
                db.save_channel_visual(
                    ckey,
                    visual_status="borderline",
                    visual_score=float(rec.get("visual_score") or 50.0),
                    note=note,
                )
                db.set_channel_review(ckey, state="pending_review", reject_reason="")
        elif verdict in rej_tokens:
            stats["rejected"] += 1
            if not dry_run:
                reason = note[:200] or "自动筛查剔除"
                if sidx_lbl.startswith("未测(初筛") or sidx_lbl.startswith("未测(故事板"):
                    db.save_channel_thumb_screen(ckey, status="fail", note=reason[:300])
                else:
                    db.save_channel_visual(ckey, visual_status="fail", visual_score=0.0, note=reason)
                db.set_channel_review(ckey, state="rejected", reject_reason=reason)
        else:
            stats["skipped_manual"] += 1

    return stats


def export_channels_xlsx(
    db: DiscoveryDB,
    output_path: Path,
    *,
    exclude_xlsx_paths: Sequence[Path] = (),
    exclude_exports_dir: Optional[Path] = None,
    history_csv_path: Optional[Path] = None,
    append_history: bool = True,
    history_batch_label: str = "",
    writeback_db: bool = False,
    exclude_source_xlsx: Optional[Path] = None,
    exclude_links_db_path: Optional[Path] = None,
    exclude_sample_clips: bool = True,
    include_review_sheets: bool = False,
    require_visual_pass: bool = True,
) -> dict[str, Any]:
    """Export clean 2-sheet styled Excel workbook (多人对话 / 物体交互) deduplicated against prior exports.

    By default require_visual_pass=True blocks channels that only passed 3-frame thumb screening
    without sidx visual verification (visual_status='pass').
    """
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    all_rows = db.list_channels(exclude_links_db=False, limit=None)
    handle_to_cid: dict[str, str] = {}
    cid_to_handle: dict[str, str] = {}
    for r in all_rows:
        h = unquote(str(r.get("handle") or "").strip()).lstrip("@").lower()
        cid = str(r.get("channel_id") or "").strip().lower()
        if h and cid:
            handle_to_cid[h] = cid
            cid_to_handle[cid] = h

    def url_ids(u: str) -> set[str]:
        nu = _norm_channel_url(u)
        if not nu:
            return set()
        ids = {nu}
        if "/@" in nu:
            h = nu.split("/@", 1)[1].split("/")[0].split("?")[0]
            if h:
                ids.add(f"h:{h}")
                if h in handle_to_cid:
                    ids.add(f"c:{handle_to_cid[h]}")
        elif "/channel/" in nu:
            c = nu.split("/channel/", 1)[1].split("/")[0].split("?")[0]
            if c:
                ids.add(f"c:{c}")
                if c in cid_to_handle:
                    ids.add(f"h:{cid_to_handle[c]}")
        return ids

    dest = Path(output_path)
    xlsx_to_exclude: list[Path] = [Path(p) for p in exclude_xlsx_paths]
    if exclude_source_xlsx:
        xlsx_to_exclude.append(Path(exclude_source_xlsx))
    if exclude_exports_dir and Path(exclude_exports_dir).is_dir():
        dest_resolved = dest.resolve()
        for p in sorted(Path(exclude_exports_dir).rglob("*.xlsx")):
            try:
                if p.resolve() == dest_resolved:
                    continue
            except OSError:
                pass
            xlsx_to_exclude.append(p)

    prior_ids: set[str] = set()
    seen_xp: set[Path] = set()
    for p in xlsx_to_exclude:
        if not p.is_file():
            continue
        rp = p.resolve()
        if rp in seen_xp:
            continue
        seen_xp.add(rp)
        xwb = openpyxl.load_workbook(p, read_only=True)
        try:
            for sname in xwb.sheetnames:
                for row in xwb[sname].iter_rows(values_only=True):
                    for val in row or ():
                        if isinstance(val, str) and "youtube.com/" in val:
                            prior_ids |= url_ids(val)
        finally:
            xwb.close()

    if history_csv_path and Path(history_csv_path).is_file():
        with Path(history_csv_path).open("r", encoding="utf-8-sig", newline="") as hf:
            for hrow in csv.DictReader(hf):
                hcid = str(hrow.get("channel_id") or "").strip().lower()
                hh = unquote(str(hrow.get("handle") or "").strip()).lstrip("@").lower()
                hurl = str(hrow.get("链接") or hrow.get("url") or "").strip()
                if hcid:
                    prior_ids.add(f"c:{hcid}")
                    if hcid in cid_to_handle:
                        prior_ids.add(f"h:{cid_to_handle[hcid]}")
                if hh:
                    prior_ids.add(f"h:{hh}")
                    if hh in handle_to_cid:
                        prior_ids.add(f"c:{handle_to_cid[hh]}")
                if hurl and "youtube.com/" in hurl:
                    prior_ids |= url_ids(hurl)

    if exclude_links_db_path and Path(exclude_links_db_path).is_file():
        for lr in load_links_db_records(Path(exclude_links_db_path)):
            if lr.get("canonical_url"):
                prior_ids |= url_ids(str(lr["canonical_url"]))
            if lr.get("channel_id"):
                cid = str(lr["channel_id"]).strip().lower()
                prior_ids.add(f"c:{cid}")
                if cid in cid_to_handle:
                    prior_ids.add(f"h:{cid_to_handle[cid]}")
            if lr.get("channel_handle"):
                h = str(lr["channel_handle"]).strip().lstrip("@").lower()
                prior_ids.add(f"h:{h}")
                if h in handle_to_cid:
                    prior_ids.add(f"c:{handle_to_cid[h]}")

    if exclude_sample_clips:
        for sr in db.list_sample_clips():
            if sr.get("channel_id"):
                cid = str(sr["channel_id"]).strip().lower()
                prior_ids.add(f"c:{cid}")
                if cid in cid_to_handle:
                    prior_ids.add(f"h:{cid_to_handle[cid]}")
            if sr.get("channel_url"):
                prior_ids |= url_ids(str(sr["channel_url"]))

    kind_map = {"conversation": "多人对话频道", "object_interaction": "物体交互频道"}
    conv_rows: list[tuple[tuple[int, int, float], str, str, str]] = []
    obj_rows: list[tuple[tuple[int, int, float], str, str, str]] = []
    ledger_meta_by_url: dict[str, tuple[str, str, str, str]] = {}
    sheet2_rows: list[tuple[tuple[int, int, float], str, str, str]] = []
    sheet3_rows: list[tuple[tuple[int, int, float], str, str, str]] = []
    seen: set[str] = set()
    skipped_prior = 0
    skipped_unverified = 0

    for ch in all_rows:
        if int(ch.get("in_links_db") or 0) == 1:
            continue
        rids: set[str] = set()
        h = unquote(str(ch.get("handle") or "").strip()).lstrip("@").lower()
        cid = str(ch.get("channel_id") or "").strip().lower()
        if h:
            rids.add(f"h:{h}")
            rids.add(f"https://www.youtube.com/@{h}")
        if cid:
            rids.add(f"c:{cid}")
            rids.add(f"https://www.youtube.com/channel/{cid}")
        if ch.get("canonical_url"):
            rids |= url_ids(str(ch["canonical_url"]))
        if rids & prior_ids:
            skipped_prior += 1
            continue
        if rids & seen:
            continue

        kind = str(ch.get("content_kind_guess") or "").strip()
        if kind not in kind_map:
            continue
        kl = kind_map[kind]
        url = _make_channel_videos_url(ch)
        if not url:
            continue

        state = str(ch.get("state") or "")
        vstat = str(ch.get("visual_status") or "unknown")
        tstat = str(ch.get("thumb_screen_status") or "unknown")
        tnote = str(ch.get("thumb_screen_note") or "").strip()
        vnote = str(ch.get("visual_note") or "").strip()
        rej = str(ch.get("reject_reason") or "").strip()
        score = float(ch.get("relevance_score") or 0.0)
        kind_ord = 0 if kind == "conversation" else 1
        niche = _classify_object_niche(kind, str(ch.get("title") or ""), ch.get("sample_titles") or [], str(ch.get("description") or ""))
        note_blob = f"{vnote} {tnote}"
        conv_note = "固定多人主持" if "固定多人主持" in note_blob else ("单人主持" if "单人主持" in note_blob else "")

        if state == "rejected":
            if any(tag in rej for tag in ("街头采访", "涉政", "缺乏明确物体", "手中无实物", "硬负向")):
                seen |= rids
                sheet3_rows.append(((0, kind_ord, -score), kl, url, rej[:60]))
            continue
        if state not in ("pending_review", "approved"):
            continue

        if vstat == "pass":
            seen |= rids
            row_note = conv_note if kind == "conversation" else niche
            ledger_meta_by_url[url] = (str(ch.get("channel_id") or ""), f"@{h}" if h else "", str(ch.get("title") or ""), str(ch["canonical_key"]))
            (conv_rows if kind == "conversation" else obj_rows).append(((0 if row_note == "固定多人主持" else 1, 0, -score), kl, url, row_note))
        elif tstat == "pass" and vstat != "fail":
            if require_visual_pass:
                seen |= rids
                skipped_unverified += 1
                note = f"{niche}；3帧预筛通过(待sidx验证)" if niche else "3帧预筛通过(待sidx验证)"
                sheet2_rows.append(((kind_ord, 1, -score), kl, url, note))
            else:
                seen |= rids
                if kind == "conversation":
                    row_note = conv_note
                else:
                    row_note = f"{niche}；3帧预筛通过(待视觉抽检)" if niche else "3帧预筛通过(待视觉抽检)"
                ledger_meta_by_url[url] = (str(ch.get("channel_id") or ""), f"@{h}" if h else "", str(ch.get("title") or ""), str(ch["canonical_key"]))
                (conv_rows if kind == "conversation" else obj_rows).append(((0 if row_note == "固定多人主持" else 1, 1, -score), kl, url, row_note))
        elif vstat == "borderline":
            seen |= rids
            note = f"{niche}；仅1段≥5s达标" if niche else "仅1段≥5s达标"
            sheet2_rows.append(((kind_ord, 0, -score), kl, url, note))
        elif tstat == "borderline" and vstat == "unknown":
            seen |= rids
            short_tn = tnote.replace("边缘", "3帧边缘") if tnote else "3帧边缘"
            note = f"{niche}；{short_tn}" if niche else short_tn
            sheet2_rows.append(((kind_ord, 1, -score), kl, url, note))
        elif vstat == "fail":
            seen |= rids
            sheet3_rows.append(((1, kind_ord, -score), kl, url, f"视觉抽检未通过({vnote[:42]})" if vnote else "视觉抽检未通过"))
        elif tstat == "fail":
            seen |= rids
            sheet3_rows.append(((2, kind_ord, -score), kl, url, f"3帧预筛剔除({tnote[:42]})" if tnote else "3帧预筛剔除"))

    conv_rows.sort(key=lambda x: x[0])
    obj_rows.sort(key=lambda x: x[0])
    sheet2_rows.sort(key=lambda x: x[0])
    sheet3_rows.sort(key=lambda x: x[0])

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill(start_color="F2F6FC", end_color="F2F6FC", fill_type="solid")
    header_font = Font(name="Arial", size=10, bold=True, color="000000")
    body_font = Font(name="Arial", size=10, bold=False, color="000000")
    link_font = Font(name="Arial", size=10, bold=False, underline="single", color="1155CC")
    thin_gray = Side(style="thin", color="D9D9D9")
    med_blue = Side(style="medium", color="2E75B6")
    header_border = Border(left=thin_gray, right=thin_gray, top=med_blue, bottom=med_blue)
    body_border = Border(left=thin_gray, right=thin_gray, top=thin_gray, bottom=thin_gray)
    align = Alignment(vertical="center")

    def write_sheet(sheet_title: str, rows_data: Sequence[tuple[Any, str, str, str]]) -> None:
        ws = wb.create_sheet(title=sheet_title)
        ws.append(["类型", "链接", "备注"])
        ws.row_dimensions[1].height = 22.0
        for col_idx in (1, 2, 3):
            cell = ws.cell(row=1, column=col_idx)
            cell.font = header_font
            cell.fill = header_fill
            cell.border = header_border
            cell.alignment = align
        for idx, (_sk, kl, url, note) in enumerate(rows_data, start=2):
            c1 = ws.cell(row=idx, column=1, value=kl)
            c2 = ws.cell(row=idx, column=2, value=url)
            c3 = ws.cell(row=idx, column=3, value=note)
            c1.font = body_font
            c2.font = link_font
            c2.hyperlink = url
            c3.font = body_font
            for c in (c1, c2, c3):
                c.border = body_border
                c.alignment = align
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:C{max(1, ws.max_row)}"
        ws.column_dimensions["A"].width = 16.0
        ws.column_dimensions["B"].width = 58.0
        ws.column_dimensions["C"].width = 38.0

    write_sheet("多人对话", conv_rows)
    write_sheet("物体交互", obj_rows)
    if include_review_sheets:
        write_sheet("边缘候选", sheet2_rows)
        write_sheet("已剔除(动画分屏PPT口播涉政等)", sheet3_rows)

    dest.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest)

    history_added = 0
    if history_csv_path and append_history and (conv_rows or obj_rows):
        hpath = Path(history_csv_path)
        hpath.parent.mkdir(parents=True, exist_ok=True)
        need_header = not hpath.is_file() or hpath.stat().st_size == 0
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        batch = history_batch_label or dest.stem
        h_headers = ["channel_id", "handle", "类型", "链接", "备注", "首次导出时间", "来源批次", "频道名称"]
        with hpath.open("a", encoding="utf-8-sig", newline="") as hf:
            hw = csv.DictWriter(hf, fieldnames=h_headers)
            if need_header:
                hw.writeheader()
            for _sk, kl, url, note in (*conv_rows, *obj_rows):
                cid_v, h_v, title_v, _ckey_v = ledger_meta_by_url.get(url, ("", "", "", ""))
                hw.writerow({
                    "channel_id": cid_v,
                    "handle": h_v,
                    "类型": kl,
                    "链接": url,
                    "备注": note,
                    "首次导出时间": now_str,
                    "来源批次": batch,
                    "频道名称": title_v,
                })
                history_added += 1

    db_written_approved = 0
    if writeback_db and (conv_rows or obj_rows):
        for _sk, _kl, url, _note in (*conv_rows, *obj_rows):
            meta = ledger_meta_by_url.get(url)
            if not meta:
                continue
            ckey_v = meta[3]
            cur = db.find_channel(canonical_key=ckey_v)
            if cur and str(cur.get("state") or "") in {"candidate", "pending_review"}:
                db.set_channel_review(ckey_v, state="approved", reject_reason="")
                db_written_approved += 1

    return {
        "output": str(dest),
        "skipped_prior": skipped_prior,
        "skipped_unverified": skipped_unverified,
        "history_added": history_added,
        "db_written_approved": db_written_approved,
        "conversation": len(conv_rows),
        "object_interaction": len(obj_rows),
        "sheet1": len(conv_rows) + len(obj_rows),
        "sheet2": len(sheet2_rows),
        "sheet3": len(sheet3_rows),
    }
