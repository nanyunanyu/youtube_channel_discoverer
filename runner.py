"""Workflow orchestration: seeding, keyword bootstrap, graph expansion, enrichment, and spec probing."""

from __future__ import annotations

import statistics
from typing import Any, Callable, Optional

from .config import CONTENT_KINDS, CURATED_SEED_CHANNELS, KEYWORD_MATRIX, DiscoverConfig
from .db import DiscoveryDB, make_channel_key
from .scoring import is_likely_short, score_channel, score_video_for_queue
from .sync_client import load_keywords_md, load_links_db_records, load_source_xlsx
from .thumb_screen import _make_cdn_session, evaluate_thumb_counts, screen_channel_thumbnails
from .visual_probe import probe_channel_visual
from .semantic_qc import AggregateSemanticResult, get_default_semantic_analyzer, semantic_models_available
from .visual_qc import VisualThresholds, YuNetDetector
from .youtube_client import CircuitBreakError, YouTubeDiscoveryClient


def _pick_representative_videos(videos: list[dict[str, Any]], *, max_pick: int, min_dur: float, max_dur: float) -> list[dict[str, Any]]:
    eligible = [
        v for v in videos
        if not is_likely_short(str(v.get("title") or ""), float(v.get("duration_sec") or 0.0))
        and (float(v.get("duration_sec") or 0.0) == 0.0 or min_dur <= float(v.get("duration_sec") or 0.0) <= max_dur)
    ]
    if not eligible:
        eligible = [v for v in videos if float(v.get("duration_sec") or 0.0) >= 60.0]
    # Prefer longer videos near the 5-25 min sweet spot
    eligible.sort(key=lambda v: (0 if 240 <= float(v.get("duration_sec") or 0) <= 1800 else 1, -float(v.get("duration_sec") or 0)))
    return eligible[:max_pick]


def seed_all(
    db: DiscoveryDB,
    config: DiscoverConfig,
    client: Optional[YouTubeDiscoveryClient] = None,
    *,
    expand_playlists: bool = True,
    seed_channel_videos: int = 3,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Import seeds from links.db (read-only), source.xlsx, and search_key_words.md."""
    stats = {
        "links_db_rows": 0,
        "xlsx_rows": 0,
        "keywords_md": 0,
        "channels_seeded": 0,
        "videos_enqueued": 0,
        "excluded_marked": 0,
    }

    records = load_links_db_records(config.links_db_path)
    stats["links_db_rows"] = len(records)
    for rec in records:
        rtype = str(rec.get("resource_type") or "")
        rid = str(rec.get("resource_id") or "")
        url = str(rec.get("canonical_url") or "")
        title = str(rec.get("title") or "")
        cid = str(rec.get("channel_id") or "")
        handle = str(rec.get("channel_handle") or "")
        kind = str(rec.get("content_kind") or "")
        lang = str(rec.get("language") or "")
        status = str(rec.get("status") or "saved")

        db.add_seed(
            seed_type="links_db",
            resource_type=rtype,
            resource_id=rid,
            canonical_url=url,
            title=title,
            content_kind=kind,
            language=lang,
            notes=f"status={status}",
        )

        if rtype == "channel":
            ch, _ = db.upsert_channel(
                channel_id=cid or (rid if rid.startswith("UC") else ""),
                handle=handle or (rid[1:] if rid.startswith("@") else ""),
                fallback_key=rid,
                title=title,
                canonical_url=url,
                depth=0,
                content_kind_hint=kind,
                language_hint=lang,
                is_seed=(status == "saved"),
                in_links_db=True,
                links_db_status=status,
                state_if_new="synced" if status == "saved" else "rejected",
            )
            if status == "excluded":
                stats["excluded_marked"] += 1
                continue
            stats["channels_seeded"] += 1
            if client is not None and seed_channel_videos > 0:
                try:
                    listing = client.list_channel_videos(ch["canonical_url"] or url, limit=12)
                    if listing.channel_id or listing.title:
                        ch, _ = db.upsert_channel(
                            channel_id=listing.channel_id or cid,
                            handle=listing.handle or handle,
                            fallback_key=ch["canonical_key"],
                            title=listing.title or title,
                            subscriber_count=listing.subscriber_count,
                            video_count_est=listing.video_count_est,
                            depth=0,
                            content_kind_hint=kind,
                            language_hint=lang,
                            is_seed=True,
                            in_links_db=True,
                            links_db_status="saved",
                        )
                    picks = _pick_representative_videos(
                        listing.videos,
                        max_pick=seed_channel_videos,
                        min_dur=config.min_video_duration_sec,
                        max_dur=config.max_probe_duration_sec,
                    )
                    for pv in picks:
                        if db.enqueue_video(
                            video_id=pv["video_id"],
                            channel_key=ch["canonical_key"],
                            channel_id=ch.get("channel_id") or "",
                            channel_handle=ch.get("handle") or "",
                            channel_title=ch.get("title") or title,
                            title=pv.get("title") or "",
                            duration_sec=float(pv.get("duration_sec") or 0.0),
                            depth=0,
                            priority=score_video_for_queue(
                                pv.get("title") or "",
                                ch.get("title") or title,
                                hint_kind=kind,
                                depth=0,
                                source_type="links_db",
                            ),
                            content_kind_hint=kind,
                            language_hint=lang,
                            source_type="links_db",
                        ):
                            stats["videos_enqueued"] += 1
                except CircuitBreakError:
                    raise
                except Exception as exc:
                    log(f"[导种] 频道 {ch['canonical_key']} 拉取代表视频失败: {exc}")

        elif rtype == "video" and status == "saved":
            ckey = make_channel_key(channel_id=cid, handle=handle)
            if ckey:
                db.upsert_channel(
                    channel_id=cid,
                    handle=handle,
                    fallback_key=ckey,
                    title=str(rec.get("channel_title") or ""),
                    depth=0,
                    content_kind_hint=kind,
                    language_hint=lang,
                    is_seed=True,
                )
            if db.enqueue_video(
                video_id=rid,
                channel_key=ckey,
                channel_id=cid,
                channel_handle=handle,
                channel_title=str(rec.get("channel_title") or ""),
                title=title,
                duration_sec=float(rec.get("duration_sec") or 0.0),
                depth=0,
                priority=score_video_for_queue(
                    title,
                    str(rec.get("channel_title") or ""),
                    hint_kind=kind,
                    depth=0,
                    source_type="links_db",
                ) + (15.0 if lang == "zh" else 0.0),
                content_kind_hint=kind,
                language_hint=lang,
                source_type="links_db",
            ):
                stats["videos_enqueued"] += 1

        elif rtype == "playlist" and status == "saved" and expand_playlists and client is not None:
            try:
                p_videos = client.list_playlist_videos(url, limit=15)
                for pv in p_videos:
                    p_ckey = make_channel_key(channel_id=pv.get("channel_id") or "")
                    if p_ckey:
                        db.upsert_channel(
                            channel_id=pv.get("channel_id") or "",
                            fallback_key=p_ckey,
                            title=pv.get("channel_title") or "",
                            depth=0,
                            content_kind_hint=kind,
                            language_hint=lang,
                            is_seed=True,
                        )
                    if db.enqueue_video(
                        video_id=pv["video_id"],
                        channel_key=p_ckey,
                        channel_id=pv.get("channel_id") or "",
                        channel_title=pv.get("channel_title") or "",
                        title=pv.get("title") or "",
                        duration_sec=float(pv.get("duration_sec") or 0.0),
                        depth=0,
                        priority=score_video_for_queue(
                            pv.get("title") or "",
                            pv.get("channel_title") or "",
                            hint_kind=kind,
                            depth=0,
                            source_type="links_db",
                        ),
                        content_kind_hint=kind,
                        language_hint=lang,
                        source_type="links_db",
                    ):
                        stats["videos_enqueued"] += 1
            except CircuitBreakError:
                raise
            except Exception as exc:
                log(f"[导种] 播放列表 {rid} 展开失败: {exc}")

    # Import source.xlsx
    for row in load_source_xlsx(config.source_xlsx_path):
        stats["xlsx_rows"] += 1
        db.add_seed(
            seed_type="xlsx",
            resource_type=row["resource_type"],
            resource_id=row["resource_id"],
            canonical_url=row["canonical_url"],
            content_kind=row["content_kind"],
            language=row["language"],
        )
        if row["resource_type"] == "video":
            if db.enqueue_video(
                video_id=row["resource_id"],
                depth=0,
                priority=score_video_for_queue("", "", hint_kind=row["content_kind"], depth=0, source_type="xlsx"),
                content_kind_hint=row["content_kind"],
                language_hint=row["language"],
                source_type="xlsx",
            ):
                stats["videos_enqueued"] += 1
        elif row["resource_type"] == "channel":
            db.upsert_channel(
                channel_id=row["resource_id"] if row["resource_id"].startswith("UC") else "",
                handle=row["resource_id"][1:] if row["resource_id"].startswith("@") else "",
                fallback_key=row["resource_id"],
                canonical_url=row["canonical_url"],
                depth=0,
                content_kind_hint=row["content_kind"],
                language_hint=row["language"],
                is_seed=True,
            )

    # Record search_key_words.md entries as keyword seeds
    for kw in load_keywords_md(config.keywords_md_path):
        stats["keywords_md"] += 1
        db.add_seed(
            seed_type="keyword",
            resource_type="query",
            resource_id=kw["query"],
            content_kind=kw["content_kind"],
            language=kw["language"],
            notes="search_key_words.md",
        )

    log(f"[导种] 完成: {stats}")
    return stats


def seed_curated_channels(
    db: DiscoveryDB,
    client: YouTubeDiscoveryClient,
    config: DiscoverConfig,
    *,
    channels: Optional[list[tuple[str, str, str, str]]] = None,
    seed_videos: int = 2,
    content_kind: str = "",
    language: str = "",
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Seed curated high-signal channels (firearms, cooking, solo instruments, multi-person podcasts)."""
    items = list(channels) if channels is not None else list(CURATED_SEED_CHANNELS)
    stats = {"processed": 0, "skipped": 0, "new_channels": 0, "tier1_pass": 0, "videos_enqueued": 0, "errors": 0}
    for url, kind, lang, note in items:
        if content_kind and kind != content_kind:
            continue
        if language and lang != language:
            continue
        handle = url.rstrip("/").split("/@")[-1] if "/@" in url else ""
        rid = f"@{handle}" if handle else url
        db.add_seed(
            seed_type="curated",
            resource_type="channel",
            resource_id=rid,
            canonical_url=url,
            content_kind=kind,
            language=lang,
            notes=note,
        )
        existing = db.find_channel(handle=handle) if handle else None
        if not force and existing and int(existing.get("is_seed") or 0) == 1 and existing.get("enrich_status") == "done":
            stats["skipped"] += 1
            continue
        try:
            listing = client.list_channel_videos(url, limit=config.channel_sample_limit)
        except CircuitBreakError:
            raise
        except Exception as exc:
            stats["errors"] += 1
            log(f"[精选种子] 拉取失败 {rid} ({note}): {str(exc)[:100]}")
            continue
        if not listing.videos:
            stats["errors"] += 1
            log(f"[精选种子] 无视频 {rid} ({note})")
            continue
        ch, created = db.upsert_channel(
            channel_id=listing.channel_id,
            handle=listing.handle or handle,
            fallback_key=rid,
            title=listing.title,
            canonical_url=url,
            subscriber_count=listing.subscriber_count,
            video_count_est=max(listing.video_count_est, len(listing.videos)),
            depth=0,
            content_kind_hint=kind,
            language_hint=lang,
            is_seed=True,
        )
        if created:
            stats["new_channels"] += 1
        non_short = [v for v in listing.videos if not is_likely_short(str(v.get("title") or ""), float(v.get("duration_sec") or 0.0))]
        durs = [float(v.get("duration_sec") or 0.0) for v in non_short if float(v.get("duration_sec") or 0.0) > 0]
        median_dur = statistics.median(durs) if durs else 0.0
        eff_title = listing.title or ch.get("title") or rid
        score_res = score_channel(
            eff_title,
            [str(v.get("title") or "") for v in non_short],
            description=listing.description,
            median_dur_sec=median_dur,
            video_count=max(listing.video_count_est, len(listing.videos)),
            discovered_from_count=max(2, int(ch.get("discovered_from_count") or 0)),
            hint_kind=kind,
            hint_lang=lang,
            min_videos=config.min_videos_in_channel,
            min_video_duration_sec=config.min_video_duration_sec,
            min_relevance_score=config.min_relevance_score,
        )
        updated = db.save_channel_enrichment(
            ch["canonical_key"],
            title=eff_title,
            channel_id=listing.channel_id or ch.get("channel_id") or "",
            handle=listing.handle or ch.get("handle") or handle,
            description=listing.description,
            subscriber_count=listing.subscriber_count,
            video_count_est=max(listing.video_count_est, len(listing.videos)),
            sample_videos=non_short[:10] if non_short else listing.videos[:10],
            recent_median_dur_sec=median_dur,
            content_kind_guess=score_res.content_kind,
            language_guess=score_res.language,
            language_confidence=score_res.language_confidence,
            mixed_zh_en=score_res.mixed_zh_en,
            relevance_score=score_res.relevance_score,
            score_breakdown=score_res.breakdown,
            passed_tier1=score_res.passed_tier1,
            reject_reason=score_res.reject_reason,
        )
        if score_res.passed_tier1:
            stats["tier1_pass"] += 1
        picks = _pick_representative_videos(
            non_short or listing.videos,
            max_pick=seed_videos,
            min_dur=config.min_video_duration_sec,
            max_dur=config.max_probe_duration_sec,
        )
        for pv in picks:
            if db.enqueue_video(
                video_id=pv["video_id"],
                channel_key=updated["canonical_key"],
                channel_id=updated.get("channel_id") or "",
                channel_handle=updated.get("handle") or "",
                channel_title=eff_title,
                title=pv.get("title") or "",
                duration_sec=float(pv.get("duration_sec") or 0.0),
                depth=0,
                priority=score_video_for_queue(
                    pv.get("title") or "",
                    eff_title,
                    hint_kind=kind,
                    depth=0,
                    source_type="manual",
                ) + 20.0,
                content_kind_hint=kind,
                language_hint=lang,
                source_type="curated",
            ):
                stats["videos_enqueued"] += 1
        stats["processed"] += 1
        log(f"[精选种子✓] {updated['canonical_key']} | {score_res.content_kind}/{score_res.language} | score={score_res.relevance_score:.1f} | {note} | {eff_title[:32]}")
    log(f"[精选种子] 完成: {stats}")
    return stats


def run_keyword_search(
    db: DiscoveryDB,
    client: YouTubeDiscoveryClient,
    config: DiscoverConfig,
    *,
    queries: Optional[list[tuple[str, str, str]]] = None,
    limit_per_query: Optional[int] = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run keyword searches to populate queue and candidate channels across missing niches."""
    plan = queries
    if plan is None:
        plan = []
        # Include user's search_key_words.md first
        for kw in load_keywords_md(config.keywords_md_path):
            plan.append((kw["query"], kw["content_kind"], kw["language"]))
        # Interleave object_interaction and conversation across languages
        for lang in ("zh", "en", "ja", "fr", "de"):
            obj_qs = KEYWORD_MATRIX["object_interaction"].get(lang, ())
            conv_qs = KEYWORD_MATRIX["conversation"].get(lang, ())
            for i in range(max(len(obj_qs), len(conv_qs))):
                if i < len(obj_qs):
                    plan.append((obj_qs[i], "object_interaction", lang))
                if i < len(conv_qs):
                    plan.append((conv_qs[i], "conversation", lang))

    totals = {"queries_run": 0, "new_videos": 0, "new_channels": 0, "errors": 0}
    seen_plan: set[tuple[str, str, str]] = set()
    for query, kind, lang in plan:
        key = (query.strip(), kind, lang)
        if not key[0] or key in seen_plan:
            continue
        seen_plan.add(key)
        if not force and db.has_keyword_run(*key):
            continue
        log(f"[搜词] ({kind}/{lang}) {query}")
        try:
            results = client.search_videos(query, limit=limit_per_query or config.keyword_search_limit)
        except CircuitBreakError:
            raise
        except Exception as exc:
            totals["errors"] += 1
            log(f"[搜词] 失败 {query}: {exc}")
            continue
        new_v = 0
        new_c = 0
        for item in results:
            dur = float(item.get("duration_sec") or 0.0)
            if is_likely_short(item.get("title") or "", dur):
                continue
            ckey = make_channel_key(channel_id=item.get("channel_id") or "", handle=item.get("channel_handle") or "")
            if ckey:
                ch, created = db.upsert_channel(
                    channel_id=item.get("channel_id") or "",
                    handle=item.get("channel_handle") or "",
                    title=item.get("channel_title") or "",
                    depth=1,
                    content_kind_hint=kind,
                    language_hint=lang,
                )
                if created:
                    new_c += 1
                ckey = ch["canonical_key"]
                if ch.get("links_db_status") == "excluded":
                    continue
            if db.enqueue_video(
                video_id=item["video_id"],
                channel_key=ckey,
                channel_id=item.get("channel_id") or "",
                channel_handle=item.get("channel_handle") or "",
                channel_title=item.get("channel_title") or "",
                title=item.get("title") or "",
                duration_sec=dur,
                views_text=item.get("views_text") or "",
                depth=1,
                priority=score_video_for_queue(
                    item.get("title") or "",
                    item.get("channel_title") or "",
                    hint_kind=kind,
                    depth=1,
                    source_type="keyword",
                ),
                content_kind_hint=kind,
                language_hint=lang,
                source_type="keyword",
            ):
                new_v += 1
        db.record_keyword_run(
            query=query,
            content_kind=kind,
            language=lang,
            result_count=len(results),
            new_videos=new_v,
            new_channels=new_c,
        )
        totals["queries_run"] += 1
        totals["new_videos"] += new_v
        totals["new_channels"] += new_c
        log(f"[搜词]   -> 返回 {len(results)} 条，新视频 {new_v}，新频道 {new_c}")
    return totals



def run_discover(
    db: DiscoveryDB,
    client: YouTubeDiscoveryClient,
    config: DiscoverConfig,
    *,
    max_videos: int = 20,
    content_kind: str = "",
    language: str = "",
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Expand watch-page related recommendations from priority queue."""
    totals = {"videos_expanded": 0, "related_seen": 0, "new_channels": 0, "new_videos": 0, "errors": 0}
    for _ in range(max(0, int(max_videos))):
        row = db.next_pending_video(
            max_depth=config.max_depth,
            max_videos_per_channel=config.max_videos_per_channel,
            content_kind=content_kind,
            language=language,
        )
        if row is None:
            break
        vid = row["video_id"]
        depth = int(row["depth"])
        hint_kind = row.get("content_kind_hint") or content_kind
        hint_lang = row.get("language_hint") or language
        log(f"[扩图] d={depth} ({hint_kind or '?'}/{hint_lang or '?'}) {vid} {str(row.get('title') or '')[:48]}")
        try:
            res = client.fetch_watch_related(vid)
        except CircuitBreakError:
            raise
        except Exception as exc:
            totals["errors"] += 1
            db.mark_video_failed(vid, str(exc))
            log(f"[扩图] 失败 {vid}: {exc}")
            continue

        owner_key = row.get("channel_key") or ""
        if res.owner_channel_id or res.owner_handle:
            owner_ch, _ = db.upsert_channel(
                channel_id=res.owner_channel_id,
                handle=res.owner_handle,
                title=res.owner_title,
                depth=depth,
                content_kind_hint=hint_kind,
                language_hint=hint_lang,
            )
            owner_key = owner_ch["canonical_key"]

        new_ch = 0
        new_v = 0
        self_kept = 0
        for rank, rel in enumerate(res.related):
            if rel.is_short or is_likely_short(rel.title, rel.duration_sec):
                continue
            rel_key = make_channel_key(channel_id=rel.channel_id, handle=rel.channel_handle)
            if not rel_key:
                continue
            # Skip self-loop recommendations from the same channel
            if owner_key and rel_key == owner_key:
                self_kept += 1
                continue
            ch, created = db.upsert_channel(
                channel_id=rel.channel_id,
                handle=rel.channel_handle,
                title=rel.channel_title,
                depth=depth + 1,
                content_kind_hint=hint_kind,
                language_hint=hint_lang,
            )
            rel_key = ch["canonical_key"]
            db.add_edge(
                from_video_id=vid,
                from_channel_key=owner_key,
                to_video_id=rel.video_id,
                to_channel_key=rel_key,
                rank=rank,
            )
            if ch.get("links_db_status") == "excluded":
                continue
            if created:
                new_ch += 1
            if depth + 1 <= config.max_depth:
                prio = score_video_for_queue(
                    rel.title,
                    rel.channel_title,
                    hint_kind=hint_kind,
                    depth=depth + 1,
                    discovered_from_count=int(ch.get("discovered_from_count") or 0),
                    source_type="related",
                )
                if prio >= -5.0 and db.enqueue_video(
                    video_id=rel.video_id,
                    channel_key=rel_key,
                    channel_id=rel.channel_id,
                    channel_handle=rel.channel_handle,
                    channel_title=rel.channel_title,
                    title=rel.title,
                    duration_sec=rel.duration_sec,
                    views_text=rel.views_text,
                    depth=depth + 1,
                    priority=prio,
                    content_kind_hint=hint_kind,
                    language_hint=hint_lang,
                    source_type="related",
                ):
                    new_v += 1

        db.mark_video_done(vid, channel_key=owner_key, related_count=len(res.related), new_channels_found=new_ch)
        totals["videos_expanded"] += 1
        totals["related_seen"] += len(res.related)
        totals["new_channels"] += new_ch
        totals["new_videos"] += new_v
        log(f"[扩图]   -> 推荐 {len(res.related)} 条，新频道 {new_ch}，入队新视频 {new_v}")
    return totals



def run_enrich(
    db: DiscoveryDB,
    client: YouTubeDiscoveryClient,
    config: DiscoverConfig,
    *,
    limit: int = 30,
    probe_specs: bool = True,
    content_kind: str = "",
    language: str = "",
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Fetch channel /videos listings, apply Tier-1 metadata scoring, and optional Tier-2 yt-dlp >=1080p/24fps probe."""
    totals = {"enriched": 0, "tier1_pass": 0, "tier1_reject": 0, "spec_pass": 0, "spec_fail": 0, "errors": 0}
    channels = db.list_channels_to_enrich(limit=limit, content_kind=content_kind, language=language)
    for ch in channels:
        ckey = ch["canonical_key"]
        url = ch.get("canonical_url") or ""
        if not url:
            db.mark_channel_enrich_failed(ckey, "缺少频道链接", permanent=True)
            continue
        try:
            listing = client.list_channel_videos(url, limit=config.channel_sample_limit)
        except CircuitBreakError:
            raise
        except Exception as exc:
            msg = str(exc)
            permanent = any(x in msg.lower() for x in ("does not exist", "terminated", "404", "no longer available", "not have a videos tab"))
            db.mark_channel_enrich_failed(ckey, msg, permanent=permanent)
            totals["errors"] += 1
            log(f"[初筛] 频道拉取失败 {ckey}: {msg[:120]}")
            continue

        non_short = [v for v in listing.videos if not is_likely_short(str(v.get("title") or ""), float(v.get("duration_sec") or 0.0))]
        durs = [float(v.get("duration_sec") or 0.0) for v in non_short if float(v.get("duration_sec") or 0.0) > 0]
        median_dur = statistics.median(durs) if durs else 0.0
        eff_title = listing.title or ch.get("title") or ""
        sample_titles = [str(v.get("title") or "") for v in non_short]

        score_res = score_channel(
            eff_title,
            sample_titles,
            description=listing.description,
            median_dur_sec=median_dur,
            video_count=max(listing.video_count_est, len(listing.videos)),
            discovered_from_count=int(ch.get("discovered_from_count") or 0),
            hint_kind=ch.get("content_kind_hint") or "",
            hint_lang=ch.get("language_hint") or "",
            min_videos=config.min_videos_in_channel,
            min_video_duration_sec=config.min_video_duration_sec,
            min_relevance_score=config.min_relevance_score,
        )
        updated = db.save_channel_enrichment(
            ckey,
            title=eff_title,
            channel_id=listing.channel_id or ch.get("channel_id") or "",
            handle=listing.handle or ch.get("handle") or "",
            description=listing.description,
            subscriber_count=listing.subscriber_count,
            video_count_est=max(listing.video_count_est, len(listing.videos)),
            sample_videos=non_short[:10] if non_short else listing.videos[:10],
            recent_median_dur_sec=median_dur,
            content_kind_guess=score_res.content_kind,
            language_guess=score_res.language,
            language_confidence=score_res.language_confidence,
            mixed_zh_en=score_res.mixed_zh_en,
            relevance_score=score_res.relevance_score,
            score_breakdown=score_res.breakdown,
            passed_tier1=score_res.passed_tier1,
            reject_reason=score_res.reject_reason,
        )
        totals["enriched"] += 1
        if score_res.passed_tier1:
            totals["tier1_pass"] += 1
            log(
                f"[初筛✓] {updated['canonical_key']} | {score_res.content_kind}/{score_res.language} "
                f"| score={score_res.relevance_score:.1f} | dur≈{median_dur:.0f}s | {eff_title[:40]}"
            )
            if probe_specs:
                probe_res = _probe_channel_specs(db, client, config, updated, non_short, log=log)
                if probe_res == "pass":
                    totals["spec_pass"] += 1
                elif probe_res == "fail":
                    totals["spec_fail"] += 1
        else:
            totals["tier1_reject"] += 1
            log(f"[初筛×] {updated['canonical_key']} | {score_res.reject_reason} | {eff_title[:40]}")
    return totals



def _probe_channel_specs(
    db: DiscoveryDB,
    client: YouTubeDiscoveryClient,
    config: DiscoverConfig,
    ch: dict[str, Any],
    videos: list[dict[str, Any]],
    *,
    log: Callable[[str], None] = print,
) -> str:
    picks = _pick_representative_videos(
        videos,
        max_pick=config.probe_videos_per_channel,
        min_dur=config.min_video_duration_sec,
        max_dur=config.max_probe_duration_sec,
    )
    if not picks:
        db.save_channel_spec_probe(ch["canonical_key"], spec_check_status="error", detail="无可探测长视频")
        return "error"

    best_height = 0
    best_fps = 0.0
    any_audio = False
    details: list[str] = []
    any_pass = False
    any_fail = False
    for pv in picks:
        res = client.probe_video_spec(pv["video_id"])
        best_height = max(best_height, res.max_height)
        best_fps = max(best_fps, res.max_fps)
        any_audio = any_audio or res.has_audio
        details.append(f"{pv['video_id']}:{res.detail}")
        if res.status == "pass":
            any_pass = True
            break
        if res.status == "fail":
            any_fail = True

    if any_pass:
        status = "pass"
        log(f"[规格✓] {ch['canonical_key']} | {details[-1]}")
    elif any_fail:
        status = "fail"
        log(f"[规格×] {ch['canonical_key']} | {' ; '.join(details)}")
    else:
        status = "error"
        log(f"[规格?] {ch['canonical_key']} | {' ; '.join(details)}")
    db.save_channel_spec_probe(
        ch["canonical_key"],
        spec_check_status=status,
        max_height=best_height,
        max_fps=best_fps,
        has_audio=any_audio,
        detail=" ; ".join(details),
    )
    return status


def run_thumb_screen(
    db: DiscoveryDB,
    config: DiscoverConfig,
    *,
    limit: int = 200,
    force: bool = False,
    content_kind: str = "",
    language: str = "",
    max_videos: int = 3,
    workers: int = 4,
    only_pending_review: bool = True,
    thresholds: VisualThresholds = VisualThresholds(),
    enable_semantic: bool = True,
    auto_update_state: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Ultra-fast Tier-2.5 face visibility + optional semantic (AI illustration & hand-object) pre-screen."""
    targets = db.list_channels_for_thumb_screen(
        limit=limit,
        force=force,
        content_kind=content_kind,
        language=language,
        only_pending_review=only_pending_review,
    )
    totals = {"checked": 0, "pass": 0, "borderline": 0, "fail": 0, "error": 0}
    if not targets:
        log("[3帧预筛] 没有符合条件的待检频道")
        return totals

    sem = None
    if enable_semantic and semantic_models_available():
        sem = get_default_semantic_analyzer()
        log("[3帧预筛] 已启用本地语义质检 (AI插画判定 + 物体交互手持物品判定)")
    elif enable_semantic:
        log("[3帧预筛] 未检测到本地 SigLIP 模型权重，仅执行人脸预筛")

    detector = YuNetDetector(score_thresh=thresholds.face_score_thresh)
    with _make_cdn_session(config, pool_size=max(12, workers * 2)) as cdn_session:
        for ch in targets:
            ckey = ch["canonical_key"]
            target_kind = str(ch.get("content_kind_guess") or content_kind or "")
            samples = ch.get("sample_videos") or []
            picks = _pick_representative_videos(
                samples,
                max_pick=max_videos,
                min_dur=config.min_video_duration_sec,
                max_dur=config.max_probe_duration_sec,
            )
            vids = [str(v.get("video_id") or "") for v in picks if v.get("video_id")]
            res = screen_channel_thumbnails(
                config,
                vids,
                target_kind=target_kind,
                detector=detector,
                max_videos=max_videos,
                workers=workers,
                min_face_height_ratio=thresholds.min_face_height_ratio,
                rel_max_face_ratio=thresholds.rel_max_face_ratio,
                session=cdn_session,
                semantic_analyzer=sem,
                semantic_thresholds=thresholds.semantic_thresholds,
            )
            db.save_channel_thumb_screen(
                ckey,
                status=res.status,
                face_summary=res.as_summary_dict(),
                note=res.note,
            )
            totals["checked"] += 1
            totals[res.status] = totals.get(res.status, 0) + 1
            icon = {"pass": "✓", "borderline": "△", "fail": "×", "error": "?"}.get(res.status, "?")
            log(f"[3帧{icon}] {ckey} | {target_kind}/{ch.get('language_guess') or '?'} | {res.note} | {str(ch.get('title') or '')[:30]}")
    return totals



def run_visual_check(
    db: DiscoveryDB,
    client: YouTubeDiscoveryClient,
    config: DiscoverConfig,
    *,
    limit: int = 20,
    only_spec_pass: bool = True,
    skip_thumb_fail: bool = True,
    require_thumb_pass: bool = False,
    force: bool = False,
    content_kind: str = "",
    language: str = "",
    keys: Optional[list[str]] = None,
    num_windows: int = 3,
    segs_per_window: int = 3,
    stop_after_clean: int = 1,
    thresholds: VisualThresholds = VisualThresholds(),
    enable_semantic: bool = True,
    auto_update_state: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run remote sidx visual QC (cuts, camera stability, faces, AI illustration, hand-object) on candidates."""
    targets = db.list_channels_for_visual_check(
        limit=limit,
        only_spec_pass=only_spec_pass,
        skip_thumb_fail=skip_thumb_fail,
        require_thumb_pass=require_thumb_pass,
        force=force,
        content_kind=content_kind,
        language=language,
        keys=keys,
    )
    totals = {"checked": 0, "pass": 0, "borderline": 0, "fail": 0, "error": 0}
    if not targets:
        log("[视觉] 没有符合条件的待检频道")
        return totals

    sem = None
    if enable_semantic and semantic_models_available():
        sem = get_default_semantic_analyzer()
        log("[视觉] 已启用本地语义质检 (AI插画判定 + 物体交互手持物品判定)")
    elif enable_semantic:
        log("[视觉] 未检测到本地 SigLIP 模型权重，仅执行基础视觉质检")

    detector = YuNetDetector(score_thresh=thresholds.face_score_thresh)
    for ch in targets:
        ckey = ch["canonical_key"]
        target_kind = str(ch.get("content_kind_guess") or content_kind or "")
        samples = ch.get("sample_videos") or []
        picks = _pick_representative_videos(
            samples,
            max_pick=2,
            min_dur=config.min_video_duration_sec,
            max_dur=config.max_probe_duration_sec,
        )
        vids = [str(v.get("video_id") or "") for v in picks if v.get("video_id")]
        log(f"[视觉] 抽检 {ckey} ({target_kind}/{ch.get('language_guess') or '?'}) {ch.get('title','')[:32]} vids={vids}")
        summary = probe_channel_visual(
            client.session,
            config,
            ckey,
            vids,
            target_kind=target_kind,
            detector=detector,
            thumbs_root=config.visual_thumbs_dir,
            thresholds=thresholds,
            num_windows=num_windows,
            segs_per_window=segs_per_window,
            stop_after_clean=stop_after_clean,
            log=log,
            semantic_analyzer=sem,
        )
        if summary.spec_meta is not None and ch.get("spec_check_status") in ("unknown", "", None):
            sm = summary.spec_meta
            db.save_channel_spec_probe(
                ckey,
                spec_check_status=str(sm.get("status") or "error"),
                max_height=int(sm.get("max_height") or 0),
                max_fps=float(sm.get("max_fps") or 0.0),
                has_audio=bool(sm.get("has_audio")),
                detail=f"{sm.get('video_id')}:{sm.get('detail')}",
            )
        db.save_channel_visual(
            ckey,
            visual_status=summary.visual_status,
            visual_score=summary.visual_score,
            clean_segments_count=summary.clean_segments_count,
            clean_seconds_total=summary.clean_seconds_total,
            sampled_seconds_total=summary.sampled_seconds_total,
            avg_static_score=summary.avg_static_score,
            cut_count=summary.cut_count,
            face_summary=summary.face_summary,
            thumbs=summary.thumbs,
            details=summary.window_details,
            note=summary.note,
        )
        if auto_update_state and str(ch.get("state") or "") in {"candidate", "pending_review"}:
            if summary.visual_status == "pass":
                db.set_channel_review(ckey, state="approved", reject_reason="")
            elif summary.visual_status == "fail":
                db.set_channel_review(ckey, state="rejected", reject_reason=f"sidx视觉质检未通过: {summary.note[:180]}")
        totals["checked"] += 1
        totals[summary.visual_status] = totals.get(summary.visual_status, 0) + 1
        icon = {"pass": "✓", "borderline": "△", "fail": "×", "error": "?"}.get(summary.visual_status, "?")
        log(f"[视觉{icon}] {ckey} | score={summary.visual_score:.1f} | {summary.note}")
    return totals




def rescore_rejected_channels(
    db: DiscoveryDB,
    config: DiscoverConfig,
    *,
    include_pending: bool = False,
    recheck_thumbs: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Offline re-score channels using updated scoring/exclusion rules and optional thumb-summary re-eval.

    By default re-scores previously auto-rejected low-score channels. When `include_pending=True`,
    also re-evaluates `pending_review` channels so newly added exclusion rules (street interviews,
    China politics, empty-handed no-object channels) immediately demote violating channels.
    Never modifies human-approved, synced, or links.db rows.
    """
    import json

    totals = {
        "checked": 0,
        "promoted": 0,
        "demoted": 0,
        "still_rejected": 0,
        "still_pending": 0,
        "thumbs_rechecked": 0,
        "thumbs_demoted": 0,
    }

    rows = db.list_channels(state="rejected", exclude_links_db=True, limit=None)
    if include_pending:
        rows = list(rows) + list(db.list_channels(state="pending_review", exclude_links_db=True, limit=None))

    for ch in rows:
        cur_state = str(ch.get("state") or "")
        reason = str(ch.get("reject_reason") or "")
        if ch.get("links_db_status") == "excluded":
            continue
        if cur_state == "rejected" and not reason.startswith("相关性分不足"):
            continue
        if str(ch.get("enrich_status") or "") != "done":
            continue

        totals["checked"] += 1
        samples = ch.get("sample_videos") or []
        sample_titles = [str(v.get("title") or "") for v in samples if v.get("title")] or list(ch.get("sample_titles") or [])
        res = score_channel(
            str(ch.get("title") or ""),
            sample_titles,
            description=str(ch.get("description") or ""),
            median_dur_sec=float(ch.get("recent_median_dur_sec") or 0.0),
            video_count=int(ch.get("video_count_est") or 0),
            discovered_from_count=int(ch.get("discovered_from_count") or 0),
            hint_kind=str(ch.get("content_kind_hint") or ""),
            hint_lang=str(ch.get("language_hint") or ""),
            min_videos=config.min_videos_in_channel,
            min_video_duration_sec=config.min_video_duration_sec,
            min_relevance_score=config.min_relevance_score,
        )
        new_state = "pending_review" if res.passed_tier1 else "rejected"
        with db._lock:
            db.conn.execute(
                """
                UPDATE channels SET
                  content_kind_guess = ?,
                  language_guess = ?,
                  language_confidence = ?,
                  mixed_zh_en = ?,
                  relevance_score = ?,
                  score_breakdown_json = ?,
                  state = ?,
                  reject_reason = ?
                WHERE id = ?
                """,
                (
                    res.content_kind,
                    res.language,
                    float(res.language_confidence),
                    1 if res.mixed_zh_en else 0,
                    float(res.relevance_score),
                    json.dumps(res.breakdown, ensure_ascii=False),
                    new_state,
                    res.reject_reason,
                    ch["id"],
                ),
            )
            db.conn.commit()
        if cur_state == "rejected" and new_state == "pending_review":
            totals["promoted"] += 1
        elif cur_state == "pending_review" and new_state == "rejected":
            totals["demoted"] += 1
        elif new_state == "rejected":
            totals["still_rejected"] += 1
        else:
            totals["still_pending"] += 1

        if recheck_thumbs and new_state == "pending_review":
            raw_ts = ch.get("thumb_face_summary_json")
            try:
                ts_obj = json.loads(raw_ts) if isinstance(raw_ts, str) and raw_ts else {}
            except Exception:
                ts_obj = {}
            fcs = ts_obj.get("face_counts")
            if isinstance(fcs, list) and fcs:
                old_tstat = str(ch.get("thumb_screen_status") or "unknown")
                split_flag = bool(ts_obj.get("split_screen_suspected"))
                sem_obj = None
                raw_sem = ts_obj.get("semantic")
                if isinstance(raw_sem, dict) and int(raw_sem.get("sample_count") or 0) > 0:
                    sem_obj = AggregateSemanticResult(
                        sample_count=int(raw_sem.get("sample_count") or 0),
                        ai_frame_prob_mean=float(raw_sem.get("ai_frame_prob_mean") or 0.0),
                        ai_frame_prob_max=float(raw_sem.get("ai_frame_prob_max") or 0.0),
                        ai_face_prob_max=float(raw_sem.get("ai_face_prob_max") or 0.0),
                        ai_suspected_ratio=float(raw_sem.get("ai_suspected_ratio") or 0.0),
                        ai_illustration_suspected=bool(raw_sem.get("ai_illustration_suspected")),
                        hands_visible_ratio=float(raw_sem.get("hands_visible_ratio") or 0.0),
                        hand_hold_prob_mean=float(raw_sem.get("hand_hold_prob_mean") or 0.0),
                        person_hold_prob_mean=float(raw_sem.get("person_hold_prob_mean") or 0.0),
                        combined_hold_score_mean=float(raw_sem.get("combined_hold_score_mean") or 0.0),
                        holding_object_ratio=float(raw_sem.get("holding_object_ratio") or 0.0),
                        holding_object_ok=bool(raw_sem.get("holding_object_ok", True)),
                        no_hand_object_suspected=bool(raw_sem.get("no_hand_object_suspected")),
                        coco_held_labels=list(raw_sem.get("coco_held_labels") or []),
                    )
                new_tstat, new_tnote = evaluate_thumb_counts(
                    [int(x) for x in fcs],
                    res.content_kind,
                    split_suspected=split_flag,
                    semantic=sem_obj,
                )
                totals["thumbs_rechecked"] += 1
                if new_tstat != old_tstat or new_tnote != str(ch.get("thumb_screen_note") or ""):
                    db.save_channel_thumb_screen(ch["canonical_key"], status=new_tstat, face_summary=ts_obj, note=new_tnote)
                    if old_tstat == "pass" and new_tstat != "pass":
                        totals["thumbs_demoted"] += 1

    log(
        f"[重评分] 已重评 {totals['checked']} 个频道 -> 晋级 {totals['promoted']} / 排除 {totals['demoted']} "
        f"(3帧重核 {totals['thumbs_rechecked']} / 降级 {totals['thumbs_demoted']})"
    )
    return totals

def run_batch(
    db: DiscoveryDB,
    client: YouTubeDiscoveryClient,
    config: DiscoverConfig,
    *,
    target: int = 100,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Iteratively seed -> search -> expand -> enrich+probe until reaching target qualified channels."""
    run_id = db.start_run("run-batch", {"target": target, "max_watch_requests": config.max_watch_requests_per_batch})
    summary: dict[str, Any] = {"target": target, "watch_requests": 0, "enriched": 0, "circuit_broken": False, "error": ""}
    try:
        # Step 1: seed from links.db + xlsx + md (idempotent)
        summary["seed"] = seed_all(db, config, client, seed_channel_videos=2, log=log)

        # Build interleaved multilingual query pool prioritizing missing niches first
        query_pool: list[tuple[str, str, str]] = []
        for idx in range(10):
            for kind in ("object_interaction", "conversation"):
                for lang in ("zh", "en", "ja", "fr", "de"):
                    qs = KEYWORD_MATRIX.get(kind, {}).get(lang, ())
                    if idx < len(qs):
                        query_pool.append((qs[idx], kind, lang))
        pool_cursor = 0

        # Ensure initial object_interaction and conversation zh seeds exist
        initial_queries = [q for q in query_pool if not db.has_keyword_run(*q)][:14]
        if initial_queries:
            run_keyword_search(db, client, config, queries=initial_queries, limit_per_query=12, log=log)
            pool_cursor = 14

        round_no = 0
        while True:
            cur_stats = db.stats()
            qualified = cur_stats["channels"]["qualified_total"]
            log(
                f"[进度] 轮次={round_no} | 达标候选={qualified}/{target} "
                f"| 待初筛频道={cur_stats['channels']['enrich_pending']} "
                f"| 待扩视频={cur_stats['videos']['pending']} "
                f"| 观看页请求={summary['watch_requests']}/{config.max_watch_requests_per_batch}"
            )
            if qualified >= target:
                break
            if summary["watch_requests"] >= config.max_watch_requests_per_batch and cur_stats["channels"]["enrich_pending"] == 0:
                log("[进度] 已达到本轮观看页安全请求上限，停止继续扩图")
                break
            if summary["enriched"] >= config.max_enrich_per_batch:
                log("[进度] 已达到本轮频道初筛上限，停止继续初筛")
                break

            round_no += 1
            # Choose which category currently has fewer qualified channels to stay balanced (~50/50)
            q_by = cur_stats.get("qualified_by_kind_lang") or {}
            conv_cnt = sum((q_by.get("conversation") or {}).values())
            obj_cnt = sum((q_by.get("object_interaction") or {}).values())
            focus_kind = "object_interaction" if obj_cnt <= conv_cnt else "conversation"

            # 1) Enrich & spec-probe pending channels first (convert queue into qualified candidates)
            enrich_pending = db.list_channels_to_enrich(limit=18, content_kind=focus_kind)
            if not enrich_pending:
                enrich_pending = db.list_channels_to_enrich(limit=18)
            if enrich_pending:
                er = run_enrich(
                    db, client, config,
                    limit=min(18, config.max_enrich_per_batch - summary["enriched"]),
                    probe_specs=True,
                    content_kind=focus_kind if db.list_channels_to_enrich(limit=1, content_kind=focus_kind) else "",
                    log=log,
                )
                summary["enriched"] += er["enriched"]
                # Re-check immediately after enriching
                if db.stats()["channels"]["qualified_total"] >= target:
                    break

            # 2) If focus_kind has fewer than 6 pending videos, top up keywords for it
            if (
                pool_cursor < len(query_pool)
                and db.next_pending_video(
                    max_depth=config.max_depth,
                    max_videos_per_channel=config.max_videos_per_channel,
                    content_kind=focus_kind,
                )
                is None
            ):
                topup_qs: list[tuple[str, str, str]] = []
                skipped_qs: list[tuple[str, str, str]] = []
                while pool_cursor < len(query_pool) and len(topup_qs) < 5:
                    cand = query_pool[pool_cursor]
                    pool_cursor += 1
                    if cand[1] == focus_kind and not db.has_keyword_run(*cand):
                        topup_qs.append(cand)
                    elif not db.has_keyword_run(*cand):
                        skipped_qs.append(cand)
                if skipped_qs:
                    query_pool.extend(skipped_qs)
                if topup_qs:
                    run_keyword_search(db, client, config, queries=topup_qs, limit_per_query=15, log=log)

            # 3) Expand watch-page recommendations if under request cap
            rem_watch = config.max_watch_requests_per_batch - summary["watch_requests"]
            if rem_watch > 0:
                batch_v = min(8, rem_watch)
                dr = run_discover(
                    db, client, config,
                    max_videos=batch_v,
                    content_kind=focus_kind if db.next_pending_video(max_depth=config.max_depth, max_videos_per_channel=config.max_videos_per_channel, content_kind=focus_kind) else "",
                    log=log,
                )
                summary["watch_requests"] += dr["videos_expanded"]
                if dr["videos_expanded"] == 0:
                    # Try pulling more keywords for missing niches
                    next_qs: list[tuple[str, str, str]] = []
                    while pool_cursor < len(query_pool) and len(next_qs) < 6:
                        cand = query_pool[pool_cursor]
                        pool_cursor += 1
                        if not db.has_keyword_run(*cand):
                            next_qs.append(cand)
                    if not next_qs:
                        log("[进度] 关键词池与视频队列均已耗尽，结束批次")
                        break
                    run_keyword_search(db, client, config, queries=next_qs, limit_per_query=15, log=log)
            else:
                if not db.list_channels_to_enrich(limit=1):
                    break

            # Safety valve: if enrich pending is empty and no more keywords exist, stop
            if (
                not db.list_channels_to_enrich(limit=1)
                and db.next_pending_video(max_depth=config.max_depth, max_videos_per_channel=config.max_videos_per_channel) is None
                and pool_cursor >= len(query_pool)
            ):
                break
    except CircuitBreakError as exc:
        summary["circuit_broken"] = True
        summary["error"] = str(exc)
        log(f"[熔断] {exc}")
    finally:
        summary["final_stats"] = db.stats()
        db.finish_run(run_id, summary)
    return summary
