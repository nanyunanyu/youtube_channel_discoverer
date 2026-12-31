"""CLI entrypoint for youtube_channel_discoverer."""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional, Sequence

from . import WORKSPACE_DIR
from .config import (
    DEFAULT_LINK_SAVER_URL,
    DEFAULT_REVIEW_HOST,
    DEFAULT_REVIEW_PORT,
    DiscoverConfig,
)
from .db import DiscoveryDB
from .face_bank_db import VALID_NAMESPACES
from .face_bank_extract import DEFAULT_RECOGNIZER, RECOGNIZERS
from .review_server import run_review_server
from .runner import rescore_rejected_channels, run_batch, run_discover, run_enrich, run_keyword_search, run_thumb_screen, run_visual_check, seed_all, seed_curated_channels
from .sync_client import (
    apply_screen_decisions,
    export_candidates_csv_bytes,
    export_candidates_json,
    export_channels_xlsx,
    sync_channels_to_link_saver,
)
from .youtube_client import YouTubeDiscoveryClient


def _print_stats(db: DiscoveryDB) -> None:
    s = db.stats()
    print(json.dumps(s, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="YouTube 频道持续发现、规格探测与复核入库工具")
    p.add_argument("--db-path", type=Path, default=None, help="discovery.db 路径")
    p.add_argument("--links-db", type=Path, default=None, help="只读 youtube_link_saver links.db 路径")
    p.add_argument("--cookie-file", type=Path, default=None, help="cookies.txt 路径（默认 youtube_tools/data/cookies.txt）")
    p.add_argument("--no-cookies", action="store_true", help="不使用登录态（匿名访问）")
    p.add_argument("--proxy", default=None, help="代理地址（默认 http://127.0.0.1:7897，传空串禁用）")
    p.add_argument("--link-saver-url", default=DEFAULT_LINK_SAVER_URL, help="youtube_link_saver 地址")

    sub = p.add_subparsers(dest="command", required=True)

    sp_seed = sub.add_parser("seed", help="从 links.db（只读）、source.xlsx、search_key_words.md 导入种子")
    sp_seed.add_argument("--offline", action="store_true", help="仅导入本地文件，不联网展开频道/播放列表")
    sp_seed.add_argument("--seed-videos", type=int, default=3, help="每个种子频道抽几条代表视频入队")

    sp_cseed = sub.add_parser("seed-curated", help="导入内置精选种子频道（枪械把玩/做饭/单人乐器/多人对话）")
    sp_cseed.add_argument("--seed-videos", type=int, default=2)
    sp_cseed.add_argument("--kind", default="")
    sp_cseed.add_argument("--lang", default="")
    sp_cseed.add_argument("--force", action="store_true")
    sp_cseed.add_argument("--min-delay", type=float, default=1.0)
    sp_cseed.add_argument("--max-delay", type=float, default=1.8)

    sp_search = sub.add_parser("search", help="按多语种关键词矩阵或自定义词搜索视频入队")
    sp_search.add_argument("--query", default="", help="指定单个搜索词")
    sp_search.add_argument("--kind", choices=("", "conversation", "object_interaction"), default="")
    sp_search.add_argument("--lang", choices=("", "zh", "en", "ja", "fr", "de"), default="")
    sp_search.add_argument("--limit", type=int, default=15)
    sp_search.add_argument("--force", action="store_true", help="忽略已跑记录重搜")
    sp_search.add_argument("--min-delay", type=float, default=1.0)
    sp_search.add_argument("--max-delay", type=float, default=2.0)

    sp_disc = sub.add_parser("discover", help="从优先级队列抓取观看页右侧推荐并扩展频道图谱")
    sp_disc.add_argument("--max-videos", type=int, default=20)
    sp_disc.add_argument("--max-depth", type=int, default=3)
    sp_disc.add_argument("--continuations", type=int, default=1)
    sp_disc.add_argument("--kind", default="")
    sp_disc.add_argument("--lang", default="")
    sp_disc.add_argument("--min-delay", type=float, default=1.0)
    sp_disc.add_argument("--max-delay", type=float, default=2.0)

    sp_enrich = sub.add_parser("enrich", help="拉取频道视频列表并执行 Tier-1 打分 + 可选 Tier-2 规格探测")
    sp_enrich.add_argument("--limit", type=int, default=30)
    sp_enrich.add_argument("--no-probe-specs", action="store_true")
    sp_enrich.add_argument("--kind", default="")
    sp_enrich.add_argument("--lang", default="")
    sp_enrich.add_argument("--min-delay", type=float, default=0.9)
    sp_enrich.add_argument("--max-delay", type=float, default=1.6)

    sp_batch = sub.add_parser("run-batch", help="一键执行：导种 → 补种 → 扩图 → 初筛 → 1080p/24fps 探测")
    sp_batch.add_argument("--target", type=int, default=100, help="目标达标候选频道数")
    sp_batch.add_argument("--max-watch-requests", type=int, default=220)
    sp_batch.add_argument("--max-enrich", type=int, default=320)
    sp_batch.add_argument("--min-delay", type=float, default=1.5)
    sp_batch.add_argument("--max-delay", type=float, default=3.0)

    sp_rev = sub.add_parser("review", help="启动本机复核 Web 页面（默认 127.0.0.1:8768）")
    sp_rev.add_argument("--host", default=DEFAULT_REVIEW_HOST)
    sp_rev.add_argument("--port", type=int, default=DEFAULT_REVIEW_PORT)
    sp_rev.add_argument("--open", dest="open_browser", action="store_true", help="启动后自动用默认浏览器打开复核页")

    sp_thumb = sub.add_parser("thumb-screen", help="极速 3 帧预筛（i.ytimg.com/vi/<id>/hq{1,2,3}.jpg + YuNet，零 yt-dlp）")
    sp_thumb.add_argument("--limit", type=int, default=200)
    sp_thumb.add_argument("--force", action="store_true")
    sp_thumb.add_argument("--kind", default="")
    sp_thumb.add_argument("--lang", default="")
    sp_thumb.add_argument("--max-videos", type=int, default=3)
    sp_thumb.add_argument("--workers", type=int, default=4)
    sp_thumb.add_argument("--include-rejected", action="store_true")
    sp_thumb.add_argument("--no-semantic", action="store_true", help="跳过本地 SigLIP/YOLO11n-Pose 语义判定（AI插画/手持物品）")

    sp_vis = sub.add_parser("visual-check", help="对候选频道做免整片下载的视觉初筛（无切镜/固定机位/前景人数/AI插画/手持物品）")
    sp_vis.add_argument("--limit", type=int, default=20)
    sp_vis.add_argument("--all-enriched", action="store_true", help="不只筛 spec_pass 频道（会在同一 yt-dlp -J 里顺带回填 1080p/24fps）")
    sp_vis.add_argument("--require-thumb-pass", action="store_true", help="仅筛查 3 帧预筛通过(pass)的频道")
    sp_vis.add_argument("--include-thumb-fail", action="store_true", help="不跳过 3 帧预筛失败的频道")
    sp_vis.add_argument("--force", action="store_true", help="重新检测已有 visual_status 的频道")
    sp_vis.add_argument("--kind", default="")
    sp_vis.add_argument("--lang", default="")
    sp_vis.add_argument("--keys", default="", help="逗号分隔的 canonical_key 列表，精确指定复核频道")
    sp_vis.add_argument("--windows", type=int, default=3)
    sp_vis.add_argument("--segs-per-window", type=int, default=3)
    sp_vis.add_argument("--stop-after-clean", type=int, default=1, help="找到第 N 段 >=5s 达标段即提前结束（默认 1，传 0 扫完所有窗口）")
    sp_vis.add_argument("--no-semantic", action="store_true", help="跳过本地 SigLIP/YOLO11n-Pose 语义判定（AI插画/手持物品）")
    sp_vis.add_argument("--no-writeback", action="store_true", help="只记录 visual_status，不自动回写 state(approved/rejected)")

    sp_apply = sub.add_parser("apply-screen", help="将筛查结果 CSV/JSON 安全回写至 discovery.db（默认不覆盖已手动审批/驳回项）")
    sp_apply.add_argument("input", type=Path, help="筛查结果 CSV 或 JSON 文件路径")
    sp_apply.add_argument("--force", action="store_true", help="强制覆盖已有 approved/rejected/synced/skipped 状态")
    sp_apply.add_argument("--dry-run", action="store_true", help="仅统计预计变更，不实际写入数据库")

    sp_sem = sub.add_parser("semantic-check", help="对本地视频切片/图片目录执行静态AI插画与人物手持物品语义检测")
    sp_sem.add_argument("target", type=Path, help="本地 .mp4 视频文件或包含图片的目录")
    sp_sem.add_argument("--kind", choices=("conversation", "object_interaction"), default="object_interaction")
    sp_sem.add_argument("--duration", type=float, default=15.0, help="视频抽检时长（秒，0 表示整段）")

    sp_sync = sub.add_parser("sync", help="将已批准（中/英）和人工排除项同步到 8767")
    sp_sync.add_argument("--dry-run", action="store_true")

    sub.add_parser("stats", help="查看当前发现库统计与象限分布")
    sp_rescore = sub.add_parser("rescore", help="离线用最新规则重评频道（支持同时过滤已有 pending_review 与 3 帧结果）")
    sp_rescore.add_argument("--include-pending", action="store_true", help="同时对现有 pending_review 频道应用最新排除规则")
    sp_rescore.add_argument("--recheck-thumbs", action="store_true", help="按最新人脸出镜阈值离线重判已存的 3 帧人脸统计")

    sp_xexp = sub.add_parser("export-xlsx", help="导出纯新增且 sidx 实测通过的双表 Excel（多人对话 / 物体交互，自动去重历史导出/源表/已采切片）")
    sp_xexp.add_argument("--output", type=Path, default=None, help="输出 xlsx 路径（默认 data/exports/YYYY-MM-DD/纯新增通过_YYYYMMDD_HHMM.xlsx）")
    sp_xexp.add_argument("--exclude-xlsx", type=Path, action="append", default=[], help="要排除的旧导出/主表 xlsx（可多次传入）")
    sp_xexp.add_argument("--no-exclude-history", action="store_true", help="不自动排除 导出历史台账.csv 与 data/exports/ 下历史导出表")
    sp_xexp.add_argument("--no-update-history", action="store_true", help="本次导出不追加写入 导出历史台账.csv")
    sp_xexp.add_argument("--history-csv", type=Path, default=None, help="自定义导出历史台账 CSV 路径（默认 data/exports/导出历史台账.csv）")
    sp_xexp.add_argument("--include-review-sheets", action="store_true", help="附加边缘候选与已剔除工作表（默认仅输出通过的多人对话与物体交互双表）")
    sp_xexp.add_argument("--no-archive", action="store_true", help="不自动将同日目录中的旧导出文件移入 过程备份/")
    sp_xexp.add_argument("--no-writeback", action="store_true", help="导出通过频道后不自动将其 state 回写为 approved")
    sp_xexp.add_argument("--allow-unverified", action="store_true", help="允许导出仅过3帧预筛、未跑sidx验证的频道（默认严禁，仅导出 visual_status=pass）")
    sp_xexp.add_argument("--no-exclude-sample-clips", action="store_true")
    sp_imp = sub.add_parser("import-clips", help="将已下载切片目录的 manifest.json 写入 sample_clips 表")
    sp_imp.add_argument("manifest", type=Path, help="manifest.json 路径")
    sp_imp.add_argument("--batch-name", default="")

    sp_fscan = sub.add_parser("face-scan", help="扫描入库切片人脸到类别隔离人脸库并执行 15s/60s 配额判定")
    sp_fscan.add_argument("--batch-name", default="")
    sp_fscan.add_argument("--category", choices=("", *VALID_NAMESPACES), default="")
    sp_fscan.add_argument("--recognizer", choices=RECOGNIZERS, default=DEFAULT_RECOGNIZER)
    sp_fscan.add_argument("--sample-fps", type=float, default=4.0)
    sp_fscan.add_argument("--auto-threshold", type=float, default=0.60)
    sp_fscan.add_argument("--review-floor", type=float, default=0.35)
    sp_fscan.add_argument("--max-cluster-sec", type=float, default=15.0)
    sp_fscan.add_argument("--max-person-sec", type=float, default=60.0)
    sp_fscan.add_argument("--data-dir", type=Path, default=None)
    sp_fscan.add_argument("--reports-dir", type=Path, default=None)

    sp_fstats = sub.add_parser("face-stats", help="查看类别隔离人脸库统计与时长配额摘要")
    sp_fstats.add_argument("--category", choices=("", *VALID_NAMESPACES), default="")
    sp_fstats.add_argument("--data-dir", type=Path, default=None)

    sp_frev = sub.add_parser("face-review", help="人工复核/修正轨迹人物归属并重算配额")
    sp_frev.add_argument("--category", choices=VALID_NAMESPACES, required=True)
    sp_frev.add_argument("--track-id", required=True)
    grp_frev = sp_frev.add_mutually_exclusive_group(required=True)
    grp_frev.add_argument("--person-id", default=None)
    grp_frev.add_argument("--new-person", action="store_true")
    grp_frev.add_argument("--reset", action="store_true")
    sp_frev.add_argument("--data-dir", type=Path, default=None)

    sp_fexp = sub.add_parser("face-export", help="导出人物配额表、切片准入表与待复核队列 CSV/JSON")
    sp_fexp.add_argument("--category", choices=("", *VALID_NAMESPACES), default="")
    sp_fexp.add_argument("--data-dir", type=Path, default=None)
    sp_fexp.add_argument("--reports-dir", type=Path, default=None)
    sp_fexp.add_argument("--recompute", action="store_true")

    sp_exp = sub.add_parser("export", help="导出候选频道 CSV 或 JSON")
    sp_exp.add_argument("--format", choices=("csv", "json"), default="csv")
    sp_exp.add_argument("--output", type=Path, required=True)
    sp_exp.add_argument("--state", default="")
    sp_exp.add_argument("--spec-status", default="")
    sp_exp.add_argument("--visual-status", default="")
    sp_exp.add_argument("--include-links-db", action="store_true")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = DiscoverConfig.from_env(
        proxy=args.proxy,
        discovery_db_path=args.db_path,
        links_db_path=args.links_db,
        cookie_file=args.cookie_file,
        link_saver_url=args.link_saver_url,
        use_cookies=not args.no_cookies,
    )

    if args.command == "review":
        return run_review_server(
            cfg.discovery_db_path,
            link_saver_url=cfg.link_saver_url,
            thumbs_dir=cfg.visual_thumbs_dir,
            proxy=cfg.proxy,
            user_agent=cfg.user_agent,
            open_browser=bool(getattr(args, "open_browser", False)),
            host=args.host,
            port=args.port,
        )

    if args.command in {"face-scan", "face-stats", "face-review", "face-export"}:
        from . import face_bank_cli

        sub_argv: list[str] = []
        if getattr(args, "data_dir", None) is not None:
            sub_argv.extend(["--data-dir", str(args.data_dir)])
        if args.command == "face-scan":
            sub_argv.extend(
                [
                    "scan",
                    "--discovery-db",
                    str(cfg.discovery_db_path),
                    "--batch-name",
                    str(args.batch_name or ""),
                    "--category",
                    str(args.category or ""),
                    "--recognizer",
                    str(args.recognizer),
                    "--sample-fps",
                    str(args.sample_fps),
                    "--auto-threshold",
                    str(args.auto_threshold),
                    "--review-floor",
                    str(args.review_floor),
                    "--max-cluster-sec",
                    str(args.max_cluster_sec),
                    "--max-person-sec",
                    str(args.max_person_sec),
                ]
            )
            if args.reports_dir is not None:
                sub_argv.extend(["--reports-dir", str(args.reports_dir)])
            if args.recognizer == "intel0095" and importlib.util.find_spec("openvino") is None:
                venv_py = WORKSPACE_DIR / "face_dedup" / ".venv" / "bin" / "python"
                if venv_py.is_file():
                    proc = subprocess.run(
                        [str(venv_py), "-m", "youtube_channel_discoverer.face_bank_cli", *sub_argv],
                        cwd=str(WORKSPACE_DIR),
                    )
                    return int(proc.returncode)
        elif args.command == "face-stats":
            sub_argv.extend(["stats", "--category", str(args.category or "")])
        elif args.command == "face-review":
            sub_argv.extend(["review", "--category", str(args.category), "--track-id", str(args.track_id)])
            if args.person_id is not None:
                sub_argv.extend(["--person-id", str(args.person_id)])
            elif args.new_person:
                sub_argv.append("--new-person")
            elif args.reset:
                sub_argv.append("--reset")
        elif args.command == "face-export":
            sub_argv.extend(["export", "--category", str(args.category or "")])
            if args.reports_dir is not None:
                sub_argv.extend(["--reports-dir", str(args.reports_dir)])
            if args.recompute:
                sub_argv.append("--recompute")
        return face_bank_cli.main(sub_argv)

    with DiscoveryDB(cfg.discovery_db_path) as db:
        if args.command == "stats":
            _print_stats(db)
            return 0
        if args.command == "import-clips":
            cnt = db.import_sample_clips_manifest(args.manifest, batch_name=args.batch_name)
            print(json.dumps({"imported": cnt, "total_sample_clips": db.stats()["sample_clips"]}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "rescore":
            res = rescore_rejected_channels(
                db,
                cfg,
                include_pending=bool(args.include_pending),
                recheck_thumbs=bool(args.recheck_thumbs),
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            _print_stats(db)
            return 0
        if args.command == "apply-screen":
            import csv

            inp = Path(args.input)
            if inp.suffix.lower() == ".json":
                payload = json.loads(inp.read_text(encoding="utf-8"))
                recs = payload["items"] if isinstance(payload, dict) and "items" in payload else payload
            else:
                with inp.open("r", encoding="utf-8-sig", newline="") as fh:
                    recs = list(csv.DictReader(fh))
            res = apply_screen_decisions(db, recs, force=bool(args.force), dry_run=bool(args.dry_run))
            print(json.dumps(res, ensure_ascii=False, indent=2))
            _print_stats(db)
            return 0
        if args.command == "export-xlsx":
            now = datetime.now()
            day_dir = now.strftime("%Y-%m-%d")
            ts = now.strftime("%Y%m%d_%H%M")
            managed_output = args.output is None
            if managed_output:
                out_dir = WORKSPACE_DIR / "data" / "exports" / day_dir
                out_p = out_dir / f"纯新增通过_{ts}.xlsx"
                if out_p.exists():
                    out_p = out_dir / f"纯新增通过_{now.strftime('%Y%m%d_%H%M%S')}.xlsx"
            else:
                out_p = args.output
            out_p.parent.mkdir(parents=True, exist_ok=True)
            exports_root = None if args.no_exclude_history else (WORKSPACE_DIR / "data" / "exports")
            history_csv = None if args.no_exclude_history else (args.history_csv or (WORKSPACE_DIR / "data" / "exports" / "导出历史台账.csv"))
            res = export_channels_xlsx(
                db,
                out_p,
                exclude_xlsx_paths=list(args.exclude_xlsx or []),
                exclude_exports_dir=exports_root,
                history_csv_path=history_csv,
                append_history=not args.no_update_history,
                writeback_db=not args.no_writeback,
                exclude_source_xlsx=cfg.source_xlsx_path,
                exclude_links_db_path=cfg.links_db_path,
                exclude_sample_clips=not args.no_exclude_sample_clips,
                include_review_sheets=bool(args.include_review_sheets),
                require_visual_pass=not args.allow_unverified,
            )
            archived: list[str] = []
            if managed_output and not args.no_archive:
                backup_dir = out_p.parent / "过程备份"
                for old in sorted(out_p.parent.iterdir()):
                    if not old.is_file() or old.resolve() == out_p.resolve() or old.name == ".DS_Store":
                        continue
                    if old.suffix.lower() not in {".xlsx", ".csv"}:
                        continue
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    dst = backup_dir / old.name
                    if dst.exists():
                        dst = backup_dir / f"{old.stem}_{now.strftime('%H%M%S')}{old.suffix}"
                    old.rename(dst)
                    archived.append(old.name)
            res["archived"] = archived
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "sync":
            summary = sync_channels_to_link_saver(db, cfg.link_saver_url, dry_run=args.dry_run)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if args.command == "export":
            if args.format == "csv":
                data = export_candidates_csv_bytes(
                    db,
                    state=args.state,
                    spec_status=args.spec_status,
                    visual_status=args.visual_status,
                    exclude_links_db=not args.include_links_db,
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_bytes(data)
            else:
                export_candidates_json(
                    db,
                    args.output,
                    state=args.state,
                    spec_status=args.spec_status,
                    visual_status=args.visual_status,
                    exclude_links_db=not args.include_links_db,
                )
            print(f"[导出] 已写入 {args.output}")
            return 0

        if args.command == "semantic-check":
            import cv2
            from .semantic_qc import aggregate_semantic_results, get_default_semantic_analyzer
            from .visual_qc import YuNetDetector, analyze_local_video_visual, count_foreground_faces

            tgt = Path(args.target)
            sem = get_default_semantic_analyzer()
            det = YuNetDetector()
            if tgt.is_dir():
                imgs = []
                fboxes = []
                names = []
                for p in sorted(tgt.iterdir()):
                    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                        continue
                    im = cv2.imread(str(p))
                    if im is None:
                        continue
                    imgs.append(im)
                    names.append(p.name)
                    fboxes.append([(b.x, b.y, b.w, b.h) for b in count_foreground_faces(im, det) if b.is_foreground])
                per = sem.analyze_frames(
                    imgs,
                    face_boxes_per_frame=fboxes,
                    check_ai=True,
                    check_hand_object=(args.kind == "object_interaction"),
                )
                agg = aggregate_semantic_results(per, target_kind=args.kind, is_thumb_screen=True)
                out = {
                    "target": str(tgt),
                    "kind": args.kind,
                    "summary": agg.as_dict(),
                    "files": [{"file": nm, **fr.as_dict()} for nm, fr in zip(names, per)],
                }
            else:
                wres = analyze_local_video_visual(
                    tgt,
                    target_kind=args.kind,
                    start_sec=0.0,
                    duration_sec=args.duration,
                    detector=det,
                    semantic_analyzer=sem,
                )
                out = {
                    "target": str(tgt),
                    "kind": args.kind,
                    "duration_sec": round(wres.duration_sec, 2),
                    "cuts": len(wres.cut_times),
                    "clean_segments_count": wres.clean_segments_count,
                    "clean_seconds_total": round(wres.clean_seconds_total, 2),
                    "label": wres.best_frame_label,
                    "segments": [s.as_dict() for s in wres.uncut_segments],
                }
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0
        if args.command == "thumb-screen":
            res = run_thumb_screen(
                db,
                cfg,
                limit=args.limit,
                force=args.force,
                content_kind=args.kind,
                language=args.lang,
                max_videos=args.max_videos,
                workers=args.workers,
                only_pending_review=not args.include_rejected,
                enable_semantic=not args.no_semantic,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            _print_stats(db)
            return 0
        if args.command == "seed" and args.offline:
            seed_all(db, cfg, client=None, expand_playlists=False, seed_channel_videos=0)
            _print_stats(db)
            return 0

        if args.command == "discover":
            cfg.max_depth = args.max_depth
            cfg.max_continuations = args.continuations
            cfg.min_delay_sec = args.min_delay
            cfg.max_delay_sec = args.max_delay
        elif args.command in {"seed-curated", "search", "enrich"}:
            cfg.min_delay_sec = args.min_delay
            cfg.max_delay_sec = args.max_delay
        elif args.command == "run-batch":
            cfg.target_candidates = args.target
            cfg.max_watch_requests_per_batch = args.max_watch_requests
            cfg.max_enrich_per_batch = args.max_enrich
            cfg.min_delay_sec = args.min_delay
            cfg.max_delay_sec = args.max_delay

        with YouTubeDiscoveryClient(cfg) as client:
            if args.command == "seed":
                seed_all(db, cfg, client=client, seed_channel_videos=args.seed_videos)
            elif args.command == "seed-curated":
                res = seed_curated_channels(
                    db,
                    client,
                    cfg,
                    seed_videos=args.seed_videos,
                    content_kind=args.kind,
                    language=args.lang,
                    force=args.force,
                )
                print(json.dumps(res, ensure_ascii=False, indent=2))
            elif args.command == "search":
                from .config import KEYWORD_MATRIX

                if args.query:
                    qs = [(args.query, args.kind or "object_interaction", args.lang or "zh")]
                elif args.kind or args.lang:
                    qs = []
                    for k, by_lang in KEYWORD_MATRIX.items():
                        if args.kind and k != args.kind:
                            continue
                        for lg, qlist in by_lang.items():
                            if args.lang and lg != args.lang:
                                continue
                            for q in qlist:
                                qs.append((q, k, lg))
                else:
                    qs = None
                res = run_keyword_search(db, client, cfg, queries=qs, limit_per_query=args.limit, force=args.force)
                print(json.dumps(res, ensure_ascii=False, indent=2))
            elif args.command == "discover":
                res = run_discover(db, client, cfg, max_videos=args.max_videos, content_kind=args.kind, language=args.lang)
                print(json.dumps(res, ensure_ascii=False, indent=2))
            elif args.command == "enrich":
                res = run_enrich(
                    db,
                    client,
                    cfg,
                    limit=args.limit,
                    probe_specs=not args.no_probe_specs,
                    content_kind=args.kind,
                    language=args.lang,
                )
                print(json.dumps(res, ensure_ascii=False, indent=2))
            elif args.command == "visual-check":
                key_list = [k.strip() for k in str(args.keys or "").split(",") if k.strip()] or None
                res = run_visual_check(
                    db,
                    client,
                    cfg,
                    limit=args.limit,
                    only_spec_pass=not args.all_enriched,
                    skip_thumb_fail=not args.include_thumb_fail,
                    require_thumb_pass=args.require_thumb_pass,
                    force=args.force,
                    content_kind=args.kind,
                    language=args.lang,
                    keys=key_list,
                    num_windows=args.windows,
                    segs_per_window=args.segs_per_window,
                    stop_after_clean=args.stop_after_clean,
                    enable_semantic=not args.no_semantic,
                    auto_update_state=not args.no_writeback,
                )
                print(json.dumps(res, ensure_ascii=False, indent=2))
            elif args.command == "run-batch":
                summary = run_batch(db, client, cfg, target=args.target)
                print(json.dumps(summary, ensure_ascii=False, indent=2))
                return 2 if summary.get("circuit_broken") else 0
            _print_stats(db)
    return 0
