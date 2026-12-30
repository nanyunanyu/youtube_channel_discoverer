"""Standalone CLI for category-isolated face banks (zero requests dependency; works in face_dedup/.venv)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from . import PACKAGE_DIR
from .face_bank_db import VALID_NAMESPACES, FaceBankDB, default_face_bank_path
from .face_bank_engine import (
    FaceBankPolicy,
    export_bank_reports,
    resolve_and_admit,
    review_track,
    scan_from_discovery_db,
)
from .face_bank_extract import DEFAULT_RECOGNIZER, RECOGNIZERS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="类别隔离人脸库扫描、时长配额校验与复核工具")
    p.add_argument("--data-dir", type=Path, default=None, help="数据目录（默认 youtube_channel_discoverer/data）")
    sub = p.add_subparsers(dest="command", required=True)

    sp_scan = sub.add_parser("scan", help="扫描 discovery.db 中 sample_clips 到独立类别的人脸库")
    sp_scan.add_argument("--discovery-db", type=Path, default=None, help="discovery.db 路径")
    sp_scan.add_argument("--batch-name", default="", help="仅扫描指定批次（如 sample_clips_30）")
    sp_scan.add_argument("--category", choices=("", *VALID_NAMESPACES), default="")
    sp_scan.add_argument("--recognizer", choices=RECOGNIZERS, default=DEFAULT_RECOGNIZER)
    sp_scan.add_argument("--sample-fps", type=float, default=4.0)
    sp_scan.add_argument("--auto-threshold", type=float, default=0.60)
    sp_scan.add_argument("--review-floor", type=float, default=0.35)
    sp_scan.add_argument("--max-cluster-sec", type=float, default=15.0)
    sp_scan.add_argument("--max-person-sec", type=float, default=60.0)
    sp_scan.add_argument("--reports-dir", type=Path, default=None)

    sp_stats = sub.add_parser("stats", help="查看隔离人脸库统计")
    sp_stats.add_argument("--category", choices=("", *VALID_NAMESPACES), default="")

    sp_rev = sub.add_parser("review", help="人工复核/修正轨迹人物归属并重算配额账本")
    sp_rev.add_argument("--category", choices=VALID_NAMESPACES, required=True)
    sp_rev.add_argument("--track-id", required=True)
    grp = sp_rev.add_mutually_exclusive_group(required=True)
    grp.add_argument("--person-id", default=None, help="归入已有 person_id（仅限同类别隔离库）")
    grp.add_argument("--new-person", action="store_true", help="新建独立 person_id")
    grp.add_argument("--reset", action="store_true", help="撤销人工/自动归属并重算")

    sp_exp = sub.add_parser("export", help="导出人物配额表、切片准入表与待复核队列 CSV/JSON")
    sp_exp.add_argument("--category", choices=("", *VALID_NAMESPACES), default="")
    sp_exp.add_argument("--reports-dir", type=Path, default=None)
    sp_exp.add_argument("--recompute", action="store_true", help="导出前先重算配额账本")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    base_data = args.data_dir if args.data_dir is not None else (PACKAGE_DIR / "data")

    if args.command == "scan":
        pol = FaceBankPolicy(
            auto_threshold=args.auto_threshold,
            review_floor=args.review_floor,
            max_cluster_sec=args.max_cluster_sec,
            max_person_sec=args.max_person_sec,
        )
        res = scan_from_discovery_db(
            discovery_db_path=args.discovery_db,
            batch_name=args.batch_name,
            category=args.category,
            recognizer=args.recognizer,
            sample_fps=args.sample_fps,
            policy=pol,
            data_dir=base_data,
            reports_root=args.reports_dir,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "stats":
        namespaces = [args.category] if args.category else list(VALID_NAMESPACES)
        out: dict[str, object] = {}
        for ns in namespaces:
            p = default_face_bank_path(ns, data_dir=base_data)
            if not p.is_file():
                out[ns] = {"exists": False, "db_path": str(p)}
                continue
            with FaceBankDB(p, ns) as bank:
                out[ns] = bank.stats()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "review":
        p = default_face_bank_path(args.category, data_dir=base_data)
        with FaceBankDB(p, args.category) as bank:
            stats = review_track(
                bank,
                args.track_id,
                person_id=args.person_id,
                new_person=args.new_person,
                reset=args.reset,
            )
            rep_dir = base_data / "face_bank_reports" / args.category
            reports = export_bank_reports(bank, rep_dir)
        print(json.dumps({"stats": stats, "reports": {k: str(v) for k, v in reports.items()}}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "export":
        namespaces = [args.category] if args.category else list(VALID_NAMESPACES)
        rep_root = args.reports_dir if args.reports_dir is not None else (base_data / "face_bank_reports")
        out = {}
        for ns in namespaces:
            p = default_face_bank_path(ns, data_dir=base_data)
            if not p.is_file():
                out[ns] = {"exists": False, "db_path": str(p)}
                continue
            with FaceBankDB(p, ns) as bank:
                if args.recompute:
                    resolve_and_admit(bank)
                reports = export_bank_reports(bank, rep_root / ns)
                out[ns] = {"stats": bank.stats(), "reports": {k: str(v) for k, v in reports.items()}}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
