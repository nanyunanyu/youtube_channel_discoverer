from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from youtube_channel_discoverer.db import DiscoveryDB
from youtube_channel_discoverer.sync_client import (
    apply_screen_decisions,
    export_candidates_csv_bytes,
    export_channels_xlsx,
    load_links_db_records,
    sync_channels_to_link_saver,
)
from youtube_link_saver.db import LinkDB
from youtube_link_saver.models import save_request_from_payload


def test_read_only_links_db_and_http_sync(tmp_path: Path):
    links_path = tmp_path / "links.db"
    with LinkDB(links_path) as ldb:
        ldb.upsert(
            save_request_from_payload(
                {
                    "url": "https://www.youtube.com/@seedchan",
                    "title": "Seed Chan",
                    "content_kind": "conversation",
                    "language": "en",
                    "status": "saved",
                }
            )
        )
    recs = load_links_db_records(links_path)
    assert len(recs) == 1
    assert recs[0]["resource_id"] == "@seedchan"

    received: list[dict] = []

    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            if self.path == "/health":
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            received.append(json.loads(self.rfile.read(length).decode("utf-8")))
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with DiscoveryDB(tmp_path / "d.db") as db:
            db.upsert_channel(channel_id="UCaaaaaaaaaaaaaaaaaa", handle="enconv", title="EN Conv")
            db.save_channel_enrichment(
                "UCaaaaaaaaaaaaaaaaaa",
                content_kind_guess="conversation",
                language_guess="en",
                relevance_score=80,
                passed_tier1=True,
            )
            db.set_channel_review("UCaaaaaaaaaaaaaaaaaa", state="approved")

            db.upsert_channel(channel_id="UCbbbbbbbbbbbbbbbbbb", handle="jaobj", title="JA Obj")
            db.save_channel_enrichment(
                "UCbbbbbbbbbbbbbbbbbb",
                content_kind_guess="object_interaction",
                language_guess="ja",
                relevance_score=75,
                passed_tier1=True,
            )
            db.set_channel_review("UCbbbbbbbbbbbbbbbbbb", state="approved")

            db.upsert_channel(channel_id="UCcccccccccccccccccc", handle="badchan", title="Bad Chan")
            db.set_channel_review("UCcccccccccccccccccc", state="rejected", reject_reason="人工排除")

            summary = sync_channels_to_link_saver(db, base)
            assert summary["saved_synced"] == 1
            assert summary["excluded_synced"] == 1
            assert summary["skipped_unsupported_lang"] == 1
            assert len(received) == 2
            assert {r["status"] for r in received} == {"saved", "excluded"}

            csv_text = export_candidates_csv_bytes(db).decode("utf-8-sig")
            assert "EN Conv" in csv_text
            assert "JA Obj" in csv_text
    finally:
        srv.shutdown()
        srv.server_close()


def test_export_channels_xlsx_deduplicates_prior_exports(tmp_path: Path):
    import openpyxl

    exports_dir = tmp_path / "exports"
    (exports_dir / "2026-12-30" / "过程备份").mkdir(parents=True)
    prior_xlsx = tmp_path / "prior.xlsx"
    pwb = openpyxl.Workbook()
    pws = pwb.active
    pws.title = "多人对话"
    pws.append(["类型", "链接", "备注"])
    pws.append(["多人对话频道", "https://www.youtube.com/@oldconv/videos", ""])
    pws.append(["多人对话频道", "https://www.youtube.com/@%E5%90%AC%E5%85%B6%E8%A8%80", ""])
    pwb.save(prior_xlsx)

    hist_xlsx = exports_dir / "2026-12-30" / "过程备份" / "old.xlsx"
    hwb = openpyxl.Workbook()
    hws = hwb.active
    hws.append(["类型", "链接", "备注"])
    hws.append(["物体交互频道", "https://www.youtube.com/@histobj/videos", ""])
    hwb.save(hist_xlsx)

    with DiscoveryDB(tmp_path / "d.db") as db:
        db.upsert_channel(channel_id="UCOLD000000000000001", handle="oldconv", title="Old Conv")
        db.save_channel_enrichment("UCOLD000000000000001", content_kind_guess="conversation", language_guess="en", relevance_score=80, passed_tier1=True)
        db.save_channel_thumb_screen("UCOLD000000000000001", status="pass", note="ok")

        db.upsert_channel(channel_id="UCENC000000000000001", handle="听其言", title="听其言")
        db.save_channel_enrichment("UCENC000000000000001", content_kind_guess="conversation", language_guess="zh", relevance_score=85, passed_tier1=True)
        db.save_channel_thumb_screen("UCENC000000000000001", status="pass", note="ok")

        db.upsert_channel(channel_id="UCHIST00000000000001", handle="histobj", title="Hist Obj")
        db.save_channel_enrichment("UCHIST00000000000001", content_kind_guess="object_interaction", language_guess="en", relevance_score=70, passed_tier1=True)
        db.save_channel_thumb_screen("UCHIST00000000000001", status="pass", note="ok")

        db.upsert_channel(channel_id="UCNEWCONV00000000001", handle="newconv", title="New Duo Podcast")
        db.save_channel_enrichment("UCNEWCONV00000000001", content_kind_guess="conversation", language_guess="en", relevance_score=88, passed_tier1=True)
        db.save_channel_thumb_screen("UCNEWCONV00000000001", status="pass", note="固定多人主持")
        db.conn.execute("UPDATE channels SET visual_status='pass' WHERE channel_id='UCNEWCONV00000000001'")

        db.upsert_channel(channel_id="UCNEW000000000000001", handle="newgun", title="New Gun Review")
        db.save_channel_enrichment("UCNEW000000000000001", content_kind_guess="object_interaction", language_guess="en", relevance_score=90, passed_tier1=True)
        db.save_channel_thumb_screen("UCNEW000000000000001", status="pass", note="ok")
        db.conn.execute("UPDATE channels SET visual_status='pass' WHERE channel_id='UCNEW000000000000001'")

        # Unverified channel (only 3-frame thumb pass, visual_status='unknown') MUST be blocked by default!
        db.upsert_channel(channel_id="UCUNVER0000000000001", handle="unvervlog", title="Solo Outdoor Vlog")
        db.save_channel_enrichment("UCUNVER0000000000001", content_kind_guess="conversation", language_guess="en", relevance_score=92, passed_tier1=True)
        db.save_channel_thumb_screen("UCUNVER0000000000001", status="pass", note="3帧预筛通过")
        db.conn.commit()

        out_xlsx = exports_dir / "2026-12-31" / "纯新增通过_20261231_1500.xlsx"
        res = export_channels_xlsx(
            db,
            out_xlsx,
            exclude_xlsx_paths=[prior_xlsx],
            exclude_exports_dir=exports_dir,
        )
        assert res["skipped_prior"] == 3
        assert res["skipped_unverified"] == 1
        assert res["conversation"] == 1
        assert res["object_interaction"] == 1
        assert res["sheet1"] == 2

        wb = openpyxl.load_workbook(out_xlsx)
        assert wb.sheetnames == ["多人对话", "物体交互"]
        ws_c = wb["多人对话"]
        assert ws_c["A2"].value == "多人对话频道"
        assert ws_c["B2"].value == "https://www.youtube.com/@newconv/videos"
        assert ws_c["C2"].value == "固定多人主持"
        ws_o = wb["物体交互"]
        assert ws_o["A2"].value == "物体交互频道"
        assert ws_o["B2"].value == "https://www.youtube.com/@newgun/videos"
        assert "枪械把玩" in str(ws_o["C2"].value)

        out_review = tmp_path / "review.xlsx"
        r_rev = export_channels_xlsx(db, out_review, exclude_xlsx_paths=[prior_xlsx], include_review_sheets=True)
        # Both unvervlog and histobj (when exclude_exports_dir is omitted) lack visual_status='pass'
        assert r_rev["skipped_unverified"] == 2
        wb_r = openpyxl.load_workbook(out_review)
        assert wb_r.sheetnames == ["多人对话", "物体交互", "边缘候选", "已剔除(动画分屏PPT口播涉政等)"]
        assert wb_r["边缘候选"]["B2"].value == "https://www.youtube.com/@unvervlog/videos"

        # Opt-in allow unverified explicitly exports unvervlog (newconv/newgun are now skipped via out_xlsx in exports_dir)
        r_unv = export_channels_xlsx(db, tmp_path / "unv.xlsx", exclude_xlsx_paths=[prior_xlsx], exclude_exports_dir=exports_dir, require_visual_pass=False)
        assert r_unv["skipped_unverified"] == 0
        assert r_unv["conversation"] == 1
        assert r_unv["object_interaction"] == 0
        wb_u = openpyxl.load_workbook(tmp_path / "unv.xlsx")
        assert wb_u["多人对话"]["B2"].value == "https://www.youtube.com/@unvervlog/videos"


def test_export_channels_xlsx_history_ledger_prevents_reexport(tmp_path: Path):
    ledger = tmp_path / "导出历史台账.csv"
    with DiscoveryDB(tmp_path / "d2.db") as db:
        db.upsert_channel(channel_id="UCLEDGER000000000001", handle="ledch", title="Ledger Ch")
        db.save_channel_enrichment("UCLEDGER000000000001", content_kind_guess="conversation", language_guess="en", relevance_score=80, passed_tier1=True)
        db.save_channel_thumb_screen("UCLEDGER000000000001", status="pass", note="ok")
        db.conn.execute("UPDATE channels SET visual_status='pass' WHERE channel_id='UCLEDGER000000000001'")
        db.conn.commit()

        r1 = export_channels_xlsx(db, tmp_path / "run1.xlsx", history_csv_path=ledger, append_history=True)
        assert r1["conversation"] == 1
        assert r1["history_added"] == 1
        assert ledger.is_file()

        # Second export without exclude_xlsx_paths/exclude_exports_dir skips via ledger alone
        r2 = export_channels_xlsx(db, tmp_path / "run2.xlsx", history_csv_path=ledger, append_history=True)
        assert r2["skipped_prior"] == 1
        assert r2["conversation"] == 0
        assert r2["history_added"] == 0


def test_apply_screen_decisions_preserves_manual_states(tmp_path: Path):
    with DiscoveryDB(tmp_path / "wb.db") as db:
        db.upsert_channel(channel_id="UCMAN000000000000001", handle="man", title="Manual")
        db.set_channel_review("UCMAN000000000000001", state="approved", reject_reason="")
        db.upsert_channel(channel_id="UCPASS00000000000001", handle="p1", title="Pass")
        db.set_channel_review("UCPASS00000000000001", state="pending_review")
        db.upsert_channel(channel_id="UCFAIL00000000000001", handle="f1", title="Fail")
        db.set_channel_review("UCFAIL00000000000001", state="pending_review")

        res = apply_screen_decisions(
            db,
            [
                {"channel_id": "UCMAN000000000000001", "最终结论": "已剔除", "sidx详情": "should not override"},
                {"channel_id": "UCPASS00000000000001", "最终结论": "通过", "sidx结果": "≥5s达标", "sidx详情": "ok", "规格": "1080p@30+音轨"},
                {"channel_id": "UCFAIL00000000000001", "最终结论": "已剔除", "sidx结果": "未测(初筛剔除)", "sidx详情": "多人干扰"},
            ],
        )
        assert res["skipped_manual"] == 1
        assert res["approved"] == 1
        assert res["rejected"] == 1
        assert db.find_channel(channel_id="UCMAN000000000000001")["state"] == "approved"
        assert db.find_channel(channel_id="UCPASS00000000000001")["state"] == "approved"
        assert db.find_channel(channel_id="UCFAIL00000000000001")["state"] == "rejected"
