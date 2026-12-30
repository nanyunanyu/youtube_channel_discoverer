from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from youtube_channel_discoverer.db import DiscoveryDB
from youtube_channel_discoverer.sync_client import (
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

    prior_xlsx = tmp_path / "prior.xlsx"
    pwb = openpyxl.Workbook()
    pws = pwb.active
    pws.title = "工作表1"
    pws.append(["类型", "链接", "备注"])
    pws.append(["多人对话频道", "https://www.youtube.com/@oldconv/videos", ""])
    pwb.save(prior_xlsx)

    with DiscoveryDB(tmp_path / "d.db") as db:
        db.upsert_channel(channel_id="UCOLD000000000000001", handle="oldconv", title="Old Conv")
        db.save_channel_enrichment("UCOLD000000000000001", content_kind_guess="conversation", language_guess="en", relevance_score=80, passed_tier1=True)
        db.save_channel_thumb_screen("UCOLD000000000000001", status="pass", note="ok")

        db.upsert_channel(channel_id="UCNEW000000000000001", handle="newgun", title="New Gun Review")
        db.save_channel_enrichment("UCNEW000000000000001", content_kind_guess="object_interaction", language_guess="en", relevance_score=90, passed_tier1=True)
        db.save_channel_thumb_screen("UCNEW000000000000001", status="pass", note="ok")

        out_xlsx = tmp_path / "out.xlsx"
        res = export_channels_xlsx(db, out_xlsx, exclude_xlsx_paths=[prior_xlsx])
        assert res["skipped_prior"] == 1
        assert res["sheet1"] == 1

        wb = openpyxl.load_workbook(out_xlsx)
        assert wb.sheetnames == ["工作表1", "边缘候选", "已剔除(动画分屏PPT口播涉政等)"]
        ws = wb["工作表1"]
        assert ws["A2"].value == "物体交互频道"
        assert ws["B2"].value == "https://www.youtube.com/@newgun/videos"
        assert "枪械把玩" in str(ws["C2"].value)
