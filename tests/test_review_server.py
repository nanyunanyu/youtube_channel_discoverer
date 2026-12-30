from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from youtube_channel_discoverer.db import DiscoveryDB
from youtube_channel_discoverer.review_server import make_review_handler


def _seed_review_db(db: DiscoveryDB) -> None:
    # 1. Visual pass channel (priority)
    db.upsert_channel(channel_id="UCVISPASS00000000001", handle="vispass", title="Visual Pass Conv")
    db.save_channel_enrichment(
        "UCVISPASS00000000001",
        title="Visual Pass Conv",
        channel_id="UCVISPASS00000000001",
        handle="vispass",
        sample_videos=[{"video_id": "vidPass0001", "title": "Studio Chat Ep 1", "duration_sec": 600}],
        content_kind_guess="conversation",
        language_guess="zh",
        relevance_score=85.0,
        passed_tier1=True,
    )
    db.save_channel_spec_probe("UCVISPASS00000000001", spec_check_status="pass", max_height=1080, max_fps=30.0, has_audio=True)
    db.save_channel_visual(
        "UCVISPASS00000000001",
        visual_status="pass",
        visual_score=96.0,
        clean_segments_count=2,
        clean_seconds_total=24.0,
        details=[{"video_id": "vidPass0001", "offset_sec": 120.0, "dur_sec": 18.0, "cuts": 0, "clean_cnt": 1, "clean_sec": 18.0}],
        thumbs=["UCVISPASS00000000001/w1_vidPass0001.jpg"],
        note="视觉通过",
    )

    # 2. Thumb pass without spec probe (also priority!)
    db.upsert_channel(channel_id="UCTHMPASS00000000002", handle="thmpass", title="Thumb Pass Obj")
    db.save_channel_enrichment(
        "UCTHMPASS00000000002",
        title="Thumb Pass Obj",
        channel_id="UCTHMPASS00000000002",
        handle="thmpass",
        sample_videos=[{"video_id": "vidThmb0002", "title": "Chef Cooking", "duration_sec": 480}],
        content_kind_guess="object_interaction",
        language_guess="en",
        relevance_score=80.0,
        passed_tier1=True,
    )
    db.save_channel_thumb_screen(
        "UCTHMPASS00000000002",
        status="pass",
        face_summary={"frames": 3, "per_video": {"vidThmb0002": [1, 1, 1]}},
        note="3帧预筛通过(=1人 3/3帧)",
    )

    # 3. Borderline channel
    db.upsert_channel(channel_id="UCBDRLINE00000000003", handle="borderline", title="Borderline Channel")
    db.save_channel_enrichment(
        "UCBDRLINE00000000003",
        title="Borderline Channel",
        channel_id="UCBDRLINE00000000003",
        handle="borderline",
        sample_videos=[{"video_id": "vidBdr00003", "title": "Maybe Good", "duration_sec": 400}],
        content_kind_guess="conversation",
        language_guess="en",
        relevance_score=70.0,
        passed_tier1=True,
    )
    db.save_channel_thumb_screen("UCBDRLINE00000000003", status="borderline", note="边缘")

    # 4. Thumb fail channel
    db.upsert_channel(channel_id="UCTHMFAIL00000000004", handle="thmfail", title="Thumb Fail POV")
    db.save_channel_enrichment(
        "UCTHMFAIL00000000004",
        title="Thumb Fail POV",
        channel_id="UCTHMFAIL00000000004",
        handle="thmfail",
        sample_videos=[{"video_id": "vidFail0004", "title": "POV Hands Only", "duration_sec": 300}],
        content_kind_guess="object_interaction",
        language_guess="en",
        relevance_score=75.0,
        passed_tier1=True,
    )
    db.save_channel_thumb_screen("UCTHMFAIL00000000004", status="fail", note="pov_no_face")

    # 5. Seed channel already in links.db
    db.upsert_channel(
        channel_id="UCLINKSDB00000000005",
        handle="inlinksdb",
        title="LinksDB Seed",
        in_links_db=True,
        links_db_status="saved",
        state_if_new="synced",
    )


def test_quality_tiers_stats_and_review_workbench_endpoints(tmp_path: Path):
    fetch_calls: list[tuple[str, str]] = []
    fake_jpeg = b"\xff\xd8\xff\xe0" + (b"\x00" * 300) + b"\xff\xd9"

    def fake_fetcher(video_id: str, slot: str) -> bytes | None:
        fetch_calls.append((video_id, slot))
        if video_id == "vidThmb0002" and slot == "hq1":
            return fake_jpeg
        return None

    with DiscoveryDB(tmp_path / "review.db") as db:
        _seed_review_db(db)

        stats = db.stats()
        assert stats["channels"]["pending_review_discovered"] == 4
        assert stats["channels"]["priority_pending"] == 2
        assert stats["channels"]["borderline_pending"] == 1
        assert stats["channels"]["visual_pass_pending"] == 1

        srv = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_review_handler(
                db,
                link_saver_url="http://127.0.0.1:1",
                yt_thumb_cache_dir=tmp_path / "yt_cache",
                thumb_fetcher=fake_fetcher,
            ),
        )
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            # Home page renders
            with urlopen(f"{base}/") as resp:
                html = resp.read().decode("utf-8")
            assert "YouTube 频道视觉快筛与复核台" in html
            assert "逐条快筛" in html

            # Priority tier returns visual_pass first, then thumb_pass (even when spec_check_status=unknown!)
            with urlopen(f"{base}/api/candidates?state=pending_review&quality_tier=priority") as resp:
                data = json.loads(resp.read().decode("utf-8"))
            assert data["total"] == 2
            keys = [it["canonical_key"] for it in data["items"]]
            assert keys == ["UCVISPASS00000000001", "UCTHMPASS00000000002"]
            assert data["items"][0]["visual_windows"][0]["offset_sec"] == 120.0
            assert data["items"][1]["thumb_face_summary"]["per_video"]["vidThmb0002"] == [1, 1, 1]

            # Borderline and thumb_status filters
            with urlopen(f"{base}/api/candidates?state=pending_review&quality_tier=borderline") as resp:
                bdata = json.loads(resp.read().decode("utf-8"))
            assert [it["canonical_key"] for it in bdata["items"]] == ["UCBDRLINE00000000003"]

            with urlopen(f"{base}/api/candidates?state=pending_review&thumb_status=fail") as resp:
                fdata = json.loads(resp.read().decode("utf-8"))
            assert [it["canonical_key"] for it in fdata["items"]] == ["UCTHMFAIL00000000004"]

            # Source filter for links_db
            with urlopen(f"{base}/api/candidates?source=links_db") as resp:
                ldata = json.loads(resp.read().decode("utf-8"))
            assert [it["canonical_key"] for it in ldata["items"]] == ["UCLINKSDB00000000005"]

            # YouTube thumbnail proxy caches on disk
            with urlopen(f"{base}/yt-thumb/vidThmb0002/hq1.jpg") as resp:
                assert resp.read() == fake_jpeg
            with urlopen(f"{base}/yt-thumb/vidThmb0002/hq1.jpg") as resp:
                assert resp.read() == fake_jpeg
            assert len(fetch_calls) == 1
            assert (tmp_path / "yt_cache" / "vidThmb0002_hq1.jpg").is_file()

            # Path traversal / invalid slot rejected
            with pytest.raises(HTTPError) as exc_info:
                urlopen(f"{base}/yt-thumb/vidThmb0002/evil.jpg")
            assert exc_info.value.code == 404
            with pytest.raises(HTTPError) as exc_info2:
                urlopen(f"{base}/yt-thumb/bad_id/hq1.jpg")
            assert exc_info2.value.code == 404

            # Update metadata in place without changing state
            req_meta = Request(
                f"{base}/api/review",
                data=json.dumps(
                    {
                        "keys": ["UCTHMPASS00000000002"],
                        "action": "update_meta",
                        "overrides": {"UCTHMPASS00000000002": {"content_kind": "conversation", "language": "zh"}},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_meta) as resp:
                res_meta = json.loads(resp.read().decode("utf-8"))
            assert res_meta["updated"] == 1
            updated_row = db.find_channel(canonical_key="UCTHMPASS00000000002")
            assert updated_row is not None
            assert updated_row["state"] == "pending_review"
            assert updated_row["content_kind_guess"] == "conversation"
            assert updated_row["language_guess"] == "zh"

            # Reject with custom reason & verify previous snapshot returned for undo
            req_rej = Request(
                f"{base}/api/review",
                data=json.dumps(
                    {
                        "keys": ["UCTHMPASS00000000002"],
                        "action": "reject",
                        "reject_reason": "人工排除: 无人脸/纯手",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_rej) as resp:
                res_rej = json.loads(resp.read().decode("utf-8"))
            assert res_rej["updated"] == 1
            prev = res_rej["previous"]["UCTHMPASS00000000002"]
            assert prev["state"] == "pending_review"
            rej_row = db.find_channel(canonical_key="UCTHMPASS00000000002")
            assert rej_row is not None
            assert rej_row["state"] == "rejected"
            assert rej_row["reject_reason"] == "人工排除: 无人脸/纯手"

            # Undo via restore action
            req_undo = Request(
                f"{base}/api/review",
                data=json.dumps(
                    {
                        "keys": ["UCTHMPASS00000000002"],
                        "action": "restore",
                        "overrides": {"UCTHMPASS00000000002": prev},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_undo) as resp:
                res_undo = json.loads(resp.read().decode("utf-8"))
            assert res_undo["updated"] == 1
            restored = db.find_channel(canonical_key="UCTHMPASS00000000002")
            assert restored is not None
            assert restored["state"] == "pending_review"
            assert restored["reject_reason"] == ""

            # CSV export respects quality_tier filter
            with urlopen(f"{base}/api/export.csv?state=pending_review&quality_tier=priority") as resp:
                csv_text = resp.read().decode("utf-8-sig")
            assert "Visual Pass Conv" in csv_text
            assert "Thumb Pass Obj" in csv_text
            assert "Thumb Fail POV" not in csv_text
        finally:
            srv.shutdown()
            srv.server_close()
