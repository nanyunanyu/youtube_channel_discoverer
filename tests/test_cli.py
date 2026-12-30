from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from youtube_channel_discoverer.db import DiscoveryDB
from youtube_channel_discoverer.review_server import make_review_handler
from youtube_channel_discoverer.runner import run_discover, run_enrich
from youtube_channel_discoverer.config import DiscoverConfig
from youtube_channel_discoverer.youtube_client import (
    ChannelListing,
    RelatedVideo,
    SpecProbeResult,
    WatchRelatedResult,
)


class _FakeClient:
    def fetch_watch_related(self, video_id: str) -> WatchRelatedResult:
        return WatchRelatedResult(
            video_id=video_id,
            owner_channel_id="UCSEED00000000000001",
            owner_handle="seed",
            owner_title="Seed",
            related=[
                # Self-loop should be ignored
                RelatedVideo(video_id="self0000001", channel_id="UCSEED00000000000001", channel_handle="seed", title="Self"),
                # Genuine new channel
                RelatedVideo(
                    video_id="newvid00001",
                    channel_id="UCNEWW00000000000001",
                    channel_handle="newconv",
                    channel_title="New Conv",
                    title="Studio Podcast Ep 1",
                    duration_sec=600,
                ),
            ],
        )

    def list_channel_videos(self, _url: str, limit: int = 25) -> ChannelListing:
        return ChannelListing(
            channel_id="UCNEWW00000000000001",
            handle="newconv",
            title="New Conv",
            subscriber_count=12000,
            video_count_est=30,
            videos=[
                {"video_id": "newvid00001", "title": "Studio Interview: Friends in Tokyo", "duration_sec": 600},
                {"video_id": "newvid00002", "title": "Roundtable Podcast Ep 2", "duration_sec": 900},
                {"video_id": "newvid00003", "title": "Sit down conversation with guest about travel", "duration_sec": 540},
                {"video_id": "newvid00004", "title": "Couple Q&A conversation", "duration_sec": 480},
            ],
        )

    def probe_video_spec(self, video_id: str) -> SpecProbeResult:
        return SpecProbeResult(video_id, True, "pass", max_height=1080, max_fps=30.0, has_audio=True, detail="1920x1080@30fps + audio")


def test_discover_enrich_and_review_server(tmp_path: Path):
    cfg = DiscoverConfig(discovery_db_path=tmp_path / "d.db")
    fake = _FakeClient()
    with DiscoveryDB(cfg.discovery_db_path) as db:
        db.upsert_channel(
            channel_id="UCSEED00000000000001",
            handle="seed",
            title="Seed",
            is_seed=True,
            in_links_db=True,
            links_db_status="saved",
            state_if_new="synced",
        )
        db.enqueue_video(
            video_id="seedvid0001",
            channel_key="UCSEED00000000000001",
            content_kind_hint="conversation",
            language_hint="en",
            depth=0,
            priority=50,
        )
        dr = run_discover(db, fake, cfg, max_videos=5)  # type: ignore[arg-type]
        assert dr["videos_expanded"] == 2
        assert dr["new_channels"] == 1

        er = run_enrich(db, fake, cfg, limit=10, probe_specs=True)  # type: ignore[arg-type]
        assert er["tier1_pass"] == 1
        assert er["spec_pass"] == 1

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_review_handler(db, link_saver_url="http://127.0.0.1:1"))
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with urlopen(f"{base}/api/candidates?state=pending_review&spec_status=pass") as resp:
                data = json.loads(resp.read().decode("utf-8"))
            assert data["total"] == 1
            key = data["items"][0]["canonical_key"]

            req = Request(
                f"{base}/api/review",
                data=json.dumps({"keys": [key], "action": "approve"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            assert res["updated"] == 1
            assert db.stats()["channels"]["approved"] == 1
        finally:
            srv.shutdown()
            srv.server_close()
