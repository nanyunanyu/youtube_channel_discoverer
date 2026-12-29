from __future__ import annotations

from pathlib import Path

from youtube_channel_discoverer.db import DiscoveryDB


def test_channel_handle_upgrades_and_merges_edges(tmp_path: Path):
    with DiscoveryDB(tmp_path / "d.db") as db:
        ch1, created = db.upsert_channel(handle="WorldFriends77", title="World Friends", depth=1)
        assert created is True
        assert ch1["canonical_key"] == "@worldfriends77"

        db.enqueue_video(video_id="vid_a111111", channel_key="@worldfriends77", depth=1, priority=10)
        db.add_edge(
            from_video_id="seed_000001",
            from_channel_key="UCSEED00000000000001",
            to_video_id="vid_a111111",
            to_channel_key="@worldfriends77",
            rank=0,
        )

        # Now discover the same channel with UC ID
        ch2, created2 = db.upsert_channel(channel_id="UC7QteRlErpm27bkZ6izFwKg", handle="worldfriends77", depth=0)
        assert created2 is False
        assert ch2["id"] == ch1["id"]
        assert ch2["canonical_key"] == "UC7QteRlErpm27bkZ6izFwKg"
        assert ch2["min_depth"] == 0

        # Add second distinct recommending source -> co-occurrence count becomes 2
        db.add_edge(
            from_video_id="seed_000002",
            from_channel_key="UCSEED00000000000002",
            to_video_id="vid_b222222",
            to_channel_key="UC7QteRlErpm27bkZ6izFwKg",
            rank=1,
        )
        found = db.find_channel(channel_id="UC7QteRlErpm27bkZ6izFwKg")
        assert found is not None
        assert found["discovered_from_count"] == 2
        assert db.count_channels() == 1


def test_next_pending_video_respects_per_channel_cap_and_excluded(tmp_path: Path):
    with DiscoveryDB(tmp_path / "d.db") as db:
        db.upsert_channel(channel_id="UC111111111111111111", title="Active")
        db.upsert_channel(
            channel_id="UC222222222222222222",
            title="Excluded",
            links_db_status="excluded",
            in_links_db=True,
            state_if_new="rejected",
        )
        db.enqueue_video(video_id="exc00000001", channel_key="UC222222222222222222", priority=999, depth=0)
        db.enqueue_video(video_id="act00000001", channel_key="UC111111111111111111", priority=50, depth=0)
        db.enqueue_video(video_id="act00000002", channel_key="UC111111111111111111", priority=40, depth=0)

        first = db.next_pending_video(max_depth=3, max_videos_per_channel=1)
        assert first is not None and first["video_id"] == "act00000001"
        db.mark_video_done("act00000001", channel_key="UC111111111111111111", related_count=20, new_channels_found=5)

        # Should stop picking UC1111... once videos_expanded_count reaches 1
        second = db.next_pending_video(max_depth=3, max_videos_per_channel=1)
        assert second is None
