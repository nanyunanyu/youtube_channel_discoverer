from __future__ import annotations

from pathlib import Path

from youtube_channel_discoverer.db import DiscoveryDB
from youtube_channel_discoverer.thumb_screen import evaluate_thumb_counts


def test_evaluate_thumb_counts_conversation():
    st, note = evaluate_thumb_counts([2, 2, 3, 1, 2, 2], "conversation")
    assert st == "pass"
    assert "≥2人" in note

    st2, note2 = evaluate_thumb_counts([1, 1, 1, 1, 0, 1], "conversation")
    assert st2 == "fail"
    assert "0/6" in note2

    st3, _ = evaluate_thumb_counts([1, 1, 2, 1, 1, 1, 1, 1, 1], "conversation")
    assert st3 == "borderline"

    # Too many faceless frames or suspected split-screen MUST hard-fail
    st_noface, note_nf = evaluate_thumb_counts([0, 0, 0, 0, 0, 2, 2, 1, 1], "conversation")
    assert st_noface == "fail"
    assert "不见人物脸" in note_nf

    st_split, _ = evaluate_thumb_counts([2, 2, 2, 2, 2, 2], "conversation", split_suspected=True)
    assert st_split == "fail"


def test_evaluate_thumb_counts_object_interaction():
    st, _ = evaluate_thumb_counts([1, 2, 1, 1, 1, 0], "object_interaction")
    assert st == "pass"

    st_pov, note_pov = evaluate_thumb_counts([0, 0, 0, 0, 0, 0], "object_interaction")
    assert st_pov == "fail"
    assert "pov_no_face" in note_pov

    # 4/9 frames with no face (>35%) MUST fail under strict face-visibility rule
    st_lowface, note_lf = evaluate_thumb_counts([1, 1, 1, 1, 1, 0, 0, 0, 0], "object_interaction")
    assert st_lowface == "fail"
    assert "不见人物脸" in note_lf

    st_multi, _ = evaluate_thumb_counts([2, 2, 2, 2, 1, 2], "object_interaction")
    assert st_multi == "fail"


def test_db_thumb_screen_columns_and_visual_queue_skip(tmp_path: Path):
    with DiscoveryDB(tmp_path / "t.db") as db:
        db.upsert_channel(channel_id="UC_PASS0000000000001", title="Pass")
        db.save_channel_enrichment("UC_PASS0000000000001", content_kind_guess="object_interaction", language_guess="en", relevance_score=70, passed_tier1=True)
        db.save_channel_thumb_screen("UC_PASS0000000000001", status="pass", note="ok")

        db.upsert_channel(channel_id="UC_FAIL0000000000001", title="Fail")
        db.save_channel_enrichment("UC_FAIL0000000000001", content_kind_guess="object_interaction", language_guess="en", relevance_score=80, passed_tier1=True)
        db.save_channel_thumb_screen("UC_FAIL0000000000001", status="fail", note="pov_no_face")

        # Visual queue should automatically skip thumb_screen='fail' and pick 'pass'
        vis_targets = db.list_channels_for_visual_check(limit=10, only_spec_pass=False, skip_thumb_fail=True)
        assert [c["canonical_key"] for c in vis_targets] == ["UC_PASS0000000000001"]
        stats = db.stats()["channels"]
        assert stats["thumb_pass"] == 1
        assert stats["thumb_fail"] == 1
