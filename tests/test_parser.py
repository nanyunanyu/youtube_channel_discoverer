from __future__ import annotations

import json

import pytest

from youtube_channel_discoverer.youtube_client import (
    CircuitBreakError,
    _check_response_safety,
    evaluate_formats_spec,
    extract_yt_initial_data,
    extract_ytcfg,
    parse_channel_videos_initial_data,
    parse_continuation_payload,
    parse_duration_text,
    parse_watch_initial_data,
)


def _sample_lockup(vid: str, title: str, ch_name: str, uc_id: str, handle: str, dur_badge: str = "12:34") -> dict:
    return {
        "lockupViewModel": {
            "contentId": vid,
            "contentType": "LOCKUP_CONTENT_TYPE_VIDEO",
            "contentImage": {
                "thumbnailViewModel": {
                    "overlays": [
                        {
                            "thumbnailBottomOverlayViewModel": {
                                "badges": [{"thumbnailBadgeViewModel": {"text": dur_badge}}]
                            }
                        }
                    ]
                }
            },
            "metadata": {
                "lockupMetadataViewModel": {
                    "title": {"content": title},
                    "metadata": {
                        "contentMetadataViewModel": {
                            "metadataRows": [
                                {"metadataParts": [{"text": {"content": ch_name}}]},
                                {"metadataParts": [{"text": {"content": "120K"}}, {"text": {"content": "1y ago"}}]},
                            ]
                        }
                    },
                    "image": {
                        "decoratedAvatarViewModel": {
                            "rendererContext": {
                                "commandContext": {
                                    "onTap": {
                                        "innertubeCommand": {
                                            "browseEndpoint": {
                                                "browseId": uc_id,
                                                "canonicalBaseUrl": f"/@{handle}",
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                }
            },
        }
    }


def test_extract_initial_data_handles_braces_in_strings():
    payload = {"a": "hello }; world", "nested": {"x": 1}}
    html = f"<script>var ytInitialData = {json.dumps(payload)};</script><script>var z = 2;</script>"
    parsed = extract_yt_initial_data(html)
    assert parsed == payload
    cfg = extract_ytcfg('"INNERTUBE_API_KEY":"AIzaTest","INNERTUBE_CLIENT_VERSION":"2.20261222.00.00"')
    assert cfg == {"api_key": "AIzaTest", "client_version": "2.20261222.00.00"}


def test_parse_watch_initial_data_lockup_and_compact():
    data = {
        "contents": {
            "twoColumnWatchNextResults": {
                "results": {
                    "results": {
                        "contents": [
                            {"videoPrimaryInfoRenderer": {"title": {"runs": [{"text": "Seed Video"}]}}},
                            {
                                "videoSecondaryInfoRenderer": {
                                    "owner": {
                                        "videoOwnerRenderer": {
                                            "title": {"runs": [{"text": "Seed Channel"}]},
                                            "navigationEndpoint": {
                                                "browseEndpoint": {
                                                    "browseId": "UC000000000000000001",
                                                    "canonicalBaseUrl": "/@SeedChan",
                                                }
                                            },
                                        }
                                    }
                                }
                            },
                        ]
                    }
                },
                "secondaryResults": {
                    "secondaryResults": {
                        "results": [
                            {
                                "itemSectionRenderer": {
                                    "contents": [
                                        _sample_lockup(
                                            "aaaaaaaaaaa",
                                            "Street Interview in Berlin",
                                            "Berlin Talks",
                                            "UC111111111111111111",
                                            "berlintalks",
                                            "15:10",
                                        ),
                                        _sample_lockup(
                                            "bbbbbbbbbbb",
                                            "Tiny Short",
                                            "Short Guy",
                                            "UC222222222222222222",
                                            "shortguy",
                                            "SHORTS",
                                        ),
                                        {
                                            "compactVideoRenderer": {
                                                "videoId": "ccccccccccc",
                                                "title": {"simpleText": "Roundtable Podcast Ep 9"},
                                                "longBylineText": {
                                                    "runs": [
                                                        {
                                                            "text": "Table Talk",
                                                            "navigationEndpoint": {
                                                                "browseEndpoint": {
                                                                    "browseId": "UC333333333333333333",
                                                                    "canonicalBaseUrl": "/@tabletalk",
                                                                }
                                                            },
                                                        }
                                                    ]
                                                },
                                                "lengthText": {"simpleText": "1:02:03"},
                                            }
                                        },
                                        {
                                            "continuationItemRenderer": {
                                                "continuationEndpoint": {
                                                    "continuationCommand": {"token": "CONT_TOK_1"}
                                                }
                                            }
                                        },
                                    ]
                                }
                            }
                        ]
                    }
                },
            }
        }
    }
    res = parse_watch_initial_data("seedvid1234", data)
    assert res.owner_channel_id == "UC000000000000000001"
    assert res.owner_handle == "seedchan"
    assert res.continuation_token == "CONT_TOK_1"
    assert len(res.related) == 3
    assert res.related[0].channel_id == "UC111111111111111111"
    assert res.related[0].duration_sec == 910.0
    assert res.related[1].is_short is True
    assert res.related[2].video_id == "ccccccccccc"
    assert res.related[2].duration_sec == 3723.0


def test_parse_continuation_payload():
    payload = {
        "onResponseReceivedEndpoints": [
            {
                "appendContinuationItemsAction": {
                    "continuationItems": [
                        _sample_lockup(
                            "ddddddddddd",
                            "Kitchen Knife Review",
                            "Chef Lab",
                            "UC444444444444444444",
                            "cheflab",
                            "8:20",
                        )
                    ]
                }
            }
        ]
    }
    items, tok = parse_continuation_payload(payload)
    assert tok == ""
    assert len(items) == 1
    assert items[0].channel_handle == "cheflab"
    assert parse_duration_text("8:20") == 500.0


def test_evaluate_formats_spec_landscape_vertical_and_failures():
    landscape = evaluate_formats_spec(
        {
            "id": "v1",
            "formats": [
                {"vcodec": "avc1", "acodec": "none", "width": 1920, "height": 1080, "fps": 30},
                {"vcodec": "none", "acodec": "mp4a"},
            ],
        }
    )
    assert landscape.passed is True
    assert landscape.max_height == 1080
    assert landscape.is_vertical is False

    vertical = evaluate_formats_spec(
        {
            "id": "v2",
            "formats": [
                {"vcodec": "vp9", "acodec": "opus", "width": 1080, "height": 1920, "fps": 24},
            ],
        }
    )
    assert vertical.passed is True
    assert vertical.is_vertical is True

    low_res = evaluate_formats_spec(
        {
            "id": "v3",
            "formats": [
                {"vcodec": "avc1", "acodec": "mp4a", "width": 1280, "height": 720, "fps": 30},
            ],
        }
    )
    assert low_res.passed is False
    assert low_res.status == "fail"

    live = evaluate_formats_spec({"id": "v4", "is_live": True, "live_status": "is_live", "formats": []})
    assert live.passed is False
    assert live.status == "fail"


def test_circuit_breaker_triggers_on_429_and_bot_check():
    with pytest.raises(CircuitBreakError):
        _check_response_safety("https://www.youtube.com/watch?v=abc", 429, "")
    with pytest.raises(CircuitBreakError):
        _check_response_safety("https://consent.youtube.com/m?continue=x", 200, "")
    with pytest.raises(CircuitBreakError):
        _check_response_safety("https://www.youtube.com/watch?v=abc", 200, "Sign in to confirm you're not a bot")


def test_parse_channel_videos_initial_data():
    sample = {
        "metadata": {
            "channelMetadataRenderer": {
                "externalId": "UCrfKGpvbEQXcbe68dzXgJuA",
                "title": "Forgotten Weapons",
                "description": "Firearm mechanics and disassembly",
                "vanityChannelUrl": "http://www.youtube.com/@ForgottenWeapons",
            }
        },
        "header": {
            "pageHeaderRenderer": {
                "content": {
                    "pageHeaderViewModel": {
                        "metadata": {
                            "contentMetadataViewModel": {
                                "metadataRows": [
                                    {
                                        "metadataParts": [
                                            {"text": {"content": "@ForgottenWeapons"}},
                                            {"accessibilityLabel": "3.27 million subscribers, 4.7K videos"},
                                        ]
                                    }
                                ]
                            }
                        }
                    }
                }
            }
        },
        "contents": {
            "twoColumnBrowseResultsRenderer": {
                "tabs": [
                    {
                        "tabRenderer": {
                            "title": "Videos",
                            "selected": True,
                            "content": {
                                "richGridRenderer": {
                                    "contents": [
                                        {
                                            "richItemRenderer": {
                                                "content": {
                                                    "lockupViewModel": {
                                                        "contentId": "uJXNd0iM-_Y",
                                                        "contentType": "LOCKUP_CONTENT_TYPE_VIDEO",
                                                        "metadata": {
                                                            "lockupMetadataViewModel": {
                                                                "title": {"content": "Trap Shotgun Disassembly"},
                                                                "metadata": {
                                                                    "contentMetadataViewModel": {
                                                                        "metadataRows": [
                                                                            {"metadataParts": [{"text": {"content": "370K views"}}]}
                                                                        ]
                                                                    }
                                                                },
                                                            }
                                                        },
                                                        "contentImage": {
                                                            "thumbnailViewModel": {
                                                                "overlays": [
                                                                    {
                                                                        "thumbnailBottomOverlayViewModel": {
                                                                            "badges": [
                                                                                {"thumbnailBadgeViewModel": {"text": "21:12"}}
                                                                            ]
                                                                        }
                                                                    }
                                                                ]
                                                            }
                                                        },
                                                    }
                                                }
                                            }
                                        }
                                    ]
                                }
                            },
                        }
                    }
                ]
            }
        },
    }
    listing = parse_channel_videos_initial_data(sample, limit=10)
    assert listing is not None
    assert listing.channel_id == "UCrfKGpvbEQXcbe68dzXgJuA"
    assert listing.handle == "forgottenweapons"
    assert listing.subscriber_count == 3_270_000
    assert listing.video_count_est == 4_700
    assert len(listing.videos) == 1
    assert listing.videos[0]["video_id"] == "uJXNd0iM-_Y"
    assert listing.videos[0]["duration_sec"] == 1272.0
