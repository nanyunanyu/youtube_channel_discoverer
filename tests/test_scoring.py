from __future__ import annotations

from youtube_channel_discoverer.scoring import detect_language, score_channel


def test_detect_language_multilingual():
    assert detect_language(["街头采访：年轻人怎么看工作？", "圆桌对谈：城市生活"]).language == "zh"
    assert detect_language(["Street Interview in London", "Friends Deep Conversation Podcast"]).language == "en"
    assert detect_language(["街頭インタビュー東京", "友達と雑談ポッドキャスト"]).language == "ja"
    assert detect_language(["Recette de cuisine maison", "Comment faire une pâte brisée"]).language == "fr"
    assert detect_language(["Kochen in der Küche", "Rezept für schnelle Pasta mit Käse"]).language == "de"
    assert detect_language(["서울 거리 인터뷰 한국어 대화"]).language == "other"


def test_score_channel_positive_and_negative():
    good_conv = score_channel(
        "Street Talks Studio",
        [
            "Street Interview: What makes a good friend?",
            "Roundtable Podcast: Couples debate habits",
            "We asked strangers about their careers",
            "Deep conversation with two guests",
        ],
        median_dur_sec=720,
        video_count=45,
        discovered_from_count=3,
    )
    assert good_conv.passed_tier1 is True
    assert good_conv.content_kind == "conversation"
    assert good_conv.language == "en"
    assert good_conv.relevance_score >= 60

    good_obj = score_channel(
        "木工与手冲工坊",
        [
            "手工木工制作胡桃木桌面收纳盒",
            "手冲咖啡器具开箱测评与实测",
            "厨房烘焙甜点制作教程",
            "桌面改造好物拆解修理",
        ],
        median_dur_sec=600,
        video_count=30,
    )
    assert good_obj.passed_tier1 is True
    assert good_obj.content_kind == "object_interaction"
    assert good_obj.language == "zh"

    bad_anime = score_channel(
        "Anime Explained",
        ["Minecraft Gameplay Walkthrough Ep 1", "Top 10 Animated Video Essay", "Roblox Official Music Video"],
        median_dur_sec=600,
        video_count=50,
    )
    assert bad_anime.passed_tier1 is False
    assert "硬负向词" in bad_anime.reject_reason

    bad_shorts = score_channel(
        "Street Interview Clips",
        ["Street interview #shorts", "Street interview quick clip"],
        median_dur_sec=35,
        video_count=50,
    )
    assert bad_shorts.passed_tier1 is False
    assert "Shorts" in bad_shorts.reject_reason


def test_traditional_chinese_and_new_variants_pass_tier1():
    tw_tech = score_channel(
        "蘋果爹",
        [
            "iPad mini 一個月心得｜開箱實測體驗",
            "新相機鏡頭對比評測｜優缺點分析",
            "MacBook 上手使用心得與教程",
        ],
        median_dur_sec=600,
        video_count=40,
    )
    assert tw_tech.passed_tier1 is True
    assert tw_tech.content_kind == "object_interaction"
    assert tw_tech.language == "zh"

    street_alt = score_channel(
        "On the spot Korea",
        [
            "What Do Korean Students REALLY Think About Work?",
            "We talk to strangers in Seoul about dating",
            "Ask people on the spot: salary expectations",
        ],
        median_dur_sec=480,
        video_count=25,
    )
    assert street_alt.passed_tier1 is True
    assert street_alt.content_kind == "conversation"
    assert street_alt.language == "en"


def test_firearms_and_solo_instrument_channels_score_as_object_interaction():
    gun_ch = score_channel(
        "Forgotten Weapons",
        [
            "Browning Recoilless Trap Shotgun: Field Strip and Disassembly",
            "Beretta Carbine Rifle Review at the Shooting Range",
            "Classic 9mm Pistol Tabletop Review",
            "Revolver Gunsmithing History and Mechanics",
        ],
        median_dur_sec=900,
        video_count=200,
    )
    assert gun_ch.passed_tier1 is True
    assert gun_ch.content_kind == "object_interaction"
    assert gun_ch.language == "en"

    guitar_ch = score_channel(
        "指弹吉他教室",
        [
            "单人吉他指弹演奏教学与和弦演示",
            "木吉他独奏练习教程",
            "古筝独奏与吉他弹奏对比演示",
            "小提琴和吉他乐器实拍教程",
        ],
        median_dur_sec=420,
        video_count=60,
    )
    assert guitar_ch.passed_tier1 is True
    assert guitar_ch.content_kind == "object_interaction"
    assert guitar_ch.language == "zh"
