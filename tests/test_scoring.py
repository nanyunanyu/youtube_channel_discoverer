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
        "Studio Talks Roundtable",
        [
            "Sit down interview: What makes a good friend?",
            "Roundtable Podcast: Couples debate habits",
            "Two hosts chat with guest about careers",
            "Deep conversation with two guests in studio",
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
            "手冲咖啡器具开箱与拆解",
            "厨房烘焙甜点制作菜谱",
            "工具箱拆解修理与翻新",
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
        "Podcast Quick Clips",
        ["Studio podcast #shorts", "Roundtable quick clip"],
        median_dur_sec=35,
        video_count=50,
    )
    assert bad_shorts.passed_tier1 is False
    assert "Shorts" in bad_shorts.reject_reason


def test_traditional_chinese_and_new_variants_pass_tier1():
    tw_tech = score_channel(
        "蘋果爹",
        [
            "iPad mini 開箱拆箱與相機對比",
            "新相機鏡頭開箱與三腳架上手",
            "機械鍵盤與耳機開箱拆解",
        ],
        median_dur_sec=600,
        video_count=40,
    )
    assert tw_tech.passed_tier1 is True
    assert tw_tech.content_kind == "object_interaction"
    assert tw_tech.language == "zh"

    studio_conv = score_channel(
        "Sofa Deep Talk Podcast",
        [
            "Sit down with two friends: career reflections",
            "In conversation with our co-host about books",
            "Face to face Q&A podcast episode 12",
        ],
        median_dur_sec=480,
        video_count=25,
    )
    assert studio_conv.passed_tier1 is True
    assert studio_conv.content_kind == "conversation"
    assert studio_conv.language == "en"


def test_reject_street_interview_china_politics_and_empty_hand_channels():
    # 1. Street interviews MUST be hard-rejected
    street_en = score_channel(
        "On the spot Korea",
        [
            "Street Interview: Asking strangers about salary",
            "Vox pop in Seoul: talk to strangers",
            "Public interview on campus",
        ],
        median_dur_sec=480,
        video_count=25,
    )
    assert street_en.passed_tier1 is False
    assert "街头采访" in street_en.reject_reason

    street_zh = score_channel(
        "城市街访日记",
        ["街头采访路人周末去哪玩", "随机采访大学生消费观", "街访年轻人对工作的看法"],
        median_dur_sec=420,
        video_count=30,
    )
    assert street_zh.passed_tier1 is False
    assert "街头采访" in street_zh.reject_reason

    # 2. China politics channels MUST be hard-rejected
    pol_zh = score_channel(
        "王志安时政评论",
        ["中南海最新政经观察", "台海局势与两岸政治深度对谈", "时政热点访谈节目"],
        median_dur_sec=1200,
        video_count=100,
    )
    assert pol_zh.passed_tier1 is False
    assert "涉政" in pol_zh.reject_reason

    pol_en = score_channel(
        "China Unfiltered",
        ["Chinese Politics Roundtable", "CCP Policy Discussion with Guest", "China Geopolitics Podcast"],
        median_dur_sec=900,
        video_count=80,
    )
    assert pol_en.passed_tier1 is False
    assert "涉政" in pol_en.reject_reason

    # 3. Empty-handed talking heads with no physical object evidence MUST be rejected for object_interaction
    empty_obj = score_channel(
        "美国买房理财说",
        ["达拉斯房产投资心得分享", "2026股市理财趋势深度体验", "如何通过思维改变人生"],
        median_dur_sec=600,
        video_count=40,
        hint_kind="object_interaction",
    )
    assert empty_obj.passed_tier1 is False
    assert ("手中无实物" in empty_obj.reject_reason) or ("缺乏明确物体" in empty_obj.reject_reason) or ("相关性分不足" in empty_obj.reject_reason)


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
