"""Configuration, keyword matrices, and defaults for youtube_channel_discoverer."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import PACKAGE_DIR, WORKSPACE_DIR

DEFAULT_PROXY = "http://127.0.0.1:7897"
DEFAULT_LINK_SAVER_URL = "http://127.0.0.1:8767"
DEFAULT_REVIEW_HOST = "127.0.0.1"
DEFAULT_REVIEW_PORT = 8768
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

CONTENT_KINDS = ("conversation", "object_interaction")
LANGUAGES = ("zh", "en", "ja", "fr", "de", "other")
LINK_SAVER_SYNC_LANGUAGES = frozenset({"zh", "en"})

CONTENT_KIND_LABELS = {
    "conversation": "多人对话",
    "object_interaction": "物体交互",
}
LANGUAGE_LABELS = {
    "zh": "中文",
    "en": "英文",
    "ja": "日语",
    "fr": "法语",
    "de": "德语",
    "other": "其他",
}


def default_ytdlp_bin() -> str:
    override = os.environ.get("YOUTUBE_YTDLP_BIN", "").strip()
    if override and Path(override).exists():
        return override
    base = Path.home() / "Library/Application Support/misterdownloadmanager/tools/yt-dlp"
    try:
        if base.is_dir():
            found = sorted(base.glob("*/yt-dlp_macos"), reverse=True)
            for cand in found:
                if cand.is_file():
                    return str(cand)
    except OSError:
        pass
    which = shutil.which("yt-dlp")
    if which:
        return which
    for cand in ("/opt/homebrew/bin/yt-dlp", "/usr/local/bin/yt-dlp"):
        if Path(cand).exists():
            return cand
    return "yt-dlp"


# Balanced multilingual search queries to bootstrap missing quadrants
# (especially object_interaction and non-English conversation).
KEYWORD_MATRIX: dict[str, dict[str, tuple[str, ...]]] = {
    "conversation": {
        "zh": (
            "街头采访",
            "中文播客 对谈",
            "圆桌讨论 访谈",
            "街访 路人",
            "多人聊天 播客",
            "人物访谈 面对面",
            "双人播客 对话",
            "脱口秀 嘉宾 对谈",
            "双人 播客 视频 实拍",
            "面对面 聊一聊 访谈",
            "嘉宾 对谈 播客 录制",
            "情侣 问答 对话",
        ),
        "en": (
            "street interview people",
            "roundtable conversation podcast",
            "two person interview talk show",
            "panel discussion studio",
            "vox pop street interview",
            "friends deep conversation video podcast",
            "couple Q&A conversation",
            "public street trivia interview",
            "in studio video podcast two hosts",
            "sit down interview two people",
            "duo video podcast episode",
            "celebrity duo interview friendship test",
        ),
        "ja": (
            "街頭インタビュー",
            "対談 ポッドキャスト",
            "座談会 トーク",
            "街録 インタビュー",
            "二人 対談 動画",
        ),
        "fr": (
            "interview de rue",
            "podcast discussion table ronde",
            "micro trottoir",
            "entretien duo conversation",
            "podcast vidéo deux personnes",
        ),
        "de": (
            "Straßenumfrage Interview",
            "Gesprächsrunde Podcast",
            "Doppelinterview Gespräch",
            "Talkrunde Studio",
            "Video Podcast zwei Personen",
        ),
    },
    "object_interaction": {
        "zh": (
            "做饭 烹饪 教程",
            "开箱 测评 实拍",
            "木工 手工 制作",
            "桌面改造 好物",
            "烘焙 甜点 制作",
            "手冲咖啡 制作",
            "修理 拆解 DIY",
            "健身 器械 动作演示",
            "好物开箱 上手体验",
            "厨房料理 一镜",
            "露脸 做饭 讲解",
            "博主 开箱 上手 评测",
            "咖啡师 出镜 手冲",
            "手工 制作 博主 讲解",
            "桌面好物 博主 演示",
        ),
        "en": (
            "cooking recipe kitchen tutorial",
            "tech unboxing hands on review",
            "woodworking workshop build",
            "desk setup build tour",
            "baking bread pastry kitchen",
            "espresso coffee making tutorial",
            "DIY craft maker project",
            "gadget teardown repair",
            "gym equipment workout demo",
            "product demo studio hands on",
            "cook with me chef on camera",
            "on camera unboxing review desk",
            "barista teaches espresso on camera",
            "woodworker explains build workshop",
            "makeup tutorial get ready with me",
        ),
        "ja": (
            "料理 レシピ キッチン",
            "開封 レビュー ガジェット",
            "DIY 木工 ハンドメイド",
            "デスクツアー 紹介",
            "コーヒー 淹れ方",
            "顔出し 料理 レシピ",
            "ガジェット レビュー 解説",
        ),
        "fr": (
            "recette cuisine tutoriel",
            "déballage test produit",
            "bricolage menuiserie atelier",
            "pâtisserie maison",
            "recette face caméra cuisine",
        ),
        "de": (
            "kochen rezept küche",
            "unboxing test erfahrung",
            "holzwerken diy werkstatt",
            "backen rezept anleitung",
            "kochen mit mir rezept",
        ),
    },
}


# Positive / negative scoring dictionaries (matched case-insensitively on titles/descriptions).
CONVERSATION_POSITIVE: tuple[str, ...] = (
    # English
    "street interview",
    "vox pop",
    "interview",
    "podcast",
    "roundtable",
    "round table",
    "panel",
    "conversation",
    "talk show",
    "chatting",
    "deep talk",
    "q&a",
    "cast",
    "guest",
    "debate",
    "friends",
    "couples",
    "ask strangers",
    "asking strangers",
    "ask people",
    "ask students",
    "talk to strangers",
    "we talk to",
    "what do",
    "really think",
    "on the spot",
    "public interview",
    "sit down with",
    "sit down",
    "with guest",
    "with guests",
    "chat with",
    "in conversation",
    "discussion",
    "dialogue",
    "hosted by",
    "co-host",
    "real talk",
    "couch talk",
    "face to face",
    "unfiltered",
    "trivia",
    "confessions",
    "speed dating",
    "lie detector",
    "friendship test",
    "we asked",
    # Chinese (Simplified + Traditional)
    "街头采访",
    "街頭採訪",
    "街访",
    "街訪",
    "随机采访",
    "隨機採訪",
    "采访",
    "採訪",
    "访谈",
    "訪談",
    "对谈",
    "對談",
    "对话",
    "對話",
    "播客",
    "圆桌",
    "圓桌",
    "座谈",
    "座談",
    "聊天",
    "聊聊",
    "畅聊",
    "對話錄",
    "对话录",
    "面对面",
    "面對面",
    "嘉宾",
    "嘉賓",
    "谈话",
    "談話",
    "辩论",
    "辯論",
    "问答",
    "問答",
    "节目",
    "節目",
    "三人行",
    "双人",
    "雙人",
    "多人",
    # Japanese
    "街頭インタビュー",
    "インタビュー",
    "対談",
    "座談会",
    "ポッドキャスト",
    "雑談",
    "街録",
    "トーク",
    # French
    "interview de rue",
    "micro trottoir",
    "micro-trottoir",
    "table ronde",
    "entretien",
    "débat",
    "discussion",
    "podcast",
    "entretien",
    # German
    "straßenumfrage",
    "strassenumfrage",
    "gesprächsrunde",
    "talkrunde",
    "doppelinterview",
    "gespräch",
    "umfrage",
    "podcast",
    "interview",
)

OBJECT_INTERACTION_POSITIVE: tuple[str, ...] = (
    # English
    "cooking",
    "cook",
    "kitchen",
    "recipe",
    "chef",
    "baking",
    "bake",
    "bread",
    "pastry",
    "unboxing",
    "unbox",
    "hands-on",
    "hands on",
    "teardown",
    "review",
    "desk setup",
    "workspace",
    "woodworking",
    "woodwork",
    "workshop",
    "diy",
    "craft",
    "crafting",
    "pottery",
    "ceramics",
    "build",
    "building",
    "repair",
    "restoration",
    "restore",
    "espresso",
    "coffee",
    "barista",
    "brew",
    "workout",
    "dumbbell",
    "kettlebell",
    "fitness",
    "gym",
    "equipment",
    "gear",
    "setup",
    "knife",
    "pan",
    "meal prep",
    "gadgets",
    "maker",
    "assemble",
    "assembly",
    "soldering",
    "painting",
    "sewing",
    "knitting",
    "gardening",
    "camera gear",
    "camera",
    "lens",
    "keyboard build",
    "taste test",
    "how to make",
    "how to cook",
    "homemade",
    "setup tour",
    "tech review",
    "bake with me",
    "cook with me",
    "what's in my",
    "unboxing & review",
    "tutorial",
    # Chinese (Simplified + Traditional)
    "做饭",
    "做飯",
    "烹饪",
    "烹飪",
    "下厨",
    "下廚",
    "厨房",
    "廚房",
    "菜谱",
    "菜譜",
    "食谱",
    "食譜",
    "美食",
    "料理",
    "家常菜",
    "下饭菜",
    "烘焙",
    "甜点",
    "甜點",
    "做菜",
    "煮",
    "炒",
    "炖",
    "燉",
    "煎",
    "拌",
    "开箱",
    "開箱",
    "拆箱",
    "测评",
    "測評",
    "上手",
    "实测",
    "實測",
    "评测",
    "評測",
    "体验",
    "體驗",
    "心得",
    "对比",
    "對比",
    "数码",
    "數碼",
    "相机",
    "相機",
    "镜头",
    "鏡頭",
    "无人机",
    "無人機",
    "说明书",
    "說明書",
    "桌面",
    "桌搭",
    "改造",
    "木工",
    "手工",
    "手作",
    "陶艺",
    "陶藝",
    "拼装",
    "拼裝",
    "拆解",
    "修理",
    "维修",
    "維修",
    "翻新",
    "家电",
    "家電",
    "咖啡",
    "手冲",
    "手沖",
    "健身",
    "器械",
    "运动",
    "運動",
    "训练",
    "訓練",
    "收纳",
    "收納",
    "带货",
    "帶貨",
    "好物",
    "神器",
    "教程",
    "教學",
    "制作",
    "製作",
    # Japanese
    "料理",
    "レシピ",
    "キッチン",
    "調理",
    "作り置き",
    "お菓子作り",
    "パン作り",
    "開封",
    "レビュー",
    "ガジェット",
    "デスクツアー",
    "木工",
    "ハンドメイド",
    "工作",
    "修理",
    "コーヒー",
    "筋トレ",
    # French
    "recette",
    "recettes",
    "plat",
    "préparation",
    "gâteau",
    "maison",
    "dégustation",
    "tuto",
    "cuisine",
    "cuisiner",
    "pâtisserie",
    "déballage",
    "unboxing",
    "test produit",
    "bricolage",
    "menuiserie",
    "atelier",
    "réparation",
    "café",
    # German
    "kochen",
    "rezept",
    "rezepte",
    "zutaten",
    "zubereitung",
    "küche",
    "backen",
    "unboxing",
    "werkstatt",
    "holzwerken",
    "bastelei",
    "reparatur",
    "kaffee",
    "auspacken",
)

# Strong negative signals: video/channel types that violate visual/content specs.
HARD_NEGATIVE_TERMS: tuple[str, ...] = (
    "vtuber",
    "v-tuber",
    "hololive",
    "nijisanji",
    "minecraft",
    "roblox",
    "fortnite",
    "valorant",
    "genshin",
    "gameplay",
    "walkthrough",
    "playthrough",
    "let's play",
    "lets play",
    "speedrun",
    "official music video",
    "lyric video",
    "lyrics",
    "karaoke",
    "full album",
    "audiobook",
    "audio book",
    "sleep music",
    "rain sounds",
    "white noise",
    "lo-fi",
    "lofi",
    "animated",
    "animation",
    "anime",
    "cartoon",
    "nursery rhyme",
    "kids songs",
    "cocomelon",
    "stickman",
    "video essay",
    "compilation",
    "try not to laugh",
    "breaking news",
    "news live",
    "24/7 live",
    "股票",
    "财经早报",
    "新闻联播",
    "动画",
    "动漫",
    "解说",
    "影视解说",
    "游戏实况",
    "实况",
    "手游",
    "原神",
    "王者荣耀",
    "和平精英",
    "有声书",
    "睡前故事",
    "白噪音",
    "儿歌",
    "卡拉ok",
    "伴奏",
    "純享",
    "混剪",
    "切り抜き",
    "ゲーム実況",
    "アニメ",
    "作業用bgm",
)

SOFT_NEGATIVE_TERMS: tuple[str, ...] = (
    "reacts to",
    "american reacts",
    "reacting to",
    "reaction",
    "shorts",
    "#shorts",
    "pov",
    "no talking",
    "asmr",
    "audio only",
    "clips",
    "highlights",
    "trailer",
    "teaser",
    "movie recap",
    "tier list",
    "top 10",
    "explained in",
    "why ",
    "history of",
    "documentary",
    "news",
    "broadcast",
    "school news",
    "morning announcements",
    "lecture",
    "sermon",
    "church",
    "webinar",
    "zoom",
    "pure audio",
    "搬运",
    "合集",
    "盘点",
    "排行榜",
    "历史",
    "科普",
    "纯享",
    "无人声",
    "静音",
    "新闻",
    "播报",
    "早报",
    "课堂",
    "网课",
    "第一视角",
    "沉浸式无声",
)

# Channels whose brand strongly indicates heavy broadcast logos/watermarks/frequent cuts.
# Kept soft so review UI can still show reason if encountered.
NEWS_LOGO_MARKERS: tuple[str, ...] = (
    "cctv",
    "bbc news",
    "cnn",
    "fox news",
    "msnbc",
    "nbc news",
    "abc news",
    "cbs news",
    "reuters",
    "associated press",
    "cnbc",
    "bloomberg",
    "al jazeera",
    "dw news",
    "france 24",
    "nhk world",
    "电视台",
    "卫视",
    "广播",
    "日报",
    "晚报",
)


@dataclass
class DiscoverConfig:
    proxy: str = DEFAULT_PROXY
    cookie_file: Path = field(default_factory=lambda: WORKSPACE_DIR / "youtube_tools" / "data" / "cookies.txt")
    links_db_path: Path = field(default_factory=lambda: WORKSPACE_DIR / "youtube_link_saver" / "data" / "links.db")
    link_saver_url: str = DEFAULT_LINK_SAVER_URL
    source_xlsx_path: Path = field(default_factory=lambda: WORKSPACE_DIR / "source.xlsx")
    keywords_md_path: Path = field(default_factory=lambda: WORKSPACE_DIR / "search_key_words.md")
    discovery_db_path: Path = field(default_factory=lambda: PACKAGE_DIR / "data" / "discovery.db")
    visual_thumbs_dir: Path = field(default_factory=lambda: PACKAGE_DIR / "data" / "visual_thumbs")
    ytdlp_bin: str = field(default_factory=default_ytdlp_bin)
    user_agent: str = DEFAULT_USER_AGENT
    accept_language: str = "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7"
    use_cookies: bool = True

    # Crawl rate limiting & anti-drift policy (conservative because we reuse logged-in cookies)
    min_delay_sec: float = 1.5
    max_delay_sec: float = 3.0
    max_depth: int = 3
    max_videos_per_channel: int = 4
    max_continuations: int = 1
    self_loop_cap: int = 3
    channel_sample_limit: int = 25
    keyword_search_limit: int = 15

    # Filtering thresholds
    min_videos_in_channel: int = 4
    min_video_duration_sec: float = 120.0
    max_probe_duration_sec: float = 5400.0
    min_relevance_score: float = 30.0
    target_min_height: int = 1080
    target_min_fps: float = 24.0
    probe_videos_per_channel: int = 2

    # Batch target proportions (for --target 100)
    target_candidates: int = 100
    max_watch_requests_per_batch: int = 220
    max_enrich_per_batch: int = 320

    def proxy_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.proxy:
            env["http_proxy"] = self.proxy
            env["https_proxy"] = self.proxy
            env["ALL_PROXY"] = self.proxy
        return env

    @classmethod
    def from_env(
        cls,
        *,
        proxy: str | None = None,
        discovery_db_path: Path | None = None,
        links_db_path: Path | None = None,
        cookie_file: Path | None = None,
        link_saver_url: str | None = None,
        use_cookies: bool = True,
    ) -> "DiscoverConfig":
        env_proxy = os.environ.get("YOUTUBE_PROXY", "").strip() or DEFAULT_PROXY
        return cls(
            proxy=proxy.strip() if proxy is not None else env_proxy,
            discovery_db_path=discovery_db_path.expanduser() if discovery_db_path else PACKAGE_DIR / "data" / "discovery.db",
            links_db_path=links_db_path.expanduser() if links_db_path else WORKSPACE_DIR / "youtube_link_saver" / "data" / "links.db",
            cookie_file=cookie_file.expanduser() if cookie_file else WORKSPACE_DIR / "youtube_tools" / "data" / "cookies.txt",
            link_saver_url=(link_saver_url or os.environ.get("LINK_SAVER_URL") or DEFAULT_LINK_SAVER_URL).rstrip("/"),
            use_cookies=bool(use_cookies),
        )
