"""Authenticated YouTube watch-page parser, continuation pager, and yt-dlp wrapper."""

from __future__ import annotations

import hashlib
import http.cookiejar
import json
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import requests

from youtube_link_saver.models import CHANNEL_ID_RE, VIDEO_ID_RE, normalize_handle
from youtube_tools.runtime.auth import cookie_file_status

from .config import DiscoverConfig
from .db import extract_handle_from_base_url

_DURATION_TEXT_RE = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})$")
_BOT_OR_CAPTCHA_MARKERS = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you\u2019re not a bot",
    "our systems have detected unusual traffic",
    "sorry/index",
    "recaptcha",
    "verify you are human",
)


class CircuitBreakError(RuntimeError):
    """Raised when YouTube rate-limits, blocks, or presents a verification gate."""


@dataclass
class RelatedVideo:
    video_id: str
    title: str = ""
    channel_id: str = ""
    channel_handle: str = ""
    channel_title: str = ""
    views_text: str = ""
    published_text: str = ""
    duration_sec: float = 0.0
    is_short: bool = False


@dataclass
class WatchRelatedResult:
    video_id: str
    owner_channel_id: str = ""
    owner_handle: str = ""
    owner_title: str = ""
    title: str = ""
    duration_sec: float = 0.0
    related: list[RelatedVideo] = field(default_factory=list)
    continuation_token: str = ""
    api_key: str = ""
    client_version: str = ""


@dataclass
class ChannelListing:
    channel_id: str = ""
    handle: str = ""
    title: str = ""
    description: str = ""
    subscriber_count: int = 0
    video_count_est: int = 0
    videos: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SpecProbeResult:
    video_id: str
    passed: bool
    status: str  # pass / fail / error
    max_height: int = 0
    max_fps: float = 0.0
    has_audio: bool = False
    is_vertical: bool = False
    detail: str = ""


def parse_duration_text(text: str) -> float:
    raw = str(text or "").strip()
    m = _DURATION_TEXT_RE.match(raw)
    if not m:
        return 0.0
    hours = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    secs = int(m.group(3) or 0)
    return float(hours * 3600 + mins * 60 + secs)


def _extract_json_after_marker(text: str, marker: str) -> Optional[dict[str, Any]]:
    idx = text.find(marker)
    if idx < 0:
        return None
    start = text.find("{", idx + len(marker))
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for pos in range(start, len(text)):
        ch = text[pos]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    data = json.loads(text[start : pos + 1])
                    return data if isinstance(data, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def extract_yt_initial_data(html: str) -> Optional[dict[str, Any]]:
    for marker in ("var ytInitialData =", "window[\"ytInitialData\"] =", "ytInitialData ="):
        parsed = _extract_json_after_marker(html, marker)
        if parsed is not None:
            return parsed
    return None


def extract_ytcfg(html: str) -> dict[str, str]:
    api_key = ""
    client_ver = ""
    m_key = re.search(r'"INNERTUBE_API_KEY"\s*:\s*"([^"]+)"', html)
    if m_key:
        api_key = m_key.group(1)
    m_ver = re.search(r'"INNERTUBE_CLIENT_VERSION"\s*:\s*"([^"]+)"', html)
    if m_ver:
        client_ver = m_ver.group(1)
    return {"api_key": api_key, "client_version": client_ver}


def _find_browse_channel(obj: Any) -> tuple[str, str]:
    if isinstance(obj, dict):
        be = obj.get("browseEndpoint")
        if isinstance(be, dict):
            bid = str(be.get("browseId") or "")
            if CHANNEL_ID_RE.match(bid):
                return bid, extract_handle_from_base_url(str(be.get("canonicalBaseUrl") or ""))
        for val in obj.values():
            cid, handle = _find_browse_channel(val)
            if cid:
                return cid, handle
    elif isinstance(obj, list):
        for item in obj:
            cid, handle = _find_browse_channel(item)
            if cid:
                return cid, handle
    return "", ""


def _parse_lockup_view_model(lv: dict[str, Any]) -> Optional[RelatedVideo]:
    vid = str(lv.get("contentId") or "").strip()
    if not VIDEO_ID_RE.match(vid):
        return None
    content_type = str(lv.get("contentType") or "")
    if content_type and "PLAYLIST" in content_type.upper():
        return None

    md = (lv.get("metadata") or {}).get("lockupMetadataViewModel") or {}
    title = str((md.get("title") or {}).get("content") or "").strip()
    rows = ((md.get("metadata") or {}).get("contentMetadataViewModel") or {}).get("metadataRows") or []

    channel_title = ""
    views_text = ""
    published_text = ""
    if rows and isinstance(rows[0], dict):
        parts = rows[0].get("metadataParts") or []
        if parts and isinstance(parts[0], dict):
            channel_title = str((parts[0].get("text") or {}).get("content") or "").strip()
    if len(rows) >= 2 and isinstance(rows[1], dict):
        parts = rows[1].get("metadataParts") or []
        if parts and isinstance(parts[0], dict):
            views_text = str((parts[0].get("text") or {}).get("content") or "").strip()
        if len(parts) >= 2 and isinstance(parts[1], dict):
            published_text = str((parts[1].get("text") or {}).get("content") or "").strip()

    channel_id, channel_handle = _find_browse_channel(md.get("image") or lv)
    duration_sec = 0.0
    is_short = False
    overlays = (
        ((lv.get("contentImage") or {}).get("thumbnailViewModel") or {}).get("overlays") or []
    )
    for ov in overlays:
        if not isinstance(ov, dict):
            continue
        badges = (ov.get("thumbnailBottomOverlayViewModel") or {}).get("badges") or []
        for badge in badges:
            txt = str((badge.get("thumbnailBadgeViewModel") or {}).get("text") or "").strip()
            if txt.upper() == "SHORTS":
                is_short = True
            elif duration_sec <= 0:
                dur = parse_duration_text(txt)
                if dur > 0:
                    duration_sec = dur
    if 0 < duration_sec <= 65.0:
        is_short = True

    return RelatedVideo(
        video_id=vid,
        title=title,
        channel_id=channel_id,
        channel_handle=channel_handle,
        channel_title=channel_title,
        views_text=views_text,
        published_text=published_text,
        duration_sec=duration_sec,
        is_short=is_short,
    )


def _parse_compact_video_renderer(cv: dict[str, Any]) -> Optional[RelatedVideo]:
    vid = str(cv.get("videoId") or "").strip()
    if not VIDEO_ID_RE.match(vid):
        return None
    title_obj = cv.get("title") or {}
    title = str(title_obj.get("simpleText") or "").strip()
    if not title:
        runs = title_obj.get("runs") or []
        title = "".join(str(r.get("text") or "") for r in runs if isinstance(r, dict)).strip()

    channel_id = ""
    channel_handle = ""
    channel_title = ""
    byline = cv.get("longBylineText") or cv.get("shortBylineText") or {}
    runs = byline.get("runs") or []
    if runs and isinstance(runs[0], dict):
        channel_title = str(runs[0].get("text") or "").strip()
        be = (runs[0].get("navigationEndpoint") or {}).get("browseEndpoint") or {}
        bid = str(be.get("browseId") or "")
        if CHANNEL_ID_RE.match(bid):
            channel_id = bid
        channel_handle = extract_handle_from_base_url(str(be.get("canonicalBaseUrl") or ""))

    dur_text = str(((cv.get("lengthText") or {}).get("simpleText")) or "").strip()
    duration_sec = parse_duration_text(dur_text)
    views_text = str(((cv.get("shortViewCountText") or cv.get("viewCountText") or {}).get("simpleText")) or "").strip()
    published_text = str(((cv.get("publishedTimeText") or {}).get("simpleText")) or "").strip()
    is_short = (0 < duration_sec <= 65.0) or ("#shorts" in title.lower())

    return RelatedVideo(
        video_id=vid,
        title=title,
        channel_id=channel_id,
        channel_handle=channel_handle,
        channel_title=channel_title,
        views_text=views_text,
        published_text=published_text,
        duration_sec=duration_sec,
        is_short=is_short,
    )


def _extract_continuation_token(item: dict[str, Any]) -> str:
    cont = item.get("continuationItemRenderer")
    if not isinstance(cont, dict):
        return ""
    ep = cont.get("continuationEndpoint") or {}
    cmd = ep.get("continuationCommand") or {}
    tok = str(cmd.get("token") or "").strip()
    return tok


def parse_related_items(items: list[Any]) -> tuple[list[RelatedVideo], str]:
    videos: list[RelatedVideo] = []
    continuation_token = ""
    for item in items:
        if not isinstance(item, dict):
            continue
        if "lockupViewModel" in item and isinstance(item["lockupViewModel"], dict):
            rv = _parse_lockup_view_model(item["lockupViewModel"])
            if rv:
                videos.append(rv)
        elif "compactVideoRenderer" in item and isinstance(item["compactVideoRenderer"], dict):
            rv = _parse_compact_video_renderer(item["compactVideoRenderer"])
            if rv:
                videos.append(rv)
        elif "continuationItemRenderer" in item:
            tok = _extract_continuation_token(item)
            if tok and not continuation_token:
                continuation_token = tok
    return videos, continuation_token


def parse_watch_initial_data(video_id: str, data: dict[str, Any]) -> WatchRelatedResult:
    two_col = (data.get("contents") or {}).get("twoColumnWatchNextResults") or {}
    sr_list = (
        ((two_col.get("secondaryResults") or {}).get("secondaryResults") or {}).get("results") or []
    )
    items: list[Any] = []
    for entry in sr_list:
        if not isinstance(entry, dict):
            continue
        if "itemSectionRenderer" in entry and isinstance(entry["itemSectionRenderer"], dict):
            items.extend(entry["itemSectionRenderer"].get("contents") or [])
        else:
            items.append(entry)
    related, cont_token = parse_related_items(items)

    owner_channel_id = ""
    owner_handle = ""
    owner_title = ""
    title = ""
    primary_items = (((two_col.get("results") or {}).get("results") or {}).get("contents") or [])
    for pitem in primary_items:
        if not isinstance(pitem, dict):
            continue
        if "videoPrimaryInfoRenderer" in pitem:
            runs = ((pitem["videoPrimaryInfoRenderer"].get("title") or {}).get("runs") or [])
            if runs:
                title = "".join(str(r.get("text") or "") for r in runs if isinstance(r, dict)).strip()
        if "videoSecondaryInfoRenderer" in pitem:
            owner = (((pitem["videoSecondaryInfoRenderer"].get("owner") or {}).get("videoOwnerRenderer")) or {})
            runs = ((owner.get("title") or {}).get("runs") or [])
            if runs and isinstance(runs[0], dict):
                owner_title = str(runs[0].get("text") or "").strip()
            be = (owner.get("navigationEndpoint") or {}).get("browseEndpoint") or {}
            bid = str(be.get("browseId") or "")
            if CHANNEL_ID_RE.match(bid):
                owner_channel_id = bid
            owner_handle = extract_handle_from_base_url(str(be.get("canonicalBaseUrl") or ""))

    return WatchRelatedResult(
        video_id=video_id,
        owner_channel_id=owner_channel_id,
        owner_handle=owner_handle,
        owner_title=owner_title,
        title=title,
        related=related,
        continuation_token=cont_token,
    )


def _parse_compact_count(text: str) -> int:
    raw = str(text or "").strip().replace(",", "")
    if not raw:
        return 0
    m = re.search(r"(\d+(?:\.\d+)?)\s*(billion|million|thousand|万|億|亿|[KMBkmb])?", raw, re.IGNORECASE)
    if not m:
        return 0
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    mult = {
        "k": 1_000,
        "thousand": 1_000,
        "万": 10_000,
        "m": 1_000_000,
        "million": 1_000_000,
        "亿": 100_000_000,
        "億": 100_000_000,
        "b": 1_000_000_000,
        "billion": 1_000_000_000,
    }.get(unit, 1)
    return int(round(val * mult))


def _parse_video_renderer(vr: dict[str, Any]) -> Optional[dict[str, Any]]:
    vid = str(vr.get("videoId") or "").strip()
    if not VIDEO_ID_RE.match(vid):
        return None
    title_obj = vr.get("title") or {}
    title = str(title_obj.get("simpleText") or "").strip()
    if not title:
        runs = title_obj.get("runs") or []
        title = "".join(str(r.get("text") or "") for r in runs if isinstance(r, dict)).strip()
    dur_text = str(((vr.get("lengthText") or {}).get("simpleText")) or "").strip()
    dur_sec = parse_duration_text(dur_text)
    views_text = str(((vr.get("shortViewCountText") or vr.get("viewCountText") or {}).get("simpleText")) or "").strip()
    return {
        "video_id": vid,
        "title": title,
        "duration_sec": dur_sec,
        "views_text": views_text,
    }


def parse_channel_videos_initial_data(data: dict[str, Any], *, limit: int = 25) -> Optional[ChannelListing]:
    """Parse YouTube channel /videos ytInitialData without spawning yt-dlp."""
    if not isinstance(data, dict):
        return None
    meta = (data.get("metadata") or {}).get("channelMetadataRenderer") or {}
    cid = str(meta.get("externalId") or "").strip()
    if not CHANNEL_ID_RE.match(cid):
        cid = ""
    title = str(meta.get("title") or "").strip()
    description = str(meta.get("description") or "").strip()
    vanity = str(meta.get("vanityChannelUrl") or "")
    handle = extract_handle_from_base_url(vanity)

    subscriber_count = 0
    video_count_est = 0
    hdr = data.get("header") or {}
    phvm = ((hdr.get("pageHeaderRenderer") or {}).get("content") or {}).get("pageHeaderViewModel") or {}
    if not title:
        title = str((((phvm.get("title") or {}).get("dynamicTextViewModel") or {}).get("text") or {}).get("content") or "").strip()
    meta_rows = (((phvm.get("metadata") or {}).get("contentMetadataViewModel") or {}).get("metadataRows")) or []
    for row in meta_rows:
        if not isinstance(row, dict):
            continue
        for part in row.get("metadataParts") or []:
            if not isinstance(part, dict):
                continue
            txt = str((part.get("text") or {}).get("content") or "").strip()
            a11y = str(part.get("accessibilityLabel") or "").strip()
            if txt.startswith("@") and not handle:
                handle = normalize_handle(txt)
            src = a11y or txt
            low = src.lower()
            if "subscriber" in low or "订阅" in src or "訂閱" in src or "登録者" in src or "abonn" in low:
                m_sub = re.search(r"(\d+(?:[.,]\d+)?\s*(?:billion|million|thousand|万|億|亿|[KMB])?)\s*(?:subscriber|订阅|訂閱|登録|abonn)", src, re.IGNORECASE)
                if m_sub:
                    subscriber_count = max(subscriber_count, _parse_compact_count(m_sub.group(1)))
            if "video" in low or "视频" in src or "影片" in src or "本" in src or "vidéo" in low:
                m_vid = re.search(r"(\d+(?:[.,]\d+)?\s*(?:billion|million|thousand|万|億|亿|[KMB])?)\s*(?:video|视频|影片|本|vidéo)", src, re.IGNORECASE)
                if m_vid:
                    video_count_est = max(video_count_est, _parse_compact_count(m_vid.group(1)))

    c4 = hdr.get("c4TabbedHeaderRenderer") or {}
    if not subscriber_count:
        sub_txt = str((c4.get("subscriberCountText") or {}).get("simpleText") or "")
        if sub_txt:
            subscriber_count = _parse_compact_count(sub_txt)

    tabs = ((data.get("contents") or {}).get("twoColumnBrowseResultsRenderer") or {}).get("tabs") or []
    grid_items: list[Any] = []
    for tab in tabs:
        tr = (tab or {}).get("tabRenderer") if isinstance(tab, dict) else None
        if not isinstance(tr, dict):
            continue
        if tr.get("selected") or str(tr.get("title") or "").lower() in ("videos", "视频", "影片", "動画", "vidéos"):
            grid = ((tr.get("content") or {}).get("richGridRenderer") or {}).get("contents") or []
            if grid:
                grid_items = grid
                if tr.get("selected"):
                    break

    videos: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in grid_items:
        if len(videos) >= max(1, int(limit)):
            break
        if not isinstance(item, dict):
            continue
        content = (item.get("richItemRenderer") or {}).get("content") or {}
        if not isinstance(content, dict):
            continue
        if "lockupViewModel" in content and isinstance(content["lockupViewModel"], dict):
            rv = _parse_lockup_view_model(content["lockupViewModel"])
            if rv and rv.video_id not in seen:
                seen.add(rv.video_id)
                videos.append(
                    {
                        "video_id": rv.video_id,
                        "title": rv.title,
                        "duration_sec": rv.duration_sec,
                        "views_text": rv.views_text or rv.channel_title,
                    }
                )
        elif "videoRenderer" in content and isinstance(content["videoRenderer"], dict):
            vd = _parse_video_renderer(content["videoRenderer"])
            if vd and vd["video_id"] not in seen:
                seen.add(vd["video_id"])
                videos.append(vd)

    if not videos and not cid and not title:
        return None
    return ChannelListing(
        channel_id=cid,
        handle=handle,
        title=title,
        description=description,
        subscriber_count=subscriber_count,
        video_count_est=max(video_count_est, len(videos)),
        videos=videos,
    )


def parse_continuation_payload(payload: dict[str, Any]) -> tuple[list[RelatedVideo], str]:
    items: list[Any] = []
    for ep in payload.get("onResponseReceivedEndpoints") or []:
        if not isinstance(ep, dict):
            continue
        for key in ("appendContinuationItemsAction", "reloadContinuationItemsCommand"):
            action = ep.get(key)
            if isinstance(action, dict):
                items.extend(action.get("continuationItems") or [])
    return parse_related_items(items)


def _check_response_safety(url: str, status_code: int, text: str) -> None:
    if status_code == 429:
        raise CircuitBreakError("YouTube 返回 HTTP 429（请求频率过高），已触发熔断暂停")
    host = (urlparse(url).hostname or "").lower()
    if "consent.youtube.com" in host or "/sorry/" in url:
        raise CircuitBreakError(f"YouTube 跳转到验证/同意页 ({host})，已触发熔断暂停")
    low = (text or "")[:120000].lower()
    for marker in _BOT_OR_CAPTCHA_MARKERS:
        if marker in low:
            raise CircuitBreakError(f"检测到 YouTube 人机验证提示（{marker}），已触发熔断暂停，请人工检查登录态")


def _compute_sapisidhash(jar: http.cookiejar.CookieJar, origin: str = "https://www.youtube.com") -> str:
    sapisid = ""
    for cookie in jar:
        if "youtube.com" in (cookie.domain or "") and cookie.name in ("SAPISID", "__Secure-3PAPISID"):
            if cookie.value:
                sapisid = cookie.value
                if cookie.name == "SAPISID":
                    break
    if not sapisid:
        return ""
    ts = int(time.time())
    digest = hashlib.sha1(f"{ts} {sapisid} {origin}".encode("utf-8")).hexdigest()
    return f"SAPISIDHASH {ts}_{digest}"


def _format_channel_videos_url(channel_url: str) -> str:
    url = str(channel_url or "").strip().rstrip("/")
    if not url:
        return ""
    for suffix in ("/videos", "/shorts", "/streams", "/featured", "/playlists", "/about"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    return url + "/videos"


def evaluate_formats_spec(
    payload: dict[str, Any],
    *,
    min_height: int = 1080,
    min_fps: float = 24.0,
) -> SpecProbeResult:
    vid = str(payload.get("id") or "")
    if payload.get("is_live") or payload.get("live_status") in {"is_live", "is_upcoming"}:
        return SpecProbeResult(vid, False, "fail", detail=f"直播或未开播 ({payload.get('live_status')})")
    availability = str(payload.get("availability") or "")
    if availability in {"subscriber_only", "needs_auth", "private"}:
        return SpecProbeResult(vid, False, "fail", detail=f"不可用 ({availability})")

    formats = payload.get("formats") or []
    has_audio = False
    best_eff_res = 0
    best_fps = 0.0
    best_is_vertical = False
    qualifying = False
    best_desc = ""

    for fmt in formats:
        if not isinstance(fmt, dict):
            continue
        acodec = str(fmt.get("acodec") or "none")
        vcodec = str(fmt.get("vcodec") or "none")
        if acodec != "none":
            has_audio = True
        if vcodec == "none":
            continue
        h = int(fmt.get("height") or 0)
        w = int(fmt.get("width") or 0)
        fps = float(fmt.get("fps") or 0.0)
        # Support both landscape (1920x1080) and vertical (1080x1920) per procurement spec
        eff_res = min(w, h) if (w > 0 and h > 0) else h
        is_vert = (h > w) if (w > 0 and h > 0) else False
        if eff_res > best_eff_res or (eff_res == best_eff_res and fps > best_fps):
            best_eff_res = eff_res
            best_fps = fps
            best_is_vertical = is_vert
            best_desc = f"{w}x{h}@{fps:.0f}fps" if w and h else f"{eff_res}p@{fps:.0f}fps"
        if eff_res >= min_height and fps >= min_fps:
            qualifying = True

    if qualifying and has_audio:
        return SpecProbeResult(
            vid, True, "pass",
            max_height=best_eff_res, max_fps=best_fps, has_audio=True,
            is_vertical=best_is_vertical, detail=f"{best_desc} + audio",
        )
    reasons = []
    if not qualifying:
        reasons.append(f"最高 {best_desc or '无视频流'} (需≥{min_height}p且≥{min_fps:.0f}fps)")
    if not has_audio:
        reasons.append("无音轨")
    return SpecProbeResult(
        vid, False, "fail",
        max_height=best_eff_res, max_fps=best_fps, has_audio=has_audio,
        is_vertical=best_is_vertical, detail="；".join(reasons),
    )


class YouTubeDiscoveryClient:
    def __init__(self, config: DiscoverConfig, *, log: Callable[[str], None] = print) -> None:
        self.config = config
        self.log = log
        self._last_request_at = 0.0
        self._jar: Optional[http.cookiejar.MozillaCookieJar] = None
        self.cookies_active = False
        self.session = requests.Session()
        if config.proxy:
            self.session.proxies = {"http": config.proxy, "https": config.proxy}
        self.session.headers.update(
            {
                "User-Agent": config.user_agent,
                "Accept-Language": config.accept_language,
            }
        )
        self._load_cookies_if_ready()

    def _load_cookies_if_ready(self) -> None:
        if not self.config.use_cookies:
            return
        ok, reason = cookie_file_status(self.config.cookie_file)
        if not ok:
            self.log(f"[登录态] 未使用 cookies ({reason})，将匿名访问公开页面")
            return
        try:
            jar = http.cookiejar.MozillaCookieJar(str(self.config.cookie_file))
            jar.load(ignore_discard=True, ignore_expires=True)
            self._jar = jar
            self.session.cookies = jar
            self.cookies_active = True
            self.log(f"[登录态] 已加载 youtube_tools 登录态 ({self.config.cookie_file.name})")
        except Exception as exc:
            self.log(f"[登录态] cookies 加载失败，将匿名访问: {exc}")

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "YouTubeDiscoveryClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _throttle(self) -> None:
        delay = random.uniform(self.config.min_delay_sec, self.config.max_delay_sec)
        elapsed = time.monotonic() - self._last_request_at
        if self._last_request_at > 0 and elapsed < delay:
            time.sleep(delay - elapsed)
        self._last_request_at = time.monotonic()

    def _ytdlp_base_cmd(self) -> list[str]:
        cmd = [self.config.ytdlp_bin, "--no-warnings"]
        if self.cookies_active and self.config.cookie_file.is_file():
            cmd.extend(["--cookies", str(self.config.cookie_file)])
        if self.config.proxy:
            cmd.extend(["--proxy", self.config.proxy])
        return cmd

    def fetch_watch_related(self, video_id: str, *, max_continuations: Optional[int] = None) -> WatchRelatedResult:
        self._throttle()
        url = f"https://www.youtube.com/watch?v={video_id}"
        resp = self.session.get(url, timeout=25)
        _check_response_safety(resp.url, resp.status_code, resp.text)
        if resp.status_code != 200:
            raise RuntimeError(f"观看页返回 HTTP {resp.status_code}")
        init_data = extract_yt_initial_data(resp.text)
        if not init_data:
            raise RuntimeError("观看页中未找到 ytInitialData")
        ytcfg = extract_ytcfg(resp.text)
        result = parse_watch_initial_data(video_id, init_data)
        result.api_key = ytcfg["api_key"]
        result.client_version = ytcfg["client_version"]

        # Optional continuation paging for more related recommendations
        pages = self.config.max_continuations if max_continuations is None else int(max_continuations)
        seen_ids = {r.video_id for r in result.related}
        token = result.continuation_token
        for _ in range(max(0, pages)):
            if not token or not result.api_key:
                break
            try:
                more, next_tok = self._fetch_continuation(token, result.api_key, result.client_version)
            except CircuitBreakError:
                raise
            except Exception as exc:
                self.log(f"[推荐翻页] {video_id} 翻页失败（已保留前 {len(result.related)} 条）: {exc}")
                break
            for rv in more:
                if rv.video_id not in seen_ids:
                    seen_ids.add(rv.video_id)
                    result.related.append(rv)
            token = next_tok
        result.continuation_token = token
        return result

    def _fetch_continuation(self, token: str, api_key: str, client_version: str) -> tuple[list[RelatedVideo], str]:
        self._throttle()
        endpoint = f"https://www.youtube.com/youtubei/v1/next?key={api_key}"
        headers = {
            "Content-Type": "application/json",
            "Origin": "https://www.youtube.com",
            "Referer": "https://www.youtube.com/",
        }
        if self._jar is not None:
            auth = _compute_sapisidhash(self._jar)
            if auth:
                headers["Authorization"] = auth
        body = {
            "context": {
                "client": {
                    "clientName": "WEB",
                    "clientVersion": client_version or "2.20261222.00.00",
                    "hl": "en",
                    "gl": "US",
                }
            },
            "continuation": token,
        }
        resp = self.session.post(endpoint, headers=headers, json=body, timeout=25)
        _check_response_safety(resp.url, resp.status_code, resp.text)
        if resp.status_code != 200:
            raise RuntimeError(f"continuation HTTP {resp.status_code}")
        payload = resp.json()
        return parse_continuation_payload(payload)

    def list_channel_videos(self, channel_url: str, *, limit: Optional[int] = None) -> ChannelListing:
        self._throttle()
        target = _format_channel_videos_url(channel_url)
        if not target:
            raise ValueError("empty channel_url")
        max_items = int(limit or self.config.channel_sample_limit)

        # Fast path: direct HTTP GET of /videos HTML parsing ytInitialData (reuses session & TLS)
        try:
            resp = self.session.get(target, timeout=25)
            _check_response_safety(resp.url, resp.status_code, resp.text)
            if resp.status_code == 404:
                raise RuntimeError("channel 404 does not exist")
            if resp.status_code == 200:
                init_data = extract_yt_initial_data(resp.text)
                if init_data:
                    alerts = init_data.get("alerts") or []
                    for al in alerts:
                        al_txt = json.dumps(al, ensure_ascii=False).lower()
                        if "does not exist" in al_txt or "terminated" in al_txt or "no longer available" in al_txt:
                            raise RuntimeError("channel does not exist or terminated")
                    parsed = parse_channel_videos_initial_data(init_data, limit=max_items)
                    if parsed is not None and parsed.videos:
                        if not parsed.handle and "/@" in target:
                            parsed.handle = extract_handle_from_base_url(target)
                        return parsed
        except CircuitBreakError:
            raise
        except RuntimeError as exc:
            if any(x in str(exc).lower() for x in ("404", "does not exist", "terminated")):
                raise
        except Exception:
            pass

        # Fallback: yt-dlp --flat-playlist
        cmd = [
            *self._ytdlp_base_cmd(),
            "--flat-playlist",
            "--playlist-end",
            str(max_items),
            "--dump-single-json",
            target,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, env=self.config.proxy_env())
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            _check_response_safety(target, 200, stderr)
            tail = stderr.splitlines()[-1][:240] if stderr else f"yt-dlp exit {proc.returncode}"
            raise RuntimeError(tail)
        data = json.loads(proc.stdout)
        entries = data.get("entries") or []
        videos: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            vid = str(entry.get("id") or "").strip()
            if not VIDEO_ID_RE.match(vid):
                continue
            dur = float(entry.get("duration") or 0.0)
            views = entry.get("view_count")
            videos.append(
                {
                    "video_id": vid,
                    "title": str(entry.get("title") or "").strip(),
                    "duration_sec": dur,
                    "views_text": f"{int(views):,}" if isinstance(views, (int, float)) and views > 0 else "",
                }
            )
        cid = str(data.get("channel_id") or "").strip()
        if not CHANNEL_ID_RE.match(cid):
            cid = ""
        handle = normalize_handle(str(data.get("uploader_id") or ""))
        if not handle and "/@" in target:
            handle = extract_handle_from_base_url(target)
        return ChannelListing(
            channel_id=cid,
            handle=handle,
            title=str(data.get("channel") or data.get("uploader") or data.get("title") or "").strip(),
            description=str(data.get("description") or "").strip(),
            subscriber_count=int(data.get("channel_follower_count") or 0),
            video_count_est=int(data.get("playlist_count") or len(videos)),
            videos=videos,
        )

    def list_playlist_videos(self, playlist_url: str, *, limit: int = 30) -> list[dict[str, Any]]:
        self._throttle()
        cmd = [
            *self._ytdlp_base_cmd(),
            "--flat-playlist",
            "--playlist-end",
            str(limit),
            "--dump-single-json",
            playlist_url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, env=self.config.proxy_env())
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            _check_response_safety(playlist_url, 200, stderr)
            tail = stderr.splitlines()[-1][:240] if stderr else f"yt-dlp exit {proc.returncode}"
            raise RuntimeError(tail)
        data = json.loads(proc.stdout)
        out: list[dict[str, Any]] = []
        for entry in data.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            vid = str(entry.get("id") or "").strip()
            if not VIDEO_ID_RE.match(vid):
                continue
            out.append(
                {
                    "video_id": vid,
                    "title": str(entry.get("title") or "").strip(),
                    "duration_sec": float(entry.get("duration") or 0.0),
                    "channel_id": str(entry.get("channel_id") or "").strip(),
                    "channel_title": str(entry.get("channel") or entry.get("uploader") or "").strip(),
                }
            )
        return out

    def search_videos(self, query: str, *, limit: Optional[int] = None) -> list[dict[str, Any]]:
        self._throttle()
        n = int(limit or self.config.keyword_search_limit)
        cmd = [
            *self._ytdlp_base_cmd(),
            "--flat-playlist",
            "--dump-single-json",
            f"ytsearch{n}:{query}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, env=self.config.proxy_env())
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            _check_response_safety("https://www.youtube.com/results", 200, stderr)
            tail = stderr.splitlines()[-1][:240] if stderr else f"yt-dlp exit {proc.returncode}"
            raise RuntimeError(tail)
        data = json.loads(proc.stdout)
        out: list[dict[str, Any]] = []
        for entry in data.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            vid = str(entry.get("id") or "").strip()
            if not VIDEO_ID_RE.match(vid):
                continue
            cid = str(entry.get("channel_id") or "").strip()
            if not CHANNEL_ID_RE.match(cid):
                cid = ""
            ch_url = str(entry.get("channel_url") or entry.get("uploader_url") or "")
            out.append(
                {
                    "video_id": vid,
                    "title": str(entry.get("title") or "").strip(),
                    "duration_sec": float(entry.get("duration") or 0.0),
                    "channel_id": cid,
                    "channel_handle": extract_handle_from_base_url(ch_url),
                    "channel_title": str(entry.get("channel") or entry.get("uploader") or "").strip(),
                    "views_text": f"{int(entry['view_count']):,}" if isinstance(entry.get("view_count"), (int, float)) else "",
                }
            )
        return out

    def probe_video_spec(self, video_id: str) -> SpecProbeResult:
        self._throttle()
        url = f"https://www.youtube.com/watch?v={video_id}"
        cmd = [
            *self._ytdlp_base_cmd(),
            "--no-playlist",
            "-J",
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=75, env=self.config.proxy_env())
        except subprocess.TimeoutExpired:
            return SpecProbeResult(video_id, False, "error", detail="yt-dlp 探测超时")
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            _check_response_safety(url, 200, stderr)
            tail = stderr.splitlines()[-1][:200] if stderr else f"yt-dlp exit {proc.returncode}"
            return SpecProbeResult(video_id, False, "error", detail=tail)
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return SpecProbeResult(video_id, False, "error", detail=f"JSON 解析失败: {exc}")
        return evaluate_formats_spec(
            payload,
            min_height=self.config.target_min_height,
            min_fps=self.config.target_min_fps,
        )
