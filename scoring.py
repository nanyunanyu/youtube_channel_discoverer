"""Language detection, channel relevance scoring, and queue prioritization."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from .config import (
    CHINA_POLITICS_TERMS,
    CONVERSATION_POSITIVE,
    EMPTY_HAND_NON_OBJECT_TERMS,
    HARD_NEGATIVE_TERMS,
    NEWS_LOGO_MARKERS,
    OBJECT_INTERACTION_POSITIVE,
    SOFT_NEGATIVE_TERMS,
    STREET_INTERVIEW_TERMS,
)

_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]")
_HAN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_THAI_RE = re.compile(r"[\u0e00-\u0e7f]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒß]+")
_NON_SPACE_RE = re.compile(r"\S")

_FR_STOP = frozenset(
    {
        "le", "la", "les", "des", "une", "un", "est", "pour", "avec", "dans",
        "sur", "pas", "plus", "vous", "nous", "tout", "mais", "qui", "que",
        "aux", "ce", "cette", "ces", "son", "ses", "leur", "être", "faire",
        "comment", "pourquoi", "recette", "cuisine", "entretien", "rue",
    }
)
_FR_DIACRITICS_RE = re.compile(r"[éèêëàâçùûîïôœÉÈÊËÀÂÇÙÛÎÏÔŒ]")

_DE_STOP = frozenset(
    {
        "der", "die", "das", "und", "ist", "ein", "eine", "einen", "einem",
        "nicht", "mit", "von", "für", "auf", "wie", "wir", "ihr", "ich",
        "sie", "über", "aus", "bei", "nach", "auch", "noch", "nur", "oder",
        "kochen", "rezept", "küche", "backen", "straße", "umfrage", "gespräch",
    }
)
_DE_DIACRITICS_RE = re.compile(r"[äöüßÄÖÜ]")

_EN_STOP = frozenset(
    {
        "the", "and", "to", "of", "in", "for", "with", "how", "what", "why",
        "you", "your", "this", "that", "from", "are", "is", "on", "at", "by",
        "my", "our", "we", "they", "can", "best", "real", "new", "make", "out",
        "about", "into", "when", "who", "vs",
    }
)

_OTHER_LATIN_STOP = frozenset(
    {
        # Spanish / Portuguese / Italian / Turkish / Indonesian markers to avoid mislabeling as EN
        "el", "los", "las", "con", "por", "para", "como", "más", "que", "cómo",
        "qué", "está", "não", "com", "você", "uma", "gli", "della", "sono",
        "che", "yang", "dan", "dengan", "untuk", "tidak", "ini", "itu", "bisa",
        "bir", "ve", "ile", "için",
    }
)


@dataclass
class LanguageResult:
    language: str
    confidence: float
    mixed_zh_en: bool = False
    stats: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScoreResult:
    content_kind: str
    language: str
    language_confidence: float
    mixed_zh_en: bool
    relevance_score: float
    passed_tier1: bool
    reject_reason: str
    breakdown: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _match_terms(text_lower: str, terms: Sequence[str]) -> list[str]:
    hits: list[str] = []
    for term in terms:
        t = term.lower().strip()
        if not t:
            continue
        if t.isascii() and len(t) <= 4 and t.isalpha():
            if re.search(rf"\b{re.escape(t)}\b", text_lower):
                hits.append(term)
        elif t in text_lower:
            hits.append(term)
    return hits


def detect_language(texts: Sequence[str]) -> LanguageResult:
    """Heuristically classify text language into zh/en/ja/fr/de/other."""
    joined = " ".join(str(t or "") for t in texts if str(t or "").strip())
    if not joined:
        return LanguageResult("other", 0.0, stats={"empty": True})

    non_space = max(1, len(_NON_SPACE_RE.findall(joined)))
    kana = len(_HIRAGANA_KATAKANA_RE.findall(joined))
    han = len(_HAN_RE.findall(joined))
    hangul = len(_HANGUL_RE.findall(joined))
    cyrillic = len(_CYRILLIC_RE.findall(joined))
    arabic = len(_ARABIC_RE.findall(joined))
    thai = len(_THAI_RE.findall(joined))
    devanagari = len(_DEVANAGARI_RE.findall(joined))

    words = [w.lower() for w in _LATIN_WORD_RE.findall(joined)]
    word_count = len(words)
    en_hits = sum(1 for w in words if w in _EN_STOP)
    fr_hits = sum(1 for w in words if w in _FR_STOP)
    de_hits = sum(1 for w in words if w in _DE_STOP)
    other_latin_hits = sum(1 for w in words if w in _OTHER_LATIN_STOP)
    fr_dia = len(_FR_DIACRITICS_RE.findall(joined))
    de_dia = len(_DE_DIACRITICS_RE.findall(joined))

    stats = {
        "kana": kana,
        "han": han,
        "hangul": hangul,
        "word_count": word_count,
        "en_hits": en_hits,
        "fr_hits": fr_hits,
        "de_hits": de_hits,
        "other_latin_hits": other_latin_hits,
    }

    # Mixed Chinese-English indicator (e.g. Chinese learning podcasts titled in English)
    mixed_zh_en = han >= 4 and word_count >= 5

    if hangul >= 4 and hangul >= kana and hangul * 3 >= han:
        return LanguageResult("other", min(0.95, hangul / non_space + 0.4), mixed_zh_en=False, stats={**stats, "script": "hangul"})
    if kana >= 3 and (kana / non_space >= 0.04 or kana >= han * 0.15):
        return LanguageResult("ja", min(0.98, 0.55 + (kana + han) / non_space), mixed_zh_en=False, stats=stats)
    if han >= 4 and (han / non_space >= 0.10 or (han >= 8 and han >= kana * 3)):
        # Wait: if English words overwhelmingly dominate (e.g., "Learn Chinese HSK2 ... 一就"), mark lower confidence
        conf = min(0.98, 0.5 + han / non_space)
        if mixed_zh_en and en_hits >= 4 and han < word_count * 1.2:
            conf = min(conf, 0.6)
        return LanguageResult("zh", conf, mixed_zh_en=mixed_zh_en, stats=stats)

    non_latin_other = max(cyrillic, arabic, thai, devanagari)
    if non_latin_other >= 5 and non_latin_other / non_space >= 0.12:
        return LanguageResult("other", min(0.95, 0.5 + non_latin_other / non_space), mixed_zh_en=False, stats={**stats, "script": "non_latin"})

    # Check non-EN/FR/DE Latin languages (e.g. Spanish/Portuguese/Indonesian) before defaulting to English
    fr_score = fr_hits * 2.0 + fr_dia * 1.2
    de_score = de_hits * 2.0 + de_dia * 1.5
    en_score = en_hits * 1.8
    other_score = other_latin_hits * 1.9

    if word_count == 0:
        return LanguageResult("other", 0.2, mixed_zh_en=False, stats=stats)

    best_latin = max(
        ("fr", fr_score),
        ("de", de_score),
        ("en", en_score),
        ("other", other_score),
        key=lambda item: item[1],
    )
    lang, top = best_latin
    if lang == "fr" and fr_score >= 3.0 and fr_score > en_score * 0.9:
        return LanguageResult("fr", min(0.95, 0.45 + fr_score / max(6.0, word_count)), mixed_zh_en=False, stats=stats)
    if lang == "de" and de_score >= 3.0 and de_score > en_score * 0.9:
        return LanguageResult("de", min(0.95, 0.45 + de_score / max(6.0, word_count)), mixed_zh_en=False, stats=stats)
    if lang == "other" and other_score >= 4.0 and other_score > en_score * 1.1:
        return LanguageResult("other", min(0.9, 0.45 + other_score / max(8.0, word_count)), mixed_zh_en=False, stats=stats)
    if en_score >= 1.8 or (word_count >= 4 and fr_dia == 0 and de_dia == 0 and other_latin_hits == 0):
        conf = min(0.95, 0.45 + en_score / max(6.0, word_count))
        return LanguageResult("en", conf, mixed_zh_en=mixed_zh_en, stats=stats)
    if fr_dia >= 2 and fr_score >= de_score:
        return LanguageResult("fr", 0.55, mixed_zh_en=False, stats=stats)
    if de_dia >= 2:
        return LanguageResult("de", 0.55, mixed_zh_en=False, stats=stats)
    return LanguageResult("other", 0.3, mixed_zh_en=False, stats=stats)


def score_channel(
    title: str,
    sample_titles: Sequence[str],
    *,
    description: str = "",
    median_dur_sec: float = 0.0,
    video_count: int = 0,
    discovered_from_count: int = 0,
    hint_kind: str = "",
    hint_lang: str = "",
    min_videos: int = 4,
    min_video_duration_sec: float = 120.0,
    min_relevance_score: float = 30.0,
) -> ScoreResult:
    """Compute Tier-1 metadata score for a YouTube channel."""
    clean_samples = [str(s or "").strip() for s in sample_titles if str(s or "").strip()]
    lang_inputs = [title, *clean_samples[:20]]
    if description:
        lang_inputs.append(description[:400])
    lang_res = detect_language(lang_inputs)
    eff_lang = lang_res.language
    if eff_lang == "other" and lang_res.confidence < 0.35 and hint_lang in {"zh", "en", "ja", "fr", "de"}:
        eff_lang = hint_lang

    combined_header = f"{title} {description[:500]}".lower()
    all_titles_lower = [s.lower() for s in clean_samples]
    full_text = (combined_header + " " + " ".join(all_titles_lower)).strip()

    conv_header_hits = _match_terms(combined_header, CONVERSATION_POSITIVE)
    obj_header_hits = _match_terms(combined_header, OBJECT_INTERACTION_POSITIVE)
    conv_video_hits = sum(1 for t in all_titles_lower if _match_terms(t, CONVERSATION_POSITIVE))
    obj_video_hits = sum(1 for t in all_titles_lower if _match_terms(t, OBJECT_INTERACTION_POSITIVE))

    denom = max(1, len(all_titles_lower))
    conv_ratio = conv_video_hits / denom if all_titles_lower else 0.0
    obj_ratio = obj_video_hits / denom if all_titles_lower else 0.0

    # Unique terms across corpus (avoid double counting giant lists)
    conv_unique = len(set(_match_terms(full_text, CONVERSATION_POSITIVE)))
    obj_unique = len(set(_match_terms(full_text, OBJECT_INTERACTION_POSITIVE)))

    conv_raw = min(22.0, len(set(conv_header_hits)) * 8.0) + conv_ratio * 42.0 + min(18.0, conv_unique * 4.5)
    obj_raw = min(22.0, len(set(obj_header_hits)) * 8.0) + obj_ratio * 42.0 + min(18.0, obj_unique * 4.5)

    # Light tie-break nudge from seed/search hint (never overrides strong signal)
    if hint_kind == "conversation":
        conv_raw += 6.0
    elif hint_kind == "object_interaction":
        obj_raw += 6.0

    if conv_raw >= obj_raw:
        kind = "conversation"
        base_score = conv_raw
    else:
        kind = "object_interaction"
        base_score = obj_raw

    # Hard & soft negative checks + dedicated street-interview / China-politics / empty-hand filters
    street_header_hits = _match_terms(combined_header, STREET_INTERVIEW_TERMS)
    street_video_hits = sum(1 for t in all_titles_lower if _match_terms(t, STREET_INTERVIEW_TERMS))
    street_ratio = street_video_hits / denom if all_titles_lower else 0.0

    pol_header_hits = _match_terms(combined_header, CHINA_POLITICS_TERMS)
    pol_video_hits = sum(1 for t in all_titles_lower if _match_terms(t, CHINA_POLITICS_TERMS))
    pol_ratio = pol_video_hits / denom if all_titles_lower else 0.0

    empty_hand_header_hits = _match_terms(combined_header, EMPTY_HAND_NON_OBJECT_TERMS)
    empty_hand_video_hits = sum(1 for t in all_titles_lower if _match_terms(t, EMPTY_HAND_NON_OBJECT_TERMS))
    empty_hand_ratio = empty_hand_video_hits / denom if all_titles_lower else 0.0

    hard_video_hits = sum(1 for t in all_titles_lower if _match_terms(t, HARD_NEGATIVE_TERMS))
    hard_header_hits = _match_terms(combined_header, HARD_NEGATIVE_TERMS)
    soft_video_hits = sum(1 for t in all_titles_lower if _match_terms(t, SOFT_NEGATIVE_TERMS))
    soft_header_hits = _match_terms(combined_header, SOFT_NEGATIVE_TERMS)
    news_hits = _match_terms(title.lower(), NEWS_LOGO_MARKERS)

    hard_ratio = hard_video_hits / denom if all_titles_lower else 0.0
    soft_ratio = soft_video_hits / denom if all_titles_lower else 0.0

    penalty = 0.0
    if hard_header_hits:
        penalty += 35.0
    penalty += min(45.0, hard_ratio * 60.0)
    if soft_header_hits:
        penalty += 12.0
    penalty += min(28.0, soft_ratio * 32.0)
    if kind == "object_interaction" and (empty_hand_header_hits or empty_hand_ratio >= 0.30):
        penalty += 25.0
    # Note: Hard subtitles and watermarks/channel logos are allowed; NEWS_LOGO_MARKERS are kept only as metadata tags.

    # Structural bonuses / penalties
    cooccur_bonus = min(20.0, max(0, int(discovered_from_count) - 1) * 7.0)
    dur_bonus = 0.0
    if median_dur_sec >= 480:
        dur_bonus = 10.0
    elif median_dur_sec >= 240:
        dur_bonus = 7.0
    elif median_dur_sec >= min_video_duration_sec:
        dur_bonus = 3.0
    elif median_dur_sec > 0 and median_dur_sec < 90:
        penalty += 35.0

    catalog_bonus = 0.0
    if video_count >= 20:
        catalog_bonus = 6.0
    elif video_count >= 10:
        catalog_bonus = 3.0

    total = max(0.0, min(100.0, base_score + cooccur_bonus + dur_bonus + catalog_bonus - penalty))

    reject_reason = ""
    if video_count > 0 and video_count < min_videos:
        reject_reason = f"视频数过少 ({video_count}<{min_videos})"
    elif median_dur_sec > 0 and median_dur_sec < 75.0:
        reject_reason = f"疑似Shorts频道 (中位时长 {median_dur_sec:.0f}s)"
    elif pol_header_hits or pol_video_hits >= 2 or pol_ratio >= 0.15:
        hit_label = ",".join(pol_header_hits[:2]) or f"{pol_video_hits}条命中"
        reject_reason = f"命中涉政排除词 ({hit_label})"
    elif street_header_hits or street_video_hits >= 2 or street_ratio >= 0.20:
        hit_label = ",".join(street_header_hits[:2]) or f"{street_video_hits}条命中"
        reject_reason = f"命中街头采访排除词 ({hit_label})"
    elif hard_header_hits or hard_ratio >= 0.45:
        hit_label = ",".join(hard_header_hits[:2]) or f"{hard_ratio:.0%}"
        reject_reason = f"命中硬负向词 ({hit_label})"
    elif kind == "object_interaction" and empty_hand_header_hits and not obj_header_hits and obj_ratio < 0.50:
        reject_reason = f"手中无实物/非物体交互域 ({','.join(empty_hand_header_hits[:2])})"
    elif kind == "object_interaction" and all_titles_lower and not (
        (obj_video_hits >= 2 and obj_ratio >= 0.30) or (len(obj_header_hits) >= 1 and obj_video_hits >= 2)
    ):
        reject_reason = f"缺乏明确物体交互证据 ({obj_video_hits}/{len(all_titles_lower)}条命中)"
    elif total < min_relevance_score:
        reject_reason = f"相关性分不足 ({total:.1f}<{min_relevance_score:.1f})"

    breakdown = {
        "conv_raw": round(conv_raw, 1),
        "obj_raw": round(obj_raw, 1),
        "conv_video_hits": conv_video_hits,
        "obj_video_hits": obj_video_hits,
        "sample_count": len(all_titles_lower),
        "cooccur_bonus": round(cooccur_bonus, 1),
        "dur_bonus": round(dur_bonus, 1),
        "catalog_bonus": round(catalog_bonus, 1),
        "penalty": round(penalty, 1),
        "street_hits": street_header_hits[:3],
        "street_video_hits": street_video_hits,
        "pol_hits": pol_header_hits[:3],
        "pol_video_hits": pol_video_hits,
        "empty_hand_hits": empty_hand_header_hits[:3],
        "hard_header_hits": hard_header_hits[:4],
        "soft_header_hits": soft_header_hits[:4],
        "hard_ratio": round(hard_ratio, 2),
        "soft_ratio": round(soft_ratio, 2),
        "news_hits": news_hits[:2],
        "lang_stats": lang_res.stats,
    }
    return ScoreResult(
        content_kind=kind,
        language=eff_lang,
        language_confidence=round(lang_res.confidence, 2),
        mixed_zh_en=lang_res.mixed_zh_en,
        relevance_score=round(total, 1),
        passed_tier1=not reject_reason,
        reject_reason=reject_reason,
        breakdown=breakdown,
    )


def score_video_for_queue(
    title: str,
    channel_title: str = "",
    *,
    hint_kind: str = "",
    depth: int = 0,
    discovered_from_count: int = 0,
    source_type: str = "",
) -> float:
    """Priority score for watch-page expansion queue."""
    text = f"{channel_title} {title}".lower()
    conv_hits = len(_match_terms(text, CONVERSATION_POSITIVE))
    obj_hits = len(_match_terms(text, OBJECT_INTERACTION_POSITIVE))
    hard_hits = len(_match_terms(text, HARD_NEGATIVE_TERMS))
    soft_hits = len(_match_terms(text, SOFT_NEGATIVE_TERMS))
    street_hits = len(_match_terms(text, STREET_INTERVIEW_TERMS))
    pol_hits = len(_match_terms(text, CHINA_POLITICS_TERMS))

    if hint_kind == "conversation":
        rel = conv_hits * 12.0 + obj_hits * 2.0
    elif hint_kind == "object_interaction":
        rel = obj_hits * 12.0 + conv_hits * 2.0
    else:
        rel = max(conv_hits, obj_hits) * 12.0

    seed_boost = 40.0 if source_type in {"links_db", "xlsx", "manual"} else (25.0 if source_type == "keyword" else 0.0)
    cooccur_boost = min(24.0, max(0, discovered_from_count - 1) * 8.0)
    depth_penalty = depth * 9.0
    neg_penalty = hard_hits * 35.0 + soft_hits * 10.0 + street_hits * 50.0 + pol_hits * 60.0
    return round(seed_boost + rel + cooccur_boost - depth_penalty - neg_penalty, 2)


def is_likely_short(title: str, duration_sec: float = 0.0) -> bool:
    if duration_sec > 0 and duration_sec <= 65.0:
        return True
    tl = (title or "").lower()
    return "#shorts" in tl or "#short " in tl
