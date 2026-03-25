from __future__ import annotations

import re
from typing import Dict


NOISE_PATTERNS = [
    r"(.)\1{4,}",
    r"[#＃]{2,}",
    r"\b(?:wow|omg|amazing|must watch|shocking)\b",
]


def safe_text(value: str) -> str:
    return value or ""


def repeated_ngram_ratio(text: str, n: int = 3) -> float:
    tokens = text.split()
    if len(tokens) < n * 2:
        return 0.0
    grams = [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    unique = len(set(grams))
    return max(0.0, 1.0 - unique / len(grams))


def garbage_ratio(text: str) -> float:
    if not text:
        return 0.0
    bad = sum(1 for ch in text if not (ch.isalnum() or ch.isspace() or ch in "#-_:,.!?/"))
    return bad / max(1, len(text))


def compute_rule_features(record: Dict) -> Dict:
    title = safe_text(record.get("title", ""))
    ocr = safe_text(record.get("ocr", ""))
    asr = safe_text(record.get("asr", ""))
    desc = safe_text(record.get("description", ""))
    hashtags = record.get("hashtags", []) or []
    merged = " ".join([title, ocr, asr, desc, " ".join(hashtags)]).strip()

    short_title = len(title.split()) <= 4 if title else True
    ocr_empty = len(ocr.strip()) == 0
    asr_empty = len(asr.strip()) == 0
    hashtag_count = len(hashtags)
    repeat_ratio = repeated_ngram_ratio(merged)
    garbage = garbage_ratio(merged)
    noise_hits = sum(1 for p in NOISE_PATTERNS if re.search(p, merged, flags=re.I))

    text_evidence_insufficient = (
        short_title and ocr_empty and asr_empty
    ) or (len(merged.split()) <= 8)

    suspect_visual_dominant = (
        short_title and ocr_empty and asr_empty and hashtag_count <= 3
    )

    return {
        "short_title": short_title,
        "ocr_empty": ocr_empty,
        "asr_empty": asr_empty,
        "hashtag_count": hashtag_count,
        "repeat_ratio": round(repeat_ratio, 4),
        "garbage_ratio": round(garbage, 4),
        "noise_pattern_hits": noise_hits,
        "text_evidence_insufficient_rule": text_evidence_insufficient,
        "suspect_visual_dominant_rule": suspect_visual_dominant,
    }
