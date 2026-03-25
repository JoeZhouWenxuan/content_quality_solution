from __future__ import annotations

from typing import Any, Dict


DIMENSION_KEYS = [
    "information_completeness",
    "expression_clarity",
    "noise_level_inverse",
    "cross_source_consistency",
    "anti_misleading_score",
    "information_density",
]


def clamp_score(value: Any) -> int:
    try:
        score = int(round(float(value)))
    except Exception:
        score = 50
    return max(0, min(100, score))


def score_to_level(score: int) -> str:
    if score >= 80:
        return "high"
    if score >= 50:
        return "medium"
    return "low"


def normalize_result(payload: Dict[str, Any], fallback_doc_id: str) -> Dict[str, Any]:
    payload = payload or {}
    result: Dict[str, Any] = {
        "doc_id": payload.get("doc_id") or fallback_doc_id,
        "source_type": payload.get("source_type", "hybrid"),
        "text_evidence_insufficient": bool(payload.get("text_evidence_insufficient", False)),
        "structured_semantics": payload.get("structured_semantics", {}),
        "information_spans": payload.get("information_spans", {}),
        "conflicts": payload.get("conflicts", []),
        "dimension_scores": {},
        "overall_summary": payload.get("overall_summary", ""),
    }

    raw_scores = payload.get("dimension_scores", {}) or {}
    for key in DIMENSION_KEYS:
        item = raw_scores.get(key, {}) or {}
        score = clamp_score(item.get("score", 50))
        result["dimension_scores"][key] = {
            "score": score,
            "level": score_to_level(score),
            "reason": item.get("reason", ""),
            "evidence": item.get("evidence", []),
        }
    return result
