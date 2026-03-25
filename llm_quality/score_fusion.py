from __future__ import annotations

from typing import Dict

from schemas import score_to_level


WEIGHTS = {
    "information_completeness": 0.20,
    "expression_clarity": 0.15,
    "noise_level_inverse": 0.15,
    "cross_source_consistency": 0.15,
    "anti_misleading_score": 0.15,
    "information_density": 0.20,
}


def fuse_scores(result: Dict, rule_features: Dict) -> Dict:
    scores = result["dimension_scores"]
    source_type = result.get("source_type", "hybrid")

    completeness = scores["information_completeness"]["score"]
    clarity = scores["expression_clarity"]["score"]
    noise_inv = scores["noise_level_inverse"]["score"]
    consistency = scores["cross_source_consistency"]["score"]
    anti_misleading = scores["anti_misleading_score"]["score"]
    density = scores["information_density"]["score"]

    if source_type == "visual_dominant":
        density = max(density, 60)

    if rule_features.get("garbage_ratio", 0) > 0.10:
        noise_inv = max(0, noise_inv - 15)

    if rule_features.get("repeat_ratio", 0) > 0.30:
        density = max(0, density - 10)
        noise_inv = max(0, noise_inv - 10)

    if rule_features.get("text_evidence_insufficient_rule"):
        completeness = min(completeness, 65)

    final_score = round(
        WEIGHTS["information_completeness"] * completeness
        + WEIGHTS["expression_clarity"] * clarity
        + WEIGHTS["noise_level_inverse"] * noise_inv
        + WEIGHTS["cross_source_consistency"] * consistency
        + WEIGHTS["anti_misleading_score"] * anti_misleading
        + WEIGHTS["information_density"] * density,
        2,
    )

    result["fused_dimension_scores"] = {
        "information_completeness": completeness,
        "expression_clarity": clarity,
        "noise_level_inverse": noise_inv,
        "cross_source_consistency": consistency,
        "anti_misleading_score": anti_misleading,
        "information_density": density,
    }
    result["final_score"] = final_score
    result["final_level"] = score_to_level(int(round(final_score)))
    result["rules_summary"] = rule_features
    return result
