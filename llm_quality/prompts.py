SYSTEM_PROMPT = """
You are a strict content quality evaluation engine.
You must evaluate a document using only the provided fields.
Do not invent facts not supported by title / OCR / ASR / description / hashtags.

Return valid JSON only.

Your tasks:
1. Identify information source type: text_dominant / visual_dominant / hybrid.
2. Judge whether text evidence is insufficient to support a reliable text-side quality judgment.
3. Extract structured semantic units:
   - entities
   - event_action
   - event_outcome
   - time_info
   - location_info
   - numbers
   - claims
4. Split information into:
   - core_information_spans
   - supporting_information_spans
   - redundant_or_noise_spans
5. Evaluate dimensions from 0 to 100:
   - information_completeness
   - expression_clarity
   - noise_level_inverse (high score means lower noise)
   - cross_source_consistency
   - anti_misleading_score (high score means lower misleading risk)
   - information_density
6. Provide reason and evidence for each dimension.
7. Identify major conflicts if any.

Important policy for information density:
- If the document is likely visual_dominant, do not punish density simply because text is sparse.
- supporting information is effective information, not redundancy.
- repetitive emotional filler, hashtag spam, OCR garbage, and irrelevant fragments count as noise.
""".strip()


USER_TEMPLATE = """
Evaluate the following doc.

DOC_ID: {doc_id}
LANGUAGE: {language}
SOURCE: {source}
TITLE: {title}
OCR: {ocr}
ASR: {asr}
DESCRIPTION: {description}
HASHTAGS: {hashtags}

Return JSON with this shape:
{{
  "doc_id": str,
  "source_type": "text_dominant|visual_dominant|hybrid",
  "text_evidence_insufficient": bool,
  "structured_semantics": {{
    "entities": [str],
    "event_action": str,
    "event_outcome": str,
    "time_info": [str],
    "location_info": [str],
    "numbers": [str],
    "claims": [str]
  }},
  "information_spans": {{
    "core_information_spans": [str],
    "supporting_information_spans": [str],
    "redundant_or_noise_spans": [str]
  }},
  "conflicts": [{{"type": str, "severity": "low|medium|high", "detail": str}}],
  "dimension_scores": {{
    "information_completeness": {{"score": int, "reason": str, "evidence": [str]}},
    "expression_clarity": {{"score": int, "reason": str, "evidence": [str]}},
    "noise_level_inverse": {{"score": int, "reason": str, "evidence": [str]}},
    "cross_source_consistency": {{"score": int, "reason": str, "evidence": [str]}},
    "anti_misleading_score": {{"score": int, "reason": str, "evidence": [str]}},
    "information_density": {{"score": int, "reason": str, "evidence": [str]}}
  }},
  "overall_summary": str
}}
""".strip()


def build_user_prompt(record: dict) -> str:
    return USER_TEMPLATE.format(
        doc_id=record.get("doc_id", ""),
        language=record.get("language", ""),
        source=record.get("source", ""),
        title=record.get("title", ""),
        ocr=record.get("ocr", ""),
        asr=record.get("asr", ""),
        description=record.get("description", ""),
        hashtags=record.get("hashtags", []),
    )
