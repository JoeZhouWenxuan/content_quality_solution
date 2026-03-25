from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable

from llm_client import LLMClient
from prompts import SYSTEM_PROMPT, build_user_prompt
from rule_features import compute_rule_features
from schemas import normalize_result
from score_fusion import fuse_scores


def load_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    args = parser.parse_args()

    client = LLMClient()
    output_rows = []

    for record in load_jsonl(Path(args.input)):
        doc_id = record.get("doc_id", "")
        rule_feats = compute_rule_features(record)
        llm_payload = client.chat_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_user_prompt(record),
        )
        normalized = normalize_result(llm_payload, fallback_doc_id=doc_id)
        fused = fuse_scores(normalized, rule_feats)
        output_rows.append(fused)

    write_jsonl(Path(args.output), output_rows)


if __name__ == "__main__":
    main()
