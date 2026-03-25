from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--input_json", required=True)
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    encoder = bundle["encoder"]
    model = bundle["model"]

    rows = load_jsonl(args.input_json)
    df = pd.DataFrame(rows)
    X = encoder.transform(df)
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)

    for row, p, y in zip(rows, prob, pred):
        print(json.dumps({
            "doc_id": row.get("doc_id"),
            "text_evidence_insufficient_pred": int(y),
            "score": round(float(p), 4)
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
