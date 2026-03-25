from __future__ import annotations

import argparse
import json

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
    prob = model.predict_proba(X)
    labels = list(model.classes_)
    pred = model.predict(X)

    for row, p_vec, y in zip(rows, prob, pred):
        score_map = {label: round(float(score), 4) for label, score in zip(labels, p_vec)}
        print(json.dumps({
            "doc_id": row.get("doc_id"),
            "source_type_pred": y,
            "scores": score_map,
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
