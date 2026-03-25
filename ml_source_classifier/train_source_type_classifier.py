from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from feature_builder import TextFeatureEncoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--model_out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.train_csv)
    y = df["label"].astype(str)

    train_df, valid_df, y_train, y_valid = train_test_split(
        df, y, test_size=0.25, random_state=42, stratify=y
    )

    encoder = TextFeatureEncoder(max_features=5000)
    X_train = encoder.fit_transform(train_df)
    X_valid = encoder.transform(valid_df)

    model = LogisticRegression(max_iter=400, class_weight="balanced", multi_class="auto")
    model.fit(X_train, y_train)
    pred = model.predict(X_valid)
    print(classification_report(y_valid, pred, digits=4))

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"encoder": encoder, "model": model}, args.model_out)
    print(f"saved to {args.model_out}")


if __name__ == "__main__":
    main()
