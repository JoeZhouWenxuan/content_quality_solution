from __future__ import annotations

from typing import Iterable, List

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize_hashtags(value) -> str:
    if isinstance(value, list):
        return " ".join(map(str, value))
    if pd.isna(value):
        return ""
    return str(value)


def merged_text(df: pd.DataFrame) -> List[str]:
    title = df["title"].fillna("").astype(str)
    ocr = df["ocr"].fillna("").astype(str)
    asr = df["asr"].fillna("").astype(str)
    desc = df["description"].fillna("").astype(str)
    hashtags = df["hashtags"].apply(normalize_hashtags)
    return (title + " [SEP] " + ocr + " [SEP] " + asr + " [SEP] " + desc + " [SEP] " + hashtags).tolist()


def rule_features(df: pd.DataFrame) -> pd.DataFrame:
    title = df["title"].fillna("").astype(str)
    ocr = df["ocr"].fillna("").astype(str)
    asr = df["asr"].fillna("").astype(str)
    desc = df["description"].fillna("").astype(str)
    hashtags = df["hashtags"].apply(normalize_hashtags)
    merged = title + " " + ocr + " " + asr + " " + desc + " " + hashtags

    feat = pd.DataFrame()
    feat["title_token_len"] = title.apply(lambda x: len(x.split()))
    feat["ocr_token_len"] = ocr.apply(lambda x: len(x.split()))
    feat["asr_token_len"] = asr.apply(lambda x: len(x.split()))
    feat["desc_token_len"] = desc.apply(lambda x: len(x.split()))
    feat["merged_token_len"] = merged.apply(lambda x: len(x.split()))
    feat["ocr_empty"] = (ocr.str.strip() == "").astype(int)
    feat["asr_empty"] = (asr.str.strip() == "").astype(int)
    feat["desc_empty"] = (desc.str.strip() == "").astype(int)
    feat["hashtag_count"] = hashtags.apply(lambda x: len([t for t in x.split() if t]))
    feat["punct_ratio"] = merged.apply(lambda x: sum(1 for ch in x if ch in "!?.,#") / max(1, len(x)))
    feat["digit_ratio"] = merged.apply(lambda x: sum(1 for ch in x if ch.isdigit()) / max(1, len(x)))
    return feat


class TextFeatureEncoder:
    def __init__(self, max_features: int = 5000) -> None:
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=1)
        self.rule_columns: List[str] = []

    def fit_transform(self, df: pd.DataFrame):
        text = merged_text(df)
        X_text = self.vectorizer.fit_transform(text)
        X_rule_df = rule_features(df)
        self.rule_columns = list(X_rule_df.columns)
        X_rule = X_rule_df.values
        return hstack([X_text, X_rule])

    def transform(self, df: pd.DataFrame):
        text = merged_text(df)
        X_text = self.vectorizer.transform(text)
        X_rule_df = rule_features(df)
        X_rule = X_rule_df[self.rule_columns].values
        return hstack([X_text, X_rule])
