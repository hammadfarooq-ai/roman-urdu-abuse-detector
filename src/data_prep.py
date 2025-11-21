import json
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import pandas as pd

from . import config


ROMAN_URDU_STOPWORDS: Tuple[str, ...] = (
    "ka",
    "ki",
    "ke",
    "ko",
    "se",
    "mein",
    "hai",
    "hain",
    "tha",
    "thi",
    "ho",
    "bhi",
    "aur",
    "ye",
    "woh",
    "kuch",
    "koi",
    "tum",
    "tumhara",
    "meri",
    "mera",
    "hum",
    "un",
    "par",
    "per",
    "bohat",
    "bahut",
    "magar",
    "lekin",
    "agar",
    "kyun",
    "kyon",
    "kyunki",
    "ky",
    "ab",
    "to",
    "ya",
)


@dataclass
class DataQualityReport:
    missing: Dict[str, int]
    duplicates: int
    outliers: int
    total_rows: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "missing": {k: int(v) for k, v in self.missing.items()},
            "duplicates": int(self.duplicates),
            "outliers": int(self.outliers),
            "total_rows": int(self.total_rows),
        }


class DataPreprocessor:
    """Utility class for cleaning and normalizing Roman Urdu comments."""

    def __init__(self, stopwords: Iterable[str] = ROMAN_URDU_STOPWORDS) -> None:
        self.stopwords = set(stopwords)
        self.url_pattern = re.compile(r"http\S+|www\.[a-z0-9./]+", flags=re.IGNORECASE)
        self.mention_pattern = re.compile(r"@[A-Za-z0-9_]+")
        self.punctuation_pattern = re.compile(r"[^a-zA-Z0-9\s]")

    def load_dataset(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        return df

    def summarize_missing(self, df: pd.DataFrame) -> Dict[str, int]:
        missing = df.isna().sum().to_dict()
        print(f"Missing values per column: {missing}")
        return missing

    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[config.TEXT_COLUMN] = df[config.TEXT_COLUMN].fillna(" ")
        df = df.dropna(subset=[config.TARGET_COLUMN])
        return df

    def summarize_duplicates(self, df: pd.DataFrame) -> int:
        duplicate_count = df.duplicated().sum()
        print(f"Duplicate rows: {duplicate_count}")
        return duplicate_count

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop_duplicates().reset_index(drop=True)

    def summarize_outliers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        length_series = df[config.TEXT_COLUMN].astype(str).str.len()
        q1, q3 = length_series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = max(q1 - 1.5 * iqr, 1)
        upper = q3 + 1.5 * iqr
        mask = (length_series < lower) | (length_series > upper)
        outliers = df[mask]
        print(f"Potential noisy/outlier rows: {mask.sum()}")
        return outliers, int(mask.sum())

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        text = text.lower()
        text = self.url_pattern.sub(" ", text)
        text = self.mention_pattern.sub(" ", text)
        text = text.replace("#", " ")
        text = self.punctuation_pattern.sub(" ", text)
        text = re.sub(r"\d+", " ", text)
        tokens = [tok for tok in text.split() if tok not in self.stopwords and len(tok) > 1]
        normalized = " ".join(tokens)
        return re.sub(r"\s+", " ", normalized).strip()

    def preprocess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, DataQualityReport]:
        config.ensure_directories()
        df = df[[config.TEXT_COLUMN, config.TARGET_COLUMN]].copy()

        missing = self.summarize_missing(df)
        df = self.handle_missing(df)

        duplicates = self.summarize_duplicates(df)
        df = self.remove_duplicates(df)

        outliers_df, outlier_count = self.summarize_outliers(df)
        if not outliers_df.empty:
            df = df.drop(outliers_df.index)

        df[config.TEXT_COLUMN] = df[config.TEXT_COLUMN].astype(str).apply(self.clean_text)
        df = df[df[config.TEXT_COLUMN].str.strip().astype(bool)]
        df = df.reset_index(drop=True)

        report = DataQualityReport(
            missing=missing,
            duplicates=duplicates,
            outliers=outlier_count,
            total_rows=len(df),
        )

        config.ensure_directories()
        with open(config.QUALITY_REPORT_PATH, "w", encoding="utf-8") as fp:
            json.dump(report.to_dict(), fp, indent=2)

        return df, report

