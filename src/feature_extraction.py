from dataclasses import dataclass
from typing import Optional, Tuple

import joblib
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


@dataclass
class VectorizerConfig:
    method: str = "tfidf"
    ngram_range: Tuple[int, int] = (1, 2)
    max_features: Optional[int] = 5000


class FeatureExtractor:
    def __init__(self, config: VectorizerConfig) -> None:
        self.config = config
        self.vectorizer = self._build_vectorizer()

    def _build_vectorizer(self):
        if self.config.method.lower() == "bow":
            return CountVectorizer(
                ngram_range=self.config.ngram_range,
                max_features=self.config.max_features,
            )
        return TfidfVectorizer(
            ngram_range=self.config.ngram_range,
            max_features=self.config.max_features,
            sublinear_tf=True,
        )

    def fit_transform(self, texts):
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts):
        return self.vectorizer.transform(texts)

    def save(self, path):
        joblib.dump(self.vectorizer, path)

    @staticmethod
    def load(path):
        extractor = FeatureExtractor(VectorizerConfig())
        extractor.vectorizer = joblib.load(path)
        return extractor

