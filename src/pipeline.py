from pathlib import Path
from typing import Optional

import pandas as pd

from . import config
from .data_prep import DataPreprocessor
from .feature_extraction import FeatureExtractor, VectorizerConfig
from .model_training import ModelTrainer


def _resolve_data_path(custom_path: Optional[str]) -> Path:
    if custom_path:
        return Path(custom_path)
    if config.RAW_DATA_PATH.exists():
        return config.RAW_DATA_PATH
    if config.SAMPLE_DATA_PATH.exists():
        print(
            "WARNING: Falling back to sample dataset. "
            "Replace data/raw/roman_urdu_dataset.csv with your collected data."
        )
        return config.SAMPLE_DATA_PATH
    raise FileNotFoundError(
        "Dataset not found. Please place your CSV at data/raw/roman_urdu_dataset.csv"
    )


def run_pipeline(dataset_path: Optional[str] = None) -> None:
    config.ensure_directories()
    data_path = _resolve_data_path(dataset_path)
    print(f"Loading dataset from {data_path}")

    df = pd.read_csv(data_path, keep_default_na=False)
    preprocessor = DataPreprocessor()
    cleaned_df, report = preprocessor.preprocess(df)
    cleaned_df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    print(f"Cleaned dataset saved to {config.PROCESSED_DATA_PATH}")
    print(f"Data quality report: {report.to_dict()}")

    vectorizer_cfg = VectorizerConfig(
        method=config.VECTORIZER_TYPE,
        ngram_range=config.NGRAM_RANGE,
        max_features=config.MAX_FEATURES,
    )
    extractor = FeatureExtractor(vectorizer_cfg)
    features = extractor.fit_transform(cleaned_df[config.TEXT_COLUMN])
    extractor.save(config.VECTORIZER_PATH)
    print(f"Vectorizer saved to {config.VECTORIZER_PATH}")

    trainer = ModelTrainer()
    metrics = trainer.train_and_evaluate(features, cleaned_df[config.TARGET_COLUMN])
    print("Model training complete. Metrics summary:")
    for name, metric in metrics.items():
        display_metrics = {
            k: v for k, v in metric.items() if k in {"accuracy", "precision", "recall", "f1"}
        }
        print(f"  {name}: {display_metrics}")


if __name__ == "__main__":
    run_pipeline()

