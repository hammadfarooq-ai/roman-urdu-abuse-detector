from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "roman_urdu_dataset.csv"
SAMPLE_DATA_PATH = DATA_DIR / "raw" / "roman_urdu_sample.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "roman_urdu_clean.csv"
QUALITY_REPORT_PATH = DATA_DIR / "processed" / "data_quality_report.json"

MODEL_DIR = BASE_DIR / "models"
PLOTS_DIR = MODEL_DIR / "plots"
METRICS_PATH = MODEL_DIR / "metrics_summary.csv"
METRICS_JSON = MODEL_DIR / "metrics_details.json"
BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.joblib"

TEXT_COLUMN = "comment"
TARGET_COLUMN = "label"

TEST_SIZE = 0.25
RANDOM_STATE = 42

VECTORIZER_TYPE = "tfidf"
NGRAM_RANGE = (1, 2)
MAX_FEATURES = 5000

LABEL_MAPPING = {
    "A": "Abusive",
    "NA": "Non-Abusive",
}


def ensure_directories() -> None:
    """Guarantee that all directories referenced in the config exist."""
    for path in (DATA_DIR, MODEL_DIR, PLOTS_DIR, PROCESSED_DATA_PATH.parent):
        path.mkdir(parents=True, exist_ok=True)

