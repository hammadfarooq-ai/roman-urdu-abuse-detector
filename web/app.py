import math
import sys
from pathlib import Path

from flask import Flask, render_template, request
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_prep import DataPreprocessor  # noqa: E402
import config as app_config  # noqa: E402


app = Flask(__name__, template_folder="templates", static_folder="static")

preprocessor = DataPreprocessor()
vectorizer = None
model = None


def load_artifacts():
    global vectorizer, model
    vectorizer_path = BASE_DIR / "models" / "vectorizer.joblib"
    model_path = BASE_DIR / "models" / "best_model.joblib"
    if vectorizer_path.exists():
        vectorizer = joblib.load(vectorizer_path)
    if model_path.exists():
        model = joblib.load(model_path)


load_artifacts()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    comment = ""
    error = None

    if request.method == "POST":
        comment = request.form.get("comment", "")
        if not comment.strip():
            error = "Please enter a Roman Urdu comment."
        elif model is None or vectorizer is None:
            error = "Model artifacts not found. Train models before running the app."
        else:
            cleaned = preprocessor.clean_text(comment)
            features = vectorizer.transform([cleaned])
            label = model.predict(features)[0]
            prediction = app_config.LABEL_MAPPING.get(label, label)
            if hasattr(model, "predict_proba"):
                confidence = float(max(model.predict_proba(features)[0]))
            elif hasattr(model, "decision_function"):
                score = model.decision_function(features)
                if score.ndim == 1:
                    confidence = float(1 / (1 + math.exp(-abs(score[0]))))

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        comment=comment,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)

