import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from . import config


@dataclass
class TrainingResult:
    name: str
    model_path: Path
    metrics: Dict[str, float]


class ModelTrainer:
    def __init__(
        self,
        test_size: float = config.TEST_SIZE,
        random_state: int = config.RANDOM_STATE,
        output_dir: Path = config.MODEL_DIR,
    ) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.output_dir = Path(output_dir)
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.models = {
            "multinomial_nb": MultinomialNB(alpha=0.3),
            "linear_svm": LinearSVC(),
            "random_forest": RandomForestClassifier(
                n_estimators=300, max_depth=None, random_state=self.random_state
            ),
        }

    def _plot_confusion_matrix(self, y_true, y_pred, title: str, path: Path) -> None:
        matrix = confusion_matrix(y_true, y_pred, labels=list(config.LABEL_MAPPING.keys()))
        plt.figure(figsize=(4, 3))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=list(config.LABEL_MAPPING.values()),
            yticklabels=list(config.LABEL_MAPPING.values()),
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    def train_and_evaluate(self, X, y) -> Dict[str, Dict[str, float]]:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        metrics_summary: Dict[str, Dict[str, float]] = {}
        model_artifacts: Dict[str, Path] = {}

        for name, model in self.models.items():
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_test, predictions, average="weighted", zero_division=0
            )
            report = classification_report(
                y_test, predictions, output_dict=True, zero_division=0
            )

            metrics_summary[name] = {
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1": round(float(f1), 4),
            }

            self._plot_confusion_matrix(
                y_test,
                predictions,
                title=f"Confusion Matrix - {name}",
                path=self.plots_dir / f"{name}_confusion_matrix.png",
            )

            model_path = self.output_dir / f"{name}.joblib"
            joblib.dump(model, model_path)
            model_artifacts[name] = model_path

            metrics_summary[name]["classification_report"] = report

        self._save_metrics(metrics_summary)
        self._plot_accuracy_bar(metrics_summary)

        best_model_name = max(metrics_summary, key=lambda m: metrics_summary[m]["f1"])
        joblib.dump(joblib.load(model_artifacts[best_model_name]), config.BEST_MODEL_PATH)

        return metrics_summary

    def _plot_accuracy_bar(self, metrics: Dict[str, Dict[str, float]]) -> None:
        df = (
            pd.DataFrame(metrics)
            .T[["accuracy", "precision", "recall", "f1"]]
            .sort_values(by="f1", ascending=False)
        )
        plt.figure(figsize=(6, 4))
        df.plot(kind="bar")
        plt.ylim(0, 1)
        plt.ylabel("Score")
        plt.title("Model Comparison")
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(self.plots_dir / "model_comparison.png")
        plt.close()

    def _save_metrics(self, metrics: Dict[str, Dict[str, float]]) -> None:
        summary_df = (
            pd.DataFrame(metrics)
            .T[["accuracy", "precision", "recall", "f1"]]
            .sort_values(by="f1", ascending=False)
        )
        summary_df.to_csv(config.METRICS_PATH)
        with open(config.METRICS_JSON, "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)

