# Roman Urdu Cyber Abuse Detection

A complete NLP/ML workflow for detecting abusive Roman Urdu comments collected from social media. The pipeline covers custom data acquisition, manual labeling (`A` = Abusive, `NA` = Non-Abusive), systematic preprocessing, TF–IDF feature extraction, multi-model training/evaluation, and a Flask front-end for real-time inference.

> **Important:** The bundled sample CSV is only a tiny placeholder. You must collect **≥ 5,000** Roman Urdu comments yourself (per project rubric), label them manually, and place the CSV in `data/raw/roman_urdu_dataset.csv` before running the real experiments.

---

## Project Highlights
- **Data quality reporting:** Missing values, duplicates, and text-length outlier detection plus a saved JSON audit (`data/processed/data_quality_report.json`).
- **Roman Urdu text normalization:** URL/mention stripping, punctuation cleanup, stop-word removal (custom list), and whitespace normalization.
- **Flexible feature extraction:** TF–IDF bi-gram model (default) with `MAX_FEATURES` and vectorizer artifacts stored for deployment.
- **Model zoo:** Multinomial Naïve Bayes, Linear SVM, and Random Forest trained with 75/25 stratified splits.
- **Comprehensive evaluation:** Classification reports, precision/recall/F1/accuracy summary CSV, confusion-matrix heatmaps, and comparison bar chart.
- **Flask web UI:** Simple form that reuses preprocessing + vectorizer to classify arbitrary Roman Urdu comments on demand.
- **Jupyter support:** Notebook for running the pipeline interactively or showcasing results.

---

## Directory Layout
```
Vu Project/
├── data/
│   ├── raw/               # Place collected CSV here (sample included)
│   ├── processed/         # Cleaned dataset + quality report
│   └── interim/           # Reserved for auxiliary steps
├── models/
│   ├── *.joblib           # Saved models + best model + vectorizer
│   ├── metrics_summary.csv
│   ├── metrics_details.json
│   └── plots/             # Confusion matrices + comparison chart
├── notebooks/
│   └── roman_urdu_pipeline.ipynb
├── src/
│   ├── config.py
│   ├── data_prep.py
│   ├── feature_extraction.py
│   ├── model_training.py
│   ├── pipeline.py
│   └── __main__.py        # enables `python -m src`
├── web/
│   ├── app.py
│   ├── templates/index.html
│   └── static/styles.css
├── requirements.txt
└── RUN_GUIDE.txt          # CLI quick-start (text-only, no Markdown)
```

---

## Environment Setup
1. **Create/activate** a Python 3.10+ environment (Anaconda recommended).
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. (Optional) Download NLTK stopwords if you plan to extend preprocessing:
   ```python
   import nltk
   nltk.download('stopwords')
   ```

---

## Data Preparation Checklist
1. **Collect ≥ 5,000 Roman Urdu comments** from YouTube/Facebook/Twitter/etc.
2. **Manually label** each row with `A` (Abusive) or `NA` (Non-Abusive).
3. Save the dataset as CSV with headers `comment,label`.
4. Place the file at `data/raw/roman_urdu_dataset.csv`.
5. (Optional) Keep an anonymized sample in `data/raw/` for documentation.

> Tip: Use spreadsheet filters or annotation tools to speed up manual labeling, but ensure final labels are consistent and reviewed.

---

## Running the Training Pipeline
The entire ETL → features → model training flow is scripted.

```bash
python -m src
```

This command will:
1. Auto-detect `data/raw/roman_urdu_dataset.csv` (or fall back to the small sample).
2. Clean the data via `DataPreprocessor` and save `data/processed/roman_urdu_clean.csv`.
3. Fit the TF–IDF vectorizer and persist it to `models/vectorizer.joblib`.
4. Train Multinomial NB, Linear SVM, and Random Forest classifiers (75/25 split).
5. Generate metrics/plots under `models/`.
6. Export `models/best_model.joblib` (highest F1) for deployment.

All configurable knobs (ngram range, max features, test split, etc.) live in `src/config.py`.

---

## Interpreting Outputs
- `data/processed/data_quality_report.json` – counts of missing values, duplicates, outliers, and remaining rows.
- `models/metrics_summary.csv` – table of accuracy/precision/recall/F1 per model.
- `models/metrics_details.json` – full classification reports (per-class).
- `models/plots/` – PNG confusion matrices + comparison bar chart for presentations.
- `models/*.joblib` – pickled estimators; `best_model.joblib` is a copy of the top performer.

Use these artifacts in your report/presentation to justify model choices and data hygiene.

---

## Web Interface
Launch the Flask UI after training:
```bash
cd web
set FLASK_APP=app.py        # use `export` on macOS/Linux
flask run
```
Then open `http://127.0.0.1:5000/` to test real-time predictions:
- Type any Roman Urdu comment.
- The server cleans the text, vectorizes it via the saved TF–IDF model, and returns the predicted label (`Abusive` / `Non-Abusive`) plus a confidence estimate (if available).

If you see “Model artifacts not found,” re-run `python -m src` first.

---

## Notebook Workflow
`notebooks/roman_urdu_pipeline.ipynb` demonstrates:
- Running the pipeline from a cell (`from src.pipeline import run_pipeline`).
- Inspecting the generated JSON metrics for manual analysis.
- A handy place to try alternative vectorizers, feature engineering ideas, or hyper-parameter tuning for your thesis report.

Open it via Jupyter/Anaconda:
```
jupyter notebook notebooks/roman_urdu_pipeline.ipynb
```

---

## Deliverables & Documentation Tips
- **SRS / Design Docs:** Reference `RUN_GUIDE.txt` for CLI steps and elaborate in your report about each functional requirement (data collection, preprocessing, feature extraction, modeling, evaluation, deployment).
- **Screenshots:** Capture confusion matrices, metric tables, and the Flask UI in action with both abusive and non-abusive test inputs.
- **Model justification:** Discuss why TF–IDF + Multinomial NB often performs well on sparse text, and compare it with SVM/RF results (advantages, limitations, runtime, interpretability).
- **Ethical considerations:** Document how you handled sensitive content, anonymization, and labeling consistency.

---

## Future Enhancements
- Collect more diverse Roman Urdu slang/orthography variants to boost robustness.
- Experiment with FastText or multilingual transformers (mBERT, XLM-R) for contextual embeddings.
- Add data augmentation strategies (noise injection, transliteration normalization).
- Integrate user authentication and logging into the Flask app for production deployments.
- Deploy the inference API on a cloud platform (Heroku, Render, Azure) and hook up a lightweight frontend.

---

## Support & Troubleshooting
- **Dependencies won’t install**: ensure pip points to the same interpreter you’ll use to run the project (e.g., `python -m pip install -r requirements.txt`).
- **Pipeline errors about dataset**: verify the CSV path/name and column headers (`comment,label`). The script logs warnings and stops if the file is missing.
- **Models underperform**: check class balance, stop-word list coverage, spelling variations, and consider hyper-parameter tuning (especially SVM/RF).
- **Web app shows “artifacts not found”**: run `python -m src` again; ensure `models/vectorizer.joblib` and `models/best_model.joblib` exist.

Good luck with your Roman Urdu cyber abuse detection project!

