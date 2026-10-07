# Fake News Detection Using Machine Learning
### A Comparative and Explainable Approach with Cross-Dataset Evaluation

A B.Tech (Information Technology) machine-learning project that classifies news
articles as **Fake** or **Real** using TF-IDF text features and three classic
algorithms: **Logistic Regression**, **Multinomial Naive Bayes** and a
**Linear Support Vector Machine**. The project compares the three models fairly,
explains which words drive their decisions, tests them on a second dataset, and
provides a Streamlit web application for live predictions.

> **Important:** the system does **not** check facts. It learns word patterns from the
> labelled ISOT dataset and predicts whether a new article *resembles* the Fake or Real
> articles it was trained on.

---

## 1. Problem statement
Fake news spreads quickly on the internet and manual fact-checking cannot keep up.
Given the text of a news article (title + body), can a machine-learning model
predict whether it belongs to the "fake" or the "real" class, how do different
algorithms compare, *why* does the model decide what it decides, and does the model
still work on news from a different source?

## 2. Objectives
1. Build a clean, reproducible text-classification pipeline on the ISOT dataset.
2. Train and fairly compare Logistic Regression, Naive Bayes and SVM using the same data,
   split and features.
3. Evaluate with accuracy, precision, recall, F1-score, confusion matrix and training time.
4. Explain the models by showing which words push predictions towards Fake or Real.
5. Test generalisation on a different dataset (FakeNewsNet), i.e. cross-dataset evaluation.
6. Save the trained models and provide a Streamlit web app for custom predictions.

## 3. Dataset
**ISOT Fake News Dataset** (University of Victoria), in `dataset/ISOT/`.

| File | Articles | Source | Columns |
|---|---|---|---|
| `Fake.csv` | 23,481 | various websites flagged as unreliable | title, text, subject, date |
| `True.csv` | 21,417 | Reuters news agency | title, text, subject, date |
| **Total** | **44,898** | 2016-2017, mainly US politics and world news | |

Labels: **Fake = 0**, **Real = 1**.

After cleaning, 9 empty articles and 6,063 duplicate articles are removed, leaving
**38,826 articles** (17,900 Fake, 20,926 Real).

**Second dataset for cross-dataset evaluation: FakeNewsNet** (PolitiFact and GossipCop
headlines), downloaded automatically into `dataset/FakeNewsNet/` by
`src/cross_dataset_evaluation.py`.

## 4. Technologies used
Python 3 · pandas · NumPy · scikit-learn · matplotlib · seaborn · joblib · Streamlit · Plotly

## 5. ML algorithms
| Algorithm | scikit-learn class | Why |
|---|---|---|
| Logistic Regression | `LogisticRegression(max_iter=1000)` | strong, simple linear baseline for text; gives probabilities |
| Naive Bayes | `MultinomialNB(alpha=1.0)` | classic, very fast text classifier based on word frequencies |
| Support Vector Machine | `LinearSVC(C=1.0)` | maximum-margin linear classifier; state-of-the-art classic method for sparse text |

`LinearSVC` is used instead of a kernel `SVC`: with 50,000 sparse TF-IDF features the
data is close to linearly separable, and a kernel SVM would take far longer and use far more
memory (it compares every training article with every other one).

## 6. Project architecture

```
ISOT CSV files
   │  load + label (Fake = 0, Real = 1) + combine
   ▼
Text preprocessing  (title + text → lowercase, remove URLs/HTML/symbols,
   │                 remove "(Reuters)" tag, remove empty & duplicate articles)
   ▼
Train/test split    (80% / 20%, stratified, random_state = 42)
   ▼
TF-IDF              (fit on TRAINING text only, 50,000 features, English stop words)
   ▼
Model training      (Logistic Regression · Naive Bayes · Linear SVM)
   ▼
Prediction + evaluation  →  comparison table, confusion matrices, charts
   ▼
Explainability      (word weights)        Cross-dataset test (FakeNewsNet)
   ▼
Model saving (joblib)  →  Streamlit web app  (loads saved models, no retraining)
```

### Folder structure
```
ML FAKE NEWS/
├── app.py                         Streamlit web application (entry point)
├── .streamlit/config.toml         dark theme for the web app
├── ui/                            web-app front end (theme, components, charts, pages)
├── requirements.txt
├── README.md
├── dataset/
│   ├── ISOT/  Fake.csv, True.csv
│   └── FakeNewsNet/               (downloaded automatically, not in Git)
├── src/
│   ├── data_utils.py              shared pipeline: load, clean, split, TF-IDF
│   ├── model_utils.py             shared helpers: metrics, plots, saving, explaining, predicting
│   ├── check_dataset.py           Step 1  - inspect the CSV files
│   ├── prepare_dataset.py         Step 2  - labels, combine, shuffle
│   ├── preprocess_data.py         Step 3  - text cleaning demo
│   ├── tf_idf_features.py         Step 4  - TF-IDF demo
│   ├── train_test_split.py        Step 5  - leakage-free split demo
│   ├── logistic_regression.py     Step 6/7 - Logistic Regression
│   ├── naive_bayes.py             Step 8  - Naive Bayes
│   ├── svm.py                     Step 9  - Linear SVM
│   ├── train_all_models.py        MAIN: train + evaluate + save all three models
│   ├── evaluate_models.py         Step 10 - results files; re-checks saved models
│   ├── explainability.py          Step 11 - top words per class
│   ├── cross_dataset_evaluation.py Step 12 - test on FakeNewsNet
│   ├── pipeline_ablation.py       effect of each preprocessing/leakage fix
│   └── predict_news.py            predict a custom article from the terminal
├── models/                        saved .pkl files (created by training, not in Git)
├── results/                       tables and charts (created by the scripts)
└── docs/
    ├── VIVA_NOTES.md              every concept explained from zero + viva Q&A
    ├── PRESENTATION_NOTES.md      slide-by-slide content
    └── PROJECT_REPORT.md          full project report
```

## 7. Methodology
1. **Load & label** both CSV files and combine them (`data_utils.load_raw_dataset`).
2. **Preprocess** title + text (`data_utils.build_content`).
3. **Remove** empty and duplicate articles (`data_utils.prepare_dataset`).
4. **Split** the cleaned text 80/20 with stratification (`data_utils.split_data`).
5. **TF-IDF**: fit on the training text, transform both sets (`data_utils.get_features`).
6. **Train** the three models on identical features (`train_all_models.py`).
7. **Evaluate** on the untouched test set; save metrics, confusion matrices, charts.
8. **Explain** using model word weights (`explainability.py`).
9. **Cross-dataset test** on FakeNewsNet (`cross_dataset_evaluation.py`).
10. **Save** the vectorizer and models with joblib; **serve** them in Streamlit.

## 8. Preprocessing
Implemented once in `src/data_utils.py` and used by training, evaluation, the command-line
predictor and the web app, so a custom article is processed exactly like the training data.

| Step | Example | Why |
|---|---|---|
| Combine title + text | `"Senate passes bill" + " WASHINGTON..."` | the headline carries strong signals |
| Remove `CITY (Reuters) -` dateline and the word "reuters" | `WASHINGTON (Reuters) - The…` → `The…` | 99.2% of Real articles contain it and almost no Fake ones do, a shortcut that tells the model the source, not the content |
| Lowercase | `Trump` → `trump` | same word, same feature |
| Remove URLs, HTML tags | `https://…`, `<b>` | noise |
| Replace non-letters with spaces | `U.S.` → `u s`, `older.Photo` → `older photo` | keeps words apart, removes numbers/symbols |
| Remove extra spaces | | tidy text |
| Drop empty & duplicate articles | 6,063 duplicates removed | duplicates in both train and test inflate the test score |

## 9. TF-IDF
**TF-IDF (Term Frequency × Inverse Document Frequency)** gives each word in an article a
score that is high when the word is frequent *in this article* but rare *across all
articles*. Settings: `stop_words="english"` (drop "the", "is", "and"…),
`max_features=50000` (keep the 50,000 most frequent words). The result is a **sparse
matrix** (articles × 50,000 words) that stores only non-zero values, so it is never
converted to a dense array.

## 10. Train/test split
* 80% training (31,060 articles), 20% testing (7,766 articles)
* `stratify=label` keeps the same Fake/Real ratio (46.1% / 53.9%) in both sets
* `random_state=42` makes the split identical on every run and for every model
* **Leakage-free order:** split the text first, then fit TF-IDF on the training text only
  and *transform* the test text. (The original version fitted TF-IDF on all articles
  before splitting; this is fixed.)

## 11. Model training
`python src/train_all_models.py` prepares the data once, builds one TF-IDF matrix and
trains all three models on it, timing each `fit()` call and each `predict()` call.

## 12. Evaluation metrics
Positive class for precision/recall/F1 = **Real (1)** (the scikit-learn default for
labels 0/1). The classification reports in `results/classification_reports.txt` also give
per-class values for Fake.

* **Accuracy**: share of all test articles classified correctly
* **Precision**: of the articles predicted Real, how many really are Real
* **Recall**: of the truly Real articles, how many were found
* **F1-score**: harmonic mean of precision and recall
* **Confusion matrix**: counts of correct and wrong predictions per class

## 13. Results
All numbers below were produced by running the scripts in this repository
(ISOT test set, 7,766 articles).

| Algorithm | Accuracy | Precision | Recall | F1 Score | Training Time* |
|---|---|---|---|---|---|
| Logistic Regression | 97.72 % | 97.33 % | 98.47 % | 97.90 % | 0.80 s |
| Naive Bayes | 93.57 % | 93.18 % | 95.03 % | 94.10 % | 0.04 s |
| **SVM (LinearSVC)** | **98.54 %** | **98.34 %** | **98.97 %** | **98.65 %** | 0.46 s |

\* Training time depends on the computer and varies a little between runs
(across our runs Logistic Regression took 0.80-1.55 s and SVM 0.46-0.63 s). Prediction of all 7,766 test
articles took under 0.01 s for every model.

**Confusion matrices** (rows = actual Fake/Real, columns = predicted Fake/Real):

| Logistic Regression | Naive Bayes | SVM |
|---|---|---|
| [[3467, 113], [64, 4122]] | [[3289, 291], [208, 3978]] | [[3510, 70], [43, 4143]] |

**Best model: Linear SVM** (highest accuracy, precision, recall and F1).
Naive Bayes is the fastest to train but the least accurate.

![Model comparison](results/model_comparison.png)

### Effect of the pipeline fixes (ablation study, `src/pipeline_ablation.py`)
Accuracy (%) as each fix is added to the original Step-7 pipeline:

| Setting | Logistic Regression | Naive Bayes | SVM |
|---|---|---|---|
| 1. Original (TF-IDF fitted before split, raw text) | 98.69 | 93.85 | 99.53 |
| 2. + TF-IDF fitted on training text only | 98.67 | 93.85 | 99.53 |
| 3. + text cleaning | 98.70 | 93.78 | 99.54 |
| 4. + duplicates removed | 98.45 | 93.77 | 99.20 |
| 5. + "(Reuters)" removed (final) | **97.72** | **93.57** | **98.54** |

The TF-IDF leakage had almost no measurable effect here, but fixing it is still the correct
method. Removing duplicates and the Reuters shortcut lowered the scores. The final numbers
are lower but more honest. (Setting 1 for Logistic Regression gave 98.69% here vs. 98.65%
in the original Step-7 run; the small difference is most likely due to a different
scikit-learn version.)

### Cross-dataset evaluation (`src/cross_dataset_evaluation.py`)
FakeNewsNet's public files contain **headlines only**, so headline-only models were also
trained on the ISOT training headlines (same split).

| Test set (headlines) | Logistic Regression | Naive Bayes | SVM | "Always Real" baseline |
|---|---|---|---|---|
| ISOT test (same dataset) | 93.86 % | 93.88 % | 94.48 % | 53.9 % |
| FakeNewsNet - PolitiFact (977) | 65.92 % | 61.72 % | 67.45 % | 56.3 % |
| FakeNewsNet - GossipCop (20,709) | 46.69 % | 31.53 % | 43.95 % | 76.4 % |

The full-article models (trained on title + text) did even worse on these headlines
(PolitiFact 56.5-62.0%, GossipCop 26.0-33.8%). **Conclusion:** ~98% accuracy on ISOT does
not carry over to other sources; the models learned ISOT-specific style and topics.

![Cross-dataset accuracy](results/cross_dataset_accuracy.png)

## 14. Explainability
All three models are linear: each word has one weight (for Naive Bayes:
log P(word | Real) − log P(word | Fake)). Sorting the weights gives the top words per class
(`results/top_words_*.png`, `results/top_words.csv`). The web app also explains each single
prediction (word contribution = TF-IDF value × weight).

| | Top words (Logistic Regression) |
|---|---|
| → Fake | video, just, image, featured, gop, read, hillary, getty, wire, mr |
| → Real | said, wednesday, tuesday, thursday, republican, friday, monday, presidential, nov, minister |

Interpretation: the Real side reflects **Reuters' house style** (attribution with "said",
weekday dates, "spokesman", "statement"); the Fake side reflects **blog/website formatting**
("featured image via Getty", "video", "watch", "read more", "breaking"). Naive Bayes
instead favours words that appear almost only in one class (e.g. *myanmar*, *catalonia*
appear only in Reuters world news).

**Limitation:** a word's weight shows a *correlation in this dataset*, not causation. A
"Fake" word does not make an article fake.

![Top words - Logistic Regression](results/top_words_logistic_regression.png)

## 15. Streamlit application
`streamlit run app.py` opens a dark, dashboard-style web app (custom theme in
`.streamlit/config.toml`, interactive Plotly charts) with a sidebar menu in three sections:

| Section | Page | What it shows |
|---|---|---|
| Dashboard | **Overview** | Hero, headline KPIs (articles, models, best accuracy, best model), the 6-step ML pipeline, links to every page |
| Dashboard | **Model Comparison** | Best-model banner, one scorecard per model, tabs with metric/accuracy/error charts, interactive confusion matrices, training/prediction time, ablation study, data table with CSV download |
| Analysis | **Fake News Prediction** | Headline + article input with word/character count, example articles, model choice, **Analyze Article** / **Clear**. The result card shows *POTENTIALLY FAKE* / *LIKELY REAL*, a confidence ring (probability for LR and NB; SVM shows its decision score because it has no probability), model used and processing time, plus the most influential words and the article with those words highlighted |
| Analysis | **Explainability** | Explanation of the latest prediction (re-run it with another model in one click) and the global top-20 words per class for each model |
| Research | **Cross-Dataset Evaluation** | Test-set cards, accuracy vs. majority baseline, precision/recall/F1/macro-F1 table, confusion matrix per test set and model, and a key finding computed from the results |
| Research | **About Project** | Architecture diagram and project documentation (problem, objectives, dataset, models, features, evaluation, limitations, future scope) |

| Overview | Fake News Prediction |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Prediction](docs/screenshots/prediction.png) |
| **Model Comparison** | **Cross-Dataset Evaluation** |
| ![Model comparison](docs/screenshots/model_comparison.png) | ![Cross-dataset](docs/screenshots/cross_dataset.png) |

Every number in the app is read from `results/` or computed by the saved models; nothing is
hard-coded. The app loads the saved models from `models/` once (cached) and never retrains.
Inputs and the latest result are kept when you switch pages.

Front-end code layout (the ML code in `src/` is used unchanged):

```
app.py               page setup, sidebar navigation
.streamlit/config.toml   dark theme
ui/theme.py          colours + global CSS
ui/components.py     reusable cards, headers, result card, tables
ui/charts.py         Plotly charts
ui/data.py           cached access to results/ and the trained models (calls src/)
ui/navigation.py     page registry for buttons/links between pages
ui/views/            one module per page (overview, comparison, prediction, ...)
```

## 16. Installation
```bash
cd "D:\ML FAKE NEWS"
python -m venv venv                # optional but recommended
venv\Scripts\activate              # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## 17. How to run
Run every command **from the project folder** (`D:\ML FAKE NEWS`):

```bash
# 1. Train all three models, save them, write results/ (≈ 30 seconds)
python src/train_all_models.py

# 2. Explainability charts
python src/explainability.py

# 3. Cross-dataset evaluation (downloads FakeNewsNet on the first run, needs internet)
python src/cross_dataset_evaluation.py

# 4. (optional) ablation study, re-check saved models, predict from the terminal
python src/pipeline_ablation.py
python src/evaluate_models.py
python src/predict_news.py --title "Some headline" --text "Some article text"

# 5. Web app (opens http://localhost:8501)
streamlit run app.py
```

If you trained the models before the redesigned app existed, run
`python src/evaluate_models.py` once: it writes `results/confusion_matrices.csv` (used by the
app's confusion-matrix charts) from the saved models without retraining. Re-run
`python src/cross_dataset_evaluation.py` to add the cross-dataset confusion-matrix counts.

The step-by-step learning scripts (`check_dataset.py` … `svm.py`) can each be run on their
own in the same way, e.g. `python src/naive_bayes.py`.

## 18. Limitations
* **No fact-checking:** predictions are based on word patterns, not on verifying claims.
* **Source bias:** every ISOT Real article is from Reuters, so the models partly learn
  "Reuters style vs. other websites' style". Removing the "(Reuters)" tag reduces but does
  not remove this (e.g. "said" and weekdays remain strong Real signals).
* **Poor cross-dataset generalisation:** large accuracy drop on FakeNewsNet.
* **Time and topic:** data from 2016-2017, mainly US politics; vocabulary changes over time.
* **Bag-of-words:** TF-IDF ignores word order, sarcasm and context.
* **Probabilities:** Naive Bayes probabilities are often extreme; LinearSVC gives no
  probabilities at all (a decision score is shown instead).
* **Default hyper-parameters:** no tuning was done; all models use standard settings.
* English only.

## 19. Future scope
* Train on several datasets together (ISOT + FakeNewsNet + LIAR + WELFake) for better generalisation.
* Hyper-parameter tuning with cross-validation (e.g. `C` for LR/SVM, `alpha` for NB, n-grams).
* Word n-grams and character n-grams; probability calibration for SVM.
* Transformer models (e.g. BERT) for context-aware understanding.
* Stronger explainability tools (LIME, SHAP).
* Add source credibility, social-context and fact-checking-database features.
* Multilingual support and deployment to the cloud.

## 20. Documentation
* [`docs/VIVA_NOTES.md`](docs/VIVA_NOTES.md): every concept from zero, with viva Q&A
* [`docs/PRESENTATION_NOTES.md`](docs/PRESENTATION_NOTES.md): slide-by-slide content
* [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md): full project report
