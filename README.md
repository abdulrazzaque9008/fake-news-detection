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
   split and tuning procedure.
3. Evaluate with accuracy, precision, recall, F1-score, confusion matrix and training time.
4. Explain the models by showing which words push predictions towards Fake or Real.
5. Test generalisation on a different dataset (FakeNewsNet), i.e. cross-dataset evaluation.
6. Optimise TF-IDF and model hyperparameters with cross-validation, and test dimensionality
   reduction (TruncatedSVD), without using the test set for any decision.
7. Save the trained pipelines and provide a Streamlit web app for custom predictions.

## 3. Dataset
**ISOT Fake News Dataset** (University of Victoria), in `dataset/ISOT/`.

| File | Articles | Source | Columns |
|---|---|---|---|
| `Fake.csv` | 23,481 | various websites flagged as unreliable | title, text, subject, date |
| `True.csv` | 21,417 | Reuters news agency | title, text, subject, date |
| **Total** | **44,898** | 2016-2017, mainly US politics and world news | |

Labels: **Fake = 0**, **Real = 1**.

After cleaning, 9 empty articles, 6,063 exact duplicates and 258 near-duplicates
(cosine similarity ≥ 0.9) are removed, leaving **38,568 articles** (17,765 Fake, 20,803 Real).

**Second dataset for cross-dataset evaluation: FakeNewsNet** (PolitiFact and GossipCop
headlines), downloaded automatically into `dataset/FakeNewsNet/` by
`src/cross_dataset_evaluation.py`.

## 4. Technologies used
Python 3 · pandas · NumPy · scikit-learn · matplotlib · seaborn · joblib · Streamlit · Plotly

## 5. ML algorithms
Each model is a complete scikit-learn `Pipeline` with its own TF-IDF settings, all chosen by
5-fold cross-validation (`results/best_params.json`):

| Algorithm | Final classifier | Final TF-IDF | Why this algorithm |
|---|---|---|---|
| Logistic Regression | `LogisticRegression(C=1000)` | words + word pairs, 50,000 features, stop words kept, sublinear TF | strong linear baseline for text; gives probabilities |
| Naive Bayes | `MultinomialNB(alpha=0.0001)` | words + word pairs, 200,000 features, English stop words removed, sublinear TF | classic, very fast probabilistic text classifier |
| **Linear SVM** (best) | `LinearSVC(C=9)` | words + word pairs, 50,000 features, stop words kept, sublinear TF | maximum-margin linear classifier, strong on sparse text |

`LinearSVC` is used instead of a kernel `SVC`: with tens of thousands of sparse TF-IDF
features the data is close to linearly separable, and a kernel SVM would take far longer and
use far more memory (it compares every training article with every other one).

## 6. Project architecture

```
ISOT CSV files
   │  load + label (Fake = 0, Real = 1) + combine
   ▼
Text preprocessing  (title + text → lowercase, remove URLs incl. pic.twitter.com and bare
   │                 domains, HTML, symbols, "(Reuters)" tag)
   ▼
De-duplication      (empty, exact duplicates, near-duplicates with cosine ≥ 0.9)
   ▼
Train/test split    (80% / 20%, stratified, random_state = 42)
   ▼
Hyperparameter tuning on the TRAINING set only (5-fold stratified cross-validation)
   │   TF-IDF settings × model settings; TF-IDF + TruncatedSVD compared
   ▼
Final pipeline per model:  preprocessing → TF-IDF (n-grams 1-2) → classifier
   ▼                       (TruncatedSVD tested but not kept: lower CV score)
Evaluation once on the untouched test set → comparison, confusion matrices, charts
   ▼
Explainability (word / word-pair weights)        Cross-dataset test (FakeNewsNet)
   ▼
Pipelines saved with joblib  →  Streamlit web app (loads saved pipelines, no retraining)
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
│   ├── processed/                 cached cleaned dataset (created automatically, not in Git)
│   └── FakeNewsNet/               (downloaded automatically, not in Git)
├── src/
│   ├── data_utils.py              loading, cleaning, de-duplication, split, TextPreprocessor
│   ├── pipelines.py               builds the full pipelines (preprocess → TF-IDF → [SVD] → model)
│   ├── model_utils.py             metrics, plots, saving/loading, explanations, prediction
│   ├── check_dataset.py           Step 1  - inspect the CSV files
│   ├── prepare_dataset.py         Step 2  - labels, combine, shuffle
│   ├── preprocess_data.py         Step 3  - text cleaning demo
│   ├── tf_idf_features.py         Step 4  - TF-IDF demo
│   ├── train_test_split.py        Step 5  - leakage-free split demo
│   ├── logistic_regression.py     Step 6/7 - Logistic Regression (+ its tuning grid)
│   ├── naive_bayes.py             Step 8  - Naive Bayes (+ its tuning grid)
│   ├── svm.py                     Step 9  - Linear SVM (+ its tuning grid)
│   ├── train_all_models.py        MAIN: train + evaluate + save the tuned pipelines
│   ├── evaluate_models.py         Step 10 - results files; re-checks saved pipelines
│   ├── explainability.py          Step 11 - top words per class
│   ├── cross_dataset_evaluation.py Step 12 - test on FakeNewsNet
│   ├── tune_models.py             Step 13 - cross-validated tuning + TruncatedSVD comparison
│   ├── dimensionality_reduction.py TruncatedSVD vs TF-IDF on the test set (report only)
│   ├── preprocessing_comparison.py cleaning variants compared with cross-validation
│   ├── pipeline_ablation.py       effect of each preprocessing/leakage fix and of tuning
│   └── predict_news.py            predict a custom article from the terminal
├── models/                        saved pipelines (.pkl, created by training, not in Git)
├── results/                       tables and charts (created by the scripts)
└── docs/
    ├── VIVA_NOTES.md              every concept explained from zero + viva Q&A
    ├── PRESENTATION_NOTES.md      slide-by-slide content
    └── PROJECT_REPORT.md          full project report
```

## 7. Methodology
1. **Load & label** both CSV files and combine them (`data_utils.load_raw_dataset`).
2. **Preprocess** title + text (`data_utils.build_content`).
3. **Remove** empty, duplicate and near-duplicate articles (`data_utils.prepare_dataset`).
4. **Split** 80/20 with stratification (`data_utils.split_frame`).
5. **Tune** TF-IDF + model settings with 5-fold cross-validation on the training set; compare
   TF-IDF with TF-IDF + TruncatedSVD (`tune_models.py` → `results/best_params.json`).
6. **Train** the final pipeline of each model on the full training set (`train_all_models.py`).
7. **Evaluate** once on the untouched test set; save metrics, confusion matrices, charts.
8. **Explain** using model word weights (`explainability.py`).
9. **Cross-dataset test** on FakeNewsNet (`cross_dataset_evaluation.py`).
10. **Save** the complete pipelines with joblib; **serve** them in Streamlit.

## 8. Preprocessing
Implemented once in `src/data_utils.py`. The `TextPreprocessor` step is the first step of every
saved pipeline, so a custom article is processed exactly like the training data.

| Step | Example | Why |
|---|---|---|
| Combine title + text | `"Senate passes bill" + " WASHINGTON..."` | the headline carries strong signals |
| Remove `CITY (Reuters) -` dateline and the word "reuters" | `WASHINGTON (Reuters) - The…` → `The…` | 99.2% of Real articles contain it and almost no Fake ones do, a shortcut that tells the model the source, not the content |
| Lowercase | `Trump` → `trump` | same word, same feature |
| Remove URLs, **including** `pic.twitter.com/…` and bare domains (`site.com/page`) | `pic.twitter.com/4FPAe2KypA` → removed | the old pattern only caught `http`/`www` links, so these became junk tokens (`pic`, `twitter`, `com`, `fpae`) found in 14.8% of fake and 0% of real articles |
| Remove HTML tags, replace non-letters with spaces | `U.S.` → `u s` | keeps words apart, removes numbers/symbols |
| Drop empty & exact duplicate articles | 6,063 removed | duplicates in both train and test inflate the score |
| Drop **near-duplicates** (cosine ≥ 0.9) | 258 removed | the same story re-published with small edits; 1.0% of test articles had a near-identical twin in the training set (100% same label) |

Cleaning variants compared with 5-fold cross-validation on the training split
(`src/preprocessing_comparison.py` → `results/preprocessing_cv.csv`, baseline models):

| Variant | LR CV F1 | SVM CV F1 |
|---|---|---|
| V0 original cleaning | 97.95 ± 0.16 | 98.58 ± 0.19 |
| V1 + improved URL removal (**used**) | 97.93 ± 0.18 | 98.59 ± 0.17 |
| V2 + photo-credit boilerplate removed (optional) | 97.75 ± 0.16 | 98.45 ± 0.18 |

The URL fix is score-neutral (it removes junk tokens without losing information). Removing
"Featured image via Getty Images"-style boilerplate lowers the score slightly, which shows it
is a small source shortcut; it is available as `REMOVE_PHOTO_CREDITS` (off by default).

## 9. TF-IDF
**TF-IDF (Term Frequency × Inverse Document Frequency)** gives each word in an article a
score that is high when the word is frequent *in this article* but rare *across all
articles*. The settings were **tuned with cross-validation** (17 configurations tried):

| Setting | Original | Tuned (LR & SVM) | Tuned (NB) | Meaning |
|---|---|---|---|---|
| `ngram_range` | (1, 1) | **(1, 2)** | **(1, 2)** | also use word pairs such as "white house", "said on" |
| `max_features` | 50,000 | 50,000 | **200,000** | vocabulary size |
| `stop_words` | english | **None (kept)** | english | keep or drop "the", "on", "said"… |
| `sublinear_tf` | False | **True** | **True** | use 1 + log(count): repeated words count less |
| `min_df` | 1 | **2** | **2** | ignore terms that occur in only one article |

The result is a **sparse matrix** that stores only non-zero values; it is never converted to
a dense array.

## 10. Train/test split
* 80% training (30,854 articles), 20% testing (7,714 articles)
* `stratify=label` keeps the same Fake/Real ratio (46.1% / 53.9%) in both sets
* `random_state=42` makes the split identical on every run and for every model
* **Leakage-free:** TF-IDF is fitted on the training text only (inside the pipeline, so also
  inside every cross-validation fold); the test set is used once, after all choices are made.

## 11. Model training and optimisation
**Cross-validation (`src/tune_models.py`).** The 30,854 training articles are cut into 5
stratified parts; each part is used once for validation while TF-IDF + model are fitted on
the other 4. Every setting is scored by its mean F1 over the 5 folds.

* **Stage 1:** 17 TF-IDF settings × the hyperparameter grid of each model
  (LR `C` ∈ {1, 10, 100}, NB `alpha` ∈ {0.001 … 1}, SVM `C` ∈ {0.1, 0.3, 1, 3}).
* **Stage 1b:** if a best value is on the edge of its grid, the grid is extended (×3, ×10):
  LR `C` → 300, 1000; NB `alpha` → 0.000333, 0.0001; SVM `C` → 9, 30.
* **Stage 2:** TF-IDF + **TruncatedSVD** (100, 300, 500 components) on each model's best TF-IDF.
* **Decision:** per model, keep the variant with the higher mean CV F1; the best model is the
  one with the highest CV F1. The test set plays no role in any choice.

**Why TruncatedSVD instead of PCA?** PCA must first centre every feature, which turns the
sparse TF-IDF matrix (over 99% zeros) into a dense 30,854 × 50,000+ matrix (gigabytes of
memory). TruncatedSVD does the same kind of projection without centring and works directly
on sparse data; for text it is called Latent Semantic Analysis (LSA). (Multinomial Naive
Bayes cannot use SVD output directly because it contains negative values, so the components
are rescaled to 0-1 with `MinMaxScaler` for that model.)

`python src/train_all_models.py` then trains the chosen pipeline of each model on the full
training set, and also re-trains the original settings on the same split (for before/after).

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
All numbers below were produced by running the scripts in this repository.

### Cross-validation (training set, 5 folds) - used for every decision

| Algorithm | Original settings | Tuned TF-IDF | + SVD 100 | + SVD 300 | + SVD 500 | Kept |
|---|---|---|---|---|---|---|
| Logistic Regression | 97.88% | **99.21% ± 0.12** | 98.67% | 99.01% | 99.12% | TF-IDF only |
| Naive Bayes | 93.86% | **96.43% ± 0.40** | 83.30% | 79.55% | 77.37% | TF-IDF only |
| **Linear SVM** | 98.58% | **99.40% ± 0.06** | 98.66% | 99.04% | 99.17% | TF-IDF only |

(CV F1-score. TruncatedSVD compresses the features into a few hundred components and loses
word-level detail; it never beat the plain TF-IDF, so it is not used in the final models.)

### Test set (7,714 articles, used once) - before vs after

| Algorithm | Accuracy before → after | Precision | Recall | F1 before → after |
|---|---|---|---|---|
| Logistic Regression | 97.90% → **99.03%** | 98.81% | 99.40% | 98.07% → **99.10%** |
| Naive Bayes | 93.79% → **96.45%** | 96.69% | 96.73% | 94.32% → **96.71%** |
| **Linear SVM** | 98.68% → **99.38%** | **99.28%** | **99.57%** | 98.78% → **99.42%** |

"Before" = original TF-IDF and default model settings, retrained on exactly the same cleaned
data and split, so the difference comes from tuning alone. (The very first version of the
project reported 98.54% for SVM on a slightly different dataset version without near-duplicate
removal; see the ablation study below.)

**Confusion matrices** (tuned models; rows = actual Fake/Real, columns = predicted Fake/Real):

| Logistic Regression | Naive Bayes | Linear SVM |
|---|---|---|
| [[3503, 50], [25, 4136]] | [[3415, 138], [136, 4025]] | [[3523, 30], [18, 4143]] |

**Best model: Linear SVM**: highest cross-validated F1 (99.40%, lowest spread ± 0.06) and
highest test scores (48 errors out of 7,714 articles). The test score agrees with the CV
estimate, which indicates the tuning did not overfit.

**Training time.** Fitting the classifier itself takes about 1.5 s (SVM), 1.0 s (LR) and
0.1 s (NB). The full pipeline (text cleaning + bigram TF-IDF + classifier) takes about
80 s on our machine, most of it text processing. Times vary between computers and runs.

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
FakeNewsNet's public files contain **headlines only**, so headline-only versions of the tuned
pipelines were also trained on the ISOT training headlines (same split).

| Test set (headlines) | Logistic Regression | Naive Bayes | Linear SVM | "Always Real" baseline |
|---|---|---|---|---|
| ISOT test (same dataset) | 95.58 % | 93.36 % | 95.29 % | 53.9 % |
| FakeNewsNet - PolitiFact (971) | 64.06 % | 59.94 % | 63.03 % | 56.4 % |
| FakeNewsNet - GossipCop (20,706) | 37.76 % | 32.19 % | 37.55 % | 76.4 % |

The full-article pipelines applied to these headlines scored 57.0-59.4% (PolitiFact) and
28.4-33.4% (GossipCop).

**Effect of tuning on generalisation (honest result).** Before tuning, the headline-only SVM
scored 94.48% / 67.45% / 43.95% on ISOT / PolitiFact / GossipCop; after tuning 95.29% /
63.03% / 37.55%. Tuning improved accuracy on **unseen ISOT articles** but **not** on news from
other sources: the tuned models fit ISOT's writing style (including publisher formatting) even
more closely. ~99% accuracy on ISOT therefore does not mean ~99% on real-world news.

![Cross-dataset accuracy](results/cross_dataset_accuracy.png)

## 14. Explainability
All three models are linear: each word or word pair has one weight (for Naive Bayes:
log P(term | Real) − log P(term | Fake)). Sorting the weights gives the top terms per class
(`results/top_words_*.png`, `results/top_words.csv`). The web app also explains each single
prediction: contribution = TF-IDF value × weight. For these linear models the contributions
plus a constant add up exactly to the model's score (verified in testing).

| | Top terms (Linear SVM, tuned) |
|---|---|
| → Fake | via, video, read more, president trump, breaking, read, featured image, watch, gop, image |
| → Real | said, said on, president donald, on tuesday, on wednesday, on, on thursday, on friday, on monday, republican |

Interpretation: the Real side reflects **Reuters' house style** ("X said on Tuesday",
"President Donald Trump"); the Fake side reflects **website formatting** ("featured image via
Getty Images", "read more", "watch the video", "breaking"). Word pairs make these style
patterns even easier to learn. Naive Bayes favours terms almost exclusive to one class,
including Reuters boilerplate such as "independently created … editorial" (sponsored-content
footer) and photo credits ("getty images", "century wire").

**Limitation:** a term's weight shows a *correlation in this dataset*, not causation. A
"Fake" word does not make an article fake.

![Top words - Linear SVM](results/top_words_svm.png)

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
# 1. Train the three tuned pipelines, save them, write results/ (about 10-15 minutes;
#    the first run also searches for near-duplicates, ~3 minutes, then caches the dataset)
python src/train_all_models.py

# 2. Explainability charts
python src/explainability.py

# 3. Cross-dataset evaluation (downloads FakeNewsNet on the first run, needs internet)
python src/cross_dataset_evaluation.py

# 4. Web app (opens http://localhost:8501)
streamlit run app.py
```

The tuned settings are already stored in `results/best_params.json`, so step 1 does **not**
need to re-tune. Optional scripts:

```bash
python src/tune_models.py --jobs 2           # re-run the cross-validated tuning (~45-60 min, ~4 GB RAM per job)
python src/dimensionality_reduction.py       # TF-IDF vs TF-IDF + TruncatedSVD on the test set (~20 min)
python src/preprocessing_comparison.py       # cleaning variants compared with cross-validation
python src/pipeline_ablation.py              # effect of every fix and of tuning
python src/evaluate_models.py                # re-check the saved pipelines
python src/predict_news.py --title "Some headline" --text "Some article text"
```

**Upgrading from an older version:** the saved models are now complete pipelines. If the
app says the models are not trained, run `python src/train_all_models.py` once (it also
deletes the obsolete `models/tfidf_vectorizer.pkl`).

The step-by-step learning scripts (`check_dataset.py` … `svm.py`) can each be run on their
own in the same way, e.g. `python src/svm.py` trains and evaluates the tuned Linear SVM.

## 18. Limitations
* **No fact-checking:** predictions are based on word patterns, not on verifying claims.
* **Source bias:** every ISOT Real article is from Reuters, so the models partly learn
  "Reuters style vs. other websites' style". Removing the "(Reuters)" tag reduces but does
  not remove this ("said on Tuesday", photo credits and sponsorship footers remain strong
  signals; word pairs make such patterns easier to learn).
* **Poor cross-dataset generalisation:** large accuracy drop on FakeNewsNet, and tuning for
  ISOT made it slightly worse. The ~99% test accuracy is valid for ISOT-like articles only.
* **No "perfect" accuracy:** the remaining errors (48 of 7,714 for SVM) were not forced to
  zero; doing so would require using the test set or overfitting.
* **Optional boilerplate removal:** removing photo-credit text lowers CV F1 slightly
  (`results/preprocessing_cv.csv`); it is off by default and documented as a trade-off.
* **Time and topic:** data from 2016-2017, mainly US politics; vocabulary changes over time.
* **Bag-of-words:** TF-IDF (even with word pairs) ignores longer word order, sarcasm and context.
* **Probabilities:** Naive Bayes probabilities are often extreme; LinearSVC gives no
  probabilities at all (a decision score is shown instead).
* **Selection optimism:** choosing the best of many settings by CV makes the CV score slightly
  optimistic; the untouched test set gives the unbiased estimate (it agrees closely here).
* English only.

## 19. Future scope
* Train on several datasets together (ISOT + FakeNewsNet + LIAR + WELFake) and select models
  with leave-one-dataset-out validation, to optimise for generalisation instead of ISOT accuracy.
* Remove more source boilerplate and test style-independent features.
* Character n-grams; probability calibration for SVM (`CalibratedClassifierCV`).
* Transformer models (e.g. BERT) for context-aware understanding.
* Stronger explainability tools (LIME, SHAP).
* Add source credibility, social-context and fact-checking-database features.
* Multilingual support and deployment to the cloud.

## 20. Documentation
* [`docs/VIVA_NOTES.md`](docs/VIVA_NOTES.md): every concept from zero, with viva Q&A
* [`docs/PRESENTATION_NOTES.md`](docs/PRESENTATION_NOTES.md): slide-by-slide content
* [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md): full project report
