# Fake News Detection Using Machine Learning
## A Comparative and Explainable Approach with Cross-Dataset Evaluation

*Project Report: B.Tech Information Technology*

*(Add: student name(s), roll number(s), guide, department, college, academic year,
certificate, declaration and acknowledgement pages as required by your college format.)*

---

## Abstract

The rapid spread of fake news on the internet makes automatic detection methods
valuable. This project builds, optimises and compares three classic machine-learning
classifiers (Logistic Regression, Multinomial Naive Bayes and a Linear Support Vector Machine)
for classifying news articles as fake or real. The ISOT Fake News dataset (44,898 articles)
was cleaned, de-duplicated (6,063 exact and 258 near-duplicates removed) and stripped of a
source tag ("(Reuters)") that acted as a label shortcut, leaving 38,568 articles. Text was
represented with TF-IDF features inside scikit-learn pipelines. TF-IDF settings and model
hyperparameters were tuned with 5-fold stratified cross-validation on the training portion of
a stratified 80/20 split only, and TF-IDF was compared with TF-IDF + TruncatedSVD (PCA being
unsuitable for sparse data); dimensionality reduction lowered the cross-validated F1 for all
models and was not kept. On the held-out test set of 7,714 articles, used once, the tuned
Linear SVM achieved the best performance (accuracy 99.38%, precision 99.28%, recall 99.57%,
F1-score 99.42%, up from 98.68% accuracy with the original settings), followed by Logistic
Regression (99.03%) and Naive Bayes (96.45%). Explainability analysis of the model weights
showed that the models rely heavily on source-specific writing style. A cross-dataset
evaluation on FakeNewsNet headlines confirmed this limitation: accuracy dropped from about 95%
(ISOT headlines) to 60-64% on PolitiFact and below the majority baseline on GossipCop, and
tuning did not improve this transfer. The tuned pipelines were saved with joblib and deployed
in a Streamlit web application for live, explained predictions.

**Keywords:** fake news detection, text classification, TF-IDF, logistic regression, naive
Bayes, support vector machine, cross-validation, hyperparameter tuning, TruncatedSVD,
explainability, cross-dataset evaluation

---

## 1. Introduction

News is increasingly consumed through websites and social media, where anyone can publish
content. False or misleading articles ("fake news") can spread quickly and influence public
opinion; Vosoughi et al. [14] found that false news spread farther and faster than true news
on Twitter. Professional fact-checking is accurate but slow and cannot cover the volume of
online content.

Machine learning offers a way to automatically flag articles whose *language* resembles
known fake news, so that human fact-checkers can prioritise them. This project implements
such a system using classic, interpretable text-classification methods and, importantly,
examines *what* the models learn and *whether* their performance holds on data from other
sources.

## 2. Problem Statement

Given the title and body text of a news article, predict whether it belongs to the *fake*
or *real* class, and:
1. compare three machine-learning algorithms under identical conditions,
2. explain which textual features drive the predictions, and
3. assess whether a model trained on one dataset generalises to another dataset.

## 3. Objectives

1. Build a reproducible, leakage-free preprocessing and feature-extraction pipeline.
2. Train Logistic Regression, Multinomial Naive Bayes and Linear SVM on the same data and split,
   with TF-IDF and model hyperparameters tuned by cross-validation on the training set only.
3. Compare TF-IDF with TF-IDF + dimensionality reduction (TruncatedSVD) and keep the better variant.
4. Evaluate with accuracy, precision, recall, F1-score, confusion matrix, training and prediction time.
5. Provide global and per-article explanations based on word weights.
6. Evaluate generalisation on the FakeNewsNet dataset.
7. Persist the complete pipelines and provide a Streamlit web interface for custom predictions.

## 4. Literature Overview

- **Surveys.** Shu et al. [4] review fake-news detection on social media from a data-mining
  perspective, distinguishing *content-based* approaches (using the text of the news) from
  *social-context* approaches (using user engagement). This project is content-based.
- **ISOT dataset.** Ahmed, Traore and Saad [1, 2] introduced the ISOT dataset and studied
  n-gram features (TF and TF-IDF) with classifiers including SVM, Linear SVM, logistic
  regression, k-NN, decision trees and stochastic gradient descent.
- **Other datasets.** LIAR [5] provides short statements labelled by PolitiFact;
  FakeNewsNet [3] provides news content from PolitiFact and GossipCop with social context.
- **Classic text classification.** TF-IDF weighting [7] is a standard text representation.
  Joachims [8] showed that SVMs suit text categorisation because text is high-dimensional and
  sparse. McCallum and Nigam [9] compared event models for naive Bayes text classification
  and found the multinomial model usually performs better on larger vocabularies.
  LIBLINEAR [10] provides efficient linear SVM and logistic-regression solvers for large
  sparse data (used by scikit-learn's `LinearSVC`).
- **Generalisation.** Pérez-Rosas et al. [13] reported clear performance drops in
  cross-domain fake-news experiments, and Geirhos et al. [15] describe "shortcut learning",
  where models exploit spurious cues in a dataset. Both motivate our cross-dataset test and
  our removal of the Reuters tag.
- **Advanced methods.** Transformer models such as BERT [11] and model-agnostic explanation
  methods such as LIME [12] and SHAP [16] are discussed as future work.

## 5. Dataset

### 5.1 ISOT Fake News Dataset
| File | Articles | Source | Subjects |
|---|---|---|---|
| Fake.csv | 23,481 | websites flagged as unreliable | News, politics, left-news, Government News, US_News, Middle-east |
| True.csv | 21,417 | Reuters | politicsNews, worldnews |

Columns: `title`, `text`, `subject`, `date`; period 2016-2017. No missing values. Labels
were assigned from the file: Fake = 0, Real = 1. The `subject` column was **not** used as a
feature because its categories differ completely between the two files and would reveal the label.

### 5.2 Data-quality findings
| Finding | Count | Action |
|---|---|---|
| Articles with empty body text | 631 (630 fake, 1 real) | kept (title still informative) unless empty after cleaning (9 removed) |
| Duplicate articles after cleaning | 6,063 | removed |
| Same text with conflicting labels | 0 | (would be removed) |
| Near-duplicates (cosine similarity ≥ 0.9 to an earlier article) | 258 (2 with contradictory labels) | removed |
| Test articles with a near-identical twin in the training set (before removal) | 77 (1.0%), 100% same label | leakage, fixed by the removal above |
| Real articles containing "(Reuters)" | 99.2% (fake: ≈0%) | dateline and word removed |
| URL fragments such as `pic.twitter.com/…` | 14.8% of fake, 0% of real | now removed (were split into junk tokens) |

Final dataset: **38,568 articles** (17,765 fake = 46.1%, 20,803 real = 53.9%).

### 5.3 FakeNewsNet (cross-dataset evaluation)
Public CSV files of FakeNewsNet [3] (PolitiFact and GossipCop). They contain the headline,
URL and tweet IDs but **no article body**. After the same cleaning and de-duplication:
PolitiFact 971 headlines (423 fake, 548 real) and GossipCop 20,706 headlines (4,886 fake,
15,820 real).

## 6. Methodology and System Architecture

```
Fake.csv ┐
True.csv ┴─► label → combine → clean → drop empty / duplicates / near-duplicates
              → stratified 80/20 split ─────────────────────────────┐
                                                                    │ test set (untouched)
   training set ─► tune_models.py: 5-fold stratified CV             │
                   TF-IDF grid × model grids (+ grid-edge extension)│
                   TF-IDF vs TF-IDF + TruncatedSVD                  │
                   → results/best_params.json                       │
   training set ─► train_all_models.py: fit final pipelines ────────┴─► evaluate once
                   preprocess → TF-IDF → classifier                     → results/
                   → models/*.pkl (complete pipelines)
                         │
                         ▼
 explainability.py · cross_dataset_evaluation.py · predict_news.py · app.py (Streamlit)
```

Implementation modules:
- `src/data_utils.py`: loading, labelling, preprocessing (`TextPreprocessor`), exact and
  near-duplicate removal (cached), train/test split.
- `src/pipelines.py`: builds the complete pipelines from the tuned settings.
- `src/tune_models.py`: cross-validated tuning and the TruncatedSVD comparison.
- `src/model_utils.py`: training/timing/metrics, confusion-matrix plots, joblib save/load,
  word weights, per-article explanation, prediction for new articles.
- `src/logistic_regression.py`, `naive_bayes.py`, `svm.py`: model definitions and grids.
- `src/train_all_models.py`, `evaluate_models.py`, `explainability.py`,
  `cross_dataset_evaluation.py`, `dimensionality_reduction.py`, `preprocessing_comparison.py`,
  `pipeline_ablation.py`, `predict_news.py`, `app.py`.

## 7. Preprocessing

Each article is transformed by `build_content(title, text)`:
1. Remove a leading `CITY (Reuters) -` dateline from the body.
2. Concatenate title and body.
3. Lowercase.
4. Remove URLs, including `pic.twitter.com/…` links and bare domains (`site.com/page`), and
   HTML tags.
5. Replace every non-letter character with a space (removes digits and punctuation, keeps
   words such as `older.Photo` apart).
6. Remove the word "reuters" anywhere; collapse whitespace.

Then empty, duplicate and near-duplicate texts are removed (cosine similarity of TF-IDF
vectors ≥ 0.9, computed from the text only, without labels). The same function is the first
step (`TextPreprocessor`) of every saved pipeline, so custom articles in the web application
are processed exactly like the training data.

Three cleaning variants were compared with 5-fold cross-validation on the training set
(`results/preprocessing_cv.csv`): the improved URL removal did not change the CV score
(it removes junk tokens without loss), while additionally removing photo-credit boilerplate
("Featured image via Getty Images") lowered CV F1 slightly, showing that this boilerplate is a
small source shortcut. Photo-credit removal is therefore available as an option
(`REMOVE_PHOTO_CREDITS`) but off by default; this trade-off is listed under Limitations.

## 8. Feature Extraction: TF-IDF

`TfidfVectorizer` tokenises words of two or more characters, weights each term by
`tf × idf` with scikit-learn's smoothed `idf(t) = ln((1 + n) / (1 + df(t))) + 1`, and
L2-normalises each document vector. The settings were selected by cross-validation:

| Setting | Original | Tuned: LR and SVM | Tuned: NB |
|---|---|---|---|
| n-grams | 1 | **1-2 (words + word pairs)** | **1-2** |
| max_features | 50,000 | 50,000 | **200,000** |
| stop words | English list removed | **kept** | English list removed |
| sublinear_tf (1 + log tf) | no | **yes** | **yes** |
| min_df | 1 | **2** | **2** |

The vectorizer is part of the pipeline and is therefore **fitted only on training text**
(also inside every cross-validation fold). The output is a SciPy sparse matrix (30,854 ×
50,000 for training); it is never converted to a dense array.

## 9. Algorithms

**Logistic Regression.** Models `P(real | x) = σ(w·x + b)`, where σ is the sigmoid
function; weights are learned by minimising the regularised log-loss (L2, lbfgs solver,
`max_iter=2000`). Tuned: `C = 1000` (weak regularisation).

**Multinomial Naive Bayes.** Uses Bayes' theorem with the assumption that terms are
conditionally independent given the class:
`P(c | d) ∝ P(c) · Π_t P(t | c)^{x_t}`. Term probabilities are estimated from (TF-IDF
weighted) term frequencies with additive smoothing. Tuned: `alpha = 0.0001`.

**Linear Support Vector Machine.** `LinearSVC` finds the hyperplane `w·x + b = 0` maximising
the margin between classes, minimising the squared hinge loss with L2 regularisation.
Tuned: `C = 9`. A linear kernel was chosen because text data is high-dimensional and usually
close to linearly separable [8]; kernel SVMs scale poorly (at least quadratically) with the
number of training documents, while LIBLINEAR [10] trains in about 1.5 s here.

### 9.1 Hyperparameter optimisation and dimensionality reduction

All choices were made by **5-fold stratified cross-validation on the 30,854 training
articles**; the test set was not used for any decision.

1. **Stage 1:** 17 TF-IDF configurations (the original one plus all combinations of n-grams
   {1, 1-2}, max_features {50k, 200k}, stop words {English, none}, sublinear TF {no, yes},
   min_df = 2) × each model's grid (LR `C` ∈ {1, 10, 100}; NB `alpha` ∈ {0.001, 0.003, 0.01,
   0.03, 0.1, 0.3, 1}; SVM `C` ∈ {0.1, 0.3, 1, 3}). Each (TF-IDF setting, fold) is fitted once
   and all classifier settings are evaluated on it, which is equivalent to grid search with
   cross-validation but faster.
2. **Stage 1b:** the best value of every model lay on the edge of its grid, so the grids were
   extended (LR `C` 300, 1000; NB `alpha` 0.000333, 0.0001; SVM `C` 9, 30). The resulting
   gains were small (≤ 0.06 points CV F1).
3. **Stage 2:** each model's best TF-IDF was combined with **TruncatedSVD** (100, 300 and 500
   components, followed by L2 normalisation, and min-max scaling for Naive Bayes, which cannot
   accept negative inputs). PCA was not used: it requires centring the data, which turns the
   sparse TF-IDF matrix into a dense matrix of tens of gigabytes; TruncatedSVD performs the same
   kind of projection without centring and is the standard method for text (Latent Semantic
   Analysis).
4. **Decision rule:** for each model, keep the variant (TF-IDF only or TF-IDF + SVD) with the
   higher mean CV F1; the best model is the one with the highest CV F1.
5. **Check:** the exact final pipelines were cross-validated again with scikit-learn's
   `cross_validate` (`results/final_cv.csv`), reproducing the selection scores.

## 10. Experimental Setup

| Item | Value |
|---|---|
| Train / test | 30,854 / 7,714 articles (80/20, stratified, `random_state=42`) |
| Model selection | 5-fold stratified CV on the training set, metric: F1 (Real class) |
| Features | tuned TF-IDF per model (Section 8) |
| Positive class for P/R/F1 | Real (1) |
| Timing | `time.perf_counter()` around `fit()` and `predict()`; classifier-only fit time also reported |
| Software | Python 3.13, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, joblib 1.6.0, Streamlit 1.65.0, Plotly 7.1.0 |
| Hardware | 4-CPU Linux machine (cloud development environment) |

## 11. Evaluation Metrics

With TP/TN/FP/FN from the confusion matrix (positive = Real):
- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 · Precision · Recall / (Precision + Recall)
- Macro-F1 (cross-dataset) = mean of the F1 for each class

## 12. Results

### 12.1 Cross-validation (training set) - basis of all decisions

| Algorithm | Original settings | Tuned TF-IDF | + SVD 100 | + SVD 300 | + SVD 500 | Selected |
|---|---|---|---|---|---|---|
| Logistic Regression | 97.88% | **99.21% ± 0.12** | 98.67% | 99.01% | 99.12% | TF-IDF only |
| Naive Bayes | 93.86% | **96.43% ± 0.40** | 83.30% | 79.55% | 77.37% | TF-IDF only |
| Linear SVM | 98.58% | **99.40% ± 0.06** | 98.66% | 99.04% | 99.17% | TF-IDF only |

(mean 5-fold CV F1; `results/svd_comparison.csv`, all settings in `results/tuning_cv_results.csv`)

### 12.2 Test set (7,714 articles, evaluated once)

| Algorithm | Accuracy | Precision | Recall | F1 Score | Classifier fit | Full pipeline fit |
|---|---|---|---|---|---|---|
| Logistic Regression | 99.03% | 98.81% | 99.40% | 99.10% | 1.0 s | 79 s |
| Naive Bayes | 96.45% | 96.69% | 96.73% | 96.71% | 0.1 s | 82 s |
| **Linear SVM** | **99.38%** | **99.28%** | **99.57%** | **99.42%** | 1.5 s | 82 s |

Before vs after tuning (original settings retrained on the same data and split):

| Algorithm | Accuracy before → after | F1 before → after |
|---|---|---|
| Logistic Regression | 97.90% → 99.03% (+1.13) | 98.07% → 99.10% (+1.03) |
| Naive Bayes | 93.79% → 96.45% (+2.66) | 94.32% → 96.71% (+2.39) |
| Linear SVM | 98.68% → 99.38% (+0.70) | 98.78% → 99.42% (+0.64) |

Per-class results for the Fake class (from `results/classification_reports.txt`):

| Algorithm | Fake precision | Fake recall | Fake F1 |
|---|---|---|---|
| Logistic Regression | 99.29% | 98.59% | 98.94% |
| Naive Bayes | 96.17% | 96.12% | 96.14% |
| Linear SVM | 99.49% | 99.16% | 99.32% |

### 12.3 Confusion matrices
(rows = actual Fake / Real; columns = predicted Fake / Real)

| Logistic Regression | Naive Bayes | Linear SVM |
|---|---|---|
| 3503 · 50 | 3415 · 138 | 3523 · 30 |
| 25 · 4136 | 136 · 4025 | 18 · 4143 |

Figures: `results/confusion_matrix_*.png`, `results/model_comparison.png`.

### 12.4 Ablation study: effect of each fix and of tuning

ABLATION_TABLE_PLACEHOLDER

(accuracy in %, `results/pipeline_ablation.csv`)

### 12.5 Cross-dataset evaluation

Headline-only versions of the tuned pipelines (trained on ISOT training headlines), accuracy:

| Test set | LR | NB | SVM | Majority ("Real") baseline |
|---|---|---|---|---|
| ISOT test headlines | 95.58% | 93.36% | 95.29% | 53.9% |
| FakeNewsNet PolitiFact | 64.06% | 59.94% | 63.03% | 56.4% |
| FakeNewsNet GossipCop | 37.76% | 32.19% | 37.55% | 76.4% |

Before tuning, the same experiment gave 93.86 / 93.88 / 94.48% (ISOT), 65.92 / 61.72 / 67.45%
(PolitiFact) and 46.69 / 31.53 / 43.95% (GossipCop). Full-article tuned pipelines applied to
the headlines: PolitiFact 58.50% (LR), 59.42% (NB), 56.95% (SVM); GossipCop 31.47%, 28.40%,
33.44%. Details incl. precision, recall, F1, macro-F1 and confusion counts:
`results/cross_dataset_results.csv`.

## 13. Comparison and Discussion

- **Linear SVM** is best on every metric, both in cross-validation (99.40% F1, smallest
  spread ± 0.06) and on the test set (99.42% F1, 48 errors out of 7,714). Maximum-margin
  training is well suited to high-dimensional sparse text [8].
- **Logistic Regression** is close behind (−0.35 points accuracy) and provides probabilities.
- **Naive Bayes** has the fastest classifier fit (≈0.1 s) and gained the most from tuning
  (+2.7 points), but stays ~3 points behind; its independence assumption and generative nature
  make it less precise than discriminative models, and its probabilities are extreme.
- **What helped:** word pairs (bigrams) and sublinear term frequency in TF-IDF, and weaker
  regularisation (larger `C`) / less smoothing (smaller `alpha`). Every choice was made by
  cross-validation; the test results agree closely with the CV estimates (SVM 99.42% vs
  99.40%), which indicates that the tuning did not overfit.
- **Dimensionality reduction did not help.** TruncatedSVD with up to 500 components scored
  below the full TF-IDF for every model (and much lower for Naive Bayes, whose input had to be
  rescaled). Compressing 50,000 features into a few hundred components loses word-level
  detail, and linear models already handle sparse high-dimensional data efficiently.
- **Accuracy is not 100%**, and was deliberately not forced: the remaining errors would only
  disappear by tuning on the test set or by overfitting.
- **Ablation:** fitting TF-IDF before the split had a negligible effect (≤0.02 points);
  removing duplicates, near-duplicates and the Reuters shortcut lowered the scores (making them
  more honest), and tuning then raised them again.
- **Cross-dataset:** performance drops sharply on FakeNewsNet, and tuning for ISOT made it
  *slightly worse* for the headline models (SVM PolitiFact 67.45% → 63.03%). The tuned models
  capture ISOT's writing style and publisher formatting even better (see Section 14), which
  helps on ISOT but not on other sources. On GossipCop the models predict many real celebrity
  headlines as fake and score below the majority baseline; the labelling also differs (ISOT by
  *source website*, FakeNewsNet by *fact-checkers*).

## 14. Explainability

Each model is linear in the TF-IDF features, so each term (word or word pair) has a single
weight (Naive Bayes: `log P(t | real) − log P(t | fake)`). Global explanations sort the
weights; local explanations (in the app) multiply the article's TF-IDF values by the weights.
For these linear models the contributions plus a constant reproduce the model's score exactly
(this was verified numerically; the decomposition also holds through TruncatedSVD by
projecting the weights back with the SVD components).

| Model (tuned) | Top terms → Fake | Top terms → Real |
|---|---|---|
| Logistic Regression | via, video, read more, president trump, read, image, featured image, gop, featured, this | said, said on, on wednesday, president donald, on tuesday, on, on thursday, on friday, said in, on monday |
| Linear SVM | via, video, read more, president trump, breaking, read, featured image, watch, gop, image | said, said on, president donald, on tuesday, on wednesday, on, on thursday, on friday, on monday, republican |
| Naive Bayes | getty images, screen capture, image video, century wire, watch video, image screenshot, flickr, image screen, somodevilla, chip somodevilla | hariri, rakhine, puigdemont, president tayyip, factbox, rajoy, fdp, rakhine state, euro zone, al zor |

**Interpretation.** LR and SVM rely mostly on *style and formatting*: Reuters' attribution
style ("said on Tuesday", "President Donald Trump") versus web-site conventions ("featured
image via Getty Images", "watch the video", "read more", "breaking"). Word pairs make these
patterns even easier to learn, which explains part of the tuning gain. Naive Bayes emphasises
terms almost exclusive to one class: photo credits and site signatures on the fake side, and
world-news topics plus Reuters boilerplate (e.g. "independently created … editorial" from a
sponsored-content footer) on the real side. **These weights are correlations in the training data,
not causal evidence of falsehood.** The explainability results also explain the
cross-dataset drop.

Figures: `results/top_words_logistic_regression.png`, `results/top_words_naive_bayes.png`,
`results/top_words_svm.png`; table: `results/top_words.csv`.

## 15. Web Application

`app.py` (Streamlit) loads the three saved pipelines once (`@st.cache_resource`, reloaded
automatically after re-training) and provides:

1. **Overview**: hero section, headline KPIs, visual ML pipeline and links to every page.
2. **Model Comparison**: model scorecards, metric charts, an **Optimization** tab (before/after
   tuning, TF-IDF vs TruncatedSVD, chosen settings), confusion matrices, timing, ablation table.
3. **Fake News Prediction**: headline and text input, model selection, "Analyze Article" button;
   output "POTENTIALLY FAKE" / "LIKELY REAL" with a confidence ring, class probabilities (LR, NB) or decision score
   (SVM), a warning for texts with few known words, and the words that pushed the prediction
   towards each class.
4. **Explainability**: top-word charts with interpretation and limitations.
5. **Cross-Dataset Evaluation**: FakeNewsNet results.
6. **About Project**.

The application never retrains; the raw title and text go into the saved pipeline, whose
first step is the same `build_content()` preprocessing used in training. The wording is deliberately hedged ("Potentially fake", "Likely real", "Model
prediction") and never claims that an article is definitely fake or true.

## 16. Limitations

1. The system classifies *resemblance to the training data*; it does not verify facts.
2. ISOT's real class comes from a single source (Reuters), introducing source/style bias;
   removing the Reuters tag reduces but does not eliminate it.
3. Poor cross-dataset generalisation (Section 12.5); tuning for ISOT did not improve it and
   slightly reduced it for headline models. The ~99% accuracy is valid for ISOT-like articles.
4. Temporal and topical scope: 2016-2017, mainly US politics and world news; English only.
5. Bag-of-words TF-IDF ignores word order, negation, sarcasm and context.
6. Selecting the best of many settings makes cross-validation scores slightly optimistic; the
   untouched test set provides the unbiased estimate (it agrees closely here). Optional
   photo-credit removal lowers in-dataset scores slightly and is off by default.
7. Naive Bayes probabilities are poorly calibrated; LinearSVC provides no probabilities.
8. FakeNewsNet was evaluated on headlines only, because its public files contain no bodies.

## 17. Future Scope

- Train on combinations of datasets (ISOT, FakeNewsNet, LIAR [5], others) and evaluate with
  leave-one-dataset-out testing.
- Model selection that targets generalisation (e.g. leave-one-dataset-out validation) instead
  of in-dataset accuracy; removing further source boilerplate.
- Character n-grams; probability calibration for the SVM.
- Transformer-based models such as BERT [11].
- Model-agnostic explanations with LIME [12] or SHAP [16].
- Social-context, source-credibility and fact-checking-database features [4].
- Multilingual detection and cloud deployment of the web app.

## 18. Conclusion

A complete, reproducible fake-news classification system was developed using TF-IDF features
and three classic algorithms. Careful preprocessing (removing exact and near-duplicates and a
source tag that leaked the label, fixing URL fragments, and fitting TF-IDF only on training
data) produced an honest evaluation, and hyperparameter tuning with 5-fold cross-validation on
the training set improved every model genuinely: the Linear SVM reached 99.38% accuracy and
99.42% F1 on the untouched test set (from 98.68%), Logistic Regression 99.03% and Naive Bayes
96.45%. Dimensionality reduction with TruncatedSVD (used instead of PCA, which is unsuitable
for sparse TF-IDF) did not improve any model and was therefore not used. Explainability showed that the models mainly learn
source-specific writing style, and the cross-dataset evaluation confirmed that the
near-perfect in-dataset accuracy does not transfer to other news sources. Such systems are
therefore best used as decision-support tools that prioritise articles for human
fact-checking, trained on diverse data, rather than as automatic judges of truth.

---

## References

*(Check each reference against the original publication and format it in your college's
required citation style.)*

[1] H. Ahmed, I. Traore, and S. Saad, "Detection of Online Fake News Using N-Gram Analysis
and Machine Learning Techniques," in *Intelligent, Secure, and Dependable Systems in
Distributed and Cloud Environments (ISDDC 2017)*, Lecture Notes in Computer Science,
vol. 10618, Springer, 2017, pp. 127-138.

[2] H. Ahmed, I. Traore, and S. Saad, "Detecting opinion spams and fake news using text
classification," *Security and Privacy*, vol. 1, no. 1, e9, 2018.

[3] K. Shu, D. Mahudeswaran, S. Wang, D. Lee, and H. Liu, "FakeNewsNet: A Data Repository
with News Content, Social Context, and Spatiotemporal Information for Studying Fake News on
Social Media," *Big Data*, vol. 8, no. 3, pp. 171-188, 2020.

[4] K. Shu, A. Sliva, S. Wang, J. Tang, and H. Liu, "Fake News Detection on Social Media:
A Data Mining Perspective," *ACM SIGKDD Explorations Newsletter*, vol. 19, no. 1,
pp. 22-36, 2017.

[5] W. Y. Wang, "'Liar, Liar Pants on Fire': A New Benchmark Dataset for Fake News
Detection," in *Proc. 55th Annual Meeting of the Association for Computational Linguistics
(ACL)*, 2017, pp. 422-426.

[6] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine
Learning Research*, vol. 12, pp. 2825-2830, 2011.

[7] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval,"
*Information Processing & Management*, vol. 24, no. 5, pp. 513-523, 1988.

[8] T. Joachims, "Text categorization with Support Vector Machines: Learning with many
relevant features," in *Proc. European Conference on Machine Learning (ECML)*, LNCS
vol. 1398, Springer, 1998, pp. 137-142.

[9] A. McCallum and K. Nigam, "A comparison of event models for naive Bayes text
classification," in *AAAI-98 Workshop on Learning for Text Categorization*, 1998.

[10] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, and C.-J. Lin, "LIBLINEAR: A Library
for Large Linear Classification," *Journal of Machine Learning Research*, vol. 9,
pp. 1871-1874, 2008.

[11] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep
Bidirectional Transformers for Language Understanding," in *Proc. NAACL-HLT*, 2019,
pp. 4171-4186.

[12] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why Should I Trust You?': Explaining the
Predictions of Any Classifier," in *Proc. 22nd ACM SIGKDD International Conference on
Knowledge Discovery and Data Mining*, 2016, pp. 1135-1144.

[13] V. Pérez-Rosas, B. Kleinberg, A. Lefevre, and R. Mihalcea, "Automatic Detection of
Fake News," in *Proc. 27th International Conference on Computational Linguistics (COLING)*,
2018, pp. 3391-3401.

[14] S. Vosoughi, D. Roy, and S. Aral, "The spread of true and false news online,"
*Science*, vol. 359, no. 6380, pp. 1146-1151, 2018.

[15] R. Geirhos et al., "Shortcut learning in deep neural networks," *Nature Machine
Intelligence*, vol. 2, pp. 665-673, 2020.

[16] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions,"
in *Advances in Neural Information Processing Systems 30 (NIPS)*, 2017.
