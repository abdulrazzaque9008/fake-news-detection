# Fake News Detection Using Machine Learning
## A Comparative and Explainable Approach with Cross-Dataset Evaluation

*Project Report: B.Tech Information Technology*

*(Add: student name(s), roll number(s), guide, department, college, academic year,
certificate, declaration and acknowledgement pages as required by your college format.)*

---

## Abstract

The rapid spread of fake news on the internet makes automatic detection methods
valuable. This project builds and compares three classic machine-learning classifiers
(Logistic Regression, Multinomial Naive Bayes and a Linear Support Vector Machine) for
classifying news articles as fake or real. The ISOT Fake News dataset (44,898 articles) was
cleaned, de-duplicated (6,063 duplicates removed) and stripped of a source tag
("(Reuters)") that acted as a label shortcut, leaving 38,826 articles. Text was represented
with TF-IDF features (50,000 terms), fitted only on the training portion of a stratified
80/20 split to avoid data leakage. On the held-out test set of 7,766 articles, the Linear SVM
achieved the best performance (accuracy 98.54%, precision 98.34%, recall 98.97%,
F1-score 98.65%), followed by Logistic Regression (97.72% accuracy) and Naive Bayes
(93.57%), which trained fastest. An ablation study quantified the effect of each
preprocessing fix. Explainability analysis of the model weights showed that the models rely
heavily on source-specific writing style. A cross-dataset evaluation on FakeNewsNet
headlines confirmed this limitation: accuracy dropped from about 94% (ISOT headlines) to
62-67% on PolitiFact and below the majority baseline on GossipCop. The trained models were
saved with joblib and deployed in a Streamlit web application for live, explained predictions.

**Keywords:** fake news detection, text classification, TF-IDF, logistic regression, naive
Bayes, support vector machine, explainability, cross-dataset evaluation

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
2. Train Logistic Regression, Multinomial Naive Bayes and Linear SVM on the same TF-IDF features.
3. Evaluate with accuracy, precision, recall, F1-score, confusion matrix, training and prediction time.
4. Provide global and per-article explanations based on word weights.
5. Evaluate generalisation on the FakeNewsNet dataset.
6. Persist the models and provide a Streamlit web interface for custom predictions.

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
| Real articles containing "(Reuters)" | 99.2% (fake: ≈0%) | dateline and word removed |

Final dataset: **38,826 articles** (17,900 fake = 46.1%, 20,926 real = 53.9%); average length
≈414 words after cleaning.

### 5.3 FakeNewsNet (cross-dataset evaluation)
Public CSV files of FakeNewsNet [3] (PolitiFact and GossipCop). They contain the headline,
URL and tweet IDs but **no article body**. After the same cleaning and de-duplication:
PolitiFact 977 headlines (427 fake, 550 real) and GossipCop 20,709 headlines (4,886 fake,
15,823 real).

## 6. Methodology and System Architecture

```
            ┌────────────── Training (src/train_all_models.py) ──────────────┐
Fake.csv ┐  │                                                                 │
True.csv ┴─►│ label → combine → build_content() → drop empty/duplicates      │
            │   → stratified 80/20 split → TF-IDF fit on train                │
            │   → LR / NB / LinearSVC → evaluate → results/ + models/*.pkl    │
            └─────────────────────────────────────────────────────────────────┘
                         │ saved vectorizer + models
                         ▼
 explainability.py · cross_dataset_evaluation.py · predict_news.py · app.py (Streamlit)
            (all reuse the same build_content() and the saved vectorizer)
```

Implementation modules:
- `src/data_utils.py`: loading, labelling, preprocessing, de-duplication, split, TF-IDF.
- `src/model_utils.py`: training/timing/metrics, confusion-matrix plots, joblib save/load,
  word weights, per-article explanation, prediction for new articles.
- `src/logistic_regression.py`, `naive_bayes.py`, `svm.py`: model definitions.
- `src/train_all_models.py`, `evaluate_models.py`, `explainability.py`,
  `cross_dataset_evaluation.py`, `pipeline_ablation.py`, `predict_news.py`, `app.py`.

## 7. Preprocessing

Each article is transformed by `build_content(title, text)`:
1. Remove a leading `CITY (Reuters) -` dateline from the body.
2. Concatenate title and body.
3. Lowercase.
4. Remove URLs (`http…`, `www…`) and HTML tags.
5. Replace every non-letter character with a space (removes digits and punctuation, keeps
   words such as `older.Photo` apart).
6. Remove the word "reuters" anywhere; collapse whitespace.

Then empty texts and duplicate texts are removed. Exactly the same function is used for
custom articles in the web application.

## 8. Feature Extraction: TF-IDF

`TfidfVectorizer(stop_words="english", max_features=50000)`:
- tokenises words of two or more characters, removes English stop words,
- keeps the 50,000 most frequent terms,
- weights each term by `tf × idf`, where scikit-learn's smoothed
  `idf(t) = ln((1 + n) / (1 + df(t))) + 1`,
- L2-normalises each document vector.

The vectorizer is **fitted only on the training text** and then used to transform the test
text. The output is a SciPy sparse matrix (31,060 × 50,000 for training); it is never
converted to a dense array (a dense version would require about 12 GB of memory).

## 9. Algorithms

**Logistic Regression.** Models `P(real | x) = σ(w·x + b)`, where σ is the sigmoid
function; weights are learned by minimising the regularised log-loss (L2, C = 1.0, lbfgs
solver, `max_iter=1000`).

**Multinomial Naive Bayes.** Uses Bayes' theorem with the assumption that terms are
conditionally independent given the class:
`P(c | d) ∝ P(c) · Π_t P(t | c)^{x_t}`. Term probabilities are estimated from (TF-IDF
weighted) term frequencies with Laplace smoothing (`alpha = 1.0`).

**Linear Support Vector Machine.** `LinearSVC` finds the hyperplane `w·x + b = 0` maximising
the margin between classes, minimising the squared hinge loss with L2 regularisation
(C = 1.0). A linear kernel was chosen because text data is high-dimensional and usually
close to linearly separable [8]; kernel SVMs scale poorly (at least quadratically) with the
number of training documents, while LIBLINEAR [10] trains in under a second here.

All models use default hyper-parameters (no tuning), so the comparison reflects the
algorithms rather than tuning effort.

## 10. Experimental Setup

| Item | Value |
|---|---|
| Train / test | 31,060 / 7,766 articles (80/20, stratified, `random_state=42`) |
| Features | TF-IDF, 50,000 terms, English stop words removed |
| Positive class for P/R/F1 | Real (1) |
| Timing | `time.perf_counter()` around `fit()` and `predict()` |
| Software | Python 3.13, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, joblib 1.6.0, Streamlit 1.65.0 |
| Hardware | 4-CPU Linux machine (cloud development environment) |

## 11. Evaluation Metrics

With TP/TN/FP/FN from the confusion matrix (positive = Real):
- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 · Precision · Recall / (Precision + Recall)
- Macro-F1 (cross-dataset) = mean of the F1 for each class

## 12. Results

### 12.1 Main comparison (ISOT test set, 7,766 articles)

| Algorithm | Accuracy | Precision | Recall | F1 Score | Training Time | Prediction Time |
|---|---|---|---|---|---|---|
| Logistic Regression | 97.72% | 97.33% | 98.47% | 97.90% | 0.80 s | 0.008 s |
| Naive Bayes | 93.57% | 93.18% | 95.03% | 94.10% | 0.04 s | 0.008 s |
| **Linear SVM** | **98.54%** | **98.34%** | **98.97%** | **98.65%** | 0.46 s | 0.005 s |

(Times vary slightly between runs; Logistic Regression took 0.80-1.55 s and SVM 0.46-0.63 s across our runs.)

Per-class results (from `results/classification_reports.txt`):

| Algorithm | Fake precision | Fake recall | Fake F1 |
|---|---|---|---|
| Logistic Regression | 98.19% | 96.84% | 97.51% |
| Naive Bayes | 94.05% | 91.87% | 92.95% |
| Linear SVM | 98.79% | 98.04% | 98.42% |

### 12.2 Confusion matrices
(rows = actual Fake / Real; columns = predicted Fake / Real)

| Logistic Regression | Naive Bayes | Linear SVM |
|---|---|---|
| 3467 · 113 | 3289 · 291 | 3510 · 70 |
| 64 · 4122 | 208 · 3978 | 43 · 4143 |

Figures: `results/confusion_matrix_*.png`, `results/model_comparison.png`.

### 12.3 Ablation study: effect of the pipeline fixes

| Setting | Articles | LR | NB | SVM |
|---|---|---|---|---|
| 1. Original pipeline (TF-IDF fitted before split, raw text) | 44,898 | 98.69 | 93.85 | 99.53 |
| 2. + TF-IDF fitted on training text only | 44,898 | 98.67 | 93.85 | 99.53 |
| 3. + text cleaning | 44,898 | 98.70 | 93.78 | 99.54 |
| 4. + duplicates removed | 38,826 | 98.45 | 93.77 | 99.20 |
| 5. + Reuters tag removed (final) | 38,826 | 97.72 | 93.57 | 98.54 |

(accuracy in %, `results/pipeline_ablation.csv`)

### 12.4 Cross-dataset evaluation

Headline-only models (trained on ISOT training headlines), accuracy:

| Test set | LR | NB | SVM | Majority ("Real") baseline |
|---|---|---|---|---|
| ISOT test headlines | 93.86% | 93.88% | 94.48% | 53.9% |
| FakeNewsNet PolitiFact | 65.92% | 61.72% | 67.45% | 56.3% |
| FakeNewsNet GossipCop | 46.69% | 31.53% | 43.95% | 76.4% |

Full-article models (title + text) applied to the same headlines: PolitiFact 56.50% (LR),
62.03% (NB), 58.44% (SVM); GossipCop 26.01%, 28.48%, 33.84%. Full details incl. precision,
recall, F1 and macro-F1: `results/cross_dataset_results.csv`.

## 13. Comparison and Discussion

- **Linear SVM** is best on every metric. Maximum-margin training is well suited to
  high-dimensional sparse text [8].
- **Logistic Regression** is close behind (−0.82 points accuracy) and provides probabilities.
- **Naive Bayes** is the fastest to train (≈0.04 s) but ~5 points less accurate; its
  independence assumption and generative nature make it less precise than discriminative
  models on this large dataset, and its probabilities are poorly calibrated (often ≈0 or ≈1).
- All models predict 7,766 articles in under 0.01 s, so prediction speed is not a concern.
- **Ablation:** fitting TF-IDF before the split had a negligible effect here (≤0.02 points),
  but removing duplicates (−0.3 points for SVM) and the Reuters shortcut (−0.7 points for
  LR and SVM) lowered the scores, showing that the original figures were slightly optimistic.
- **Cross-dataset:** performance dropped sharply. On GossipCop the models predicted many
  real celebrity headlines as fake, scoring below the majority baseline: the "real" style the
  model learned is Reuters political/world reporting, which entertainment headlines do not
  resemble. The difference in labelling (ISOT labels by *source website*, FakeNewsNet by
  *fact-checkers*) also contributes.

## 14. Explainability

Each model is linear in the TF-IDF features, so each term has a single weight
(Naive Bayes: `log P(t | real) − log P(t | fake)`). Global explanations sort the weights;
local explanations (in the app) multiply the article's TF-IDF values by the weights.

| Model | Top terms → Fake | Top terms → Real |
|---|---|---|
| Logistic Regression | video, just, image, featured, gop, read, hillary, getty, wire, mr | said, wednesday, tuesday, thursday, republican, friday, monday, presidential, nov, minister |
| Linear SVM | video, read, featured, image, gop, just, getty, breaking, wire, com | said, wednesday, tuesday, thursday, nov, friday, republican, monday, factbox, presidential |
| Naive Bayes | pic, getty, featured, gop, screenshot, image, js, com, bundy, hilarious | myanmar, rohingya, catalan, catalonia, hariri, mugabe, puigdemont, spd, zuma, rakhine |

**Interpretation.** LR and SVM rely mostly on *style and formatting*: Reuters' attribution
style ("said", "told", "spokesman", weekday dates, "factbox") versus web-site conventions
("featured image via Getty Images", "watch the video", "read more", "breaking", "pic").
Naive Bayes emphasises terms almost exclusive to one class, often world-news topics present
only in Reuters' `worldnews` section. **These weights are correlations in the training data,
not causal evidence of falsehood.** The explainability results also explain the
cross-dataset drop.

Figures: `results/top_words_logistic_regression.png`, `results/top_words_naive_bayes.png`,
`results/top_words_svm.png`; table: `results/top_words.csv`.

## 15. Web Application

`app.py` (Streamlit) loads the saved TF-IDF vectorizer and three models (`@st.cache_resource`)
and provides:

1. **Overview**: hero section, headline KPIs, visual ML pipeline and links to every page.
2. **Model Comparison**: metrics table, comparison chart, confusion matrices, ablation table.
3. **Fake News Prediction**: headline and text input, model selection, "Analyze Article" button;
   output "POTENTIALLY FAKE" / "LIKELY REAL" with a confidence ring, class probabilities (LR, NB) or decision score
   (SVM), a warning for texts with few known words, and the words that pushed the prediction
   towards each class.
4. **Explainability**: top-word charts with interpretation and limitations.
5. **Cross-Dataset Evaluation**: FakeNewsNet results.
6. **About Project**.

The application never retrains and uses the same `build_content()` preprocessing as
training. The wording is deliberately hedged ("Potentially fake", "Likely real", "Model
prediction") and never claims that an article is definitely fake or true.

## 16. Limitations

1. The system classifies *resemblance to the training data*; it does not verify facts.
2. ISOT's real class comes from a single source (Reuters), introducing source/style bias;
   removing the Reuters tag reduces but does not eliminate it.
3. Poor cross-dataset generalisation (Section 12.4).
4. Temporal and topical scope: 2016-2017, mainly US politics and world news; English only.
5. Bag-of-words TF-IDF ignores word order, negation, sarcasm and context.
6. Default hyper-parameters; no cross-validation-based tuning.
7. Naive Bayes probabilities are poorly calibrated; LinearSVC provides no probabilities.
8. FakeNewsNet was evaluated on headlines only, because its public files contain no bodies.

## 17. Future Scope

- Train on combinations of datasets (ISOT, FakeNewsNet, LIAR [5], others) and evaluate with
  leave-one-dataset-out testing.
- Hyper-parameter tuning with cross-validation; word/character n-grams; probability calibration.
- Transformer-based models such as BERT [11].
- Model-agnostic explanations with LIME [12] or SHAP [16].
- Social-context, source-credibility and fact-checking-database features [4].
- Multilingual detection and cloud deployment of the web app.

## 18. Conclusion

A complete, reproducible fake-news classification system was developed using TF-IDF features
and three classic algorithms. Under identical conditions, the Linear SVM performed best on
the ISOT test set (98.54% accuracy, 98.65% F1), Logistic Regression was close (97.72%), and
Naive Bayes was fastest but least accurate (93.57%). Careful preprocessing (removing
duplicates and a source tag that leaked the label, and fitting TF-IDF only on training data)
produced a more honest evaluation. Explainability showed that the models mainly learn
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
