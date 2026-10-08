# Presentation Notes (13 slides)

All numbers are from the project's actual runs (`results/`). Charts to paste into the slides
are in the `results/` folder. "Say" = what to speak; keep slides short and talk around them.

---

## Slide 1: Title
**Fake News Detection Using Machine Learning**
*A Comparative and Explainable Approach with Cross-Dataset Evaluation*

- Student name · Roll number · B.Tech Information Technology, 3rd year
- Guide name · Department · College · Year

**Say:** "Our project compares three machine-learning algorithms for detecting fake news,
explains their decisions, and tests whether they work on news from other sources."

---

## Slide 2: Problem Statement
- Fake news spreads faster than it can be fact-checked manually.
- Need: an automatic way to flag articles that *look like* fake news.
- Questions we answer:
  1. How accurately can classic ML classify fake vs real news?
  2. Which algorithm works best: LR, Naive Bayes or SVM?
  3. *Why* does the model decide what it decides?
  4. Does it still work on a different dataset?

---

## Slide 3: Motivation
- Misinformation affects elections, public health and public trust.
- Manual fact-checking is slow and expensive.
- Many projects report ~99% accuracy on one dataset, but do they generalise? We test this.
- Explainability builds trust: users should see *why* an article was flagged.

---

## Slide 4: Objectives
1. Build a clean, leakage-free text-classification pipeline.
2. Train and fairly compare Logistic Regression, Naive Bayes and Linear SVM.
3. Tune TF-IDF and every model with cross-validation; test dimensionality reduction (TruncatedSVD).
4. Evaluate with Accuracy, Precision, Recall, F1, Confusion Matrix and training time.
5. Explain predictions using word importance.
6. Evaluate on a second dataset (FakeNewsNet).
7. Deploy as a Streamlit web application.

---

## Slide 5: Dataset
**ISOT Fake News Dataset** (University of Victoria)

| | Fake | Real | Total |
|---|---|---|---|
| Original | 23,481 | 21,417 | 44,898 |
| After cleaning, removing duplicates & near-duplicates | 17,765 | 20,803 | 38,568 |

- Columns: title, text, subject, date · Years 2016-2017 · Labels Fake = 0, Real = 1
- Real = Reuters articles; Fake = articles from unreliable websites
- Found **6,063 duplicates**, **258 near-duplicates** (1% of test articles had a twin in
  training) and a **"(Reuters)" tag in 99.2% of real articles**: all removed
- Second dataset: **FakeNewsNet** headlines (PolitiFact 971, GossipCop 20,706)

---

## Slide 6: Methodology
```
ISOT → Labels → Combine → Clean text → Remove duplicates + near-duplicates
→ 80/20 stratified split
→ 5-fold cross-validation on the TRAINING set: tune TF-IDF + model, test TruncatedSVD
→ final pipeline per model: cleaning → TF-IDF (word pairs) → classifier
→ evaluate ONCE on the test set → Explain → Save pipeline (joblib) → Streamlit
```
- Preprocessing: lowercase, remove URLs (incl. pic.twitter.com), HTML, symbols, "(Reuters)" tag
- TF-IDF: word importance = frequent in this article × rare overall
- **No data leakage:** TF-IDF inside the pipeline → fitted on training folds only; test set
  never used for any choice

---

## Slide 7: Algorithms
| Algorithm | Idea | Tuned setting |
|---|---|---|
| Logistic Regression | weighted sum of word scores → sigmoid → probability | `C = 1000` |
| Multinomial Naive Bayes | Bayes' theorem with word frequencies, assumes words independent | `alpha = 0.0001` |
| Linear SVM | widest-margin boundary between classes | `LinearSVC(C = 9)` |

**Say:** "We used LinearSVC instead of kernel SVM because text data with tens of thousands of
features is almost linearly separable and LinearSVC trains in about a second, while a kernel
SVM would be very slow on 31,000 articles."

---

## Slide 8: Optimisation (cross-validation + dimensionality reduction)
5-fold stratified CV on 30,854 training articles; 17 TF-IDF settings × model grids.

| Model | CV F1 original | CV F1 tuned | + TruncatedSVD (500) |
|---|---|---|---|
| Logistic Regression | 97.88% | **99.21%** | 99.12% |
| Naive Bayes | 93.86% | **96.43%** | 77.37% |
| Linear SVM | 98.58% | **99.40%** | 99.17% |

- Biggest gain: **word pairs (bigrams)** + sublinear TF + tuned `C` / `alpha`
- **TruncatedSVD, not PCA:** PCA needs centred data → sparse TF-IDF becomes dense (GBs);
  TruncatedSVD (LSA) works on sparse data
- SVD scored lower for every model → **final models use TF-IDF without reduction**
- Chart: app → Model Comparison → Optimization tab

---

## Slide 9: Results
Test set: 7,714 articles (used once, after all choices)

| Algorithm | Accuracy | Precision | Recall | F1 | Before tuning (acc.) |
|---|---|---|---|---|---|
| Logistic Regression | 99.03% | 98.81% | 99.40% | 99.10% | 97.90% |
| Naive Bayes | 96.45% | 96.69% | 96.73% | 96.71% | 93.79% |
| **Linear SVM** | **99.38%** | **99.28%** | **99.57%** | **99.42%** | 98.68% |

- Images: `results/model_comparison.png`, `results/confusion_matrix_svm.png`
- SVM confusion matrix: 3,523 fake ✔, 4,143 real ✔, 30 fake → real ✘, 18 real → fake ✘
- **Best: Linear SVM** (also best in cross-validation: 99.40% ± 0.06). **Fastest: Naive Bayes.**
- Test F1 (99.42%) ≈ CV F1 (99.40%) → no overfitting to the tuning. Not 100%, and not forced.

---

## Slide 10: Explainability
- Linear models → one weight per word / word pair → top terms per class
- Image: `results/top_words_svm.png`

| Pushes to FAKE | Pushes to REAL |
|---|---|
| via, video, read more, breaking, featured image, watch, gop | said, said on, president donald, on tuesday, on wednesday, republican |

- The models learned **writing style** (Reuters: "said on Tuesday"; blogs: "Watch the video",
  "Featured image via Getty Images"), and word pairs make this even easier
- ⚠ Correlation, not causation: a word does not make an article fake

---

## Slide 11: Cross-Dataset Evaluation + Streamlit Demo
**Cross-dataset (tuned headline-only models, accuracy):**

| ISOT test | PolitiFact | GossipCop |
|---|---|---|
| 93.4-95.6% | 59.9-64.1% | 32.2-37.8% (baseline 76.4%) |

- Image: `results/cross_dataset_accuracy.png`
- **Key finding:** high in-dataset accuracy does not transfer to other news sources, and
  tuning for ISOT did not improve the transfer (SVM PolitiFact 67.5% → 63.0%).

**Live demo (`streamlit run app.py`):**
1. Model Comparison page → Optimization tab
2. Prediction page → "Example 2 · sensational blog style" → Analyze → **FAKE** + words
3. Same page → "Example 1 · news-agency style" → **REAL**
4. Explainability page

---

## Slide 12: Limitations
- Predicts *resemblance* to training data; **does not verify facts**
- All real ISOT articles come from one source (Reuters) → style bias
- Large accuracy drop on other datasets; tuning optimised ISOT, not generalisation
- 2016-2017 US-politics news; English only
- TF-IDF (even with word pairs) ignores longer context and sarcasm
- Naive Bayes probabilities are extreme; SVM gives no probability

---

## Slide 13: Future Scope & Conclusion
**Future scope:** train on multiple datasets with leave-one-dataset-out validation ·
remove more source boilerplate · BERT / transformers · LIME / SHAP · source credibility &
social-context features · multilingual support · cloud deployment

**Conclusion:**
- After cross-validated tuning, Linear SVM gave the best results: 99.38% accuracy, 99.42% F1
  on ISOT (from 98.68%); TruncatedSVD did not help, so it is not used.
- Careful preprocessing (dedup + near-dup removal, removing the Reuters shortcut,
  leakage-free TF-IDF, tuning on training data only) gives an honest evaluation.
- Explainability and cross-dataset testing show that the models mostly learn source style,
  so fake news detection needs diverse training data and should support, not replace,
  human fact-checking.

**Thank you, questions?**
