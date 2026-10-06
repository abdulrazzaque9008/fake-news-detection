# Presentation Notes (12 slides)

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
3. Evaluate with Accuracy, Precision, Recall, F1, Confusion Matrix and training time.
4. Explain predictions using word importance.
5. Evaluate on a second dataset (FakeNewsNet).
6. Deploy as a Streamlit web application.

---

## Slide 5: Dataset
**ISOT Fake News Dataset** (University of Victoria)

| | Fake | Real | Total |
|---|---|---|---|
| Original | 23,481 | 21,417 | 44,898 |
| After cleaning & removing duplicates | 17,900 | 20,926 | 38,826 |

- Columns: title, text, subject, date · Years 2016-2017 · Labels Fake = 0, Real = 1
- Real = Reuters articles; Fake = articles from unreliable websites
- Found **6,063 duplicates** and a **"(Reuters)" tag in 99.2% of real articles**: both removed
- Second dataset: **FakeNewsNet** headlines (PolitiFact 977, GossipCop 20,709)

---

## Slide 6: Methodology
```
ISOT → Labels → Combine → Clean text → Remove duplicates
→ 80/20 stratified split → TF-IDF (fit on train only, 50,000 words)
→ LR / NB / SVM → Evaluate → Compare → Explain → Save (joblib) → Streamlit
```
- Preprocessing: lowercase, remove URLs, HTML, numbers/symbols, "(Reuters)" tag
- TF-IDF: word importance = frequent in this article × rare overall
- **No data leakage:** split first, then fit TF-IDF only on training text
- Same split + same features for all models → fair comparison

---

## Slide 7: Algorithms
| Algorithm | Idea | Setting |
|---|---|---|
| Logistic Regression | weighted sum of word scores → sigmoid → probability | `max_iter=1000` |
| Multinomial Naive Bayes | Bayes' theorem with word frequencies, assumes words independent | `alpha=1.0` |
| Linear SVM | widest-margin boundary between classes | `LinearSVC(C=1.0)` |

**Say:** "We used LinearSVC instead of kernel SVM because text data with 50,000 features is
almost linearly separable and LinearSVC trains in under a second, while a kernel SVM would
be very slow on 31,000 articles."

---

## Slide 8: Results
Test set: 7,766 articles

| Algorithm | Accuracy | Precision | Recall | F1 | Train time |
|---|---|---|---|---|---|
| Logistic Regression | 97.72% | 97.33% | 98.47% | 97.90% | 0.80 s |
| Naive Bayes | 93.57% | 93.18% | 95.03% | 94.10% | 0.04 s |
| **Linear SVM** | **98.54%** | **98.34%** | **98.97%** | **98.65%** | 0.46 s |

- Images: `results/model_comparison.png`, `results/confusion_matrix_svm.png`
- SVM confusion matrix: 3,510 fake ✔, 4,143 real ✔, 70 fake → real ✘, 43 real → fake ✘
- **Best: Linear SVM. Fastest: Naive Bayes.**
- Honest-evaluation note: the fixes (dedup + Reuters removal) lowered SVM from 99.53% to 98.54%.

---

## Slide 9: Explainability
- Linear models → one weight per word → top words per class
- Image: `results/top_words_logistic_regression.png`

| Pushes to FAKE | Pushes to REAL |
|---|---|
| video, just, image, featured, gop, read, getty, watch, breaking | said, wednesday, tuesday, thursday, friday, minister, spokesman, statement |

- The models learned **writing style** (Reuters: "said on Tuesday"; blogs: "Watch the video",
  "Featured image via Getty Images")
- ⚠ Correlation, not causation: a word does not make an article fake

---

## Slide 10: Cross-Dataset Evaluation + Streamlit Demo
**Cross-dataset (headline-only models, accuracy):**

| ISOT test | PolitiFact | GossipCop |
|---|---|---|
| 93.9-94.5% | 61.7-67.5% | 31.5-46.7% (baseline 76.4%) |

- Image: `results/cross_dataset_accuracy.png`
- **Key finding:** high in-dataset accuracy does not transfer to other news sources.

**Live demo (`streamlit run app.py`):**
1. Model Comparison page
2. Prediction page → "Example 2 - sensational blog style" → Predict → **FAKE** + words
3. Same page → "Example 1 - news-agency style" → **REAL**
4. Explainability page

---

## Slide 11: Limitations
- Predicts *resemblance* to training data; **does not verify facts**
- All real ISOT articles come from one source (Reuters) → style bias
- Large accuracy drop on other datasets
- 2016-2017 US-politics news; English only
- TF-IDF ignores word order and context; default hyper-parameters
- Naive Bayes probabilities are extreme; SVM gives no probability

---

## Slide 12: Future Scope & Conclusion
**Future scope:** train on multiple datasets · hyper-parameter tuning · n-grams ·
BERT / transformers · LIME / SHAP · source credibility & social-context features ·
multilingual support · cloud deployment

**Conclusion:**
- Linear SVM gave the best results (98.54% accuracy, 98.65% F1) on ISOT.
- Careful preprocessing (dedup, removing the Reuters shortcut, leakage-free TF-IDF) gives a
  more honest evaluation.
- Explainability and cross-dataset testing show that the models mostly learn source style,
  so fake news detection needs diverse training data and should support, not replace,
  human fact-checking.

**Thank you, questions?**
