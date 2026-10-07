# Viva Notes: Fake News Detection Using Machine Learning

These notes explain the whole project **from zero**. Every concept follows the same pattern:

> **What is it?** · **Why do we use it?** · **Where in our project?** · **Simple example** ·
> **Viva question** · **Short answer**

All numbers come from actually running the project code (see `results/`).

---

## Part 0: The project in 60 seconds (memorise this)

> "We built a system that predicts whether a news article is fake or real. We used the
> ISOT dataset of 44,898 articles, cleaned the text, removed 6,063 duplicates and a
> Reuters source tag that acted as a shortcut, and converted the text to numbers with
> TF-IDF. We trained three algorithms (Logistic Regression, Naive Bayes and Linear SVM)
> on exactly the same 80/20 split. SVM performed best with 98.54% accuracy and 98.65% F1;
> Logistic Regression got 97.72% and Naive Bayes 93.57%. Explainability showed the models
> rely mostly on writing style, for example 'said' and weekdays for Reuters and 'video',
> 'featured image' and 'getty' for fake sites. In the cross-dataset test on FakeNewsNet,
> accuracy fell to about 62-67% on PolitiFact headlines, which shows that high accuracy on
> one dataset does not mean the model works on all news. Finally we saved the models with
> joblib and built a Streamlit web app for live predictions."

---

## Part 1: Python basics used in the project

### 1.1 Variables
- **What?** A named box that stores a value: `test_size = 0.20`.
- **Why?** So we can reuse values and give them meaningful names.
- **Where?** Everywhere, e.g. `RANDOM_STATE = 42` in `data_utils.py`.
- **Viva Q:** What is a variable? **A:** A name that refers to a value stored in memory.

### 1.2 Functions (`def`)
- **What?** A reusable block of code with a name, inputs and an output.
- **Why?** Write the logic once and use it many times. Our cleaning function is used by
  training *and* by the web app, so both process text identically.
- **Where?** `clean_text()`, `build_content()`, `prepare_dataset()`, `train_and_evaluate()`.
- **Example:**
  ```python
  def clean_text(text):
      text = text.lower()
      return text
  ```
- **Viva Q:** Why did you put the preprocessing in a function in a separate file?
  **A:** To avoid copying the same code into every script; one shared version guarantees
  that all models and the app use exactly the same preprocessing.

### 1.3 Modules and `import`
- **What?** A `.py` file whose functions can be used by other files with `import`.
- **Where?** `from data_utils import get_features`; `import pandas as pd` (`pd` is a nickname).
- **Viva Q:** What does `import pandas as pd` do? **A:** Loads the pandas library and lets
  us refer to it by the short name `pd`.

### 1.4 Lists, dictionaries, tuples
- **List** `[1, 2, 3]`: ordered collection. **Dictionary** `{"Fake": 0, "Real": 1}`: key → value.
  **Tuple** `(38826, 50000)`: fixed collection, e.g. a matrix shape.
- **Where?** `LABEL_NAMES = {0: "Fake", 1: "Real"}`; `MODEL_FILES` maps model name → file name.

### 1.5 `if __name__ == "__main__":`
- **What?** Code under this line runs only when the file is run directly, not when imported.
- **Why?** `svm.py` can be run alone, *and* `train_all_models.py` can import its
  `build_model()` without retraining anything.

### 1.6 Regular expressions (`re`)
- **What?** A mini-language for finding text patterns.
- **Where?** `re.sub(r"http\S+", "", text)` deletes URLs; `[^a-zA-Z\s]` means "any
  character that is *not* a letter or space".
- **Viva Q:** What does `re.sub` do? **A:** Replaces every part of the text that matches a
  pattern with something else.

### 1.7 Relative paths (`pathlib`)
- **What?** Paths built from the project folder: `PROJECT_ROOT / "dataset" / "ISOT"`.
- **Why?** The project works on any computer and any folder; nothing like
  `D:\ML FAKE NEWS\...` is hard-coded.

---

## Part 2: Data handling

### 2.1 CSV file
- **What?** "Comma-Separated Values": a plain-text table; each line is a row, commas
  separate columns.
- **Where?** `Fake.csv`, `True.csv` with columns `title, text, subject, date`.
- **Viva Q:** Why CSV? **A:** Simple, universal format that pandas, Excel and every tool can read.

### 2.2 Pandas and DataFrame
- **What?** Pandas is a Python library for tables. A **DataFrame** is a table with rows and
  named columns, like an Excel sheet inside Python.
- **Why?** Easy loading (`pd.read_csv`), adding columns (`fake["label"] = 0`), combining
  (`pd.concat`), removing duplicates (`drop_duplicates`).
- **Where?** `data_utils.load_raw_dataset()` and `prepare_dataset()`.
- **Example:** `data.shape` → `(38826, 6)` = 38,826 rows (articles), 6 columns.
- **Viva Q:** What is a DataFrame? **A:** A 2-D labelled table in pandas, rows = records, columns = attributes.

### 2.3 NumPy
- **What?** Library for fast numerical arrays.
- **Where?** In `model_utils.py` we use `np.argsort` to sort word weights and find the top
  words; scikit-learn uses NumPy internally for all calculations.

### 2.4 Labels
- **What?** The correct answer for each example: **Fake = 0, Real = 1**.
- **Why?** The CSV files have no label column; the *file name* tells us the class, so we add it.
- **Viva Q:** Why numbers instead of words? **A:** ML algorithms work with numbers; 0/1 is
  the standard encoding for binary classification.

### 2.5 Combining and shuffling
- `pd.concat([fake, true])` stacks the two tables. Without shuffling all fake articles
  would come first. `train_test_split` shuffles before splitting (`random_state=42`
  makes the shuffle repeatable).

### 2.6 Duplicates
- **What?** The same article appearing more than once. ISOT had **6,063** duplicates after
  cleaning (mostly fake articles).
- **Why remove?** If one copy is in training and the other in testing, the model is tested on
  an article it has already seen: the score becomes too optimistic.
- **Effect measured:** removing duplicates lowered SVM accuracy from 99.54% to 99.20%.

---

## Part 3: NLP and text preprocessing

### 3.1 NLP
- **What?** Natural Language Processing: making computers work with human language.
- **Where?** Our whole pipeline: cleaning text → turning it into numbers → classifying it.

### 3.2 Text preprocessing
- **What?** Cleaning text so the same word always looks the same and noise disappears.
- **Our steps (`data_utils.build_content`):**
  1. title + " " + text
  2. remove the `CITY (Reuters) -` dateline and the word "reuters"
  3. lowercase (`Trump` = `trump`)
  4. remove URLs and HTML tags
  5. replace everything that is not a letter by a space (`U.S.` → `u s`)
  6. collapse multiple spaces
- **Example:** `"WASHINGTON (Reuters) - The U.S. Senate voted 52-48"` →
  `"the u s senate voted"`
- **Viva Q:** Why lowercase? **A:** Otherwise "Trump" and "trump" would be two different
  features, splitting the evidence.

### 3.3 Why did we remove "(Reuters)"?
- 99.2% of Real articles contain "(Reuters)"; almost no Fake ones do. A model could get very
  high accuracy just by looking for that one word. It would detect "Reuters vs. not
  Reuters", not fake news.
- Removing it made the task honest: SVM went from 99.20% to 98.54%.
- **Viva Q:** Isn't removing information cheating? **A:** No, the opposite. The tag reveals
  the *source*, which is how the dataset was labelled. Keeping it would let the model
  "cheat"; real-world fake articles won't politely lack a Reuters tag.

### 3.4 Stop words
- **What?** Very common words ("the", "is", "and") that carry little meaning.
- **Where?** `TfidfVectorizer(stop_words="english")` removes them.

### 3.5 The `clean_text()` issue in the original code
- Originally `preprocess_data.py` defined `clean_text()` but the model script never called
  it, so the model was trained on raw text. Now the cleaning lives in `data_utils.py` and
  every script calls it. Measured effect of cleaning alone: very small (LR 98.67% → 98.70%),
  because TF-IDF already lowercases and splits on punctuation by itself.

---

## Part 4: TF-IDF (Feature extraction)

### 4.1 Why do we need features?
ML models only understand numbers. **Feature extraction** turns each article into a
vector (list) of numbers.

### 4.2 TF-IDF
- **What?** Term Frequency × Inverse Document Frequency.
  - **TF**: how often a word appears in *this* article.
  - **IDF** = log(total articles / articles containing the word): high for rare words,
    low for words that appear everywhere.
  - TF × IDF is high for words that are **frequent in this article but rare overall**,
    i.e. the words that characterise it. (scikit-learn uses a smoothed IDF and normalises
    each article's vector to length 1.)
- **Analogy:** In a cricket report, "cricket" appears in every cricket article (low IDF),
  but "hat-trick" appearing 3 times in *this* report is special (high TF-IDF).
- **Where?** `data_utils.create_vectorizer()`: `TfidfVectorizer(stop_words="english",
  max_features=50000)`.
- **Result:** a matrix of 31,060 training articles × 50,000 words.
- **Viva Q:** Why TF-IDF instead of simple word counts? **A:** Counts favour common words;
  TF-IDF down-weights words that appear in almost every article and highlights informative ones.
- **Viva Q:** What is `max_features=50000`? **A:** Keep only the 50,000 most frequent words
  to limit memory and noise.

### 4.3 Sparse matrix
- **What?** A matrix that stores only non-zero values. Each article uses only a few hundred of
  the 50,000 words, so more than 99% of cells are zero.
- **Why?** A dense 31,060 × 50,000 matrix of floats would need about 12 GB of RAM; the sparse
  one needs only a few MB. We never convert it to dense.

### 4.4 `fit_transform` vs `transform`
- `fit` = **learn** the vocabulary and IDF values. `transform` = **convert** text using what
  was learned.
- Training text: `fit_transform`. Test text and user input: `transform` only.
- **Viva Q:** Why not fit TF-IDF on the test data too? **A:** Then information from the test
  set (its words and IDF values) leaks into training, making the evaluation unfair.

---

## Part 5: Machine-learning fundamentals

### 5.1 Machine learning
- **What?** Instead of writing rules by hand, the computer learns patterns from examples.

### 5.2 Supervised learning
- **What?** Learning from examples that have the correct answer (label).
- **Where?** Every training article comes with its label (Fake/Real).
- **Analogy:** Studying with an answer key.

### 5.3 Binary classification
- **What?** Predicting one of **two** classes. Ours: Fake (0) or Real (1).

### 5.4 Train/test split
- **What?** Divide the data: the model learns from the **training set** (80% = 31,060) and is
  graded on the **test set** (20% = 7,766) that it has never seen.
- **Analogy:** You practise with past papers (training) and are graded on the unseen exam (test).
- **Parameters:** `test_size=0.20`; `random_state=42` (same split every run, same split for
  every model → fair comparison); `stratify=y` (both sets keep the same Fake/Real ratio,
  46.1% / 53.9%).
- **Viva Q:** Why stratify? **A:** So that the test set represents the real class balance;
  otherwise one set could by chance contain too many of one class.

### 5.5 Data leakage
- **What?** Information from the test set accidentally being used during training.
- **In our project:** the original code fitted TF-IDF on *all* 44,898 articles before splitting.
  Fixed order now: **split → fit TF-IDF on training text → transform test text**.
- **Measured effect:** tiny here (LR 98.69% → 98.67%), because IDF values change little with
  more data, but the correct order matters scientifically and can matter a lot in other projects.
- Duplicates across train/test are another form of leakage; we removed them too.
- **Viva Q:** What is data leakage and how did you prevent it? **A:** Test information
  influencing training. We split first, fitted TF-IDF only on training data, and removed
  duplicate articles so no test article was also in training.

### 5.6 Overfitting and underfitting
- **Overfitting:** the model memorises the training data (including noise) and does badly
  on new data. **Underfitting:** the model is too simple to learn the pattern.
- **Our case:** the test score is high, so this is not classic overfitting. But the
  cross-dataset drop shows a related problem: the model fits the *dataset's* quirks
  (source style), so it does not generalise to other sources. This is sometimes called
  "dataset bias" or "shortcut learning".
- **Protection:** separate test set; regularisation (built into LR and SVM via `C`);
  smoothing in NB (`alpha`).

### 5.7 Hyper-parameters
- Settings chosen *before* training (not learned): `C`, `alpha`, `max_iter`, `max_features`.
  We used standard defaults for all models; tuning is future work.

---

## Part 6: The three algorithms

### 6.1 Logistic Regression
- **What?** A linear model: it gives each word a weight, adds up
  `weight × TF-IDF value` for the article, and passes the sum through the **sigmoid**
  function, which squashes any number into a probability between 0 and 1.
  `P(Real) = 1 / (1 + e^-(w·x + b))`. If P(Real) ≥ 0.5 → Real.
- **Why?** Simple, fast, strong baseline for text, gives probabilities and interpretable weights.
- **Where?** `src/logistic_regression.py`: `LogisticRegression(max_iter=1000)`.
  `max_iter` gives the optimiser enough steps to converge.
- **Analogy:** A judge who adds up "points" for each piece of evidence and converts the total
  into a confidence.
- **Result:** 97.72% accuracy, F1 97.90%.
- **Viva Q:** Why is it called "regression" if it classifies? **A:** It regresses (models)
  the *probability* of a class; a threshold of 0.5 then turns that into a class.

### 6.2 Naive Bayes (Multinomial)
- **What?** A probabilistic model based on **Bayes' theorem**:
  `P(class | words) ∝ P(class) × Π P(word | class)`.
  It learns how often each word appears in Fake vs Real articles.
- **"Naive"** because it assumes every word is independent of the others given the class
  (not true in language, but it works surprisingly well).
- **Multinomial** = the version for word frequencies (counts or TF-IDF weights).
- **`alpha=1.0` (Laplace smoothing):** adds 1 to every count so a word never seen in one class
  doesn't get probability 0 (which would wipe out all other evidence).
- **Where?** `src/naive_bayes.py`: `MultinomialNB(alpha=1.0)`.
- **Analogy:** A spam filter: "free", "winner" are more likely in spam, so an email full of
  them is probably spam.
- **Result:** fastest (0.04 s training) but least accurate: 93.57%, F1 94.10%.
- **Why lower?** The independence assumption ignores word combinations, and it is a
  *generative* model (models how words are produced) rather than *discriminative* (directly
  learns the boundary like LR/SVM). Its probabilities are often extreme (≈0% or ≈100%).
- **Viva Q:** Why "naive"? **A:** It assumes features (words) are independent given the class.

### 6.3 Support Vector Machine (Linear SVM)
- **What?** Finds the boundary (hyperplane) between the two classes with the **largest
  margin**, the widest possible gap to the nearest examples of each class. The nearest
  examples are the **support vectors**.
- **Why LinearSVC?** Text with 50,000 TF-IDF features is high-dimensional and usually
  linearly separable, so a linear boundary works very well. A kernel SVM (`SVC(kernel="rbf")`)
  compares all pairs of training articles; with 31,060 articles this is slow and memory-heavy.
  `LinearSVC` (LIBLINEAR library) trained in about half a second.
- **`C=1.0`:** trade-off between a wide margin and allowing a few training errors
  (regularisation).
- **Where?** `src/svm.py`: `LinearSVC(C=1.0, random_state=42)`.
- **Analogy:** Drawing the widest possible road between two groups of houses; the road
  edges touch the closest houses (support vectors).
- **Result:** **best model**: 98.54% accuracy, F1 98.65%.
- **Limitation:** gives no probability; we show the *decision score* (distance from the
  boundary: negative = Fake side, positive = Real side).
- **Viva Q:** What are support vectors? **A:** The training points closest to the decision
  boundary; they alone determine where the boundary lies.

### 6.4 Comparison summary
| | Logistic Regression | Naive Bayes | Linear SVM |
|---|---|---|---|
| Type | discriminative, linear | generative, probabilistic | discriminative, max-margin linear |
| Accuracy | 97.72% | 93.57% | **98.54%** |
| F1 | 97.90% | 94.10% | **98.65%** |
| Training time (our run) | 0.80 s | 0.04 s | 0.46 s |
| Probabilities | yes | yes (extreme) | no (decision score) |

**Viva Q:** Why did SVM win? **A:** Maximising the margin generalises well in
high-dimensional sparse text spaces, and like LR it learns the boundary directly instead of
assuming word independence like NB.

---

## Part 7: Evaluation metrics

Use the SVM confusion matrix as the example (positive class = Real):

```
                 Predicted Fake   Predicted Real
Actual Fake          3510 (TN)        70 (FP)
Actual Real            43 (FN)      4143 (TP)
```

### 7.1 Confusion matrix
- **What?** A table of actual vs predicted classes. The diagonal = correct predictions.
- **TP** real predicted real (4143) · **TN** fake predicted fake (3510) ·
  **FP** fake predicted real (70) · **FN** real predicted fake (43).
- **Viva Q:** Which error is worse here? **A:** Usually the false positive (a fake article
  labelled real), because the fake story then looks trustworthy. SVM made 70 such errors.

### 7.2 Accuracy
- `(TP + TN) / total` = (4143 + 3510) / 7766 = **98.54%**.
- Can mislead with unbalanced classes (e.g. on GossipCop, always saying "Real" gives 76.4%).

### 7.3 Precision
- `TP / (TP + FP)` = 4143 / 4213 = **98.34%**: "when the model says Real, how often is it right?"

### 7.4 Recall
- `TP / (TP + FN)` = 4143 / 4186 = **98.97%**: "of all real articles, how many did it find?"

### 7.5 F1-score
- `2 × P × R / (P + R)` = **98.65%**. The harmonic mean is low if *either* value is low, so
  it balances precision and recall in one number.
- **Viva Q:** Why use F1 and not only accuracy? **A:** F1 accounts for both kinds of error
  and is more reliable when classes are imbalanced.

### 7.6 Macro F1 (used in cross-dataset test)
- Average of the F1 for Fake and the F1 for Real; treats both classes equally.

### 7.7 Training and prediction time
- Measured with `time.perf_counter()` around `fit()` and `predict()`. NB trains fastest;
  predicting all 7,766 test articles takes under 0.01 s for every model.

---

## Part 8: Explainability

- **What?** Showing *why* a model makes its predictions.
- **How (our project):** Linear models have one weight per word.
  Positive weight → pushes towards Real; negative → towards Fake.
  For Naive Bayes we use `log P(word|Real) − log P(word|Fake)`.
  - **Global:** sort all weights → top words per class (`src/explainability.py`).
  - **Local (one article):** contribution = TF-IDF value of the word in that article ×
    weight (shown in the web app).
- **What we found (Logistic Regression):**
  - Fake: *video, just, image, featured, gop, read, hillary, getty, wire, watch, breaking*
  - Real: *said, wednesday, tuesday, thursday, republican, friday, monday, presidential, spokesman*
- **Interpretation:** these are mostly **style and formatting** signals: Reuters writes
  "X said on Tuesday", fake sites write "Watch the video", "Featured image via Getty Images".
- **Limitation:** correlation ≠ causation. A "fake" word doesn't make an article fake.
  The explanation describes the *model*, not the *truth*.
- **Viva Q:** How is your project explainable? **A:** Because the models are linear over
  TF-IDF, each word has a weight; we show the top-weighted words globally and the
  contributing words for each prediction in the app.
- **Viva Q:** What did explainability reveal? **A:** That the models largely learn source
  style, which also explains the weak cross-dataset results.

---

## Part 9: Cross-dataset evaluation

- **What?** Testing a model on a *different* dataset from the one it was trained on.
- **Why?** A high score on the same dataset doesn't prove the model works in the real world.
- **How:** Trained on ISOT, tested on **FakeNewsNet** headlines (PolitiFact = politics,
  GossipCop = entertainment). FakeNewsNet's public CSVs contain only headlines, so we also
  trained headline-only models on ISOT for a fair comparison.
- **Results (headline-only models, accuracy):**
  ISOT test 93.9-94.5% → PolitiFact 61.7-67.5% → GossipCop 31.5-46.7%
  (GossipCop "always Real" baseline = 76.4%).
- **Why the drop?** Different sources, writing styles, topics (celebrity gossip vs US
  politics), time period, and labelling methods (ISOT labels by *website*, FakeNewsNet by
  *fact-checkers*).
- **Viva Q:** What is the main conclusion of your cross-dataset evaluation? **A:** In-dataset
  accuracy of ~98% overestimates real-world performance; the models learned
  dataset-specific patterns and need more diverse training data.

---

## Part 10: Model persistence, joblib, Streamlit

### 10.1 Model persistence
- **What?** Saving a trained model to a file so it can be used later without retraining.
- **Where?** `models/logistic_regression.pkl`, `naive_bayes.pkl`, `svm.pkl`,
  `tfidf_vectorizer.pkl`.
- **Why save the vectorizer?** New text must be converted with the *same* vocabulary and IDF
  values learned in training; otherwise word number 1,234 would mean a different word.

### 10.2 joblib
- **What?** A library that saves/loads Python objects to files efficiently (good for large
  NumPy arrays). `joblib.dump(model, path)`, `joblib.load(path)`.
- **Note:** a `.pkl` file should only be loaded with a compatible scikit-learn version and
  only from a trusted source (loading a pickle can run code). That's why we retrain with
  `train_all_models.py` instead of sharing `.pkl` files in Git.

### 10.3 Streamlit
- **What?** A Python library that turns a Python script into a web app (no HTML/JS needed).
- **Where?** `app.py`; run with `streamlit run app.py`.
- **Features:** Overview, Model Comparison, Fake News Prediction, Explainability, Cross-Dataset
  Evaluation, About.
- `@st.cache_resource` loads the models once instead of on every click.
- **Viva Q:** How does the app make sure the input is processed like the training data?
  **A:** It calls the same `build_content()` function and the saved TF-IDF vectorizer's
  `transform()`, then the saved model's `predict()`.

---

## Part 11: Likely viva questions (quick answers)

| Question | Short answer |
|---|---|
| What is fake news detection? | Classifying news text as fake or real using patterns learned from labelled data. |
| Which dataset? | ISOT: 23,481 fake + 21,417 real articles (2016-17); 38,826 after cleaning/de-duplication. |
| Why ISOT? | Large, labelled, balanced, publicly available, widely used for benchmarking. |
| Biggest weakness of ISOT? | All real articles come from Reuters → source/style bias. |
| Why TF-IDF? | Simple, fast, effective numerical representation of text that down-weights common words. |
| Why these three algorithms? | Classic, fast, interpretable text classifiers representing three approaches: probabilistic (NB), linear probabilistic (LR), max-margin (SVM). |
| Best model? | Linear SVM: 98.54% accuracy, 98.65% F1. |
| Fastest? | Naive Bayes (≈0.04 s). |
| Why not deep learning (LSTM/BERT)? | Classic models already reach ~98% here, train in seconds on a laptop, and are explainable. BERT is future scope. |
| What is the 80/20 split? | 31,060 training, 7,766 testing articles. |
| What is `random_state=42`? | A fixed seed so shuffling/splitting is identical on every run. |
| What did you change from the original code? | Used the cleaning function, removed duplicates and the Reuters tag, fitted TF-IDF on training data only, shared pipeline for all models. |
| Did the accuracy drop after the fixes? | Yes, LR from 98.69% to 97.72%, but the new numbers are a more honest evaluation. |
| What is precision vs recall? | Precision: correctness of positive predictions. Recall: coverage of actual positives. |
| Can your system tell if news is true? | No. It predicts whether the text resembles the fake or real class in the training data; it does not verify facts. |
| What is the main limitation? | Poor generalisation to other datasets (PolitiFact ~62-67%, GossipCop below baseline). |
| How would you improve it? | Train on multiple datasets, tune hyper-parameters, use n-grams or transformers, add source/social features, use LIME/SHAP. |
