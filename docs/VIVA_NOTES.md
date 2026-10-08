# Viva Notes: Fake News Detection Using Machine Learning

These notes explain the whole project **from zero**. Every concept follows the same pattern:

> **What is it?** · **Why do we use it?** · **Where in our project?** · **Simple example** ·
> **Viva question** · **Short answer**

All numbers come from actually running the project code (see `results/`).

---

## Part 0: The project in 60 seconds (memorise this)

> "We built a system that predicts whether a news article is fake or real. We used the
> ISOT dataset of 44,898 articles, cleaned the text, removed 6,063 duplicates, 258
> near-duplicates and a
> Reuters source tag that acted as a shortcut, and converted the text to numbers with
> TF-IDF. We trained three algorithms (Logistic Regression, Naive Bayes and Linear SVM)
> on exactly the same 80/20 split, tuning TF-IDF and each model with 5-fold cross-validation
> on the training set only. TruncatedSVD (dimensionality reduction) was tested but scored lower,
> so it is not used. The tuned Linear SVM performed best: 99.38% test accuracy and 99.42% F1
> (from 98.68% before tuning); Logistic Regression got 99.03% and Naive Bayes 96.45%.
> Explainability showed the models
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
- **Example:** `data.shape` → `(38568, 6)` = 38,568 rows (articles), 6 columns.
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
  max_features=50000)` originally; tuned settings: word pairs (bigrams), sublinear TF,
  `min_df=2` (see Part 12).
- **Result:** a matrix of 30,854 training articles × 50,000 features (words + word pairs).
- **Viva Q:** Why TF-IDF instead of simple word counts? **A:** Counts favour common words;
  TF-IDF down-weights words that appear in almost every article and highlights informative ones.
- **Viva Q:** What is `max_features=50000`? **A:** Keep only the 50,000 most frequent words
  to limit memory and noise.

### 4.3 Sparse matrix
- **What?** A matrix that stores only non-zero values. Each article uses only a few hundred of
  the 50,000 words, so more than 99% of cells are zero.
- **Why?** A dense 30,854 × 50,000 matrix of floats would need about 12 GB of RAM; the sparse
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
- **What?** Divide the data: the model learns from the **training set** (80% = 30,854) and is
  graded on the **test set** (20% = 7,714) that it has never seen.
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
  We tuned them with 5-fold cross-validation on the training set (Part 12).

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
- **Result:** tuned (`C=1000`, bigrams): 99.03% accuracy, F1 99.10% (was 97.90% / 98.07%).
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
- **Result:** fastest (≈0.1 s classifier fit) but least accurate: tuned (`alpha=0.0001`, bigrams)
  96.45% accuracy, F1 96.71% (was 93.79% / 94.32%).
- **Why lower?** The independence assumption ignores word combinations, and it is a
  *generative* model (models how words are produced) rather than *discriminative* (directly
  learns the boundary like LR/SVM). Its probabilities are often extreme (≈0% or ≈100%).
- **Viva Q:** Why "naive"? **A:** It assumes features (words) are independent given the class.

### 6.3 Support Vector Machine (Linear SVM)
- **What?** Finds the boundary (hyperplane) between the two classes with the **largest
  margin**, the widest possible gap to the nearest examples of each class. The nearest
  examples are the **support vectors**.
- **Why LinearSVC?** Text with tens of thousands of TF-IDF features is high-dimensional and usually
  linearly separable, so a linear boundary works very well. A kernel SVM (`SVC(kernel="rbf")`)
  compares all pairs of training articles; with 30,854 articles this is slow and memory-heavy.
  `LinearSVC` (LIBLINEAR library) trained in about half a second.
- **`C=1.0`:** trade-off between a wide margin and allowing a few training errors
  (regularisation).
- **Where?** `src/svm.py`: `LinearSVC(C=1.0, random_state=42)`.
- **Analogy:** Drawing the widest possible road between two groups of houses; the road
  edges touch the closest houses (support vectors).
- **Result:** **best model**: tuned (`C=9`, bigrams) 99.38% accuracy, F1 99.42%
  (was 98.68% / 98.78%); cross-validated F1 99.40% ± 0.06.
- **Limitation:** gives no probability; we show the *decision score* (distance from the
  boundary: negative = Fake side, positive = Real side).
- **Viva Q:** What are support vectors? **A:** The training points closest to the decision
  boundary; they alone determine where the boundary lies.

### 6.4 Comparison summary
| | Logistic Regression | Naive Bayes | Linear SVM |
|---|---|---|---|
| Type | discriminative, linear | generative, probabilistic | discriminative, max-margin linear |
| Accuracy (tuned, test) | 99.03% | 96.45% | **99.38%** |
| F1 (tuned, test) | 99.10% | 96.71% | **99.42%** |
| CV F1 (training set) | 99.21% | 96.43% | **99.40%** |
| Classifier fit time (our run) | 1.0 s | 0.1 s | 1.5 s |
| Probabilities | yes | yes (extreme) | no (decision score) |

**Viva Q:** Why did SVM win? **A:** Maximising the margin generalises well in
high-dimensional sparse text spaces, and like LR it learns the boundary directly instead of
assuming word independence like NB.

---

## Part 7: Evaluation metrics

Use the SVM confusion matrix as the example (positive class = Real):

```
                 Predicted Fake   Predicted Real
Actual Fake          3523 (TN)        30 (FP)
Actual Real            18 (FN)      4143 (TP)
```

### 7.1 Confusion matrix
- **What?** A table of actual vs predicted classes. The diagonal = correct predictions.
- **TP** real predicted real (4143) · **TN** fake predicted fake (3523) ·
  **FP** fake predicted real (70) · **FN** real predicted fake (43).
- **Viva Q:** Which error is worse here? **A:** Usually the false positive (a fake article
  labelled real), because the fake story then looks trustworthy. SVM made 70 such errors.

### 7.2 Accuracy
- `(TP + TN) / total` = (4143 + 3523) / 7714 = **99.38%**.
- Can mislead with unbalanced classes (e.g. on GossipCop, always saying "Real" gives 76.4%).

### 7.3 Precision
- `TP / (TP + FP)` = 4143 / 4173 = **99.28%**: "when the model says Real, how often is it right?"

### 7.4 Recall
- `TP / (TP + FN)` = 4143 / 4161 = **99.57%**: "of all real articles, how many did it find?"

### 7.5 F1-score
- `2 × P × R / (P + R)` = **99.42%**. The harmonic mean is low if *either* value is low, so
  it balances precision and recall in one number.
- **Viva Q:** Why use F1 and not only accuracy? **A:** F1 accounts for both kinds of error
  and is more reliable when classes are imbalanced.

### 7.6 Macro F1 (used in cross-dataset test)
- Average of the F1 for Fake and the F1 for Real; treats both classes equally.

### 7.7 Training and prediction time
- Measured with `time.perf_counter()` around `fit()` and `predict()`. We report two times:
  **classifier fit time** (only the learning algorithm: NB ≈ 0.1 s, LR ≈ 1.0 s, SVM ≈ 1.5 s) and
  **full pipeline time** (text cleaning + bigram TF-IDF + model, ≈ 80 s, mostly text processing).
  Predicting all 7,714 test articles, including cleaning, takes ≈ 12-15 s (≈ 2 ms per article).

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
- **Results (tuned headline-only models, accuracy):**
  ISOT test 93.4-95.6% → PolitiFact 59.9-64.1% → GossipCop 32.2-37.8%
  (GossipCop "always Real" baseline = 76.4%).
- **Effect of tuning:** in-dataset accuracy went up (SVM 94.48% → 95.29%), but cross-dataset
  accuracy went *down* (PolitiFact 67.45% → 63.03%, GossipCop 43.95% → 37.55%): the tuned
  models fit ISOT's style more closely. We report this honestly.
- **Why the drop?** Different sources, writing styles, topics (celebrity gossip vs US
  politics), time period, and labelling methods (ISOT labels by *website*, FakeNewsNet by
  *fact-checkers*).
- **Viva Q:** What is the main conclusion of your cross-dataset evaluation? **A:** In-dataset
  accuracy of ~99% overestimates real-world performance; the models learned
  dataset-specific patterns and need more diverse training data.

---

## Part 10: Model persistence, joblib, Streamlit

### 10.1 Model persistence
- **What?** Saving a trained model to a file so it can be used later without retraining.
- **Where?** `models/logistic_regression.pkl`, `naive_bayes.pkl`, `svm.pkl`. Each file is a
  **complete pipeline**: cleaning step + fitted TF-IDF vectorizer + trained classifier.
- **Why save the vectorizer inside it?** New text must be converted with the *same* vocabulary
  and IDF values learned in training; otherwise feature number 1,234 would mean a different
  word. Keeping it in the same file makes it impossible to combine the wrong vectorizer with a model.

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
  **A:** It passes the raw title + text to the saved pipeline, whose first step is the same
  cleaning function used in training, followed by the fitted TF-IDF and the trained model.

---

## Part 11: Data leakage checks (upgrade)

### 11.1 Near-duplicates
- **What?** Two articles that are almost identical (the same story re-published with a few
  words changed). Measured with **cosine similarity** of their TF-IDF vectors (1.0 = identical).
- **Why does it matter?** We found that 77 test articles (1.0%) had a near-identical twin
  (cosine ≥ 0.9) in the training set, all with the same label. The model gets those "for free",
  which inflates the test score and the cross-validation score.
- **What we did:** removed every article with cosine ≥ 0.9 to an earlier article (258 removed,
  2 of them even had contradictory labels) **before** splitting. This uses only the text, never
  the labels, so it is safe to do before the split.
- **Viva Q:** Why remove near-duplicates and not only exact duplicates? **A:** Exact matching
  misses copies with small edits; those still leak test information into training.

### 11.2 The full leakage checklist of the project
| Risk | Prevention |
|---|---|
| TF-IDF learning from test articles | TF-IDF is inside the pipeline: fitted on training text only (and on the training folds only during cross-validation) |
| Same article in train and test | exact duplicates and near-duplicates removed before the split |
| Tuning on the test set | all settings chosen by 5-fold CV on the training set; test set used once at the end |
| Label hidden in the text | "(Reuters)" source tag removed; `subject` column (different per class) never used |
| Cleaning that "learns" | the cleaning step is stateless (learns nothing), so it cannot leak |

### 11.3 URL fragments (preprocessing bug fixed)
- The old cleaning removed only URLs starting with `http`/`www`. Links like
  `pic.twitter.com/4FPAe2KypA` (in 14.8% of fake and 0% of real articles) turned into junk
  tokens: `pic`, `twitter`, `com`, `fpae`. "pic" and "com" even appeared among the top Fake words.
- Now all URL forms, including bare domains, are removed. Cross-validation showed no change in
  score; the fix just stops the model from learning junk.

---

## Part 12: Model optimisation (cross-validation, tuning, TruncatedSVD)

### 12.1 Cross-validation
- **What?** Instead of one validation split, the training set is cut into **k = 5 parts
  (folds)**. The model is trained 5 times, each time on 4 parts and validated on the 5th.
  The score is the **mean** (± standard deviation) of the 5 results.
- **Stratified** = every fold keeps the Fake/Real ratio.
- **Why?** Choosing settings by the test score would overfit to the test set (the test score
  would no longer be an honest estimate). CV lets us compare settings using training data only.
- **Where?** `src/tune_models.py` (`StratifiedKFold(5, shuffle=True, random_state=42)`).
- **Viva Q:** Why 5 folds? **A:** A common balance between reliable estimates (each model is
  validated on 20% of the training data, 5 times) and computing time.

### 12.2 Hyperparameter tuning (grid search)
- **What?** Trying every combination of settings in a grid and keeping the one with the best
  mean CV F1. Our grid: 17 TF-IDF configurations × each model's own grid.
- **Grid-edge extension:** if the best value is the largest/smallest value tried, the grid is
  extended (×3, ×10) so the optimum is not cut off. LR's `C` went 100 → 1000, NB's `alpha`
  0.001 → 0.0001, SVM's `C` 3 → 9 (gains ≤ 0.06 points, i.e. the grid was already close).
- **Final settings:**

| Model | TF-IDF | Classifier | CV F1 |
|---|---|---|---|
| Logistic Regression | 1-2 grams, 50,000 features, stop words kept, sublinear TF, min_df 2 | C = 1000 | 99.21% ± 0.12 |
| Naive Bayes | 1-2 grams, 200,000 features, English stop words removed, sublinear TF, min_df 2 | alpha = 0.0001 | 96.43% ± 0.40 |
| **Linear SVM** | 1-2 grams, 50,000 features, stop words kept, sublinear TF, min_df 2 | C = 9 | **99.40% ± 0.06** |

- **Viva Q:** What do `C` and `alpha` mean? **A:** `C` (LR/SVM) is the inverse regularisation
  strength: larger C = fit the training data more closely. `alpha` (NB) is the smoothing amount:
  smaller alpha = trust the observed word frequencies more.

### 12.3 What changed in TF-IDF, and why it helped
- **Bigrams (`ngram_range=(1, 2)`):** also use word pairs ("white house", "said on"). Pairs
  capture short phrases and style that single words miss. This gave the biggest improvement.
- **`sublinear_tf=True`:** uses 1 + log(count) so a word repeated 20 times does not dominate.
- **`min_df=2`:** ignore terms that appear in only one article (typos, IDs).
- **Stop words kept** (for LR/SVM): words like "said", "on" are part of the writing style
  ("said on Tuesday"), which these models use.

### 12.4 Dimensionality reduction: PCA vs TruncatedSVD
- **What?** Compressing many features into a few combined ones ("components").
- **Why not PCA?** PCA first subtracts the mean of every feature (centring). That turns the
  sparse TF-IDF matrix (over 99% zeros) into a dense matrix of 30,854 × 50,000+ values,
  gigabytes of memory, and destroys the sparse structure.
- **TruncatedSVD** computes the same kind of projection **without centring**, works directly
  on sparse data, and is the standard method for text (**Latent Semantic Analysis, LSA**).
- **Our result (CV F1):** SVD with 100 / 300 / 500 components was *always worse* than plain
  TF-IDF (SVM: 98.66 / 99.04 / 99.17% vs 99.40%; NB collapsed to 77-83% because its inputs had
  to be rescaled). Reason: compressing 50,000 word features into a few hundred components loses
  the individual-word detail that linear text models rely on, and linear models already handle
  high-dimensional sparse data well. So **the final models do not use SVD**, following the
  rule "keep whichever variant has the higher cross-validated score".
- **Viva Q:** Did dimensionality reduction improve your model? **A:** No. We tested
  TruncatedSVD (because PCA is unsuitable for sparse TF-IDF) with cross-validation; it lowered
  F1 for all three models, so we kept the full TF-IDF features.

### 12.5 scikit-learn Pipeline
- **What?** A chain of steps that behaves like one model:
  `TextPreprocessor → TfidfVectorizer → classifier` (`src/pipelines.py`).
- **Why?** (1) In cross-validation the whole chain is re-fitted on each training fold, so
  TF-IDF never sees validation data. (2) The saved `.pkl` contains everything; a new article
  goes in as raw text and the same cleaning + TF-IDF is applied automatically.
- **Viva Q:** How do you ensure a new article is processed like the training data? **A:** The
  saved file is the complete pipeline, including the cleaning step and the fitted TF-IDF.

### 12.6 Before vs after (test set, used once)
| Model | Accuracy before → after | F1 before → after |
|---|---|---|
| Logistic Regression | 97.90% → 99.03% | 98.07% → 99.10% |
| Naive Bayes | 93.79% → 96.45% | 94.32% → 96.71% |
| Linear SVM | 98.68% → 99.38% | 98.78% → 99.42% |

- The test F1 of the SVM (99.42%) agrees with its CV estimate (99.40%), so the tuning did not
  overfit. Accuracy is **not** 100%: forcing it would require using the test data or
  overfitting, which would make the result meaningless.
- **Viva Q:** Is the improvement genuine? **A:** Yes for ISOT-like data: every choice was made
  by cross-validation on the training set, and the test set was used only once. But the
  cross-dataset test shows it does not carry over to other news sources (Part 9).

---

## Part 13: Likely viva questions (quick answers)

| Question | Short answer |
|---|---|
| What is fake news detection? | Classifying news text as fake or real using patterns learned from labelled data. |
| Which dataset? | ISOT: 23,481 fake + 21,417 real articles (2016-17); 38,568 after cleaning and removing duplicates/near-duplicates. |
| Why ISOT? | Large, labelled, balanced, publicly available, widely used for benchmarking. |
| Biggest weakness of ISOT? | All real articles come from Reuters → source/style bias. |
| Why TF-IDF? | Simple, fast, effective numerical representation of text that down-weights common words. |
| Why these three algorithms? | Classic, fast, interpretable text classifiers representing three approaches: probabilistic (NB), linear probabilistic (LR), max-margin (SVM). |
| Best model? | Linear SVM (tuned): 99.38% test accuracy, 99.42% F1, CV F1 99.40% ± 0.06. |
| Fastest? | Naive Bayes (≈0.04 s). |
| Why not deep learning (LSTM/BERT)? | Classic models already reach ~98% here, train in seconds on a laptop, and are explainable. BERT is future scope. |
| What is the 80/20 split? | 30,854 training, 7,714 testing articles. |
| What is `random_state=42`? | A fixed seed so shuffling/splitting is identical on every run. |
| What did you change from the original code? | Used the cleaning function, removed duplicates and the Reuters tag, fitted TF-IDF on training data only, shared pipeline for all models. |
| Did the accuracy drop after the fixes? | Yes, LR from 98.69% to 97.72%, but the new numbers are a more honest evaluation. |
| What is precision vs recall? | Precision: correctness of positive predictions. Recall: coverage of actual positives. |
| Can your system tell if news is true? | No. It predicts whether the text resembles the fake or real class in the training data; it does not verify facts. |
| What is the main limitation? | Poor generalisation to other datasets (PolitiFact ~62-67%, GossipCop below baseline). |
| What is cross-validation? | Splitting the training set into 5 folds and validating on each fold in turn; we used it to choose all settings without touching the test set. |
| Why TruncatedSVD and not PCA? | PCA needs centred data, which makes sparse TF-IDF dense and huge; TruncatedSVD works directly on sparse data (LSA). |
| Did TruncatedSVD help? | No, CV F1 was lower for all models (e.g. SVM 99.17% with 500 components vs 99.40% without), so it is not used. |
| What gave the biggest improvement? | Word pairs (bigrams) in TF-IDF plus tuned regularisation (C / alpha). |
| Why not 100% accuracy? | Real data has ambiguous articles; 100% would only come from leakage or overfitting. |
| How would you improve it? | Train on multiple datasets, tune hyper-parameters, use n-grams or transformers, add source/social features, use LIME/SHAP. |
