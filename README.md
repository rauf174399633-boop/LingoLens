# LingoLens - Text Language Detector

A 5th-semester NLP project: given a short piece of text, identify which language
it is written in. Built with a **Streamlit** frontend and a pure **Python**
backend using classical machine learning (scikit-learn).

- **Supervised models (3):** Multinomial Naive Bayes, Logistic Regression, Linear SVM
- **Unsupervised model (1):** KMeans clustering (compared with real labels using Purity and ARI)
- **Features:** TF-IDF over character n-grams (1-3)
- **Dataset:** one CSV file (`Text`, `Language`), 17 languages, 10,337 sentences

---

## 1. Folder structure

```
lingolens/
  data/
    Language Detection.csv      <- you download this from Kaggle
  model/                        <- created by train.py
    vectorizer.joblib
    naive_bayes.joblib
    logistic_regression.joblib
    linear_svm.joblib
    best_model.joblib
    kmeans.joblib
    metrics.json
    plots/
      model_comparison.png
      confusion_matrix.png
      cluster_heatmap.png
  train.py                      <- trains all models, saves metrics + plots
  app.py                        <- Streamlit app (frontend + backend)
  requirements.txt
  README.md
```

---

## 2. Dataset

The dataset is the popular **"Language Detection"** dataset (Kaggle:
`basilb2s/language-detection`, 17 languages, **10,337 sentences**). The file is
named **`Language Detection.csv`** and has two columns:

| Column | Meaning |
|---|---|
| `Text` | a sentence in one of 17 languages |
| `Language` | the language name (label) |

**Where to get it (no login needed):** download the CSV from this GitHub mirror
and save it as `data/Language Detection.csv`:

```
https://raw.githubusercontent.com/BlamerX/Machine-Learning-Projects/master/Language%20Detection/Language%20Detection.csv
```

Or download it from Kaggle (`https://www.kaggle.com/datasets/basilb2s/language-detection`)
or with `kagglehub`:

```python
import kagglehub
path = kagglehub.dataset_download("basilb2s/language-detection")
```

Save it as:

```
data/Language Detection.csv
```

If your downloaded file has different column names, rename the columns to
`Text` and `Language` (or edit `find_column` in `train.py`).

**Important facts about this dataset**

- 17 languages: Arabic, Danish, Dutch, English, French, German, Greek, Hindi,
  Italian, Kannada, Malayalam, Portugeese, Russian, Spanish, Sweedish, Tamil, Turkish.
- It is **imbalanced**: English has 1,385 sentences while Hindi has only 63.
  That is why the project reports **macro-F1** (every language counts equally)
  together with accuracy.
- The original CSV spells two labels as **`Portugeese`** and **`Sweedish`**.
  Keep them exactly as they are (do not rename) so the results stay comparable.
- The CSV contains 70 duplicate texts. `train.py` removes them before splitting
  so the model is not tested on sentences it already saw.

---

## 3. Setup and run

### Windows (PowerShell)

```powershell
cd lingolens
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
streamlit run app.py
```

### macOS / Linux

```bash
cd lingolens
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`.

> `train.py` takes about 1-3 minutes on a normal laptop (TF-IDF + 3 models +
> KMeans). If Linear SVM calibration is slow, run
> `python train.py --no-calibrate` (faster, but the app then converts SVM scores
> to probabilities with softmax instead of calibrated probabilities).

---

## 4. What `train.py` does

1. Loads `data/Language Detection.csv`.
2. Cleans text: lowercase, removes URLs, digits and punctuation (keeps unicode letters).
3. Removes duplicate sentences (important: duplicates would leak between train and test).
4. Stratified 80/20 train/test split.
5. Fits `TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, max_features=100000)`.
6. Trains Naive Bayes, Logistic Regression and calibrated Linear SVM.
7. Evaluates each model: accuracy, macro precision, macro recall, macro F1,
   per-language scores, confusion matrix.
8. Saves the best model (by macro F1) as `model/best_model.joblib`.
9. Runs KMeans (`k = number of languages`) on the same TF-IDF features **without
   labels**, then computes:
   - **Purity:** for each cluster, take the most common true language; sum and divide by total.
   - **ARI:** Adjusted Rand Index between clusters and true labels.
   - cluster-vs-language count matrix and top character n-grams per cluster.
10. Saves everything to `model/metrics.json` and three plots in `model/plots/`.

---

## 5. The 6 app pages

| Page | What it shows |
|---|---|
| Home | KPI cards, dataset preview, language distribution |
| Dataset | missing values, duplicates, class distribution, sentence length histogram, random samples |
| Models | metrics table, accuracy/F1 bar chart, confusion matrix, per-language results |
| Unsupervised | Purity, ARI, cluster-vs-language heatmap, top n-grams per cluster |
| Live Demo | type a sentence -> predicted language, confidence, top 5 probabilities, top clues (n-grams) |
| About | project summary, pipeline, one-line model explanations, limitations |

---

## 6. How to explain the project (simple words)

- **The idea:** every language has typical letter patterns (`tion` in English,
  `sch` in German, `ção` in Portuguese). The model learns which letter
  combinations belong to which language.
- **TF-IDF:** turns text into numbers by giving higher weight to letter patterns
  that are common in one sentence but rare in others.
- **Naive Bayes:** uses Bayes' theorem to multiply the probabilities of the letter
  patterns and picks the most likely language.
- **Logistic Regression:** learns one weight per pattern and outputs a probability
  for each language.
- **Linear SVM:** finds the boundary that separates the languages with the largest margin.
- **KMeans (unsupervised):** groups sentences that look similar without using
  the language labels. Then we check how well the groups match the real
  languages. Similar languages (Spanish / Italian / Portuguese) often mix, which
  is why unsupervised is weaker than supervised.

---

## 7. Reference results and honest comparison

These are results from a real run of `train.py` on the original dataset
(stratified 80/20 split, `random_state=42`). Your numbers can differ slightly
with library versions, but should be close:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Naive Bayes | 0.9113 | 0.9701 | 0.8964 | 0.9175 |
| Logistic Regression | 0.9859 | 0.9889 | 0.9867 | 0.9877 |
| Linear SVM (best) | 0.9893 | 0.9912 | 0.9897 | 0.9904 |

Unsupervised KMeans (k = 17): **Purity = 0.8354**, **ARI = 0.7328**.

Published work on n-gram based language identification reports high accuracy
(commonly above 95% on clean sentence datasets). So in your report:

- Show **your** accuracy, macro-F1, and confusion matrix.
- Compare with the published range (for example cite Zampieri 2013 and
  Castro et al. 2017 on n-gram language identification).
- Say: "our result is comparable to / within the published range; differences
  come from the train/test split, text cleaning and n-gram range."
- **Do not** claim to beat the literature unless you have a proper benchmark
  comparison on the exact same dataset and split.
- The unsupervised model is clearly weaker (Purity 0.84 vs supervised 0.99).
  That is the expected finding: without labels, KMeans mixes similar languages
  such as Spanish, Italian and Portuguese.

---

## 8. Viva questions and short answers

1. **Why character n-grams and not words?**
   Words need a dictionary per language and fail on unseen words; character
   n-grams capture spelling patterns and work for any script.
2. **Why 1-3 grams?**
   Single letters capture the alphabet, bigrams and trigrams capture common
   letter combinations; larger ranges increase features and overfitting.
3. **Why TF-IDF and not raw counts?**
   TF-IDF down-weights patterns that appear in every sentence, so rare,
   informative patterns get more weight.
4. **Why macro-F1 instead of accuracy?**
   The dataset is imbalanced (English 1,385 sentences vs Hindi 63), so accuracy
   can look good while a small language performs badly. Macro-F1 treats every
   language equally and exposes that.
5. **What is data leakage here and how did you avoid it?**
   Removing duplicate sentences before splitting, and fitting TF-IDF only on
   the training set.
6. **Why is unsupervised weaker?**
   KMeans never sees labels, so it groups by surface similarity; similar
   languages share many n-grams and get merged.
7. **What are Purity and ARI?**
   Purity: fraction of points in the majority true class of their cluster.
   ARI: agreement between cluster assignments and true labels, corrected for chance.
8. **Limitations?**
   Very short texts (1-2 words), similar languages (Spanish/Italian/Portuguese),
   and Roman-Urdu / code-mixed text are harder.

---

## 9. Suggested report structure

1. Introduction and problem statement
2. Dataset description (rows, languages, balance, cleaning)
3. Methodology (preprocessing, TF-IDF, 3 supervised models, KMeans)
4. Results (metrics table, bar chart, confusion matrix, cluster heatmap)
5. Comparison with previous work (honest, with citations)
6. Limitations and future work (deep learning, more languages, Roman Urdu)
7. Conclusion
8. References

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `Dataset not found` | Place the CSV at `data/Language Detection.csv` |
| `Column 'Text' not found` | Rename CSV columns to `Text` and `Language` |
| `Model files not found` | Run `python train.py` first |
| App is slow on first load | Normal: models are loaded once; wait a few seconds |
| `streamlit` not found | Activate the virtual environment, then `pip install -r requirements.txt` |
