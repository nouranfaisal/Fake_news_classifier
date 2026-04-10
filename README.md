# 📰 Fake News Detection Using N-gram Features

## Overview

This project implements a complete **fake news detection** machine learning pipeline using the [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) dataset. It combines TF-IDF text features with metadata features (source domain, tweet count) and compares multiple classifiers to find the best-performing model.

---

## 📂 Files

| File | Description |
|------|-------------|
| `fake_news_using_n_gram.ipynb` | Original Jupyter Notebook |
| `fake_news_using_n_gram_clean.ipynb` | Cleaned & reorganized version |
| `README.md` | Project documentation (this file) |

---

## 📊 Dataset

**FakeNewsNet.csv**

| Column | Type | Description |
|--------|------|-------------|
| `title` | string | News headline |
| `news_url` | string | Article URL (dropped) |
| `source_domain` | string | Publishing domain |
| `tweet_num` | int | Number of tweets referencing the article |
| `real` | int | Label — `0` = Fake, `1` = Real |

**Sampling:** 5,000 fake + 5,000 real articles → balanced dataset of **10,000 samples**

---

## 🔧 Pipeline

```
Raw CSV
  │
  ├─ Drop news_url
  ├─ Drop NaN rows (239 rows had missing source_domain)
  │
  ├─ [TEXT] TF-IDF Vectorizer (max_features=5000) on title
  ├─ [TEXT] Lemmatization + Stopword Removal (preprocessing/corpus)
  │
  ├─ [META] LabelEncoder on source_domain
  ├─ [META] tweet_num (raw numeric)
  │
  ├─ scipy.sparse.hstack(X_text, X_meta)
  │
  └─ Train/Test Split (80/20, stratified)
        │
        └─ Model Training & Evaluation
```

---

## 🤖 Models Evaluated

### Individual Models

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Random Forest | 0.8295 | — | — | — |
| Naive Bayes | 0.5023 | 0.5084 | 0.7553 | 0.6077 |
| Logistic Regression | 0.7762 | 0.7523 | 0.8375 | 0.7926 |
| SVM | 0.5545 | 0.5345 | 0.9880 | 0.6937 |
| KNN | 0.7629 | 0.7670 | 0.7693 | 0.7682 |
| Decision Tree | 0.7604 | 0.7741 | 0.7492 | 0.7615 |
| Gradient Boosting | 0.8131 | 0.7953 | 0.8536 | 0.8234 |
| AdaBoost | 0.7491 | 0.7319 | 0.8024 | 0.7656 |
| XGBoost | 0.8280 | 0.8181 | 0.8526 | 0.8350 |

### Ensemble Models

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Voting Classifier (hard) | 0.8193 | 0.7896 | 0.8806 | 0.8326 |
| **Stacking Classifier** | **0.8474** | **0.8403** | **0.8656** | **0.8528** |

> ✅ **Best model: Stacking Classifier** — F1 = **0.8528**

The stacking classifier uses LR, KNN, Decision Tree, Gradient Boosting, AdaBoost, XGBoost, and Naive Bayes as base models, with **Logistic Regression** as the meta-model.

---

## ⚙️ Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost nltk scipy
```

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

---

## 🚀 How to Run

1. Upload `FakeNewsNet.csv` to your Colab session (or adjust the path)
2. Open `fake_news_using_n_gram_clean.ipynb` in Google Colab or Jupyter
3. Run all cells in order

---

## ⚠️ Notes & Known Issues

- **Logistic Regression** triggers a `ConvergenceWarning` — fixed in the clean version by setting `max_iter=1000`
- **SVM** achieves very high recall (0.988) but low precision (0.534), suggesting it predicts almost everything as "real" — consider tuning `C` and `kernel`
- **Naive Bayes** performs poorly (~50% accuracy) — likely because `MultinomialNB` doesn't work well with negative TF-IDF values from sparse hstacked features
- The `corpus` variable (lemmatized text) is built but not directly used in the final feature matrix — only the raw `df['title']` is TF-IDF vectorized. Consider replacing with the cleaned corpus for potentially better results

---

## 📈 Potential Improvements

- Use the lemmatized `corpus` for TF-IDF instead of raw titles
- Add **bigrams/trigrams** via `ngram_range=(1,2)` or `(1,3)` in `TfidfVectorizer`
- Tune hyperparameters with `GridSearchCV` or `RandomizedSearchCV`
- Try `BernoulliNB` or `ComplementNB` instead of `MultinomialNB`
- Add cross-validation for more robust evaluation
