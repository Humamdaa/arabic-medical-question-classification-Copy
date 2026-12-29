# Arabic Medical Question Classification

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white) ![NLP](https://img.shields.io/badge/NLP-Arabic-475569) ![Validation accuracy](https://img.shields.io/badge/Validation_accuracy-87.59%25-16803c)

A supervised Arabic NLP project that classifies medical questions into ten specialties using sparse text representations, class-aware feature weighting, linear support vector classifiers, and a weighted ensemble.

The project investigates how far classical machine learning can go through deliberate feature engineering and controlled validation, without pre-trained language models or external embeddings.

## Results at a glance

| Metric | Word baseline | Final ensemble |
|---|---:|---:|
| Validation accuracy | 85.56% | **87.59%** |
| Macro-F1 | 83.24% | **85.26%** |

The ensemble improves accuracy by approximately **2.02 percentage points** (computed before rounding). These are validation results, not hidden-test leaderboard scores.

## Problem and dataset

Given an Arabic medical question, predict one of ten mutually exclusive category IDs. This is a multiclass text classification task, not a diagnosis or medical recommendation system.

| Split | Questions |
|---|---:|
| Training (original) | 58,135 |
| Training (after filtering) | 58,085 |
| Validation | 7,267 |
| Test | 7,267 |

The categories are ophthalmology, dermatology, general medicine, gynecology, endocrinology, pediatrics, hypertension, dental health, hematology, and respiratory diseases. Label IDs follow the competition mapping.

## Architecture

```mermaid
flowchart TD
    A[Arabic questions] --> B[Text normalization and label mapping]
    B --> C[Training duplicate and conflict filtering]
    C --> D[Word TF-IDF baseline]
    D --> E[LinearSVC baseline]
    C --> F[Word and character TF-IDF]
    F --> G[LinearSVC]
    F --> H[Class-aware log-count weighting]
    H --> I[NB-SVM]
    C --> J[Context word and character TF-IDF]
    J --> K[Class-aware log-count weighting]
    K --> L[Context NB-SVM]
    I --> M[Weighted score ensemble]
    L --> M
    E --> N[Validation comparison]
    G --> N
    M --> N
    N --> O[Select configuration and export predictions]
```

## 1. Arabic-aware preprocessing

- Normalize Alef variants, Alef Maqsura and Ta Marbuta; remove diacritics and Tatweel.
- Convert Arabic-Indic and Persian digits to Western digits while retaining numerical information.
- Remove URLs, emails and unnecessary punctuation; preserve decimal points and slashes between digits.
- Normalize whitespace, lowercase Latin text and reduce excessive repeated letters.
- Consolidate orthographic variants of category labels into ten IDs.
- Remove conflicting labels for identical normalized training questions, duplicate training questions, and exact normalized train–validation overlaps (50 training rows removed in total).

### Why avoid aggressive preprocessing?

Stemming, lemmatization and stop-word removal were deliberately omitted from this pipeline. Medical expressions can depend on word forms, negation and short contextual phrases. Character N-grams provide an alternative way to capture shared morphology, while TF-IDF generally downweights ubiquitous terms. Numbers are retained because ages, doses and measurements can carry useful signals. These are design motivations, not conclusions from isolated preprocessing ablations.

## 2. Feature engineering

TF-IDF represents each question as a sparse vector of weighted features. The vocabulary and IDF statistics are learned exclusively from training data, then reused for validation and test transformations.

The vectorizer uses sublinear term frequency, default smoothed IDF and L2 normalization. Minimum document frequency filters rare features, and float32 sparse matrices reduce memory requirements.

| Configuration | Word N-grams | Character N-grams | Character analyzer | Minimum document frequency (word / char) |
|---|---|---|---|---|
| Baseline | 1–2 | — | — | 2 / — |
| Word + Char / NB-SVM | 1–2 | 2–5 | `char_wb` | 2 / 3 |
| Context NB-SVM | 1–3 | 3–5 | `char` | 2 / 4 |

Word N-grams capture lexical patterns; character N-grams capture overlapping substrings and spelling or morphological variation. `char_wb` operates within padded word boundaries, while `char` can capture patterns crossing adjacent words. The context configuration adds word trigrams, not transformer-style contextual embeddings.

The first combined representation scales word features by 0.6 before sparse horizontal concatenation. The context representation uses unscaled blocks and caps word and character vocabularies at 200,000 and 220,000 features respectively. These settings are experimental configurations, not universally optimal values.

## 3. Model design

### LinearSVC baseline

LinearSVC is a linear support vector classifier suited to high-dimensional sparse text data. It learns decision boundaries using margin-based optimization. The baseline uses `C=0.5` and the word-only representation; the next experiment keeps the classifier configuration and adds character features.

### NB-SVM: supervised feature reweighting

Rather than replacing the classifier, the NB-SVM-inspired implementation introduces class-specific log-count ratios. For each class, binary feature occurrence counts are computed on training questions. With `n+` and `n-` denoting positive and negative document counts, and `df+` and `df-` the corresponding feature document frequencies, the implementation computes:

```text
p = (df+ + 1) / (n+ + 1)
q = (df- + 1) / (n- + 1)
r = log(p / q)
X_weighted = X_TFIDF * r  # element-wise feature scaling
```

Positive and negative ratios indicate relative association with the target class or its complement. Their magnitudes change feature scaling before training. A separate binary LinearSVC is trained for each class in a one-vs-rest setup. This is not an independently trained Naive Bayes classifier.

The regularization parameter `C` is evaluated at 0.05, 0.1 and 0.2. Smaller values impose stronger regularization; larger values penalize training errors more heavily relative to regularization.

### Context NB-SVM

The same class-aware weighting and linear classifier are applied to the context feature configuration. Two `C` values (0.1 and 0.2) are evaluated. Several feature settings change together, so the experiment does not isolate the effect of trigrams alone.

### Weighted ensemble

The final stage combines raw decision margins from NB-SVM and Context NB-SVM, both with `C=0.1`:

```text
final_scores = 0.25 * nb_scores + 0.75 * context_scores
prediction = argmax(final_scores)
```

Context weights of 0.25, 0.50 and 0.75 are compared on validation data. The best observed configuration uses 0.75. These margins are not calibrated probabilities, and the ensemble requires no additional classifier training.

## 4. Experimental results

| Configuration | Accuracy | Macro-F1 |
|---|---:|---:|
| Word LinearSVC | 85.56% | 83.24% |
| Word + Char LinearSVC | 86.79% | 84.83% |
| NB-SVM, C=0.05 | 87.37% | 85.14% |
| NB-SVM, C=0.1 | 87.44% | 85.12% |
| NB-SVM, C=0.2 | 87.44% | 85.24% |
| Context NB-SVM, C=0.1 | 87.44% | 85.08% |
| Context NB-SVM, C=0.2 | 87.19% | 84.71% |
| Ensemble, context=0.25 | 87.52% | 85.24% |
| Ensemble, context=0.50 | 87.49% | 85.19% |
| **Ensemble, context=0.75** | **87.59%** | **85.26%** |

Accuracy is the primary selection metric, with Macro-F1 used as a secondary criterion. Macro-F1 assigns equal weight to each category, helping reveal performance differences under class imbalance.

### Error analysis

The final classification report shows strong F1 scores for dental health (0.96) and ophthalmology (0.95), but lower scores for hematology (0.67) and respiratory diseases (0.75). The row-normalized confusion matrix shows that approximately 17% of hematology and 20% of respiratory validation questions are predicted as general medicine. These observations motivate further investigation into minority classes and overlapping medical vocabulary.

## 5. Why classical ML instead of BERT?

Arabic transformer models such as AraBERT and MARBERT are meaningful alternatives because they learn contextual representations from large-scale pretraining. Fine-tuning could improve handling of semantic ambiguity, but that improvement has not been measured here.

The scope of this project is to establish a strong, resource-conscious baseline trained on the supplied competition data, with explicit control over feature extraction, regularization and evaluation. Sparse linear models offer a practical way to iterate without requiring transformer fine-tuning or GPU infrastructure. The choice is a methodological trade-off, not a claim that classical ML outperforms transformers.

## 6. Reproduce locally

Clone this repository and open a terminal in its root. Install the dependencies in a Python virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib ipython jupyter
jupyter notebook medical_questions_clean_v2.ipynb
```

Place the authorized competition CSV files (`train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`) in the repository root. The optional `label_mapping.csv` overrides the notebook's built-in mapping. On Kaggle, the notebook also searches `/kaggle/input` for the dataset. Run all cells in order.

The notebook generates:

- `output/model_results.csv`: validation experiment ranking.
- `output/submission.csv`: numeric category predictions aligned with the sample submission IDs.

The notebook uses seed 42 and verifies submission IDs, row count, category range and CSV round-trip consistency. Exact package versions were not captured, so bit-for-bit reproducibility across environments is not guaranteed.

## 7. Limitations and next experiments

- The same validation split is used for configuration selection and reporting; an independent labeled test set or cross-validation would provide stronger evidence of generalization.
- Exact duplicate filtering does not rule out near-duplicate leakage.
- The ensemble improvement is small and has not been tested for statistical significance.
- Class-weighted training, isolated preprocessing ablations, calibrated score fusion and transformer comparisons remain potential experiments, not completed work.
- The project classifies questions by specialty and is not clinically validated for medical decision-making.

## Technology stack

Python · NumPy · pandas · SciPy · scikit-learn · Matplotlib · Jupyter

## References

- [Wang & Manning (2012), Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/) — inspiration for NB-SVM-style weighting.
- [scikit-learn: TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn: LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
