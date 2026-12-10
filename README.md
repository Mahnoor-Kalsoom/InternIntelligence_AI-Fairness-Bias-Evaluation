# InternIntelligence — AI Fairness & Bias Evaluation

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-orange)
![Fairlearn](https://img.shields.io/badge/Fairlearn-0.12.0-purple)
![AIF360](https://img.shields.io/badge/AIF360-0.6.1-purple)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

An end-to-end fairness audit of an income-prediction model, plus a bias-mitigation experiment: train a baseline classifier on the UCI Adult dataset, measure how it performs across racial groups, then apply AIF360 Reweighing and measure the fairness–accuracy trade-off.

## Key finding

Reweighing cut demographic parity difference from **0.210 to 0.033** and equalized odds difference from **0.405 to 0.075**, at a cost of about 0.9 percentage points of accuracy.

## Results

### Baseline — Logistic Regression

| Metric | Value |
|---|---:|
| Accuracy | 0.8535 |
| Precision | 0.7420 |
| Recall | 0.5945 |
| F1 | 0.6601 |
| ROC AUC | 0.9061 |
| Demographic parity difference (race) | 0.2104 |
| Equalized odds difference (race) | 0.4052 |

### After AIF360 Reweighing

| Metric | Value |
|---|---:|
| Accuracy | 0.8443 |
| Precision | 0.7286 |
| Recall | 0.5568 |
| F1 | 0.6312 |
| Demographic parity difference | 0.0326 |
| Equalized odds difference | 0.0752 |

### Baseline performance by group (race)

| Group | Accuracy | Precision | Recall | F1 | Selection rate |
|---|---:|---:|---:|---:|---:|
| Amer-Indian-Eskimo | 0.881 | 1.000 | 0.222 | 0.364 | 0.034 |
| Asian-Pac-Islander | 0.822 | 0.667 | 0.627 | 0.646 | 0.244 |
| Black | 0.911 | 0.729 | 0.461 | 0.565 | 0.079 |
| Other | 0.897 | 0.500 | 0.273 | 0.353 | 0.056 |
| White | 0.847 | 0.746 | 0.605 | 0.668 | 0.206 |

The gap is clearest in selection rate and recall: the baseline predicts “>50K” far more often for White and Asian-Pac-Islander groups than for Black and Amer-Indian-Eskimo groups.

## What it does

- Loads the **UCI Adult** dataset from OpenML: 48,842 rows, target is income `>50K` (23.9% positive).
- Builds a preprocessing + Logistic Regression pipeline (standardised numeric features, one-hot encoded categorical features, 75/25 train–test split, seed 42).
- Audits the baseline with **Fairlearn** `MetricFrame`, broken down by `race`, reporting accuracy, precision, recall, F1, selection rate, true/false positive rate, demographic parity difference and equalized odds difference.
- Applies **AIF360 Reweighing** (privileged group: White) to the training data, retrains the same Logistic Regression model with sample weights, and re-audits it on the original test set.
- Saves the reweighed results to `metrics.json` (structure shown in the notebook).

## Project structure

```text
.
├── ai_fairness_bias_evaluation.ipynb  # renamed from Untitled3.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
```

Open `ai_fairness_bias_evaluation.ipynb` in Jupyter or Google Colab and run all cells. The dataset is downloaded from OpenML automatically; no local data files are needed.

## Tech stack

Python · scikit-learn · Fairlearn 0.12.0 · AIF360 0.6.1 · pandas · matplotlib · seaborn

## Limitations & next steps

- The sensitive attribute is `race` only; repeating the audit for `sex` (already hinted at in a comment in the notebook) would strengthen it.
- Reweighing is one mitigation method — comparing it with Fairlearn's `ExponentiatedGradient` (already imported in the notebook) would make a good follow-up.
- The notebook mixes Colab-specific cells (`!pip install`, `files.download`); a cleaned, runnable-from-scratch version with a `requirements.txt` is the next cleanup step.

## Author

**Mahnoor Kalsoom** — Software Engineer
- GitHub: [Mahnoor-Kalsoom](https://github.com/Mahnoor-Kalsoom)
- Internship: Artificial Intelligence Intern, Intern Intelligence (Sep 2025)
