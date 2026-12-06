# PhenoPath: PCOS Phenotype Detection and Monitoring System

An undergraduate team project (B.Tech CSE, KIIT University) that applies supervised learning to a small public clinical dataset for **PCOS vs. non-PCOS classification**, and sketches rule-based **phenotype**, **severity**, and **monitoring** prototypes on top of it.

> **Scope note.** Educational prototype, built and run in Google Colab. It is **not** a diagnostic tool and has **not** been clinically validated.
> **What is evaluated:** the classification experiment (Section "Results").
> **What is illustrative only:** the phenotype rules, severity score, and 12-month monitoring plots (see "What is and isn't validated").

---

## At a glance

| | |
|---|---|
| **Task** | Binary classification of PCOS from tabular clinical features |
| **Data** | Public Kaggle dataset, 541 rows x 45 columns; 41 clinical features remain after removing two ID columns, one empty column, and the target; not redistributed here |
| **Models** | Logistic Regression (baseline), Random Forest |
| **Evaluation** | Original notebook: one stratified 80:20 hold-out split (432 train / 109 test; 36 PCOS cases in test). Corrected notebook: 5-fold stratified CV, permutation importance, threshold and ablation analysis |
| **Environment** | Google Colab, Python, scikit-learn, pandas, matplotlib, seaborn |
| **My role** | [FILL IN. Name only what you personally did.] |

## Motivation

PCOS is a common endocrine condition, and diagnosis is often delayed because symptoms overlap with other conditions and no single test is definitive. I wanted to practise a complete applied-ML workflow on real clinical-style tabular data (cleaning, honest evaluation, interpretation, packaging) and to explore what a "beyond yes/no" system might look like: which presentation, how severe, and how it changes over time. This project covers the first part in earnest and the second part only as a prototype.

## What the notebooks do

Two notebooks are included. **`PCOS_Phenotype_Detection_Mini_Project.ipynb`** is the original project notebook (steps below). **`PhenoPath_corrected_pipeline.ipynb`** is a corrected re-implementation of the classification part that fixes the issues listed under "Known issues"; see its section further down.

1. Loads the second sheet of the Kaggle workbook; checks missing values and duplicates (none found).
2. Fills missing values (median for numeric, mode for categorical) and label-encodes object columns.
3. Basic EDA: class balance and a correlation heatmap.
4. Stratified 80:20 split (`random_state=42`); `StandardScaler` fitted on the training split only.
5. Trains Logistic Regression (`max_iter=1000`, lbfgs) and Random Forest (`n_estimators=100`, `max_depth=10`); no hyperparameter search.
6. Compares on the test set (accuracy, precision, recall, F1, ROC-AUC); picks the higher-F1 model; plots its confusion matrix and ROC curve.
7. Rule-based phenotype function and a 0-100 severity-score function (prototypes; see below).
8. Simulated 12-month trend plots.
9. Saves the selected model, scaler, feature list, and metrics to `models/` (not committed).

## Dataset and data access

- **Source:** "Polycystic Ovary Syndrome (PCOS)" dataset by Prasoon Kottarathil on Kaggle (the *without infertility* workbook; clinic data from Kerala, India). Find it on Kaggle by title and author.
- **Shape:** 541 rows, 45 columns. Target: `PCOS (Y/N)`; 364 non-PCOS and 177 PCOS.
- **Predictor groups:** anthropometrics and vitals (age, weight, height, BMI, pulse, BP), menstrual and pregnancy history, hormone and lab values (FSH, LH, FSH/LH, TSH, AMH, PRL, vitamin D3, PRG, RBS, beta-HCG), clinical signs (weight gain, hair growth, skin darkening, hair loss, pimples), lifestyle flags (fast food, regular exercise), waist/hip, and ultrasound findings (follicle counts and sizes, endometrium).
- **Not in the dataset:** fasting insulin, testosterone, acne severity score, stress, and sleep. This matters for the rule-based parts (see below).
- **Privacy / redistribution:** this repository contains **no raw data**. Download the file from Kaggle under its own terms and place it in `data/raw/`. See [`data/README.md`](data/README.md). The notebook in this repo has its outputs cleared so no data rows are shown.

## Results

### Run 1: original notebook

Single stratified hold-out split, `random_state=42`, 109 test rows (73 non-PCOS, 36 PCOS). Values are from the notebook run.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8899 | 0.8158 | 0.8611 | 0.8378 | 0.9551 |
| Random Forest | 0.9174 | 0.9355 | 0.8056 | 0.8657 | 0.9509 |

**Random Forest confusion matrix (test set, from the notebook):** TN = 71, FP = 2, FN = 7, TP = 29. These reproduce the table: precision 29/31 = 0.9355, recall 29/36 = 0.8056, accuracy 100/109 = 0.9174.

![Random Forest confusion matrix and ROC](results/figures/confusion_matrix_roc_random_forest.png)

**How to read this**

- Random Forest was selected by F1 (0.8657 vs 0.8378). It is better on accuracy and precision (few false alarms: 2 FP) but **lower on recall**: it misses 7 of 36 PCOS cases. Logistic Regression has higher recall (0.8611) and a marginally higher AUC (0.9551 vs 0.9509).
- For a screening framing, recall matters most, so "Random Forest is better" is **not** a clear conclusion here. With only 36 positive test cases, one case moves recall by about 2.8 points; the gaps between the two models are within what a different split could change. I report both rather than claiming a winner.
- The original notebook does not compute feature importances, cross-validation, or confidence intervals, so none are reported for Run 1. Treat these numbers with the caveats under "Known issues" (identifier columns were used as predictors, and two lab values were mis-encoded).

### Run 2: corrected pipeline

`notebooks/PhenoPath_corrected_pipeline.ipynb` removes the issues above and adds 5-fold stratified cross-validation (mean ± std), permutation importance, a recall-first threshold table, and an ablation that removes follicle (ultrasound) features to check how much the model leans on features that mirror the diagnostic criteria. Its results will be added here after running it on the real data; until then, rely on Run 1 only with the stated caveats.

Other figures from the notebook: [correlation heatmap](results/figures/correlation_heatmap.png) and [simulated monitoring plots](results/figures/severity_monitoring_simulated.png).

## What is and isn't validated

| Component | Status |
|---|---|
| PCOS classification (LR, RF) | Evaluated on one hold-out split; results above |
| Rule-based phenotype function | **Prototype, not validated.** Thresholds are textbook-style cut-offs (e.g. BMI > 25), not learned. The dataset has no subtype labels, and it has no insulin, testosterone, acne-score, or stress columns, so most rules cannot fire on this data. The only rules that can fire are BMI > 25 and an exercise rule that is always true for a 0/1 flag, so the subtype split printed by the notebook (55% / 45%) is an artefact of those two rules and **not a finding**. |
| Severity score (0-100) | **Hand-designed formula, not validated.** Takes manually entered values (BMI, insulin, testosterone, acne, symptom count), which are not in the dataset. Demonstrated on three hand-made examples: 24.0 (Mild), 59.0 (Moderate), 96.5 (Severe). It has not been applied to the dataset or compared with clinician ratings. |
| 12-month monitoring plots | **Simulated.** Hard-coded example trajectories for three imaginary patients; no longitudinal data was used. |

## Known issues and planned fixes

These are things I found when auditing my own notebook. Items 1-4 are implemented in `notebooks/PhenoPath_corrected_pipeline.ipynb`; items 5-7 remain open.

1. **Identifier and empty columns used as predictors.** `Sl. No`, `Patient File No.`, and an empty `Unnamed: 44` column were left in the feature matrix. They should be dropped.
2. **Numeric columns encoded as categories.** `II beta-HCG` and `AMH` are stored as text in the workbook and were label-encoded, which destroys their numeric meaning. They should be converted with `pd.to_numeric(..., errors="coerce")` and imputed.
3. **Imputation before the split.** Medians and modes were computed on the full dataset before splitting (a mild form of leakage). Imputation and scaling should sit inside a scikit-learn `Pipeline` fitted on training folds only.
4. **Single split.** Use stratified k-fold cross-validation and report mean and spread.
5. **Phenotype and severity logic** should be rebuilt on features that actually exist in the data, or clearly labelled as illustrations.
6. **EDA panel** plots the first numeric column, which is the row index; it should plot clinically meaningful variables.
7. **Streamlit demo (not included).** I built a dashboard prototype, but its input fields use feature names that do not match the trained model's feature list, so most model inputs default to zero. It is excluded from this repo until the feature mapping is fixed; its outputs should not be treated as predictions.

Once Run 2 is complete, its cross-validated metrics will replace the single-split numbers as the headline results.

## Limitations and responsible-AI considerations

- **Not clinically validated.** No prospective study, clinician review, or external test set. Outputs must not inform diagnosis or treatment.
- **Small, single-source dataset.** 541 records from clinics in one Indian state; results may not transfer to other populations, labs, or care settings.
- **Possible overlap between features and the diagnosis.** Follicle counts and menstrual-cycle features relate directly to the diagnostic criteria, which may make the task easier than real early screening.
- **No fairness analysis.** No subgroup evaluation (age, BMI range, etc.).
- **Health-data practice.** Raw data is excluded, notebook outputs are cleared, and any real deployment would need consent, governance, and regulatory review (in India, the DPDP Act 2023 is relevant).

## Repository layout

```
pcos-phenotype-monitoring/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── PCOS_Phenotype_Detection_Mini_Project.ipynb   # original project notebook, outputs cleared
│   └── PhenoPath_corrected_pipeline.ipynb            # corrected pipeline (v2), outputs cleared
├── data/
│   ├── README.md          # how to obtain the dataset
│   ├── raw/               # put the Kaggle file here (git-ignored)
│   └── processed/         # git-ignored
├── models/                # saved artefacts (git-ignored)
├── results/figures/       # figures exported from the notebook run
└── scripts/
    ├── check_repo.sh      # pre-publish safety check
    └── make_zip.sh        # builds a clean zip
```

## Running in Google Colab

1. Open the notebook from `notebooks/` in Colab.
2. Download the dataset from Kaggle and upload `PCOS_data_without_infertility.xlsx` to the Colab session (or to Drive).
3. If using Drive, mount it and set the path before the loading cell:

```python
from google.colab import drive
drive.mount('/content/drive')
file_path = "/content/drive/MyDrive/pcos/PCOS_data_without_infertility.xlsx"
```

(The notebook reads `file_path = "PCOS_data_without_infertility.xlsx"` and loads `sheet_name=1`; if you upload the file directly to the Colab session, no change is needed.)

4. Run all cells top to bottom. The notebook creates `models/` and saves four artefacts there; the last cell downloads them via `google.colab.files`.

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Place the dataset at `data/raw/PCOS_data_without_infertility.xlsx` and set `file_path` accordingly. Notes: the notebook uses `ipywidgets` and `google.colab.files`, which only work in Colab/Jupyter; skip the upload-widget cell and the final download cell when running locally.

## Team and my contribution

Team project. **My contribution:** [FILL IN. Be specific, e.g. preprocessing, modelling, evaluation, documentation.]

## References

- Fauser, B. C. J. M., et al. (Rotterdam ESHRE/ASRM-Sponsored PCOS Consensus Workshop Group). Revised 2003 consensus on diagnostic criteria and long-term health risks related to polycystic ovary syndrome. *Fertility and Sterility*, 81(1), 19-25, 2004.
- Breiman, L. Random Forests. *Machine Learning*, 45(1), 5-32, 2001.
- Pedregosa, F., et al. Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830, 2011.
- Kottarathil, P. Polycystic Ovary Syndrome (PCOS) dataset. Kaggle.

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). The dataset is **not** covered by this license; follow its Kaggle terms.
