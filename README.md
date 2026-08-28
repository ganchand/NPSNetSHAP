# NPSNetSHAP

**An Explainable Deep Learning Framework for Linking Regional Brain Structure to Neuropsychiatric Symptoms Across the Alzheimer's Disease Continuum**

NPSNetSHAP trains a deep neural network to predict neuropsychiatric symptom burden (NPI-Q total score) from 145 MUSE-atlas regional brain volumes, then uses SHAP to produce individualized, region-level explanations of each prediction.

---

## Highlights

- Predicts NPI-Q total severity from whole-brain regional sMRI features using a DNN that outperforms Lasso, Ridge, Elastic Net, SVR, and Gradient Boosting.
- Applies SHAP (SHapley Additive exPlanations) to generate individualized multivariate brain maps that reveal which regions drive each subject's prediction.
- Validated on semi-simulated data with known ground truth: NPSNetSHAP recovers all ten perturbed regions among its top-ranked features.
- Links individualized NPSNetSHAP features to clinical severity (CDR-SB) across the AD continuum.

---

## Repository Structure

```
NPSNetSHAP/
│
├── semi-simulated/                 # Validation on semi-simulated data
│   ├── SemiSimulatedDataGeneration_NPIQ_Option{1,2,3}.py
│   ├── Run_NPSNetSHAP_NPIQ_Option{1,2,3}.py
│   ├── Plot_Predictions_NPIQ_Option{1,2,3}.py
│   ├── models/                     # Conventional ML baselines
│   │   ├── LR_Model_NPIQ.py       #   Lasso
│   │   ├── RR_Model_NPIQ.py       #   Ridge
│   │   └── SVR_Model_NPIQ.py      #   SVR
│   ├── DL_Model.py
│   ├── DataProcessing_NPIQ.py
│   ├── MUSE_ROI_LABELS.csv
│   └── dataset_saba.csv
│
├── real-data/                      # Application to clinical data
│   ├── prepare_data.py             # Validates your dataset
│   ├── Run_NPSNetSHAP_NPIQ.py
│   ├── CDRSB_SHAP_Correlations_NPIQ.py
│   ├── Plot_Predictions_NPIQ.py
│   ├── Create_Nifti_Figures.py
│   ├── DL_Model.py
│   ├── DataProcessing_NPIQ.py
│   ├── MUSE_ROI_LABELS.csv
│   └── data/                       # Place your dataset here
│
├── requirements.txt
├── .gitignore
└── README.md
```

The two subprojects are **fully independent**. Each can be run on its own without the other.

---

## Getting Started

### Installation

```bash
git clone https://github.com/ganchand/NPSNetSHAP.git
cd NPSNetSHAP
pip install -r requirements.txt
```

### 1. Semi-Simulated Validation

Generate a semi-simulated dataset, train the DNN, compute SHAP values, and verify that the framework recovers the known ground-truth perturbation pattern.

```bash
cd semi-simulated

# Step 1 — Generate semi-simulated data (choose one option)
python SemiSimulatedDataGeneration_NPIQ_Option1.py

# Step 2 — Train DNN and compute SHAP values
python Run_NPSNetSHAP_NPIQ_Option1.py

# Step 3 — Plot predictions
python Plot_Predictions_NPIQ_Option1.py
```

Three data-generation strategies are provided:

| Option | Strategy |
|--------|----------|
| 1 | Extended perturbation ranges covering the full 0–20 NPI-Q range |
| 2 | Conservative CN perturbation + real MCI/AD subjects appended |
| 3 | Balanced resampling from CN with NPI-Q = 0 to a fixed target size |

Conventional ML baselines (Lasso, Ridge, SVR) are in `models/`.

### 2. Real Data Analysis

Apply NPSNetSHAP to your own clinical dataset.

```bash
cd real-data

# Step 1 — Place your CSV and validate
#   Your file: data/dataset.csv
python prepare_data.py

# Step 2 — Train DNN and compute SHAP values
python Run_NPSNetSHAP_NPIQ.py

# Step 3 — Correlate SHAP values with CDR-SB
python CDRSB_SHAP_Correlations_NPIQ.py

# Step 4 — Plot predictions
python Plot_Predictions_NPIQ.py
```

#### Required CSV Format

| Column | Description |
|--------|-------------|
| `ID` | Subject identifier |
| `DX1` | Diagnosis (`CN`, `MCI`, `EMCI`, `LMCI`, `AD`) |
| `NPI-Q Total Score` | NPI-Q total severity (0–36) |
| `CDRSB` | CDR Sum of Boxes |
| `R4`, `R11`, …, `R207` | 145 MUSE-atlas regional brain volumes |

---

## Method

### DNN Architecture

```
Input (145 features)
  → Dense(40) + ReLU + BatchNorm + Dropout(0.5)
  → Dense(30) + ReLU + BatchNorm + Dropout(0.5)
  → Dense(20) + ReLU + BatchNorm + Dropout(0.5)
  → Dense(10) + ReLU + BatchNorm + Dropout(0.5)
  → Dense(1)   Linear output
```

All layers use `RandomNormal(std=0.008)` initialization. Training uses Adam with a learning rate of 0.001, MSE loss, and 10-fold cross-validation with 30 random restarts per fold.

### SHAP Explainability

SHAP values are computed using `DeepExplainer` for each fold, then averaged across folds per subject. Positive SHAP values indicate that a region pushes the predicted NPI-Q score upward; negative values push it downward. The magnitude reflects the strength of the contribution.

### CDR-SB Correlation Analysis

Individualized NPSNetSHAP regional features are correlated with CDR-SB scores using Spearman's rank correlation across the AD continuum (CN, MCI, AD). Statistically significant correlations (p < 0.05) are projected onto a brain template for visualization.

---

## Requirements

- Python ≥ 3.8
- PyTorch
- SHAP
- scikit-learn
- NumPy, Pandas, SciPy, Matplotlib
- nibabel (for NIfTI brain maps)
- statsmodels

```bash
pip install -r requirements.txt
```

---

## Citation

If you use this code, please cite:

```
Yaghooti B, Ishrat S, Le HN, Sapkota RP, Murad T, Thakuri DS, Wong DF, Aschenbrenner A, Miller JP, Long JM, Nicol GE, Lenze EJ, Alzheimer's Disease Neuroimaging Initiative, Chand GB. Explainable deep learning reveals distributed neurodegeneration signatures of neuropsychiatric symptoms across the Alzheimer’s continuum. medRxiv 2026. DOI: https://doi.org/10.64898/2026.08.24.26361256.
```

---

## License

[license placeholder]
