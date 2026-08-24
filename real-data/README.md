# Real Data: NPSNetSHAP Analysis of NPI-Q and Brain Structure

This subproject applies the NPSNetSHAP framework to real clinical data. It trains a deep neural network to predict NPI-Q scores from regional brain volumes, generates individualized SHAP explanations, and correlates them with CDR-SB clinical severity.

## Setup

1. Place your dataset as `data/dataset.csv`.
2. Validate the file:

```
python prepare_data.py
```

### Required CSV Columns

| Column | Description |
|--------|-------------|
| `ID` | Unique subject identifier |
| `DX1` | Diagnostic label (`CN`, `MCI`, `EMCI`, `LMCI`, `AD`, etc.) |
| `NPI-Q Total Score` | NPI-Q total severity score |
| `CDRSB` | CDR Sum of Boxes score |
| `R4`, `R11`, ..., `R207` | 145 MUSE-atlas regional brain volumes |

## Pipeline

```
Step 1: Validate data
    python prepare_data.py

Step 2: Train DNN, compute SHAP values
    python Run_NPSNetSHAP_NPIQ.py

Step 3: Correlate SHAP values with CDR-SB
    python CDRSB_SHAP_Correlations_NPIQ.py

Step 4: Plot actual vs predicted NPI-Q
    python Plot_Predictions_NPIQ.py
```

## Outputs

All outputs are written to `outputs/`:

- `NPSNetSHAP_NPIQ_predictions.csv` — Cross-validated predictions
- `NPSNetSHAP_NPIQ_predictions_realdata.csv` — Full-sample predictions
- `NPSNetSHAP_NPIQ_shap_values_all_folds.csv` — SHAP values across folds
- `NPSNetSHAP_NPIQ_fold_results.csv` — Per-fold performance metrics
- `NPIQ_SHAP values of ROIs belonging to {CN,MCI,AD,All} category.csv` — Group-level SHAP summaries
- `scatter_NPIQ_two_panels.png` — Prediction scatter plots

## NIfTI Brain Maps (Optional)

`CDRSB_SHAP_Correlations_NPIQ.py` can generate NIfTI brain maps if a MUSE atlas template is available. Set the `nifti_template_path` variable in the script to point to your `roi_map.nii` file.

## Requirements

See `requirements.txt` in the repository root.
