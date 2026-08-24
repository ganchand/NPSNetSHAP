# Semi-Simulated Data: NPSNetSHAP Framework Validation

This subproject generates semi-simulated datasets from real cognitively normal (CN) subjects and validates the NPSNetSHAP explainability framework by recovering known ground-truth perturbation patterns.

## Three Network Architecture Options

| Option | Description | Script |
|--------|-------------|--------|
| **Option 1** | Extended perturbation ranges covering the full 0–20 NPI-Q range | `SemiSimulatedDataGeneration_NPIQ_Option1.py` |
| **Option 2** | Conservative CN perturbation + real MCI/AD subjects appended directly | `SemiSimulatedDataGeneration_NPIQ_Option2.py` |
| **Option 3** | Balanced resampling from CN with NPI-Q = 0 to a fixed target size | `SemiSimulatedDataGeneration_NPIQ_Option3.py` |

Each option has a corresponding NPSNetSHAP training script (`Run_NPSNetSHAP_NPIQ_Option{1,2,3}.py`) and a plotting script (`Plot_Predictions_NPIQ_Option{1,2,3}.py`).

## Pipeline

```
Step 1: Generate semi-simulated data
    python SemiSimulatedDataGeneration_NPIQ_Option1.py

Step 2: Train DNN, compute SHAP values
    python Run_NPSNetSHAP_NPIQ_Option1.py

Step 3: Plot actual vs predicted NPI-Q
    python Plot_Predictions_NPIQ_Option1.py
```

Replace `Option1` with `Option2` or `Option3` to run the other architectures.

### Conventional ML Baselines

```
python models/LR_Model_NPIQ.py     # Lasso regression
python models/RR_Model_NPIQ.py     # Ridge regression
python models/SVR_Model_NPIQ.py    # Support vector regression
```

These train on the default semi-simulated dataset and report 10-fold cross-validated Spearman correlations.

## Input

- `dataset_saba.csv` — Source dataset containing CN subjects with MUSE-atlas regional brain volumes and NPI-Q scores.

## Outputs

All outputs are written to `outputs/`:

- `NPSNetSHAP_NPIQ_Option{1,2,3}_predictions.csv` — Cross-validated predictions
- `NPSNetSHAP_NPIQ_Option{1,2,3}_predictions_realdata.csv` — Predictions on the original data
- `NPSNetSHAP_NPIQ_Option{1,2,3}_shap_values_all_folds.csv` — SHAP values per fold
- `NPSNetSHAP_NPIQ_Option{1,2,3}_fold_results.csv` — Per-fold performance metrics
- `scatter_NPIQ_two_panels_option{1,2,3}.png` — Prediction scatter plots

## Requirements

See `requirements.txt` in the repository root.
