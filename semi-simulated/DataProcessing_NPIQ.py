import pandas as pd
import numpy as np
import os


def data_processing(csv_file):
    """
    Load and prepare data for model training.

    Compatible with dataset_saba.csv and semi_simulated_data_npiq.csv.

    Column mapping vs. original paper code:
        Paper column   →  This dataset column
        'Subject ID'   →  'ID'
        'DIAGNOSIS'    →  'DX1'
        'NPI-Q'        →  'NPI-Q Total Score'  (range 0-20, higher = worse)
        ROI columns    →  R4, R11, ..., R207  (145 columns, same names)

    ROI columns are identified by name (startswith 'R' and all remaining
    chars are digits), so the function works regardless of extra metadata
    columns present in the file.

    Normalisation: raw ROI volumes are normalised by dividing each ROI
    by the subject's total ROI volume sum (matching the paper's method).
    If the data is already normalised (rows sum to ~1), the step is skipped.

    Parameters
    ----------
    csv_file : str
        Path to CSV. Must contain ROI columns (R4, R11, ...),
        'NPI-Q Total Score', and 'ID'.

    Returns
    -------
    X           : np.ndarray, shape (n_subjects, 145)
    y           : np.ndarray, shape (n_subjects, 1)
    Predictors  : list of ROI column names
    input_shape : int  (145)
    """
    data = pd.read_csv(csv_file)
    data = data.copy()   # defragment to avoid PerformanceWarning

    # Identify ROI columns: starts with 'R' and all remaining chars are digits
    roi_cols = [c for c in data.columns if c.startswith('R') and c[1:].isdigit()]

    # Drop rows with missing NPI-Q
    data = data.dropna(subset=['NPI-Q Total Score']).reset_index(drop=True)

    # Normalise by total ROI volume only if not already normalised
    row_sums = data[roi_cols].sum(axis=1)
    if row_sums.max() > 2.0:   # raw volumes are in the thousands
        data['Sum'] = row_sums
        data[roi_cols] = data[roi_cols].div(data['Sum'], axis=0)
        data = data.drop(columns=['Sum'])

    X = data[roi_cols].values                      # (n_subjects, 145)
    y = data['NPI-Q Total Score'].values
    y = np.reshape(y, (-1, 1))                     # (n_subjects, 1)

    Predictors  = roi_cols
    input_shape = X.shape[1]

    return X, y, Predictors, input_shape


# ── Quick test when run directly ──────────────────────────────────────────────
if __name__ == '__main__':
    csv_file = 'semi_simulated_data_npiq.csv'
    X, y, Predictors, input_shape = data_processing(csv_file)

    print(f'X shape      : {X.shape}')
    print(f'y shape      : {y.shape}')
    print(f'input_shape  : {input_shape}')
    print(f'NPI-Q range  : {y.min():.0f} – {y.max():.0f}')
    print(f'Any NaN in X : {np.isnan(X).any()}')
    print(f'Any NaN in y : {np.isnan(y).any()}')
    print(f'First predictor : {Predictors[0]}')
    print(f'Last predictor  : {Predictors[-1]}')
