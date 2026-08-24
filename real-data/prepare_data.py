"""
Prepare your dataset for the NPSNetSHAP pipeline.

Your CSV file must contain the following columns:
    - ID                : unique subject identifier
    - DX1               : diagnostic label (e.g. 'CN', 'MCI', 'EMCI', 'LMCI', 'AD')
    - NPI-Q Total Score : NPI-Q total severity score (integer, 0–36)
    - CDRSB             : CDR Sum of Boxes score
    - R4, R11, ..., R207: 145 MUSE-atlas regional brain volumes

Place your CSV as  data/dataset.csv  then run:

    python prepare_data.py

The script validates the file and prints a summary.
"""

import os
import sys
import pandas as pd
import numpy as np

DATA_PATH = 'data/dataset.csv'

REQUIRED_COLS = ['ID', 'DX1', 'NPI-Q Total Score', 'CDRSB']

EXPECTED_DX = {'CN', 'Cognitively normal',
               'MCI', 'EMCI', 'LMCI',
               'AD', 'AD Dementia'}


def validate(path):
    if not os.path.exists(path):
        print(f'ERROR: {path} not found.')
        print(f'Place your dataset at {path} and rerun.')
        sys.exit(1)

    df = pd.read_csv(path)

    # Check required columns
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        print(f'ERROR: missing columns: {missing}')
        sys.exit(1)

    # Check ROI columns
    roi_cols = [c for c in df.columns if c.startswith('R') and c[1:].isdigit()]
    if len(roi_cols) < 100:
        print(f'WARNING: only {len(roi_cols)} ROI columns found (expected ~145).')

    # Check diagnosis labels
    dx_vals = set(df['DX1'].dropna().unique())
    unknown = dx_vals - EXPECTED_DX
    if unknown:
        print(f'WARNING: unexpected DX1 values: {unknown}')
        print(f'  Expected: {EXPECTED_DX}')

    # Summary
    print(f'Dataset           : {path}')
    print(f'Subjects          : {len(df)}')
    print(f'ROI columns       : {len(roi_cols)}')
    print(f'Diagnosis groups  : {df["DX1"].value_counts().to_dict()}')
    print(f'NPI-Q range       : {df["NPI-Q Total Score"].min():.0f} – {df["NPI-Q Total Score"].max():.0f}')
    print(f'NPI-Q missing     : {df["NPI-Q Total Score"].isna().sum()}')
    print(f'CDR-SB range      : {df["CDRSB"].min():.1f} – {df["CDRSB"].max():.1f}')
    print(f'CDR-SB missing    : {df["CDRSB"].isna().sum()}')
    print()
    print('✓ Dataset is ready. Next steps:')
    print('  1. python Run_NPSNetSHAP_NPIQ.py')
    print('  2. python CDRSB_SHAP_Correlations_NPIQ.py')
    print('  3. python Plot_Predictions_NPIQ.py')


if __name__ == '__main__':
    validate(DATA_PATH)
