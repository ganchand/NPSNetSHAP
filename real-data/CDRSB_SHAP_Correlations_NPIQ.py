import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import nibabel as nib
from statsmodels.stats.multitest import multipletests

from Create_Nifti_Figures import create_nifti

# ── Column mapping vs. original paper code ────────────────────────────────────
# NPI-Q Total Score is already available in dataset_saba.csv and was merged into the
# SHAP output CSVs by Run_NPSNetSHAP_NPIQ.py — no manual filling needed.


def calculate_spearman_corr_pval(df, target_column):
    """Calculates Spearman's correlation and p-value for all ROI columns
    with the target column (NPI-Q Total Score)."""

    rows = []
    for column in df.columns:
        if column != target_column:
            corr, pval = spearmanr(df[target_column], df[column])
            rows.append({'Column': column, 'Correlation': corr, 'P-value': pval})

    # BUG FIX (from revised code): original used result.append() which is
    # removed in pandas >= 2.0; fixed with list-of-dicts approach
    result = pd.DataFrame(rows, columns=['Column', 'Correlation', 'P-value'])
    return result


def add_roi_names(result_df, muse_labels):
    """
    Merge human-readable ROI names from MUSE_ROI_LABELS.csv into a
    correlation result DataFrame.

    Parameters
    ----------
    result_df   : DataFrame with columns ['Column', 'Correlation', 'P-value',
                  'ROI_Index', 'ROI_value']
    muse_labels : DataFrame loaded from MUSE_ROI_LABELS.csv with columns
                  ['Index', 'Name', 'Tissue_Type', 'Hemisphere', 'Brain?']

    Returns
    -------
    DataFrame with additional columns: ROI_Name, Tissue_Type, Hemisphere, Brain
    Column order: Column, ROI_Index, ROI_Name, Tissue_Type, Hemisphere, Brain,
                  Correlation, P-value, ROI_value
    """
    labels = muse_labels.rename(columns={
        'Index':       'ROI_Index',
        'Name':        'ROI_Name',
        'Tissue_Type': 'Tissue_Type',
        'Hemisphere':  'Hemisphere',
        'Brain?':      'Brain',
    })

    merged = result_df.merge(
        labels[['ROI_Index', 'ROI_Name', 'Tissue_Type', 'Hemisphere', 'Brain']],
        on='ROI_Index',
        how='left'
    )

    col_order = ['Column', 'ROI_Index', 'ROI_Name', 'Tissue_Type', 'Hemisphere',
                 'Brain', 'Correlation', 'P-value', 'ROI_value']
    return merged[col_order]


# ── Load MUSE ROI label file ──────────────────────────────────────────────────
muse_labels = pd.read_csv('MUSE_ROI_LABELS.csv')
print(f'Loaded MUSE_ROI_LABELS.csv — {len(muse_labels)} ROI entries')

# ── Load SHAP files saved by Run_NPSNetSHAP_Model.py ────────────────────────────
# Format: NPI-Q Total Score, ROI1, ROI2, ..., ROIlast
# NPI-Q Total Score column is already filled with real scores from dataset_saba.csv
cn_AvgSHAP_CDR_brainage  = pd.read_csv('outputs/NPIQ_SHAP values of ROIs belonging to CN category.csv')
mci_AvgSHAP_CDR_brainage = pd.read_csv('outputs/NPIQ_SHAP values of ROIs belonging to MCI category.csv')
ad_AvgSHAP_CDR_brainage  = pd.read_csv('outputs/NPIQ_SHAP values of ROIs belonging to AD category.csv')
all_avg                  = pd.read_csv('outputs/NPIQ_SHAP values of ROIs belonging to All diagnositic categories.csv')

# Drop rows with missing NPI-Q before correlation analysis
for name, df in [('CN',  cn_AvgSHAP_CDR_brainage),
                 ('MCI', mci_AvgSHAP_CDR_brainage),
                 ('AD',  ad_AvgSHAP_CDR_brainage),
                 ('ALL', all_avg)]:
    missing = df['NPI-Q Total Score'].isna().sum()
    if missing > 0:
        print(f'Warning: {missing} subjects with missing NPI-Q dropped from {name} group.')

cn_AvgSHAP_CDR_brainage  = cn_AvgSHAP_CDR_brainage.dropna(subset=['NPI-Q Total Score'])
mci_AvgSHAP_CDR_brainage = mci_AvgSHAP_CDR_brainage.dropna(subset=['NPI-Q Total Score'])
ad_AvgSHAP_CDR_brainage  = ad_AvgSHAP_CDR_brainage.dropna(subset=['NPI-Q Total Score'])
all_avg                  = all_avg.dropna(subset=['NPI-Q Total Score'])

target_column = 'NPI-Q Total Score'

cn_result  = calculate_spearman_corr_pval(cn_AvgSHAP_CDR_brainage,  target_column)
mci_result = calculate_spearman_corr_pval(mci_AvgSHAP_CDR_brainage, target_column)
ad_result  = calculate_spearman_corr_pval(ad_AvgSHAP_CDR_brainage,  target_column)
all_result = calculate_spearman_corr_pval(all_avg,                   target_column)

# Filter to significant results only (p < 0.05)
cn_result  = cn_result[cn_result['P-value']   < 0.05]
mci_result = mci_result[mci_result['P-value'] < 0.05]
ad_result  = ad_result[ad_result['P-value']   < 0.05]
all_result = all_result[all_result['P-value'] < 0.05]

# Add ROI_Index and ROI_value columns for NIfTI figure generation and name lookup
# ROI column names are like R4, R11, ... → strip 'R' to get integer index
for res in [cn_result, mci_result, ad_result, all_result]:
    res['ROI_Index'] = res['Column'].str.replace('R', '', regex=False).astype(int)
    res['ROI_value'] = res['Correlation'].copy()

# ── Add human-readable ROI names from MUSE_ROI_LABELS.csv ────────────────────
cn_result  = add_roi_names(cn_result,  muse_labels)
mci_result = add_roi_names(mci_result, muse_labels)
ad_result  = add_roi_names(ad_result,  muse_labels)
all_result = add_roi_names(all_result, muse_labels)

# Print results sorted by correlation (descending)
print('CN')
print(cn_result.sort_values(by='Correlation', ascending=False)
               [['ROI_Name', 'Hemisphere', 'Correlation', 'P-value']].to_string(index=False))
print('\n')

print('MCI')
print(mci_result.sort_values(by='Correlation', ascending=False)
                [['ROI_Name', 'Hemisphere', 'Correlation', 'P-value']].to_string(index=False))
print('\n')

print('AD')
print(ad_result.sort_values(by='Correlation', ascending=False)
               [['ROI_Name', 'Hemisphere', 'Correlation', 'P-value']].to_string(index=False))
print('\n')

print('ALL')
print(all_result.sort_values(by='Correlation', ascending=False)
                [['ROI_Name', 'Hemisphere', 'Correlation', 'P-value']].to_string(index=False))
print('\n')

# ── Save correlation results (with ROI names) ─────────────────────────────────
os.makedirs('outputs', exist_ok=True)
cn_result.sort_values( by='Correlation', ascending=False).to_csv('outputs/NPIQ_CDRSB_correlations_CN.csv',  index=False)
mci_result.sort_values(by='Correlation', ascending=False).to_csv('outputs/NPIQ_CDRSB_correlations_MCI.csv', index=False)
ad_result.sort_values( by='Correlation', ascending=False).to_csv('outputs/NPIQ_CDRSB_correlations_AD.csv',  index=False)
all_result.sort_values(by='Correlation', ascending=False).to_csv('outputs/NPIQ_CDRSB_correlations_ALL.csv', index=False)
print('Saved correlation CSVs with ROI names → outputs/NPIQ_CDRSB_correlations_*.csv')

# ── Create NIfTI figures (optional) ──────────────────────────────────────────
# Requires the MUSE atlas NIfTI template (voxel value = ROI index).
# This step is skipped automatically if the template file is not accessible
# (e.g. when running on a local machine instead of the Linux server).
muse_csv_path       = 'MUSE_ROI_LABELS.csv'
nifti_template_path = '/datastore1/chandgrp/NamHLe_projects/3_reference/roi_map.nii'

try:
    cn_cdrsb_nifti  = create_nifti(muse_csv_path, nifti_template_path, cn_result)
    mci_cdrsb_nifti = create_nifti(muse_csv_path, nifti_template_path, mci_result)
    ad_cdrsb_nifti  = create_nifti(muse_csv_path, nifti_template_path, ad_result)
    all_cdrsb_nifti = create_nifti(muse_csv_path, nifti_template_path, all_result)

    # BUG FIX (from revised code): original returned nifti objects but never saved them
    nib.save(cn_cdrsb_nifti,  'outputs/NPIQ_CDRSB_SHAP_brain_CN.nii.gz')
    nib.save(mci_cdrsb_nifti, 'outputs/NPIQ_CDRSB_SHAP_brain_MCI.nii.gz')
    nib.save(ad_cdrsb_nifti,  'outputs/NPIQ_CDRSB_SHAP_brain_AD.nii.gz')
    nib.save(all_cdrsb_nifti, 'outputs/NPIQ_CDRSB_SHAP_brain_ALL.nii.gz')
    print('Saved NIfTI brain images → outputs/NPIQ_CDRSB_SHAP_brain_*.nii.gz')
    print('Open with FSLeyes or ITK-SNAP, overlay on MNI152 template.')

except Exception as e:
    print(f'Skipping NIfTI figure generation: {e}')
    print('To generate brain images, run this script on the Linux server where '
          'the NIfTI template is accessible.')
