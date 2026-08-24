import numpy as np
import nibabel as nib
import pandas as pd
import os


def create_nifti(muse_csv_path, nifti_template_path, data):
    """
    Generate a NIfTI image with data values (SHAP values / correlations)
    mapped to brain ROIs.

    Parameters
    ----------
    muse_csv_path       : str
        Path to MUSE_ROI_LABELS.csv. Accepts either 'Index' or 'ROI_Index'
        as the ROI index column name — handles both variants automatically.
    nifti_template_path : str
        Path to the MUSE atlas NIfTI file (.nii or .nii.gz) where each
        voxel's integer value equals its ROI index.
    data                : DataFrame
        Must contain 'ROI_Index' and 'ROI_value' columns.

    Returns
    -------
    nib.Nifti1Image
    """
    muse_roi = pd.read_csv(muse_csv_path)

    # Handle both 'Index' (MUSE_ROI_LABELS.csv) and 'ROI_Index' column names
    # Rename only the CSV side — 'data' already has 'ROI_Index'
    if 'Index' in muse_roi.columns and 'ROI_Index' not in muse_roi.columns:
        muse_roi = muse_roi.rename(columns={'Index': 'ROI_Index'})

    # Merge on ROI_Index — keep only the columns needed for voxel mapping
    merged_muse = pd.merge(
        muse_roi[['ROI_Index']],           # only the index column from the CSV
        data[['ROI_Index', 'ROI_value']],  # index + value from the results
        on='ROI_Index'
    )
    roi_to_value = dict(zip(merged_muse['ROI_Index'], merged_muse['ROI_value']))

    template_nifti = nib.load(nifti_template_path)
    template_data  = np.round(template_nifti.get_fdata())
    roi_image      = np.zeros_like(template_data)

    for roi_val, shap_val in roi_to_value.items():
        voxel_indices = np.argwhere(template_data == roi_val)
        for x, y, z in voxel_indices:
            roi_image[x, y, z] = shap_val

    roi_nifti = nib.Nifti1Image(roi_image, affine=template_nifti.affine,
                                 header=template_nifti.header)
    return roi_nifti
