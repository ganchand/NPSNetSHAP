import numpy as np
import pandas as pd
import os
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

os.makedirs('outputs', exist_ok=True)

N_ROUNDS = 13
BASE_SEED = 100

# ── Load data ─────────────────────────────────────────────────────────────────
data     = pd.read_csv('dataset_saba.csv')
roi_cols = [c for c in data.columns if c.startswith('R') and c[1:].isdigit()]

# ── OPTION 2: Include real MCI/AD subjects directly ───────────────────────────
# CN subjects → semi-simulated perturbation rounds (same as before)
# MCI + AD subjects → added directly with their real ROI volumes + NPI-Q scores

cn = data[data['DX1'].isin(['CN', 'Cognitively normal'])].copy()
cn = cn.dropna(subset=['NPI-Q Total Score']).reset_index(drop=True)
cn = cn[roi_cols + ['NPI-Q Total Score', 'ID']]
cn['Sum']    = cn[roi_cols].sum(axis=1)
cn[roi_cols] = cn[roi_cols].div(cn['Sum'], axis=0)
cn           = cn.drop(columns=['Sum'])

real_mci_ad = data[data['DX1'].isin(['MCI', 'EMCI', 'LMCI', 'AD', 'AD Dementia'])].copy()
real_mci_ad = real_mci_ad.dropna(subset=['NPI-Q Total Score']).reset_index(drop=True)
real_mci_ad = real_mci_ad[roi_cols + ['NPI-Q Total Score', 'ID']]
real_mci_ad['Sum']    = real_mci_ad[roi_cols].sum(axis=1)
real_mci_ad[roi_cols] = real_mci_ad[roi_cols].div(real_mci_ad['Sum'], axis=0)
real_mci_ad           = real_mci_ad.drop(columns=['Sum'])

print(f'CN subjects with NPI-Q   : {len(cn)}')
print(f'MCI/AD subjects with NPI-Q: {len(real_mci_ad)}')

# ── Top-10 ROIs most negatively correlated with NPI-Q (from CN only) ─────────
corr_list, p_val_list = [], []
for col in roi_cols:
    corr, p_val = spearmanr(cn['NPI-Q Total Score'], cn[col], nan_policy='omit')
    corr_list.append(corr)
    p_val_list.append(p_val)

fdr_p   = multipletests(p_val_list, method='fdr_bh')[1]
corr_df = pd.DataFrame({'Column': roi_cols, 'Correlation': corr_list})
corr_df = corr_df.sort_values('Correlation', ascending=True)
columns_to_change = corr_df['Column'].iloc[:10].tolist() + ['NPI-Q Total Score']
print(f'Top-10 ROIs to perturb : {columns_to_change[:-1]}')

# ── NPI-Q bands (CN only for perturbation) ────────────────────────────────────
df_0   = cn[cn['NPI-Q Total Score'] == 0].reset_index(drop=True)
df_1_2 = cn[cn['NPI-Q Total Score'].isin([1, 2])].reset_index(drop=True)
df_3p  = cn[cn['NPI-Q Total Score'] >= 3].reset_index(drop=True)
print(f'Band NPI-Q=0   : {len(df_0)} subjects')
print(f'Band NPI-Q=1-2 : {len(df_1_2)} subjects')
print(f'Band NPI-Q≥3   : {len(df_3p)} subjects')

# ── Helpers ───────────────────────────────────────────────────────────────────
def neg_uniform(rng, lo, hi, size):
    a, b = sorted([abs(lo), abs(hi)])
    return -rng.uniform(a, b, size=size)

def perturb_band(df, vol_lo, vol_hi, npiq_lo_add, npiq_hi_add,
                 secondary_rules, npiq_clip_max, seed):
    rng = np.random.default_rng(seed)
    out = df.copy()

    vol_change = neg_uniform(rng, vol_lo, vol_hi, size=(len(out),))
    npiq_add   = rng.integers(npiq_lo_add, npiq_hi_add, size=(len(out),)).astype(float)

    for col in columns_to_change:
        if col == 'NPI-Q Total Score':
            out[col] = (out[col] + npiq_add).clip(0, npiq_clip_max)
        else:
            out[col] = out[col] * (1 + vol_change)

    for col in columns_to_change:
        if col == 'NPI-Q Total Score':
            continue
        for npiq_lo_s, npiq_hi_s, v_lo_s, v_hi_s in secondary_rules:
            idx = out[(out['NPI-Q Total Score'] >= npiq_lo_s) &
                      (out['NPI-Q Total Score'] <= npiq_hi_s)].index
            if len(idx) > 0:
                change = neg_uniform(rng, v_lo_s, v_hi_s, size=(len(idx),))
                out.iloc[idx, out.columns.get_loc(col)] *= (1 + change)
    return out

# Same conservative CN perturbation ranges as before
SECONDARY_0 = [
    (4, 5, -0.10, -0.20),
    (6, 7, -0.20, -0.35),
]
SECONDARY_1_2 = [
    (5, 6, -0.10, -0.20),
    (7, 7, -0.20, -0.30),
]

# Semi-simulated CN rounds
all_frames = [cn.copy()]

for r in range(N_ROUNDS):
    s0, s1, s2 = BASE_SEED + r*3, BASE_SEED + r*3 + 1, BASE_SEED + r*3 + 2

    r0   = perturb_band(df_0,   -0.05, -0.40, 1, 8, SECONDARY_0,   7,  s0)
    r1_2 = perturb_band(df_1_2, -0.05, -0.25, 2, 6, SECONDARY_1_2, 8,  s1)
    r3p  = perturb_band(df_3p,  -0.05, -0.15, 1, 4, [],            12, s2)

    all_frames.append(pd.concat([r0, r1_2, r3p], ignore_index=True))
    print(f'Round {r+1:2d}/{N_ROUNDS} complete')

# Append real MCI/AD subjects
all_frames.append(real_mci_ad)

sim_df = pd.concat(all_frames, ignore_index=True)
print(f'\nFinal dataset shape : {sim_df.shape}')
print(f'NPI-Q mean={sim_df["NPI-Q Total Score"].mean():.1f}  '
      f'median={sim_df["NPI-Q Total Score"].median():.0f}  '
      f'max={sim_df["NPI-Q Total Score"].max():.0f}')
print('\nNPI-Q distribution:')
print(sim_df['NPI-Q Total Score'].value_counts().sort_index())

sim_df.to_csv('semi_simulated_data_npiq_option2.csv', index=False)
print('\nSaved → semi_simulated_data_npiq_option2.csv')

# ── Distribution plot ─────────────────────────────────────────────────────────
real_all = pd.read_csv('dataset_saba.csv').dropna(subset=['NPI-Q Total Score'])
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
real_all['NPI-Q Total Score'].value_counts().sort_index().plot(
    kind='bar', ax=axes[0], title='Real data — all groups', color='steelblue')
axes[0].set_xlabel('NPI-Q Total Score'); axes[0].set_ylabel('Count')
cn['NPI-Q Total Score'].value_counts().sort_index().plot(
    kind='bar', ax=axes[1], title='Original CN (n=161)', color='steelblue')
axes[1].set_xlabel('NPI-Q Total Score'); axes[1].set_ylabel('Count')
sim_df['NPI-Q Total Score'].value_counts().sort_index().plot(
    kind='bar', ax=axes[2], title=f'Option 2 — Semi-sim + Real MCI/AD (n={len(sim_df)})', color='darkorange')
axes[2].set_xlabel('NPI-Q Total Score'); axes[2].set_ylabel('Count')
plt.tight_layout()
plt.savefig('outputs/npiq_distribution_option2.png', dpi=150)
print('Saved → outputs/npiq_distribution_option2.png')
