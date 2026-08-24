import numpy as np
import pandas as pd
import os
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

os.makedirs('outputs', exist_ok=True)

N_ROUNDS = 13
BASE_SEED = 100

# ── Load & prepare CN data ────────────────────────────────────────────────────
data     = pd.read_csv('dataset_saba.csv')
roi_cols = [c for c in data.columns if c.startswith('R') and c[1:].isdigit()]

cn = data[data['DX1'].isin(['CN', 'Cognitively normal'])].copy()
cn = cn.dropna(subset=['NPI-Q Total Score']).reset_index(drop=True)
print(f'CN subjects with NPI-Q : {len(cn)}')

cn = cn[roi_cols + ['NPI-Q Total Score', 'ID']]
cn['Sum']    = cn[roi_cols].sum(axis=1)
cn[roi_cols] = cn[roi_cols].div(cn['Sum'], axis=0)
cn           = cn.drop(columns=['Sum'])

# ── Top-10 ROIs most negatively correlated with NPI-Q ────────────────────────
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

# ── NPI-Q bands ───────────────────────────────────────────────────────────────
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

# ── OPTION 1: Extended perturbation ranges to cover full 0–20 NPI-Q range ────
# Band NPI-Q=0  → push into 1–20 with graded ROI atrophy
# Band NPI-Q=1-2 → push into 3–15
# Band NPI-Q≥3  → push into 4–20
SECONDARY_0 = [
    (4,  6,  -0.10, -0.20),
    (7,  9,  -0.20, -0.40),
    (10, 12, -0.35, -0.60),
    (13, 15, -0.50, -0.75),
    (16, 18, -0.65, -0.88),
    (19, 20, -0.75, -0.95),
]
SECONDARY_1_2 = [
    (5,  7,  -0.10, -0.25),
    (8,  10, -0.20, -0.45),
    (11, 15, -0.35, -0.60),
]
SECONDARY_3P = [
    (8,  12, -0.15, -0.35),
    (13, 20, -0.30, -0.60),
]

all_frames = [cn.copy()]

for r in range(N_ROUNDS):
    s0, s1, s2 = BASE_SEED + r*3, BASE_SEED + r*3 + 1, BASE_SEED + r*3 + 2

    r0   = perturb_band(df_0,   -0.05, -0.95, 1,  21, SECONDARY_0,   20, s0)
    r1_2 = perturb_band(df_1_2, -0.05, -0.60, 2,  14, SECONDARY_1_2, 20, s1)
    r3p  = perturb_band(df_3p,  -0.05, -0.60, 1,  18, SECONDARY_3P,  20, s2)

    all_frames.append(pd.concat([r0, r1_2, r3p], ignore_index=True))
    print(f'Round {r+1:2d}/{N_ROUNDS} complete')

sim_df = pd.concat(all_frames, ignore_index=True)
print(f'\nFinal dataset shape : {sim_df.shape}')
print(f'NPI-Q mean={sim_df["NPI-Q Total Score"].mean():.1f}  '
      f'median={sim_df["NPI-Q Total Score"].median():.0f}  '
      f'max={sim_df["NPI-Q Total Score"].max():.0f}')
print('\nNPI-Q distribution:')
print(sim_df['NPI-Q Total Score'].value_counts().sort_index())

sim_df.to_csv('semi_simulated_data_npiq_option1.csv', index=False)
print('\nSaved → semi_simulated_data_npiq_option1.csv')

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
    kind='bar', ax=axes[2], title=f'Option 1 — Extended range (n={len(sim_df)})', color='darkorange')
axes[2].set_xlabel('NPI-Q Total Score'); axes[2].set_ylabel('Count')
plt.tight_layout()
plt.savefig('outputs/npiq_distribution_option1.png', dpi=150)
print('Saved → outputs/npiq_distribution_option1.png')
