import numpy as np
import pandas as pd
import os
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

os.makedirs('outputs', exist_ok=True)

TARGET_N = 2000
BASE_SEED = 100

# ── Load & prepare CN data ────────────────────────────────────────────────────
data     = pd.read_csv('dataset_saba.csv')
roi_cols = [c for c in data.columns if c.startswith('R') and c[1:].isdigit()]

cn = data[data['DX1'].isin(['CN', 'Cognitively normal'])].copy()
cn = cn.dropna(subset=['NPI-Q Total Score']).reset_index(drop=True)
cn = cn[roi_cols + ['NPI-Q Total Score', 'ID']]
cn['Sum']    = cn[roi_cols].sum(axis=1)
cn[roi_cols] = cn[roi_cols].div(cn['Sum'], axis=0)
cn           = cn.drop(columns=['Sum'])
print(f'CN subjects with NPI-Q : {len(cn)}')

# CN subjects at NPI-Q=0 are the source for generating higher scores
cn0 = cn[cn['NPI-Q Total Score'] == 0].reset_index(drop=True)
print(f'CN NPI-Q=0 source pool  : {len(cn0)}')

# ── Top-10 ROIs most negatively correlated with NPI-Q ────────────────────────
corr_list, p_val_list = [], []
for col in roi_cols:
    corr, p_val = spearmanr(cn['NPI-Q Total Score'], cn[col], nan_policy='omit')
    corr_list.append(corr)
    p_val_list.append(p_val)

fdr_p   = multipletests(p_val_list, method='fdr_bh')[1]
corr_df = pd.DataFrame({'Column': roi_cols, 'Correlation': corr_list})
corr_df = corr_df.sort_values('Correlation', ascending=True)
columns_to_change = corr_df['Column'].iloc[:10].tolist()
print(f'Top-10 ROIs to perturb : {columns_to_change}')

# ── Target counts matching real data distribution ─────────────────────────────
real_all = data.dropna(subset=['NPI-Q Total Score'])
vc       = real_all['NPI-Q Total Score'].value_counts().sort_index()
prop     = vc / len(real_all)
target_counts = (prop * TARGET_N).round().astype(int)

# Fix rounding so total == TARGET_N exactly
diff = TARGET_N - target_counts.sum()
target_counts.iloc[0] += diff   # add/remove from NPI-Q=0 bucket
print(f'\nTarget counts (total={target_counts.sum()}):')
print(target_counts)

# ── ROI atrophy per NPI-Q score (graded, matching biology) ───────────────────
# At NPI-Q=0 → no atrophy; at NPI-Q=20 → ~95% atrophy
# Intermediate values interpolated linearly in log space
def atrophy_range(npiq_score):
    """Returns (vol_shrink_lo, vol_shrink_hi) for a given NPI-Q target score.
    Returns negative fractions (multiply ROI by 1 + shrink).
    """
    if npiq_score == 0:
        return (0.0, 0.0)
    # Linear interpolation: NPI-Q 1 → ~2-5% shrink; NPI-Q 20 → ~80-95% shrink
    lo = np.interp(npiq_score, [1, 20], [0.02, 0.80])
    hi = np.interp(npiq_score, [1, 20], [0.05, 0.95])
    return (-lo, -hi)

# ── Generate subjects for each target NPI-Q score ────────────────────────────
all_frames = []

for npiq_target, n_needed in target_counts.items():
    npiq_target = int(npiq_target)
    n_needed    = int(n_needed)
    if n_needed == 0:
        continue

    rng = np.random.default_rng(BASE_SEED + npiq_target * 17)

    if npiq_target == 0:
        # Resample from existing CN NPI-Q=0 subjects with replacement
        idx   = rng.choice(len(cn0), size=n_needed, replace=True)
        batch = cn0.iloc[idx].copy().reset_index(drop=True)
        batch['NPI-Q Total Score'] = 0.0

    else:
        # Sample n_needed subjects from cn0 pool (with replacement)
        idx   = rng.choice(len(cn0), size=n_needed, replace=True)
        batch = cn0.iloc[idx].copy().reset_index(drop=True)

        # Set NPI-Q label to target score
        batch['NPI-Q Total Score'] = float(npiq_target)

        # Apply graded ROI atrophy
        lo, hi = atrophy_range(npiq_target)
        if lo != 0.0:
            shrink = rng.uniform(abs(lo), abs(hi), size=n_needed)
            for col in columns_to_change:
                batch[col] = batch[col] * (1.0 - shrink)

    all_frames.append(batch)
    print(f'  NPI-Q={npiq_target:2d}: generated {n_needed} subjects  '
          f'(atrophy range: {atrophy_range(npiq_target)})')

# ── Combine & save ────────────────────────────────────────────────────────────
sim_df = pd.concat(all_frames, ignore_index=True)
sim_df = sim_df.sample(frac=1, random_state=BASE_SEED).reset_index(drop=True)  # shuffle

print(f'\nFinal dataset shape : {sim_df.shape}')
print(f'NPI-Q mean={sim_df["NPI-Q Total Score"].mean():.2f}  '
      f'median={sim_df["NPI-Q Total Score"].median():.0f}  '
      f'std={sim_df["NPI-Q Total Score"].std():.2f}  '
      f'max={sim_df["NPI-Q Total Score"].max():.0f}')
print('\nNPI-Q distribution (simulated vs real proportions):')
sim_vc   = sim_df['NPI-Q Total Score'].value_counts().sort_index()
cmp_df   = pd.DataFrame({
    'Real_count': vc,
    'Real_pct':   (prop * 100).round(1),
    'Sim_count':  sim_vc,
    'Sim_pct':    (sim_vc / len(sim_df) * 100).round(1),
}).fillna(0)
print(cmp_df.to_string())

sim_df.to_csv('semi_simulated_data_npiq_option3.csv', index=False)
print('\nSaved → semi_simulated_data_npiq_option3.csv')

# ── Distribution comparison plot ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

x     = sorted(set(list(vc.index) + list(sim_vc.index)))
width = 0.35
xs    = np.arange(len(x))

real_vals = [prop.get(v, 0) * 100 for v in x]
sim_vals  = [(sim_vc.get(v, 0) / len(sim_df)) * 100 for v in x]

axes[0].bar(xs - width/2, real_vals, width, label='Real data', color='steelblue', alpha=0.8)
axes[0].bar(xs + width/2, sim_vals,  width, label='Semi-simulated', color='darkorange', alpha=0.8)
axes[0].set_xticks(xs)
axes[0].set_xticklabels([str(int(v)) for v in x], fontsize=8)
axes[0].set_xlabel('NPI-Q Total Score')
axes[0].set_ylabel('Percentage (%)')
axes[0].set_title('Distribution comparison\n(Real vs Option 3 Semi-Simulated)')
axes[0].legend()
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

axes[1].bar(xs, sim_vals, color='darkorange', alpha=0.8)
axes[1].set_xticks(xs)
axes[1].set_xticklabels([str(int(v)) for v in x], fontsize=8)
axes[1].set_xlabel('NPI-Q Total Score')
axes[1].set_ylabel('Percentage (%)')
axes[1].set_title(f'Option 3 — Semi-Simulated (n={len(sim_df)})')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('outputs/npiq_distribution_option3.png', dpi=150)
print('Saved → outputs/npiq_distribution_option3.png')
