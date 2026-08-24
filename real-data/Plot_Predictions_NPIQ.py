import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import os

os.makedirs('outputs', exist_ok=True)


def plot_actual_vs_predicted(actual, predicted, title, ax):
    """Scatter plot of actual vs predicted NPI-Q with regression line."""
    actual    = np.array(actual).ravel()
    predicted = np.array(predicted).ravel()

    corr, pval = spearmanr(actual, predicted)

    if pval < 2.2e-308:
        pval_str = 'p-value < 2.2E-308'
    elif pval < 0.001:
        pval_str = f'p-value = {pval:.2E}'
    else:
        pval_str = f'p-value = {pval:.3f}'

    ax.scatter(actual, predicted,
               marker='D', s=18,
               facecolors='none',
               edgecolors='#1a7a1a',
               linewidths=0.6,
               alpha=0.7)

    m, b   = np.polyfit(actual, predicted, 1)
    x_line = np.linspace(actual.min(), actual.max(), 200)
    ax.plot(x_line, m * x_line + b, color='steelblue', linewidth=1.8)

    ax.text(0.05, 0.08,
            f'ρ = {corr:.2f}, {pval_str}',
            transform=ax.transAxes, fontsize=9)

    ax.set_xlabel('Actual NPI-Q',    fontsize=11)
    ax.set_ylabel('Predicted NPI-Q', fontsize=11)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_title(title, fontsize=12)
    ax.tick_params(labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_two_panels(semisim_csv, realdata_csv, save_path='outputs/scatter_NPIQ_two_panels.png'):
    """
    Two-panel figure:
      Left  — Semi-simulated data (cross-validation predictions)
      Right — Real data (retrained model applied to dataset_saba.csv)
    """
    sim_df  = pd.read_csv(semisim_csv)
    real_df = pd.read_csv(realdata_csv)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    plot_actual_vs_predicted(
        sim_df['Actual_NPIQ'], sim_df['Predicted_NPIQ'],
        title='Semi-Simulated Data\n(10-fold cross-validation)',
        ax=axes[0]
    )

    plot_actual_vs_predicted(
        real_df['Actual_NPIQ'], real_df['Predicted_NPIQ'],
        title='Real Data\n(model retrained on all semi-simulated data)',
        ax=axes[1]
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved → {save_path}')
    plt.show()


if __name__ == '__main__':
    plot_two_panels(
        semisim_csv='outputs/NPSNetSHAP_NPIQ_predictions.csv',
        realdata_csv='outputs/NPSNetSHAP_NPIQ_predictions_realdata.csv',
    )
