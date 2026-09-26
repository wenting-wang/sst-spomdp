import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# ==========================================
# 1. Paths and Data Loading
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
RESULTS_DIR = BASE_DIR / 'outputs_run_11943503_tesbi_hdbm_8p_v5'
PARAMS_CSV = RESULTS_DIR / 'params_posteriors_hdbm_8p_v5_mask_aux.csv'
CLIN_FILE = BASE_DIR / 'data' / 'clinical_behavior.csv'

df_params = pd.read_csv(PARAMS_CSV)
df_clin = pd.read_csv(CLIN_FILE)

PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$", 
    'q_s': r"$\delta$",
    'tau': r"$\tau$", 
    # 'cost_stop_error': r"$c_{\mathrm{se}}$",
    'cost_go_error': r"$c_{\mathrm{ge}}$", 
    'alpha': r"$\alpha$",
    'gamma': r"$\gamma$",
    'rt_shift_ss': r"$\Delta_{\mathrm{ss}}$",
    'rt_shift_se': r"$\Delta_{\mathrm{se}}$"
}

target_params = ['q_d', 'q_s', 'tau', 'alpha', 'gamma', 'rt_shift_ss', 'rt_shift_se', 'cost_go_error']

# ==========================================
# 2. Data Cleaning and Merging
# ==========================================
df_pivot = df_params[df_params['index'].isin(target_params)].pivot(index='subject_id', columns='index', values='mean').reset_index()
df_clean = pd.merge(df_pivot, df_clin[['subject_id', 'adhd']], on='subject_id', how='inner').dropna(subset=target_params + ['adhd'])

# Convert ADHD scores to integers to treat them as discrete ordinal categories on the X-axis
df_clean['adhd'] = df_clean['adhd'].astype(int)

# Standardize the 8 parameters so their Y-axis scales are visually comparable (Z-scores)
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df_clean[target_params]), columns=target_params, index=df_clean.index)
df_scaled['adhd'] = df_clean['adhd'].values

# ==========================================
# 3. Generating the Grid Plot
# ==========================================
# Set up a 2x4 grid of subplots, sharing the X-axis (ADHD 0-14)
fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True)
axes = axes.flatten()

# Ensure the color palette covers all unique ADHD scores present in the data
unique_scores = sorted(df_scaled['adhd'].unique())
palette = sns.color_palette("plasma", n_colors=len(unique_scores))

for i, param in enumerate(target_params):
    ax = axes[i]
    
    # Layer 1: Minimalist Boxplot to anchor the statistical reality (Median, IQR)
    # Using white/gray to keep it out of the way of the data points
    sns.boxplot(
        data=df_scaled, x='adhd', y=param,
        ax=ax, color='white', showfliers=False, width=0.6,
        boxprops=dict(alpha=0.4, edgecolor='#555555', zorder=1),
        whiskerprops=dict(color='#555555'),
        capprops=dict(color='#555555'),
        medianprops=dict(color='black', linewidth=1.5)
    )
    
    # Layer 2: Jittered Strip Plot to expose raw heterogeneity
    # High transparency (alpha) allows dense overlapping regions to become visually darker
    sns.stripplot(
        data=df_scaled, x='adhd', y=param,
        hue='adhd', palette='plasma',
        ax=ax, alpha=0.4, size=2, jitter=0.25, legend=False, zorder=2
    )
    
    # Clean up aesthetics
    ax.set_title(PARAM_DISPLAY_NAMES.get(param, param), fontsize=14, fontweight='bold', pad=10)
    ax.set_ylabel('Parameter (Z-score)' if i % 4 == 0 else '', fontsize=12)
    ax.set_xlabel('ADHD Scores' if i >= 4 else '', fontsize=12)
    ax.tick_params(axis='x', rotation=-45, labelsize=8)
    
    # Add a baseline reference at Z=0
    ax.axhline(0, color='black', linestyle='--', alpha=0.3, zorder=0)
    
    # Despine for a cleaner, modern look
    sns.despine(ax=ax, trim=True, offset=5)

plt.tight_layout()

save_path = RESULTS_DIR / 'spectrum_stripplot_grid.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()