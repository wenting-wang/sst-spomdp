from sklearn.mixture import GaussianMixture
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from pathlib import Path


# ==========================================
# 1. Dictionary, Data Loading and Projection
# ==========================================
PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$", 
    'q_s': r"$\delta$",
    'tau': r"$\tau$", 
    'cost_go_error': r"$c_{\mathrm{ge}}$", 
    'alpha': r"$\alpha$",
    'gamma': r"$\gamma$",
    'rt_shift_ss': r"$\Delta_{\mathrm{ss}}$",
    'rt_shift_se': r"$\Delta_{\mathrm{se}}$"
}

BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
RESULTS_DIR = BASE_DIR / 'outputs_run_11943503_tesbi_hdbm_8p_v5'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df_params = pd.read_csv(RESULTS_DIR / 'params_posteriors_hdbm_8p_v5_mask_aux.csv')
df_clin = pd.read_csv(BASE_DIR / 'data' / 'clinical_behavior.csv')

target_params = list(PARAM_DISPLAY_NAMES.keys())
n_params = len(target_params)

df_pivot = df_params[df_params['index'].isin(target_params)].pivot(index='subject_id', columns='index', values='mean').reset_index()
df_clean = pd.merge(df_pivot, df_clin[['subject_id', 'adhd']], on='subject_id', how='inner').dropna(subset=target_params + ['adhd'])

# 1. Data Standardization and PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[target_params])

# Extract high ADHD group (ADHD > 5)
high_adhd_threshold = 5
high_adhd_mask = df_clean['adhd'] > high_adhd_threshold
X_high_adhd = X_scaled[high_adhd_mask]


# ==========================================
# GMM - Archetype Probabilities
# ==========================================
gmm = GaussianMixture(n_components=3, random_state=42, covariance_type='full')
gmm.fit(X_high_adhd)

probs = gmm.predict_proba(X_high_adhd)

# ==========================================
# Multi-level Sorting for Admixture Plot
# ==========================================
# Identify the dominant archetype for each subject and their max probability
dominant_arch = np.argmax(probs, axis=1)
max_probs = np.max(probs, axis=1)

df_sort = pd.DataFrame({
    'prob_0': probs[:, 0],
    'prob_1': probs[:, 1],
    'prob_2': probs[:, 2],
    'dominant': dominant_arch,
    'max_prob': max_probs
})

# Sort subjects by their dominant archetype first, then by the max probability in descending order
df_sorted = df_sort.sort_values(by=['dominant', 'max_prob'], ascending=[True, False])
probs_sorted = df_sorted[['prob_0', 'prob_1', 'prob_2']].values


# ==========================================
# Plotting Stacked Bar Chart
# ==========================================
fig, ax = plt.subplots(figsize=(14, 6))

x_pos = np.arange(len(probs_sorted))
width = 1.0

# Stacked bars
p0 = ax.bar(x_pos, probs_sorted[:, 0], width, color='#E63946', alpha=0.85, label='Archetype 0 (e.g., Over-cautious)')
p1 = ax.bar(x_pos, probs_sorted[:, 1], width, bottom=probs_sorted[:, 0], color='#457B9D', alpha=0.85, label='Archetype 1 (e.g., Delay)')
p2 = ax.bar(x_pos, probs_sorted[:, 2], width, bottom=probs_sorted[:, 0] + probs_sorted[:, 1], color='#2A9D8F', alpha=0.85, label='Archetype 2 (e.g., Inhibition Deficit)')

ax.set_xlim(-0.5, len(probs_sorted) - 0.5)
ax.set_ylim(0, 1)
ax.set_xlabel('Subjects (Grouped by Dominant Archetype & Sorted by Probability)', fontsize=14)
ax.set_ylabel('Probability / Mixture Weight', fontsize=14)
ax.set_title('Continuous Spectrum of Cognitive Control Deficits (GMM Soft-Clustering)', fontsize=16, pad=20)

ax.set_xticks([])
ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1))

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'gmm_archetype_sorted.png', dpi=300, bbox_inches='tight')