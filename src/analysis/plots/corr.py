from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Define the parameter mapping with LaTeX symbols
PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$", 
    'q_s': r"$\delta$",
    'tau': r"$\tau$", 
    'cost_stop_error': r"$c_{\mathrm{se}}$",
    'cost_go_error': r"$c_{\mathrm{ge}}$", 
    # 'cost_time': r"$c_{\mathrm{time}}$", 
    'alpha': r"$\alpha$",
    'gamma': r"$\gamma$",
    # 'w_err': r"$w_{\mathrm{err}}$"
    'rt_shift_ss': r"$\Delta_{\mathrm{ss}}$",
    'rt_shift_se': r"$\Delta_{\mathrm{se}}$"
}

# 1. Load the datasets
params_df = pd.read_csv(Path("data/params_posteriors_hdbm_9p_v7.csv"))
clinical_df = pd.read_csv(Path("data/clinical_behavior.csv"))

# 2. Extract relevant parameters and pivot the table to get 'mean' as columns
params_subset = params_df[params_df['index'].isin(PARAM_DISPLAY_NAMES.keys())]
pivot_df = params_subset.pivot(index='subject_id', columns='index', values='mean').reset_index()

# 3. Clean subject_id by removing 'NDAR_' prefix from the posterior data
pivot_df['subject_id'] = pivot_df['subject_id'].astype(str).str.replace('NDAR_', '', regex=False)
clinical_df['subject_id'] = clinical_df['subject_id'].astype(str)

# 4. Filter to keep only subjects present in clinical_behavior.csv
merged_df = pivot_df[pivot_df['subject_id'].isin(clinical_df['subject_id'])]

# 5. Select the relevant parameter columns and rename them for the plot
existing_cols = [col for col in PARAM_DISPLAY_NAMES.keys() if col in merged_df.columns]
corr_df = merged_df[existing_cols]
corr_df = corr_df.rename(columns=PARAM_DISPLAY_NAMES)

# 6. Calculate Pearson correlation matrix
corr_matrix = corr_df.corr()

# 7. Plot the correlation matrix using Seaborn
plt.figure(figsize=(10, 8))
sns.heatmap(
    corr_matrix, 
    annot=True, 
    cmap='coolwarm', 
    vmin=-1, 
    vmax=1, 
    center=0,
    fmt=".2f", 
    square=True,
    cbar_kws={"shrink": .8}
)
plt.title("Parameter Correlation Matrix")
plt.tight_layout()

# Save and display the figure
plt.savefig('outputs/corr_matrix.png', dpi=300)
# plt.show()