import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
POSTERIOR_FILE = BASE_DIR / 'data' / 'params_posteriors_hdbm_8p_v1.csv'
OUTPUT_IMG = BASE_DIR / 'outputs' / 'hdbm_empirical_grouping_ss_se.png'

MIN_POS = 0
MAX_POS = 20

def draw_stop_divider(ax, label=True):
    ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=2, zorder=0, alpha=0.8)
    if label:
        y_max = ax.get_ylim()[1]
        ax.text(0.5, y_max * 0.95, ' Stop ', color='gray', ha='center', va='top', 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'), zorder=5, fontsize=9)

def main():
    print(">>> Loading Behavior and Posterior Data...")
    df_beh = pd.read_csv(DATA_FILE).dropna(subset=['rt'])
    df_post = pd.read_csv(POSTERIOR_FILE)
    
    # Extract the 50% posterior for the three parameters
    params_of_interest = ['alpha', 'gamma', 'w_err']
    params_wide = df_post[df_post['index'].isin(params_of_interest)].pivot(
        index='subject_id', columns='index', values='50%').reset_index()
    
    # Global Z-Score calculation
    print(">>> Calculating global session-wise Z-scores...")
    subj_global_stats = df_beh.groupby('subject_id')['rt'].agg(global_mean='mean', global_std='std').reset_index()
    df_beh = df_beh.merge(subj_global_stats, on='subject_id')
    df_beh['rt_zscore'] = (df_beh['rt'] - df_beh['global_mean']) / df_beh['global_std']
    
    # Merge with parameter data and filter position
    df_beh = df_beh.merge(params_wide, on='subject_id', how='inner')
    df_filtered = df_beh[(df_beh['go_position'] >= MIN_POS) & (df_beh['go_position'] <= MAX_POS)].copy()
    
    # =========================================================================
    # Plotting: 2x2 grid for alpha, gamma, w_err (Post-SS), w_err (Post-SE)
    # =========================================================================
    print(">>> Generating Empirical Grouping Plot (SS vs SE)...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True)
    axes = axes.flatten()
    sns.set_theme(style="ticks")
    
    strat_order = ['Low (Bottom 33%)', 'Moderate (Middle 33%)', 'High (Top 33%)']
    pal = {strat_order[0]: '#2ecc71', strat_order[1]: '#f39c12', strat_order[2]: '#e74c3c'}
    
    # Define subplots configuration using 'prev_stop_acc' (1=SS, 0=SE)
    plot_configs = [
        {'param': 'alpha', 'title': r'Grouped by $\alpha$ (All Trials)', 'filter_val': None},
        {'param': 'gamma', 'title': r'Grouped by $\gamma$ (All Trials)', 'filter_val': None},
        {'param': 'w_err', 'title': r'Grouped by $w_{err}$ (Post-SS: prev_stop_acc=1)', 'filter_val': 1},
        {'param': 'w_err', 'title': r'Grouped by $w_{err}$ (Post-SE: prev_stop_acc=0)', 'filter_val': 0}
    ]
    
    for i, config in enumerate(plot_configs):
        ax = axes[i]
        p = config['param']
        
        # Calculate tertiles for the parameter
        p_values = params_wide[p].dropna()
        p33, p67 = np.percentile(p_values, [33.33, 66.67])
        
        def categorize_tertile(val):
            if pd.isna(val): return np.nan
            if val <= p33: return strat_order[0]
            elif val <= p67: return strat_order[1]
            else: return strat_order[2]
                
        # Apply categorization
        df_filtered[f'{p}_group'] = df_filtered[p].apply(categorize_tertile)
        plot_data = df_filtered.dropna(subset=[f'{p}_group']).copy()
        
        # Apply SS/SE filter if specified
        if config['filter_val'] is not None:
            if 'prev_stop_acc' in plot_data.columns:
                plot_data = plot_data[plot_data['prev_stop_acc'] == config['filter_val']]
            else:
                print("Warning: 'prev_stop_acc' column missing, unable to filter.")
        
        # Plot real data trends
        sns.lineplot(
            data=plot_data, x='go_position', y='rt_zscore', hue=f'{p}_group',
            hue_order=strat_order, errorbar=('ci', 95), marker='o', ax=ax, 
            palette=pal, linewidth=3
        )
        
        ax.set_title(config['title'], fontweight='bold')
        ax.set_xlabel('Go Trial Position (0 = Baseline)')
        ax.set_xticks(range(MIN_POS, MAX_POS + 1, 2))
        
        draw_stop_divider(ax, label=(i < 2))
        ax.legend(title=f"{p} Tertile", loc='best')
        
        if i % 2 == 0:
            ax.set_ylabel('Mean Global Z-Scored RT')
        else:
            ax.set_ylabel('')

    sns.despine()
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300)
    print(f">>> Plot saved successfully to: {OUTPUT_IMG}")

if __name__ == "__main__":
    main()