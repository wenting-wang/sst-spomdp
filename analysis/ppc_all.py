import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from pathlib import Path
import warnings

warnings.simplefilter('ignore')

# ==========================================
# 0. Configuration
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
REAL_DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
RESULTS_DIR = BASE_DIR / 'outputs_run_11943503_tesbi_hdbm_8p_v5'
PARAM_FILE = RESULTS_DIR / 'params_posteriors_hdbm_8p_v5_mask_aux.csv'

# Output paths for both plots
OUTPUT_PLOT_RT = BASE_DIR / 'ppc_all_8p_longtail_rt.png'
OUTPUT_PLOT_SLOPE = BASE_DIR / 'ppc_all_8p_longtail_slope.png'

TARGET_PARAMS = [
    'alpha', 'gamma', 'q_d', 'q_s', 
    'tau', 'cost_go_error', 'rt_shift_ss', 'rt_shift_se'
]

PARAM_LABELS = {
    'q_d': r"$\chi$", 
    'q_s': r"$\delta$",
    'tau': r"$\tau$", 
    'cost_go_error': r"$c_{\mathrm{ge}}$", 
    'alpha': r"$\alpha$",
    'gamma': r"$\gamma$",
    'rt_shift_ss': r"$\Delta_{\mathrm{ss}}$",
    'rt_shift_se': r"$\Delta_{\mathrm{se}}$"
}

MIN_FIT_LEN = 8

def plot_spectrum(df, target_y, ylabel, output_path, ylim=None):
    """Helper function to generate 2x4 spectrum plots."""
    print(f">>> Generating plot for {target_y}...")
    fig, axes = plt.subplots(2, 4, figsize=(24, 12), sharex=True, sharey=True)
    axes = axes.flatten()
    sns.set_theme(style="ticks")
    
    cmap = plt.get_cmap('coolwarm')
    
    for i, param in enumerate(TARGET_PARAMS):
        ax = axes[i]
        
        if param not in df.columns:
            continue
            
        vmin = df[param].quantile(0.05)
        vmax = df[param].quantile(0.95)
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        
        df_sorted = df.sort_values(by=param)
        
        for _, row in df_sorted.iterrows():
            color = cmap(norm(row[param]))
            ax.plot(row['x_trend'], row[target_y], color=color, alpha=0.25, linewidth=1.5)
            
        ax.set_title(f'Colored by {PARAM_LABELS[param]}', fontweight='bold', fontsize=12)
        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f'{param} value', rotation=270, labelpad=15)
        
        if i >= 4:
            ax.set_xlabel('Go Trial Position')
            ax.set_xticks([3, 5, 10, 15, 20])
        if i % 4 == 0:
            ax.set_ylabel(ylabel)
            
        ax.set_xlim(2, 21)
        if ylim:
            ax.set_ylim(ylim)

    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f">>> Plot saved to {output_path}")

def main():
    print(">>> Loading empirical data and computing strict trendlines...")
    
    # 1. Base data cleaning
    df_raw = pd.read_csv(REAL_DATA_FILE)
    df_raw.loc[df_raw['rt'] > 1000, 'rt'] = np.nan
    df_clean = df_raw[df_raw['go_position'] != 0].copy()
    
    # Core Logic: Filter for subjects with valid RT at go_position == 20
    pos20_data = df_clean[(df_clean['go_position'] == 20) & (df_clean['rt'].notna())]
    subj_pos20_counts = pos20_data.groupby('subject_id').size()
    
    valid_long_subjs = subj_pos20_counts[subj_pos20_counts >= 1].index
    df_clean = df_clean[df_clean['subject_id'].isin(valid_long_subjs)]
    
    print(f">>> Filtered full-length (pos=20) subjects: {len(valid_long_subjs)} remaining.")
    
    # Z-score standardization
    subj_stats = df_clean.dropna(subset=['rt']).groupby('subject_id')['rt'].agg(g_mean='mean', g_std='std').reset_index()
    df_clean = df_clean.merge(subj_stats, on='subject_id')
    df_clean['rt_zscore'] = (df_clean['rt'] - df_clean['g_mean']) / df_clean['g_std']
    
    # 2. Fit curve and generate both base and slope points
    curves = []
    for subj, g in df_clean.groupby('subject_id'):
        g_agg = g.groupby('go_position').agg(rt_mean=('rt_zscore', 'mean'), count=('rt_zscore', 'count')).reset_index()
        g_fit = g_agg[(g_agg['go_position'] >= 3) & (g_agg['go_position'] <= 20) & (g_agg['count'] > 1)]
        
        if len(g_fit) >= MIN_FIT_LEN:
            x_val = g_fit['go_position'].values
            y_val = g_fit['rt_mean'].values
            w_val = np.sqrt(g_fit['count'].values)
            
            z = np.polyfit(x_val, y_val, 2, w=w_val)
            p = np.poly1d(z)
            p_deriv = p.deriv() 
            
            x_trend = np.linspace(3, 20, 50)
            
            # Store both original trend and slope
            curves.append({
                'subject_id': subj,
                'x_trend': x_trend,
                'y_trend': p(x_trend),
                'y_slope': p_deriv(x_trend)
            })

    df_curves = pd.DataFrame(curves)
    print(f">>> Successfully fitted {len(df_curves)} valid subjects.")

    # 3. Load model parameters
    print(">>> Loading model parameters...")
    df_params = pd.read_csv(PARAM_FILE)
    df_pivot = df_params[df_params['index'].isin(TARGET_PARAMS)].pivot(index='subject_id', columns='index', values='mean').reset_index()
    
    # Merge parameter data directly with curve dataframe
    df_final = df_curves.merge(df_pivot, on='subject_id')
    print(f">>> {len(df_final)} subjects merged with parameters.")

    # 4. Generate the two requested plots
    # Plot 1: Z-Scored RT (with fixed y-limits)
    plot_spectrum(
        df=df_final, 
        target_y='y_trend', 
        ylabel='Fitted Global Z-Scored RT (a.u.)', 
        output_path=OUTPUT_PLOT_RT, 
        ylim=(-3, 4)
    )
    
    # Plot 2: Z-Scored RT Slope (auto-scaled y-limits)
    plot_spectrum(
        df=df_final, 
        target_y='y_slope', 
        ylabel='Fitted RT Z-Score Slope (a.u.)', 
        output_path=OUTPUT_PLOT_SLOPE, 
        ylim=None
    )

    print(">>> All processes completed successfully.")

if __name__ == "__main__":
    main()