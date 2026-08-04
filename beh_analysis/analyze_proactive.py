import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import random

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_IMG = BASE_DIR / 'outputs' / 'proactive_control_corrected.png'

MAX_POS = 20
DETREND_MACRO_FATIGUE = True 

# --- STABLE THRESHOLDS ---
# Adjusted for Z-score magnitude (values typically between -3 and 3)
STABLE_SLOPE_THRES = 0.05     
STABLE_CURVE_THRES = 0.02     

def detrend_series(y_array):
    if len(y_array) < 10: 
        return y_array
    x = np.arange(len(y_array))
    slope, intercept = np.polyfit(x, y_array, 1)
    predicted = slope * x + intercept
    return y_array - predicted + np.mean(y_array)

def fit_weighted_trends(group):
    g = group[group['go_position'] >= 2]
    x = g['go_position'].values
    y = g['rt_zscore'].values  # Fitting directly on z-score now
    w = np.sqrt(g['count'].values) 
    
    if len(x) >= 3:
        z1 = np.polyfit(x, y, 1, w=w)
        slope = z1[0]
        
        z2 = np.polyfit(x, y, 2, w=w)
        a, b_quad, c = z2
        
        if a != 0:
            vertex = -b_quad / (2 * a)
        else:
            vertex = -999
            
        if abs(slope) < STABLE_SLOPE_THRES and abs(a) < STABLE_CURVE_THRES:
            strategy = 'Stable (Flat)'
        elif 2.5 <= vertex <= (MAX_POS - 0.5):
            if a > 0:
                strategy = 'Fast-then-Slow (U-Shape)'
            else:
                strategy = 'Slow-then-Fast (Inv-U)'
        else:
            if slope > 0:
                strategy = 'Slowing Down'
            else:
                strategy = 'Speeding Up'
                
        return pd.Series({
            'linear_slope': slope, 
            'quadratic_curve': a,
            'vertex': vertex,
            'strategy': strategy
        })
        
    return pd.Series({
        'linear_slope': np.nan, 'quadratic_curve': np.nan, 'vertex': np.nan, 'strategy': np.nan
    })

def main():
    print(">>> Loading detailed data for corrected 5-Strategy Analysis...")
    if not DATA_FILE.exists():
        print(f"Error: Could not find {DATA_FILE}")
        return
        
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=['rt'])
    df = df.sort_values(['subject_id', 'block', 'run_index', 'go_position'])
    
    # 1. Detrend Macro Fatigue (if enabled)
    if DETREND_MACRO_FATIGUE:
        print(">>> [ON] Applying macro-fatigue detrending per block...")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            df['rt'] = df.groupby(['subject_id', 'block'])['rt'].transform(detrend_series)

    # 2. GLOBAL Z-SCORING: Calculate mean and std across ALL trials for each subject
    print(">>> Calculating global session-wise Z-scores...")
    subj_global_stats = df.groupby('subject_id')['rt'].agg(global_mean='mean', global_std='std').reset_index()
    df = df.merge(subj_global_stats, on='subject_id')
    df['rt_zscore'] = (df['rt'] - df['global_mean']) / df['global_std']

    # 3. Filter to max position of interest
    df_filtered = df[df['go_position'] <= MAX_POS].copy()
    
    # 4. Group by position
    subj_pos = df_filtered.groupby(['subject_id', 'go_position']).agg(
        rt_zscore=('rt_zscore', 'mean'), 
        count=('rt_zscore', 'count')
    ).reset_index()
    
    # NOTE: Removed the strict valid_subj_mask constraint here to prevent survivorship bias

    print(">>> Classifying subjects mathematically based on Z-scores...")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        trends_df = subj_pos.groupby('subject_id').apply(fit_weighted_trends).reset_index().dropna()

    pivot_df_z_long = subj_pos.merge(trends_df[['subject_id', 'strategy']], on='subject_id')
    pivot_df_z_long['go_position'] = pd.to_numeric(pivot_df_z_long['go_position'])

    # ================= VISUALIZATION =================
    print(">>> Generating grid plots...")
    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    
    fig = plt.figure(figsize=(24, 12))
    gs = fig.add_gridspec(2, 15)
    sns.set_theme(style="ticks")
    
    pal = {
        'Stable (Flat)': '#7f8c8d',
        'Slowing Down': '#e74c3c',
        'Speeding Up': '#2ecc71',
        'Fast-then-Slow (U-Shape)': '#f39c12',
        'Slow-then-Fast (Inv-U)': '#9b59b6'
    }
    
    strat_order = ['Stable (Flat)', 'Slowing Down', 'Speeding Up', 'Fast-then-Slow (U-Shape)', 'Slow-then-Fast (Inv-U)']

    def draw_stop_divider(ax, label=True):
        ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=2, zorder=0, alpha=0.8)
        if label:
            y_max = ax.get_ylim()[1]
            ax.text(0.5, y_max * 0.95, ' Stop ', color='gray', ha='center', va='top', 
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'), zorder=5, fontsize=9)

    # --- TOP ROW [0, 0:5] Global Mean ---
    ax_global = fig.add_subplot(gs[0, 0:5])
    sns.lineplot(
        data=pivot_df_z_long, x='go_position', y='rt_zscore', 
        errorbar=('ci', 95), marker='o', ax=ax_global, color='black'
    )
    title_suffix = " (Macro Detrended)" if DETREND_MACRO_FATIGUE else ""
    ax_global.set_title(f'Global Mean Z-Scored RT Trajectory{title_suffix}', fontweight='bold')
    ax_global.set_xlabel('Go Trial Position (0 = Baseline)')
    ax_global.set_ylabel('Global Z-Scored RT')
    ax_global.set_xticks(range(0, MAX_POS + 1))
    draw_stop_divider(ax_global)

    # --- TOP ROW [0, 5:10] Bar Plot ---
    ax_bar = fig.add_subplot(gs[0, 5:10])
    strat_counts = trends_df['strategy'].value_counts()
    sns.barplot(
        x=strat_counts.index, y=strat_counts.values, ax=ax_bar, 
        order=strat_order, hue=strat_counts.index, palette=pal, legend=False
    )
    ax_bar.set_title('Proportion of Subjects per Strategy', fontweight='bold')
    ax_bar.set_ylabel('Number of Subjects')
    ax_bar.set_xlabel('')
    ax_bar.tick_params(axis='x', rotation=12)
    for i, category in enumerate(strat_order):
        v = strat_counts.get(category, 0)
        ax_bar.text(i, v + (v*0.02), str(v), ha='center', va='bottom', fontweight='bold')

    # --- TOP ROW [0, 10:15] Scatter Mapping ---
    ax_scatter = fig.add_subplot(gs[0, 10:15])
    sns.scatterplot(
        data=trends_df, x='linear_slope', y='quadratic_curve', hue='strategy',
        hue_order=strat_order, palette=pal, alpha=0.6, s=20, ax=ax_scatter
    )
    ax_scatter.axhline(0, color='black', linestyle='--')
    ax_scatter.axvline(0, color='black', linestyle='--')
    rect = plt.Rectangle(
        (-STABLE_SLOPE_THRES, -STABLE_CURVE_THRES), 
        STABLE_SLOPE_THRES * 2, STABLE_CURVE_THRES * 2, 
        fill=False, edgecolor='black', linestyle='--', linewidth=1.5, zorder=0
    )
    ax_scatter.add_patch(rect)
    ax_scatter.set_title('Mathematical Feature Space Mapping (Z-Space)', fontweight='bold')
    ax_scatter.set_xlabel('Linear Slope Coefficient')
    ax_scatter.set_ylabel('Quadratic Curve Coefficient')

    # --- BOTTOM ROW: 5 Separate Strategy Subplots ---
    axes_strat = []
    random.seed(42) 
    
    for i, strategy in enumerate(strat_order):
        ax_strat = fig.add_subplot(gs[1, i*3:(i+1)*3], sharey=axes_strat[0] if i > 0 else None)
        axes_strat.append(ax_strat)
        
        strat_data = pivot_df_z_long[pivot_df_z_long['strategy'] == strategy]
        strat_subjs = trends_df[trends_df['strategy'] == strategy]['subject_id'].tolist()
        
        if len(strat_subjs) >= 10:
            sampled_subjs = random.sample(strat_subjs, 10)
            for subj in sampled_subjs:
                subj_data = strat_data[strat_data['subject_id'] == subj]
                ax_strat.plot(subj_data['go_position'], subj_data['rt_zscore'], 
                              color=pal[strategy], alpha=0.15, linewidth=1.5, zorder=5)

        sns.lineplot(
            data=strat_data, x='go_position', y='rt_zscore', 
            errorbar=('ci', 95), marker='o', ax=ax_strat, color=pal[strategy], linewidth=3.5, zorder=10
        )

        ax_strat.set_title(strategy, fontweight='bold', color=pal[strategy])
        ax_strat.set_xlabel('Go Trial Position')
        ax_strat.set_xticks(range(0, MAX_POS + 1))
        
        if i == 0:
            ax_strat.set_ylabel('Mean Global Z-Scored RT')
            draw_stop_divider(ax_strat, label=True)
        else:
            ax_strat.set_ylabel('')
            ax_strat.tick_params(labelleft=False)
            draw_stop_divider(ax_strat, label=False)

    sns.despine()
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300)
    print(f">>> Plot saved successfully to: {OUTPUT_IMG}")

if __name__ == "__main__":
    main()