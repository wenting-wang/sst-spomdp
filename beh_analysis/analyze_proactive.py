import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_IMG = BASE_DIR / 'outputs' / 'proactive_control.png'

MAX_POS = 8
# TOGGLE: Set to True to remove the macro-level fatigue trend across each block
DETREND_MACRO_FATIGUE = True 

def detrend_series(y_array):
    """Removes the linear trend from a time-series array (Block-level fatigue)."""
    if len(y_array) < 10: 
        return y_array
    x = np.arange(len(y_array))
    slope, intercept = np.polyfit(x, y_array, 1)
    predicted = slope * x + intercept
    return y_array - predicted + np.mean(y_array)

def fit_weighted_trends(group):
    """
    Fits WLS trends and classifies behavior into 4 mathematically rigorous categories:
    Speeding Up, Slowing Down, Fast-then-Slow, Slow-then-Fast.
    """
    g = group[group['go_position'] >= 2]
    
    x = g['go_position'].values
    y = g['mean_rt'].values
    w = np.sqrt(g['count'].values) # Weight by sqrt of trial count
    
    if len(x) >= 3:
        # Linear: y = mx + c
        z1 = np.polyfit(x, y, 1, w=w)
        slope = z1[0]
        
        # Quadratic: y = ax^2 + bx + c
        z2 = np.polyfit(x, y, 2, w=w)
        a, b_quad, c = z2
        
        # Calculate Vertex (Turning point of the parabola: x = -b / 2a)
        if a != 0:
            vertex = -b_quad / (2 * a)
        else:
            vertex = -999
            
        # CLASSIFICATION LOGIC
        # If the turning point is robustly inside our window (2.5 to 7.5), it's a true U-shape
        if 2.5 <= vertex <= (MAX_POS - 0.5):
            if a > 0:
                strategy = 'Fast-then-Slow (U-Shape)'
            else:
                strategy = 'Slow-then-Fast (Inv-U)'
        # If turning point is outside, the curve is monotonic in our window. Just look at the linear slope.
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
    print(">>> Loading detailed data for Proactive Rule-Based Analysis...")
    if not DATA_FILE.exists():
        print(f"Error: Could not find {DATA_FILE}")
        return
        
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=['rt'])
    
    # 1. MACRO-FATIGUE DETRENDING
    df = df.sort_values(['subject_id', 'block', 'run_index', 'go_position'])
    
    if DETREND_MACRO_FATIGUE:
        print(">>> [ON] Applying macro-fatigue detrending per block...")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            df['rt'] = df.groupby(['subject_id', 'block'])['rt'].transform(detrend_series)

    # 2. FILTER & AGGREGATE
    df_filtered = df[df['go_position'] <= MAX_POS].copy()
    
    subj_pos = df_filtered.groupby(['subject_id', 'go_position']).agg(
        mean_rt=('rt', 'mean'), count=('rt', 'count')
    ).reset_index()
    
    # Ensure subjects have the complete trajectory from 0 to MAX_POS
    required_positions = set(range(MAX_POS + 1))
    valid_subj_mask = subj_pos.groupby('subject_id')['go_position'].apply(lambda x: required_positions.issubset(set(x)))
    valid_subjects = valid_subj_mask[valid_subj_mask].index
    subj_pos = subj_pos[subj_pos['subject_id'].isin(valid_subjects)]
    
    print(f">>> Valid subjects with complete trajectories (pos 0-{MAX_POS}): {len(valid_subjects)}")

    # 3. RULE-BASED CLASSIFICATION (WLS on pos 2-8 only)
    print(">>> Classifying subjects mathematically...")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        trends_df = subj_pos.groupby('subject_id').apply(fit_weighted_trends).reset_index().dropna()

    # 4. Z-SCORE PREP FOR PLOTTING
    pivot_df = subj_pos.pivot(index='subject_id', columns='go_position', values='mean_rt')
    pivot_df = pivot_df.loc[trends_df['subject_id']] 
    
    mean_rt_subj = pivot_df.mean(axis=1)
    std_rt_subj = pivot_df.std(axis=1, ddof=0)
    pivot_df_z = pivot_df.sub(mean_rt_subj, axis=0).div(std_rt_subj, axis=0)
    
    # Merge classification back
    pivot_df_z['strategy'] = trends_df.set_index('subject_id')['strategy']
    pivot_df_z_long = pivot_df_z.reset_index().melt(
        id_vars=['subject_id', 'strategy'], var_name='go_position', value_name='rt_zscore'
    )
    pivot_df_z_long['go_position'] = pd.to_numeric(pivot_df_z_long['go_position'])

    # 5. VISUALIZATION (2x2 Grid)
    print(f">>> Generating Proactive Strategy plots...")
    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    sns.set_theme(style="whitegrid")
    
    # Color Palette for the 4 logic categories
    pal = {
        'Slowing Down': '#e74c3c',         # Red
        'Speeding Up': '#2ecc71',          # Green
        'Fast-then-Slow (U-Shape)': '#f39c12', # Orange
        'Slow-then-Fast (Inv-U)': '#9b59b6'    # Purple
    }
    
    def draw_stop_divider(ax):
        ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=2, zorder=0, alpha=0.8)
        y_max = ax.get_ylim()[1]
        ax.text(0.5, y_max * 0.95, ' Stop\n Trial ', color='gray', ha='center', va='top', 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'), zorder=5)

    # [0, 0] Global Mean Trajectory
    sns.lineplot(
        data=pivot_df_z_long, x='go_position', y='rt_zscore', 
        errorbar=('ci', 95), marker='o', ax=axes[0, 0], color='black'
    )
    title_suffix = " (Macro Detrended)" if DETREND_MACRO_FATIGUE else ""
    axes[0, 0].set_title(f'Global Mean Z-Scored RT Trajectory{title_suffix}')
    axes[0, 0].set_xlabel('Go Trial Position (0 = Pre-Stop Baseline)')
    axes[0, 0].set_ylabel('Z-Scored RT')
    axes[0, 0].set_xticks(range(0, MAX_POS + 1))
    draw_stop_divider(axes[0, 0])

    # [0, 1] Strategy Profiles
    sns.lineplot(
        data=pivot_df_z_long, x='go_position', y='rt_zscore', hue='strategy',
        errorbar=('ci', 95), marker='o', ax=axes[0, 1], palette=pal
    )
    axes[0, 1].set_title('Rule-Based Cognitive Strategy Profiles (pos 2-8)')
    axes[0, 1].set_xlabel('Go Trial Position (0 = Pre-Stop Baseline)')
    axes[0, 1].set_ylabel('Mean Z-Scored RT')
    axes[0, 1].set_xticks(range(0, MAX_POS + 1))
    draw_stop_divider(axes[0, 1])

    # [1, 0] Strategy Distribution (Bar Chart)
    strat_counts = trends_df['strategy'].value_counts()
    sns.barplot(x=strat_counts.index, y=strat_counts.values, ax=axes[1, 0], palette=pal)
    axes[1, 0].set_title('Proportion of Subjects per Strategy')
    axes[1, 0].set_ylabel('Number of Subjects')
    axes[1, 0].set_xlabel('')
    # Add counts on top of bars
    for i, v in enumerate(strat_counts.values):
        axes[1, 0].text(i, v + (v*0.02), str(v), ha='center', va='bottom', fontweight='bold')

    # [1, 1] Mathematical Feature Space Mapping
    sns.scatterplot(
        data=trends_df, x='linear_slope', y='quadratic_curve', hue='strategy',
        palette=pal, alpha=0.6, ax=axes[1, 1]
    )
    axes[1, 1].axhline(0, color='black', linestyle='--')
    axes[1, 1].axvline(0, color='black', linestyle='--')
    axes[1, 1].set_title('Mathematical Feature Space\n(How math translates to Strategy)')
    axes[1, 1].set_xlabel('Linear Slope Coefficient')
    axes[1, 1].set_ylabel('Quadratic Curve Coefficient')

    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300)
    print(f">>> Rule-based proactive analysis complete! Plot saved to: {OUTPUT_IMG}")

if __name__ == "__main__":
    main()