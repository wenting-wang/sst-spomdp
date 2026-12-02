import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import random

# --- 1. CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = BASE_DIR / 'data' / 'raw' / 'subject_go_runs_detailed.csv'
OUTPUT_IMG = BASE_DIR / 'results' / 'figures' / 'others' / 'proactive.png'

MAX_POS = 20
FIT_START_POS = 3
USE_PROPORTION = True   # Set to False to show raw trial counts on right y-axis
SAVE_PDF = False         # Also export vector PDF for manuscript typesetting
STRAT_YLIM = (-1.6, 2.0)  # Prevent extreme individual traces from compressing group means

# Secondary y-axis styling
RIGHT_AXIS_COLOR = '#999999'

# --- 2. CLASSIFICATION THRESHOLDS ---
STABLE_SLOPE_THRES = 0.03
STABLE_CURVE_THRES = 0.01


def fit_weighted_trends(group):
    g = group[group['go_position'] >= FIT_START_POS]
    g_valid = g.dropna(subset=['rt_zscore', 'count'])

    x = g_valid['go_position'].values
    y = g_valid['rt_zscore'].values
    w = np.sqrt(g_valid['count'].values)

    if len(x) >= 3:
        z1 = np.polyfit(x, y, 1, w=w)
        slope = z1[0]

        z2 = np.polyfit(x, y, 2, w=w)
        a, b_quad, c = z2

        vertex = -b_quad / (2 * a) if a != 0 else -999

        if abs(slope) < STABLE_SLOPE_THRES and abs(a) < STABLE_CURVE_THRES:
            strategy = 'Stable'
        elif FIT_START_POS <= vertex <= MAX_POS:
            strategy = 'Fast-then-Slow' if a > 0 else 'Slow-then-Fast'
        else:
            strategy = 'Slowing Down' if slope > 0 else 'Speeding Up'

        return pd.Series({
            'linear_slope': slope,
            'quadratic_curve': a,
            'vertex': vertex,
            'strategy': strategy
        })

    return pd.Series({
        'linear_slope': np.nan,
        'quadratic_curve': np.nan,
        'vertex': np.nan,
        'strategy': np.nan
    })


def compute_go_run_dist(df_subset, use_proportion=True):
    """Compute trial counts or proportions for Go run positions (1 to MAX_POS)."""
    go_only = df_subset[df_subset['go_position'] >= 1]
    counts = go_only['go_position'].value_counts().reindex(range(1, MAX_POS + 1), fill_value=0)
    if use_proportion and counts.sum() > 0:
        return (counts / counts.sum()) * 100.0
    return counts


def main():
    print("Loading data for publication-quality visualization...")
    if not DATA_FILE.exists():
        print(f"Error: Data file not found at {DATA_FILE}")
        return

    df = pd.read_csv(DATA_FILE)

    # Filter outlier trials (> 1000 ms)
    df.loc[df['rt'] > 1000, 'rt'] = np.nan
    df = df.dropna(subset=['rt'])
    df = df.sort_values(['subject_id', 'block', 'run_index', 'go_position'])

    # Compute session-wise global Z-score per subject
    subj_global_stats = df.groupby('subject_id')['rt'].agg(
        global_mean='mean', global_std='std'
    ).reset_index()
    df = df.merge(subj_global_stats, on='subject_id')
    df['rt_zscore'] = (df['rt'] - df['global_mean']) / df['global_std'].replace(0, np.nan)
    df = df.dropna(subset=['rt_zscore'])

    df_filtered = df[(df['go_position'] >= -1) & (df['go_position'] <= MAX_POS)].copy()

    # Aggregate mean Z-scored RT per subject and position
    subj_pos = df_filtered.groupby(['subject_id', 'go_position']).agg(
        rt_zscore=('rt_zscore', 'mean'),
        count=('rt_zscore', 'count')
    ).reset_index()

    # Classify subjects into 5 strategies
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        trends_df = subj_pos.groupby('subject_id').apply(fit_weighted_trends).reset_index().dropna()

    pivot_df_z_long = subj_pos.merge(trends_df[['subject_id', 'strategy']], on='subject_id')
    pivot_df_z_long['go_position'] = pd.to_numeric(pivot_df_z_long['go_position'])

    # Merge strategy back to trial-level data for grouped Go run distributions
    df_filtered_strat = df_filtered.merge(trends_df[['subject_id', 'strategy']], on='subject_id')

    # Compute strategy counts and percentages for Panel B legend
    strat_counts = trends_df['strategy'].value_counts()
    total_subjects = len(trends_df)
    strat_order = [
        'Stable',
        'Slowing Down',
        'Speeding Up',
        'Fast-then-Slow',
        'Slow-then-Fast'
    ]
    strat_labels_with_stats = {
        s: f"{s} (N={strat_counts.get(s, 0)}, {strat_counts.get(s, 0) / total_subjects * 100:.1f}%)"
        for s in strat_order
    }

    # --- 3. VISUALIZATION SETTINGS ---
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })

    # Harmonious, colorblind-friendly academic palette
    pal = {
        'Stable': '#4477AA',
        'Slowing Down': '#CC5555',
        'Speeding Up': '#228866',
        'Fast-then-Slow': '#E69F00',
        'Slow-then-Fast': '#8856A7'
    }
    global_color = '#1A1A1A'

    fig = plt.figure(figsize=(13.5, 6.8))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.34)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.28)
    gs_bot = gs_outer[1].subgridspec(1, 5, wspace=0.10)

    right_ylabel = 'Go Run Proportion (%)' if USE_PROPORTION else 'Go Run Trial Count'

    def draw_stop_divider(ax, show_label=False):
        ax.axvline(x=0, color='#777777', linestyle='--', linewidth=1.1, zorder=2, alpha=0.75)
        if show_label:
            y_min, y_max = ax.get_ylim()
            ax.text(
                0, y_max - (y_max - y_min) * 0.04, 'Stop',
                color='#555555', ha='center', va='top', fontsize=8.5,
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', pad=1.2),
                zorder=15
            )

    def add_panel_label(ax, label, x=-0.10, y=1.04):
        ax.text(
            x, y, label, transform=ax.transAxes,
            fontsize=13, fontweight='bold', va='bottom', ha='left', color='black'
        )

    # --- PANEL A: Global + 5 Strategy Mean +/- SEM Trajectories + Dual Y-Axis ---
    ax_global = fig.add_subplot(gs_top[0, 0])
    ax_global_r = ax_global.twinx()

    global_dist = compute_go_run_dist(df_filtered_strat, use_proportion=USE_PROPORTION)
    ax_global_r.bar(
        global_dist.index, global_dist.values,
        width=0.72, color='#bdc3c7', alpha=0.20, edgecolor='none', zorder=1
    )
    ax_global_r.set_ylabel(right_ylabel, fontsize=9.5, color=RIGHT_AXIS_COLOR)
    ax_global_r.tick_params(axis='y', colors=RIGHT_AXIS_COLOR, labelsize=8.5)
    ax_global_r.set_ylim(0, global_dist.max() * 1.25)
    ax_global_r.spines['top'].set_visible(False)
    ax_global_r.spines['right'].set_color(RIGHT_AXIS_COLOR)

    ax_global.set_zorder(ax_global_r.get_zorder() + 1)
    ax_global.patch.set_visible(False)
    ax_global.axhline(0, color='#95a5a6', linestyle=':', linewidth=0.9, zorder=2)

    # 5 strategy trajectories (Mean +/- SEM)
    sns.lineplot(
        data=pivot_df_z_long, x='go_position', y='rt_zscore',
        hue='strategy', hue_order=strat_order, palette=pal,
        errorbar='se', marker='o', markersize=3.0,
        linewidth=1.5, alpha=0.85, ax=ax_global, legend=False, zorder=8
    )

    # Global mean trajectory (Mean +/- SEM) on top
    sns.lineplot(
        data=pivot_df_z_long, x='go_position', y='rt_zscore',
        errorbar='se', marker='o', markersize=3.8,
        ax=ax_global, color=global_color, linewidth=2.3,
        legend=False, zorder=12
    )

    ax_global.set_xlabel('Go Trial Position', fontsize=9.5)
    ax_global.set_ylabel('Z-Scored RT', fontsize=9.5)
    ax_global.set_xticks(range(-1, MAX_POS + 1))
    ax_global.tick_params(axis='both', labelsize=8.5)
    ax_global.set_xlim(-1.6, MAX_POS + 0.6)
    ax_global.spines['top'].set_visible(False)
    draw_stop_divider(ax_global, show_label=True)
    add_panel_label(ax_global, 'A', x=-0.10, y=1.03)

    # --- PANEL B: Mathematical Feature Space (Vertex vs Curve) ---
    ax_scatter = fig.add_subplot(gs_top[0, 1])
    valid_vertex_df = trends_df[trends_df['vertex'] != -999].copy()
    valid_vertex_df['strategy_legend'] = valid_vertex_df['strategy'].map(strat_labels_with_stats)

    legend_order = [strat_labels_with_stats[s] for s in strat_order]
    pal_legend = {strat_labels_with_stats[s]: pal[s] for s in strat_order}

    sns.scatterplot(
        data=valid_vertex_df, x='vertex', y='quadratic_curve',
        hue='strategy_legend', hue_order=legend_order, palette=pal_legend,
        alpha=0.52, s=13, ax=ax_scatter, edgecolor='none'
    )
    ax_scatter.axhline(0, color='#444444', linestyle='--', linewidth=0.9, alpha=0.6)
    ax_scatter.axvspan(FIT_START_POS, MAX_POS, color='gray', alpha=0.08, zorder=0)
    ax_scatter.axhspan(-STABLE_CURVE_THRES, STABLE_CURVE_THRES, color='gray', alpha=0.08, zorder=0)
    ax_scatter.set_xlabel('Vertex Position', fontsize=9.5)
    ax_scatter.set_ylabel('Quadratic Curve Coefficient', fontsize=9.5)
    ax_scatter.set_xticks([-5, 0, FIT_START_POS, 10, 15, MAX_POS, 25])
    ax_scatter.tick_params(axis='both', labelsize=8.5)
    ax_scatter.set_xlim(-5, MAX_POS + 5)
    ax_scatter.set_ylim(-0.12, 0.14)
    ax_scatter.spines['top'].set_visible(False)
    ax_scatter.spines['right'].set_visible(False)

    leg = ax_scatter.legend(
        title=None, loc='upper right', fontsize=7.8,
        markerscale=1.4, handletextpad=0.3, borderpad=0.4, labelspacing=0.35,
        frameon=True, framealpha=0.92, facecolor='white', edgecolor='#dcdde1'
    )
    for handle in leg.legend_handles:
        handle.set_alpha(0.9)

    add_panel_label(ax_scatter, 'B', x=-0.15, y=1.03)

    # --- PANEL C: 5 Strategy Subplots with Grouped Dual Y-Axis ---
    axes_strat = []
    random.seed(42)

    grouped_dists = {}
    for strategy in strat_order:
        strat_trials = df_filtered_strat[df_filtered_strat['strategy'] == strategy]
        grouped_dists[strategy] = compute_go_run_dist(strat_trials, use_proportion=USE_PROPORTION)

    shared_r_ymax = max(d.max() for d in grouped_dists.values()) * 1.35 if USE_PROPORTION else None

    for i, strategy in enumerate(strat_order):
        ax_strat = fig.add_subplot(
            gs_bot[0, i],
            sharey=axes_strat[0] if i > 0 else None
        )
        axes_strat.append(ax_strat)

        ax_strat_r = ax_strat.twinx()

        # Grouped Go run bars on right y-axis
        dist_s = grouped_dists[strategy]
        ax_strat_r.bar(
            dist_s.index, dist_s.values,
            width=0.72, color=pal[strategy], alpha=0.14, edgecolor='none', zorder=1
        )
        ax_strat_r.spines['top'].set_visible(False)

        if USE_PROPORTION:
            ax_strat_r.set_ylim(0, shared_r_ymax)
            if i == len(strat_order) - 1:
                ax_strat_r.set_ylabel(right_ylabel, fontsize=9.5, color=RIGHT_AXIS_COLOR)
                ax_strat_r.tick_params(axis='y', colors=RIGHT_AXIS_COLOR, labelsize=8.5)
                ax_strat_r.spines['right'].set_color(RIGHT_AXIS_COLOR)
            else:
                ax_strat_r.tick_params(axis='y', labelright=False, right=False)
                ax_strat_r.spines['right'].set_visible(False)
        else:
            ax_strat_r.set_ylim(0, dist_s.max() * 1.35)
            ax_strat_r.tick_params(axis='y', colors=RIGHT_AXIS_COLOR, labelsize=7.5)
            ax_strat_r.spines['right'].set_color(RIGHT_AXIS_COLOR)
            if i == len(strat_order) - 1:
                ax_strat_r.set_ylabel(right_ylabel, fontsize=9.5, color=RIGHT_AXIS_COLOR)

        # Ensure lines sit cleanly above bars
        ax_strat.set_zorder(ax_strat_r.get_zorder() + 1)
        ax_strat.patch.set_visible(False)
        ax_strat.spines['top'].set_visible(False)
        ax_strat.axhline(0, color='#95a5a6', linestyle=':', linewidth=0.8, zorder=2)

        strat_data = pivot_df_z_long[pivot_df_z_long['strategy'] == strategy]
        strat_subjs = trends_df[trends_df['strategy'] == strategy]['subject_id'].tolist()

        # Plot 10 randomly sampled individual trajectories
        if len(strat_subjs) >= 10:
            sampled_subjs = random.sample(strat_subjs, 10)
            for subj in sampled_subjs:
                subj_data = strat_data[strat_data['subject_id'] == subj]
                ax_strat.plot(
                    subj_data['go_position'], subj_data['rt_zscore'],
                    color=pal[strategy], alpha=0.14, linewidth=0.95, zorder=5
                )

        # Plot group mean trajectory with SEM
        sns.lineplot(
            data=strat_data, x='go_position', y='rt_zscore',
            errorbar='se', marker='o', markersize=3.0,
            ax=ax_strat, color=pal[strategy], linewidth=2.0, zorder=10
        )

        # Clean in-plot strategy label shifted to the right of x=0 divider
        ax_strat.text(
            0.13, 0.96, strategy, transform=ax_strat.transAxes,
            fontsize=8.5, fontweight='bold', color=pal[strategy],
            va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.78, edgecolor='none', pad=1.2),
            zorder=15
        )

        ax_strat.set_xticks([-1, 5, 10, 15, MAX_POS])
        ax_strat.tick_params(axis='both', labelsize=8.5)
        ax_strat.set_xlim(-1.6, MAX_POS + 0.6)
        ax_strat.set_ylim(*STRAT_YLIM)
        draw_stop_divider(ax_strat, show_label=False)

        if i == 2:
            ax_strat.set_xlabel('Go Trial Position', fontsize=9.5)
        else:
            ax_strat.set_xlabel('')

        if i == 0:
            ax_strat.set_ylabel('Z-Scored RT', fontsize=9.5)
            add_panel_label(ax_strat, 'C', x=-0.26, y=1.04)
        else:
            ax_strat.set_ylabel('')
            ax_strat.tick_params(labelleft=False)

    plt.subplots_adjust(top=0.93, bottom=0.09, left=0.06, right=0.94)

    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_IMG, dpi=300, bbox_inches='tight')
    print(f"Publication-quality PNG saved to: {OUTPUT_IMG}")

    if SAVE_PDF:
        pdf_path = OUTPUT_IMG.with_suffix('.pdf')
        plt.savefig(pdf_path, bbox_inches='tight')
        print(f"Publication-quality PDF saved to: {pdf_path}")


if __name__ == "__main__":
    main()