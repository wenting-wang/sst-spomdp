import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --- 1. CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = BASE_DIR / 'data' / 'raw' / 'subject_go_runs_detailed.csv'
OUTPUT_IMG = BASE_DIR / 'results' / 'figures' / 'others' / 'reactive.png'

SAVE_PDF = False
INCLUDE_ALL_STOP = False  # Set to False for a cleaner 2-condition comparison (SS vs SE)
SSD_MIN = 50
SSD_MAX = 750
MIN_SUBJ_PER_SSD = 20     # Exclude ultra-sparse extreme SSD bins from line plots
RIGHT_AXIS_COLOR = '#999999'


def draw_bracket(ax, x1, x2, y, h, text, color='#333333', fontsize=8.5):
    """Draw a clean horizontal bracket with centered label above data."""
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=color, linewidth=1.0, zorder=10)
    ax.text(
        (x1 + x2) / 2.0, y + h * 0.45, text,
        ha='center', va='bottom', fontsize=fontsize, fontweight='bold', color=color, zorder=10
    )


def plot_box_scatter(ax, data, y_col, hue_order, pal, x_tick_labels, ylabel):
    """Draw publication-grade box plot overlaid on faint jittered subject points."""
    ax.axhline(0, color='#777777', linestyle='--', linewidth=1.0, zorder=1, alpha=0.75)

    # Jittered subject-level scatter underneath
    sns.stripplot(
        data=data, x='stop_outcome', y=y_col,
        hue='stop_outcome', order=hue_order, hue_order=hue_order,
        palette=pal, jitter=0.22, size=1.8, alpha=0.12,
        edgecolor='none', ax=ax, legend=False, zorder=2
    )
    for col in ax.collections:
        col.set_rasterized(True)

    # Clean box plot on top (outliers hidden since scatter already displays them)
    sns.boxplot(
        data=data, x='stop_outcome', y=y_col,
        hue='stop_outcome', order=hue_order, hue_order=hue_order,
        palette=pal, width=0.42, showfliers=False,
        boxprops=dict(alpha=0.82, linewidth=1.1, edgecolor='#222222'),
        whiskerprops=dict(linewidth=1.1, color='#222222'),
        capprops=dict(linewidth=1.1, color='#222222'),
        medianprops=dict(linewidth=1.6, color='#111111'),
        ax=ax, legend=False, zorder=4
    )

    ax.set_xlabel('')
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xticks(range(len(hue_order)))
    ax.set_xticklabels(x_tick_labels)
    ax.tick_params(axis='both', labelsize=8.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def main():
    print("Loading detailed data for Reactive Control analysis...")
    if not DATA_FILE.exists():
        print(f"Error: Data file not found at {DATA_FILE}")
        return

    df = pd.read_csv(DATA_FILE)

    # Filter outlier RTs (> 1000 ms)
    df.loc[df['rt'] > 1000, 'rt'] = np.nan

    # Keep local window around Stop trial (-1, 0, 1, 2, 3) and valid SSD range (50-750 ms)
    df_local = df[df['go_position'].isin([-1, 0, 1, 2, 3])].copy()
    df_local = df_local.dropna(subset=['stop_acc', 'stop_ssd'])
    df_local = df_local[df_local['stop_ssd'].between(SSD_MIN, SSD_MAX)]

    # Map Stop Accuracy
    acc_map = {1: 'Stop Success', 0: 'Stop Error', 1.0: 'Stop Success', 0.0: 'Stop Error'}
    df_local['stop_outcome'] = df_local['stop_acc'].map(acc_map)
    df_local = df_local.dropna(subset=['stop_outcome'])

    if INCLUDE_ALL_STOP:
        df_local_all = df_local.copy()
        df_local_all['stop_outcome'] = 'All Stop'
        df_local_comb = pd.concat([df_local, df_local_all], ignore_index=True)
        hue_order = ['Stop Success', 'Stop Error', 'All Stop']
        x_tick_labels = ['Stop\nSuccess', 'Stop\nError', 'All\nStop']
    else:
        df_local_comb = df_local.copy()
        hue_order = ['Stop Success', 'Stop Error']
        x_tick_labels = ['Stop\nSuccess', 'Stop\nError']

    # --- A. SUBJECT-LEVEL LOCAL TRAJECTORY (pos = -1, 0, 1, 2, 3) ---
    subj_traj = (
        df_local_comb.dropna(subset=['rt'])
        .groupby(['subject_id', 'stop_outcome', 'go_position'])['rt']
        .mean()
        .reset_index()
    )

    # --- B & C. CALCULATE PSR AND REBOUND PER RUN ---
    # Only require [-1, 1, 2] so runs of length 2 are not dropped from PSR/Rebound metrics
    df_go = df_local[df_local['go_position'].isin([-1, 1, 2])].dropna(subset=['rt'])
    pivot_df = df_go.pivot_table(
        index=['subject_id', 'block', 'run_index', 'stop_acc', 'stop_ssd', 'stop_outcome'],
        columns='go_position',
        values='rt'
    ).reset_index()

    if not {-1, 1, 2}.issubset(pivot_df.columns):
        print("Error: Missing required go_positions (-1, 1, 2) in the data.")
        return

    pivot_df = pivot_df.dropna(subset=[-1, 1, 2]).copy()
    pivot_df['psr'] = pivot_df[1] - pivot_df[-1]       # Post-Stop Response: RT(1) - RT(-1)
    pivot_df['rebound'] = pivot_df[2] - pivot_df[1]    # Reactive Rebound: RT(2) - RT(1)

    if INCLUDE_ALL_STOP:
        pivot_all = pivot_df.copy()
        pivot_all['stop_outcome'] = 'All Stop'
        combined_runs = pd.concat([pivot_df, pivot_all], ignore_index=True)
    else:
        combined_runs = pivot_df.copy()

    # Aggregate to subject level
    subj_metrics = (
        combined_runs.groupby(['subject_id', 'stop_outcome'])[['psr', 'rebound']]
        .mean()
        .reset_index()
    )

    subj_ssd_metrics = (
        combined_runs.groupby(['subject_id', 'stop_outcome', 'stop_ssd'])[['psr', 'rebound']]
        .mean()
        .reset_index()
    )

    # Filter sparse extreme SSDs based on total unique subject count
    ssd_subj_counts = pivot_df.groupby('stop_ssd')['subject_id'].nunique()
    valid_ssds = ssd_subj_counts[ssd_subj_counts >= MIN_SUBJ_PER_SSD].index
    subj_ssd_filtered = subj_ssd_metrics[subj_ssd_metrics['stop_ssd'].isin(valid_ssds)].copy()

    # Compute SSD trial proportion (%) for dual y-axis background bars
    ssd_trial_counts = pivot_df[pivot_df['stop_ssd'].isin(valid_ssds)]['stop_ssd'].value_counts().sort_index()
    ssd_prop = (ssd_trial_counts / ssd_trial_counts.sum()) * 100.0
    ssd_diffs = np.diff(ssd_prop.index.values)
    bar_width = float(np.median(ssd_diffs)) * 0.72 if len(ssd_diffs) > 0 else 30.0

    # --- 2. VISUALIZATION SETTINGS ---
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

    # Colorblind-friendly palette without red/green ambiguity
    pal = {
        'Stop Success': '#2B6CB0',
        'Stop Error': '#D97706',
        'All Stop': '#4A5568'
    }

    fig = plt.figure(figsize=(10.5, 6.8))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.35)
    gs_top = gs_outer[0].subgridspec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.28)
    gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.28)

    def add_panel_label(ax, label, x=-0.14, y=1.04):
        ax.text(
            x, y, label, transform=ax.transAxes,
            fontsize=13, fontweight='bold', va='bottom', ha='left', color='black'
        )

    # --- PANEL A: Local RT Trajectory (-1 -> 1 -> 2 -> 3 solid lines, pos=0 standalone Stop Error point) ---
    ax_traj = fig.add_subplot(gs_top[0, 0])
    ax_traj.axvline(x=0, color='#888888', linestyle='--', linewidth=1.0, zorder=1, alpha=0.7)

    traj_stats = (
        subj_traj.groupby(['stop_outcome', 'go_position'])['rt']
        .agg(mean='mean', sem='sem')
        .reset_index()
    )

    for outcome in hue_order:
        sub = traj_stats[traj_stats['stop_outcome'] == outcome].sort_values('go_position')
        color = pal[outcome]

        go_sub = sub[sub['go_position'].isin([-1, 1, 2, 3])]
        ax_traj.errorbar(
            go_sub['go_position'], go_sub['mean'], yerr=go_sub['sem'],
            fmt='-o', color=color, markersize=4.5, linewidth=2.0,
            elinewidth=1.4, capsize=2.5, label=outcome, zorder=5
        )

        if outcome == 'Stop Error':
            stop_pt = sub[sub['go_position'] == 0]
            if not stop_pt.empty:
                ax_traj.errorbar(
                    stop_pt['go_position'], stop_pt['mean'], yerr=stop_pt['sem'],
                    fmt='o', color=color, markersize=5.0,
                    elinewidth=1.4, capsize=2.5, zorder=6
                )

    y_min, y_max = ax_traj.get_ylim()
    y_span = y_max - y_min
    ax_traj.set_ylim(y_min - y_span * 0.05, y_max + y_span * 0.24)

    bracket_y1 = y_max + y_span * 0.13
    bracket_y2 = y_max + y_span * 0.05
    bracket_h = y_span * 0.025
    draw_bracket(ax_traj, -1, 1, bracket_y1, bracket_h, 'PSR (Post-Stop Response)')
    draw_bracket(ax_traj, 1, 2, bracket_y2, bracket_h, 'Rebound')

    ax_traj.set_xlabel('Go Trial Position', fontsize=9.5)
    ax_traj.set_ylabel('Mean RT (ms)', fontsize=9.5)
    ax_traj.set_xticks([-1, 0, 1, 2, 3])
    ax_traj.set_xticklabels(['Pre-Stop\nGo (-1)', 'Stop\n(0)', 'Post-Stop\nGo (1)', 'Go\n(2)', 'Go\n(3)'])
    ax_traj.tick_params(axis='both', labelsize=8.2)
    ax_traj.set_xlim(-1.35, 3.35)
    ax_traj.spines['top'].set_visible(False)
    ax_traj.spines['right'].set_visible(False)
    ax_traj.legend(
        title='Stop Outcome', title_fontsize=8.2, loc='lower right', fontsize=8.0,
        frameon=True, framealpha=0.9, facecolor='white', edgecolor='#dcdde1'
    )
    add_panel_label(ax_traj, 'A', x=-0.16, y=1.04)

    # --- PANEL B: Post-Stop Response (PSR) Box + Scatter ---
    ax_psr = fig.add_subplot(gs_top[0, 1])
    plot_box_scatter(
        ax_psr, subj_metrics, 'psr', hue_order, pal,
        x_tick_labels, r'$\Delta$RT (PSR) (ms)'
    )
    add_panel_label(ax_psr, 'B', x=-0.18, y=1.04)

    # --- PANEL C: Reactive Rebound Box + Scatter ---
    ax_rec = fig.add_subplot(gs_top[0, 2])
    plot_box_scatter(
        ax_rec, subj_metrics, 'rebound', hue_order, pal,
        x_tick_labels, r'$\Delta$RT (Rebound) (ms)'
    )
    add_panel_label(ax_rec, 'C', x=-0.18, y=1.04)

    # --- HELPER FOR ROW 2 (SSD LINEPLOTS + DUAL Y-AXIS) ---
    def plot_ssd_panel(ax, y_col, ylabel, panel_label, show_right_label=False):
        ax_r = ax.twinx()
        ax_r.bar(
            ssd_prop.index, ssd_prop.values,
            width=bar_width, color='#bdc3c7', alpha=0.22, edgecolor='none', zorder=1
        )
        ax_r.set_ylim(0, ssd_prop.max() * 1.35)
        ax_r.spines['top'].set_visible(False)
        ax_r.spines['right'].set_color(RIGHT_AXIS_COLOR)
        ax_r.tick_params(axis='y', colors=RIGHT_AXIS_COLOR, labelsize=8.5)
        if show_right_label:
            ax_r.set_ylabel('SSD Trial Proportion (%)', fontsize=9.5, color=RIGHT_AXIS_COLOR)

        ax.set_zorder(ax_r.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.axhline(0, color='#777777', linestyle='--', linewidth=1.0, zorder=2, alpha=0.75)

        sns.lineplot(
            data=subj_ssd_filtered, x='stop_ssd', y=y_col,
            hue='stop_outcome', hue_order=hue_order, palette=pal,
            errorbar='se', marker='o', markersize=3.5, linewidth=1.9,
            ax=ax, legend=False, zorder=8
        )

        ax.set_xlabel('Stop Signal Delay (ms)', fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xlim(SSD_MIN - 25, SSD_MAX + 25)
        ax.set_xticks(range(SSD_MIN, SSD_MAX + 1, 100))
        ax.tick_params(axis='both', labelsize=8.5)
        ax.spines['top'].set_visible(False)
        add_panel_label(ax, panel_label, x=-0.12, y=1.04)

    # --- PANEL D: PSR across SSD ---
    ax_ssd_psr = fig.add_subplot(gs_bot[0, 0])
    plot_ssd_panel(
        ax_ssd_psr, 'psr', r'Mean $\Delta$RT (PSR) (ms)', 'D',
        show_right_label=False
    )

    # --- PANEL E: Rebound across SSD ---
    ax_ssd_rec = fig.add_subplot(gs_bot[0, 1])
    plot_ssd_panel(
        ax_ssd_rec, 'rebound', r'Mean $\Delta$RT (Rebound) (ms)', 'E',
        show_right_label=True
    )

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