import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
from scipy.stats import beta
from pathlib import Path

# --- 1. CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_IMG = BASE_DIR / 'results' / 'figures' / 'supp' / 'bayesian.png'
SAVE_PDF = False

# Match SPOMDP initial prior (E[r] = b0 / (a0 + b0) = 1/6)
A0 = 0.833
B0 = 0.167
N_GO = 20
ALPHA_VALUES = [0.60, 0.80, 0.95]  # Matches the empirical fitted range (0.6-1.0)
MID_ALPHA_IDX = 1  # Used for the probability density heatmap in Panel B


def get_ab_trajectory(seq, alpha, a0=A0, b0=B0, predictive=True):
    """
    Compute trial-by-trial (a, b) parameters of Beta(b, a) using the SPOMDP leaky update.
    If predictive=True, index i holds the prior BEFORE observing trial i.
    If predictive=False, returns the prior plus all post-trial updates (length = len(seq) + 1).
    """
    a, b = a0, b0
    traj = [(a, b)]
    iter_seq = seq[:-1] if predictive else seq

    for trial in iter_seq:
        if trial == 0:  # Go trial
            a_new = (1.0 - alpha) * a0 + alpha * (a + 1.0)
            b_new = (1.0 - alpha) * b0 + alpha * b
        else:           # Stop trial
            a_new = (1.0 - alpha) * a0 + alpha * a
            b_new = (1.0 - alpha) * b0 + alpha * (b + 1.0)
        a, b = a_new, b_new
        traj.append((a, b))

    return traj


def main():
    print("Generating combined Bayesian component figure...")

    # --- 2. VISUALIZATION SETTINGS ---
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })

    fig = plt.figure(figsize=(10.5, 6.2))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.1], hspace=0.38)
    gs_top = gs_outer[0].subgridspec(1, 3, wspace=0.18)

    def add_panel_label(ax, label, x=-0.16, y=1.06):
        ax.text(
            x, y, label, transform=ax.transAxes,
            fontsize=13, fontweight='bold', va='bottom', ha='left', color='black'
        )

    # Shared sequence for both Panel A and Panel B: 1 Stop followed by 20 Go trials
    seq = [1] + [0] * N_GO

    # ==========================================================================
    # PANEL A: Continuous Density Gradient (1 Stop followed by 20 Go trials)
    # ==========================================================================
    x_grid = np.linspace(0.015, 0.99, 1000)
    cmap_blues = plt.cm.Blues

    axes_a = []
    y_max_cap = 5.0

    for idx, alpha in enumerate(ALPHA_VALUES):
        ax = fig.add_subplot(gs_top[0, idx], sharey=axes_a[0] if idx > 0 else None)
        axes_a.append(ax)

        ab_traj = get_ab_trajectory(seq, alpha=alpha, predictive=False)

        # 1. Initial Prior (solid gray)
        a0_val, b0_val = ab_traj[0]
        ax.plot(x_grid, beta.pdf(x_grid, b0_val, a0_val),
                color='#999999', linestyle='-', linewidth=1.2, zorder=2)

        # 2. Continuous gradient across Go trials (1 to 20) with wider blue contrast (0.90 -> 0.22)
        for step in range(2, len(ab_traj)):
            go_idx = step - 1  # 1 .. N_GO
            intensity = 0.90 - 0.68 * ((go_idx - 1) / (N_GO - 1))
            a_val, b_val = ab_traj[step]
            ax.plot(
                x_grid, beta.pdf(x_grid, b_val, a_val),
                color=cmap_blues(intensity), linestyle='-',
                linewidth=0.8, alpha=0.88, zorder=3
            )

        # 3. After Stop (solid black on top)
        a1_val, b1_val = ab_traj[1]
        ax.plot(x_grid, beta.pdf(x_grid, b1_val, a1_val),
                color='#1A1A1A', linestyle='-', linewidth=1.5, zorder=6)

        # In-plot parameter label
        ax.text(
            0.95, 0.93, rf'$\alpha = {alpha:.2f}$', transform=ax.transAxes,
            fontsize=9.5, fontweight='bold', ha='right', va='top', color='#222222',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1.5)
        )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, y_max_cap)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.tick_params(axis='both', labelsize=8.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if idx == 1:
            ax.set_xlabel('Stop Prior Probability', fontsize=9.5)
        else:
            ax.set_xlabel('')

        if idx == 0:
            ax.set_ylabel('Probability Density', fontsize=9.5)
            add_panel_label(ax, 'A', x=-0.20, y=1.06)
        else:
            ax.tick_params(labelleft=False)

    # Shared legend for Panel A
    legend_handles_a = [
        mlines.Line2D([], [], color='#999999', linewidth=1.2, label='Initial Prior'),
        mlines.Line2D([], [], color='#1A1A1A', linewidth=1.5, label='After Stop'),
        mlines.Line2D([], [], color=cmap_blues(0.60), linewidth=1.1, label='Subsequent Go Trials (1-20, dark to light)')
    ]
    fig.legend(
        handles=legend_handles_a, frameon=False, fontsize=8.5,
        loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=3, columnspacing=1.5
    )

    # ==========================================================================
    # PANEL B: Trial-by-Trial Predictive Trajectory (0 = Stop, 1-20 = Go Run)
    # ==========================================================================
    ax_seq = fig.add_subplot(gs_outer[1, 0])

    positions = np.arange(0, N_GO + 1)  # 0 (Stop), 1..20 (Go)
    y_vals = np.linspace(0.005, 0.68, 500)
    X_mesh, Y_mesh = np.meshgrid(positions, y_vals)
    Z_mesh = np.zeros_like(X_mesh, dtype=float)

    trajectories = [
        get_ab_trajectory(seq, alpha=a, predictive=True)
        for a in ALPHA_VALUES
    ]

    mid_traj = trajectories[MID_ALPHA_IDX]
    for idx, (a_val, b_val) in enumerate(mid_traj):
        Z_mesh[:, idx] = beta.pdf(y_vals, b_val, a_val)

    # Lighter grayscale colormap so purple trajectories pop cleanly
    base_cmap = plt.get_cmap('Greys')
    custom_gray_cmap = mcolors.LinearSegmentedColormap.from_list(
        'trunc_Greys', base_cmap(np.linspace(0.0, 0.52, 256))
    )
    vmax_val = np.percentile(Z_mesh[np.isfinite(Z_mesh)], 95)
    mesh = ax_seq.pcolormesh(
        X_mesh, Y_mesh, Z_mesh, cmap=custom_gray_cmap,
        shading='nearest', vmin=0, vmax=vmax_val, zorder=1
    )

    cbar = fig.colorbar(mesh, ax=ax_seq, pad=0.015, aspect=30)
    cbar.set_label(
        rf'Density ($\alpha={ALPHA_VALUES[MID_ALPHA_IDX]:.2f}$)',
        fontsize=9.0, rotation=270, labelpad=14, color='#333333'
    )
    cbar.ax.tick_params(labelsize=8.0, length=2, width=0.6)
    cbar.outline.set_visible(False)

    # Objective baseline stop rate (1/6) with subtle right-aligned label
    ax_seq.axhline(1.0 / 6.0, color='#888888', linestyle=':', linewidth=1.0, alpha=0.8, zorder=2)
    ax_seq.text(
        N_GO + 0.35, 1.0 / 6.0 + 0.015, 'Baseline (1/6)',
        color='#777777', fontsize=7.8, ha='right', va='bottom', zorder=3
    )

    # Sequential purple palette (light -> medium -> dark purple) with crisp white-edged markers
    line_colors = ['#9E9AC8', '#6A51A3', '#3F007D']
    for i, alpha in enumerate(ALPHA_VALUES):
        means = [b_val / (a_val + b_val) for a_val, b_val in trajectories[i]]
        ax_seq.plot(
            positions, means, color=line_colors[i], linestyle='-',
            marker='o', markersize=4.2, markeredgecolor='white', markeredgewidth=0.6,
            linewidth=1.5, label=rf'$\alpha = {alpha:.2f}$', zorder=5
        )

    # Mark Stop trial at position 0
    ax_seq.axvline(x=0, color='#666666', linestyle='--', linewidth=1.0, alpha=0.8, zorder=3)
    ax_seq.text(0, 0.66, 'Stop', color='#555555', fontsize=8.5, ha='center', va='bottom')

    ax_seq.set_xlabel('Go Trial Position (0 = Stop)', fontsize=9.5)
    ax_seq.set_ylabel('Expected Stop Prior', fontsize=9.5)
    ax_seq.set_xlim(-0.5, N_GO + 0.5)
    ax_seq.set_ylim(0.0, 0.65)
    ax_seq.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax_seq.set_xticks(range(0, N_GO + 1))
    ax_seq.tick_params(axis='both', labelsize=8.5)
    ax_seq.spines['top'].set_visible(False)
    ax_seq.spines['right'].set_visible(False)

    ax_seq.legend(
        title='Retention Rate', title_fontsize=8.2, fontsize=8.2,
        loc='upper right', frameon=True, framealpha=0.92,
        facecolor='white', edgecolor='#dcdde1'
    )
    add_panel_label(ax_seq, 'B', x=-0.07, y=1.04)

    plt.subplots_adjust(top=0.90, bottom=0.09, left=0.08, right=0.95)

    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_IMG, dpi=300, bbox_inches='tight')
    print(f"Publication-quality PNG saved to: {OUTPUT_IMG}")

    if SAVE_PDF:
        pdf_path = OUTPUT_IMG.with_suffix('.pdf')
        fig.savefig(pdf_path, bbox_inches='tight')
        print(f"Publication-quality PDF saved to: {pdf_path}")


if __name__ == "__main__":
    main()