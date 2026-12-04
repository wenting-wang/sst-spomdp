import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --- 1. CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_IMG = BASE_DIR / 'results' / 'figures' / 'supp' / 'fusion.png'
SAVE_PDF = False

# Fixed model constants (aligned with spomdp.py & global Discrete Weibull fit)
A0 = 0.833
B0 = 0.167
Q_GLOBAL = 0.9275
BETA_GLOBAL = 1.6055
N_GO = 20

# Baseline parameter values when holding other parameters constant
BASE_ALPHA = 0.80
BASE_GAMMA = 1.70
BASE_RHO = 6.0

# Parameter sweeps
ALPHA_SWEEP = [0.60, 0.80, 0.95]
GAMMA_SWEEP = [1.00, 1.35, 1.70, 2.15, 2.60]
RHO_SWEEP = [0.5, 1.0, 2.0, 4.0, 6.0]


# --- 2. MODEL FUNCTIONS ---
def get_dw_hazard(q, beta, x_vals):
    """Objective Discrete Weibull hazard for Go trial positions 1..N_GO."""
    x = x_vals - 1
    term = np.power(x + 1, beta) - np.power(x, beta)
    return 1.0 - np.power(q, term)


def get_prior_trajectory(alpha, n_go=N_GO, a0=A0, b0=B0):
    """
    Simulate 1 Stop trial followed by n_go Go trials (predictive prior before each Go trial).
    Returns expected stop prior E[r] at Go trial positions 1..n_go.
    """
    seq = [1] + [0] * n_go
    a, b = a0, b0
    means = []

    for trial in seq[:-1]:
        if trial == 0:  # Go trial
            a_new = (1.0 - alpha) * a0 + alpha * (a + 1.0)
            b_new = (1.0 - alpha) * b0 + alpha * b
        else:           # Stop trial
            a_new = (1.0 - alpha) * a0 + alpha * a
            b_new = (1.0 - alpha) * b0 + alpha * (b + 1.0)
        a, b = a_new, b_new
        means.append(b / (a + b))

    return np.array(means, dtype=float)


def logit(p):
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def fuse_linear_hazard(mu, h_subj, rho):
    """Method 1 (Current SPOMDP): logit(r) = logit(mu) + rho * eta"""
    return sigmoid(logit(mu) + rho * h_subj)


def fuse_logit_hazard(mu, h_subj, rho):
    """Method 2 (Logit-Hazard): logit(r) = logit(mu) + rho * logit(eta)"""
    return sigmoid(logit(mu) + rho * logit(h_subj))


# --- 3. PLOTTING ---
def style_axis(ax, show_xlabel=False, show_ylabel=False, ylabel=''):
    ax.set_xlim(0.2, N_GO + 0.8)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.tick_params(axis='both', labelsize=8.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if show_xlabel:
        ax.set_xlabel('Go Trial Position', fontsize=9.5)
    if show_ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5)
    else:
        ax.tick_params(labelleft=False)


def main():
    print("Generating fusion method comparison figure...")

    x_plot = np.arange(1, N_GO + 1)
    h_obj = get_dw_hazard(Q_GLOBAL, BETA_GLOBAL, x_plot)
    base_mu = get_prior_trajectory(BASE_ALPHA)
    base_h_subj = np.power(h_obj, BASE_GAMMA)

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

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4))
    plt.subplots_adjust(wspace=0.18, hspace=0.34, left=0.07, right=0.98, top=0.90, bottom=0.09)

    purple_colors = ['#9E9AC8', '#6A51A3', '#3F007D']
    warm_colors = ['#F4B942', '#EC7014', '#CC4C02', '#8C2D04']
    teal_colors = ['#A1D99B', '#74C476', '#41AB5D', '#238B45', '#005A32']

    methods = [
        (fuse_linear_hazard, r'Method 1: $\mathrm{logit}(\mu) + \rho \cdot \eta$'),
        (fuse_logit_hazard,  r'Method 2: $\mathrm{logit}(\mu) + \rho \cdot \mathrm{logit}(\eta)$')
    ]
    panel_labels = [['A', 'B', 'C'], ['D', 'E', 'F']]

    for row_idx, (fuse_fn, row_title) in enumerate(methods):
        is_bottom = (row_idx == 1)

        # --- COL 1: Varying alpha ---
        ax = axes[row_idx, 0]
        for i, alpha in enumerate(ALPHA_SWEEP):
            mu = get_prior_trajectory(alpha)
            r_final = fuse_fn(mu, base_h_subj, BASE_RHO)
            ax.plot(
                x_plot, r_final, color=purple_colors[i], linewidth=1.6,
                marker='o', markersize=3.6, markeredgecolor='white', markeredgewidth=0.5,
                label=rf'$\alpha = {alpha:.2f}$', zorder=5
            )
        ax.plot(x_plot, base_mu, color='#999999', linestyle=':', linewidth=1.1, label=r'Prior $\mu$ ($\alpha=0.80$)', zorder=2)
        style_axis(ax, show_xlabel=is_bottom, show_ylabel=True, ylabel=r'Expected $r_{\mathrm{final}}$')
        if row_idx == 0:
            ax.set_title(rf'Varying $\alpha$ ($\gamma={BASE_GAMMA:.2f}, \rho={BASE_RHO:.1f}$)', fontsize=9.8, pad=8)
        ax.legend(frameon=False, fontsize=7.6, loc='upper left')
        ax.text(-0.18, 1.05, panel_labels[row_idx][0], transform=ax.transAxes, fontsize=12.5, fontweight='bold')

        # Add row formula banner on the left
        ax.text(
            0.0, 1.16 if row_idx == 0 else 1.05, row_title, transform=ax.transAxes,
            fontsize=9.5, fontweight='bold', color='#222222', ha='left', va='bottom'
        )

        # --- COL 2: Varying gamma ---
        ax = axes[row_idx, 1]
        warm_idx = 0
        for gamma in GAMMA_SWEEP:
            h_subj = np.power(h_obj, gamma)
            r_final = fuse_fn(base_mu, h_subj, BASE_RHO)
            if np.isclose(gamma, 1.0):
                ax.plot(
                    x_plot, r_final, color='#222222', linestyle='--', linewidth=1.4,
                    marker='o', markersize=3.4, markeredgecolor='white', markeredgewidth=0.5,
                    label=r'$\gamma = 1.00$', zorder=6
                )
            else:
                ax.plot(
                    x_plot, r_final, color=warm_colors[warm_idx], linewidth=1.5,
                    marker='o', markersize=3.6, markeredgecolor='white', markeredgewidth=0.5,
                    label=rf'$\gamma = {gamma:.2f}$', zorder=5 - warm_idx * 0.2
                )
                warm_idx += 1
        ax.plot(x_plot, base_mu, color='#999999', linestyle=':', linewidth=1.1, zorder=2)
        style_axis(ax, show_xlabel=is_bottom, show_ylabel=False)
        if row_idx == 0:
            ax.set_title(rf'Varying $\gamma$ ($\alpha={BASE_ALPHA:.2f}, \rho={BASE_RHO:.1f}$)', fontsize=9.8, pad=8)
        ax.legend(frameon=False, fontsize=7.6, loc='upper left', ncol=2, columnspacing=0.8)
        ax.text(-0.08, 1.05, panel_labels[row_idx][1], transform=ax.transAxes, fontsize=12.5, fontweight='bold')

        # --- COL 3: Varying rho ---
        ax = axes[row_idx, 2]
        for i, rho in enumerate(RHO_SWEEP):
            r_final = fuse_fn(base_mu, base_h_subj, rho)
            ax.plot(
                x_plot, r_final, color=teal_colors[i], linewidth=1.5,
                marker='o', markersize=3.6, markeredgecolor='white', markeredgewidth=0.5,
                label=rf'$\rho = {rho:.1f}$', zorder=5
            )
        ax.plot(x_plot, base_mu, color='#999999', linestyle=':', linewidth=1.1, label=r'Prior $\mu$ ($\rho=0$)', zorder=2)
        style_axis(ax, show_xlabel=is_bottom, show_ylabel=False)
        if row_idx == 0:
            ax.set_title(rf'Varying $\rho$ ($\alpha={BASE_ALPHA:.2f}, \gamma={BASE_GAMMA:.2f}$)', fontsize=9.8, pad=8)
        ax.legend(frameon=False, fontsize=7.6, loc='upper left', ncol=2, columnspacing=0.8)
        ax.text(-0.08, 1.05, panel_labels[row_idx][2], transform=ax.transAxes, fontsize=12.5, fontweight='bold')

    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_IMG, dpi=300, bbox_inches='tight')
    print(f"Comparison figure saved to: {OUTPUT_IMG}")

    if SAVE_PDF:
        pdf_path = OUTPUT_IMG.with_suffix('.pdf')
        fig.savefig(pdf_path, bbox_inches='tight')
        print(f"Comparison PDF saved to: {pdf_path}")


if __name__ == "__main__":
    main()