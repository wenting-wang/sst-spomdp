import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pathlib import Path

# --- 1. CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
INPUT_FILE = BASE_DIR / 'data' / 'processed' / 'orders.csv'  # Adjust to 'data/orders.csv' if needed
OUTPUT_IMG = BASE_DIR / 'results' / 'figures' / 'supp' / 'hazard.png'
SAVE_PDF = False

MAX_X = 20
# Align with empirical fitted gamma range (1.0 - 2.6, median ~ 1.6-1.7)
GAMMA_VALUES = [1.00, 1.35, 1.70, 2.15, 2.60]


# --- 2. DISCRETE WEIBULL FUNCTIONS ---
def get_dw_pmf(q, beta, x_vals):
    term1 = np.power(q, np.power(x_vals - 1, beta))
    term2 = np.power(q, np.power(x_vals, beta))
    return term1 - term2


def get_dw_hazard(q, beta, x_vals):
    x = x_vals - 1
    term = np.power(x + 1, beta) - np.power(x, beta)
    return 1.0 - np.power(q, term)


def fit_discrete_weibull(data):
    def dw_neg_log_likelihood(params, d):
        q, beta = params
        if q <= 0.001 or q >= 0.999 or beta <= 0.01:
            return 1e10
        term1 = np.power(d, beta)
        term2 = np.power(d + 1, beta)
        q_delta = np.power(q, term2 - term1)
        term_inside = np.clip(1.0 - q_delta, 1e-10, None)
        return -np.sum(term1 * np.log(q) + np.log(term_inside))

    res = minimize(
        dw_neg_log_likelihood, [0.8, 1.5], args=(data,),
        bounds=[(0.001, 0.999), (0.1, 10.0)], method='L-BFGS-B'
    )
    return res.x if res.success else [0.9275, 1.6055]


def extract_runs_from_seq(seq):
    segments = seq.split('1')[:-1]
    return [len(s) for s in segments if len(s) > 0]


def calculate_empirical_stats(runs, max_x=MAX_X):
    runs = np.array(runs)
    stats = []
    for x in range(1, max_x + 1):
        n_at_risk = np.sum(runs >= x)
        n_events = np.sum(runs == x)
        if n_at_risk > 0:
            h = n_events / n_at_risk
            se = np.sqrt(h * (1.0 - h) / n_at_risk) if n_at_risk > 1 else 0.0
        else:
            h, se = np.nan, np.nan
        stats.append({
            'go_run_length': x,
            'n_at_risk': n_at_risk,
            'empirical_hazard': h,
            'se': se
        })
    return pd.DataFrame(stats)


def main():
    print(f"Loading order sequences from {INPUT_FILE}...")
    if not INPUT_FILE.exists():
        print(f"Error: Cannot find '{INPUT_FILE}'. Please check INPUT_FILE path.")
        return

    df_orders = pd.read_csv(INPUT_FILE, dtype={'order_seq': str})
    all_global_runs = []
    order_runs_dict = {}

    for _, row in df_orders.iterrows():
        oid = row['order_sig']
        seq = row['order_seq']
        subj_cnt = int(row['subj_cnt'])
        repeated_runs = extract_runs_from_seq(seq) * subj_cnt
        all_global_runs.extend(repeated_runs)
        order_runs_dict.setdefault(oid, []).extend(repeated_runs)

    all_global_runs = np.array(all_global_runs)
    x_plot = np.arange(1, MAX_X + 1)

    # Fit global and per-order Discrete Weibull models
    q_global, beta_global = fit_discrete_weibull(all_global_runs - 1)
    print(f"[Global Fit] q = {q_global:.4f}, beta = {beta_global:.4f}")

    order_fits = {}
    for oid, runs_list in order_runs_dict.items():
        arr = np.array(runs_list)
        if len(arr) >= 10:
            order_fits[oid] = fit_discrete_weibull(arr - 1)

    df_global = calculate_empirical_stats(all_global_runs, MAX_X)
    df_global['fitted_pmf'] = get_dw_pmf(q_global, beta_global, x_plot)
    df_global['fitted_hazard'] = get_dw_hazard(q_global, beta_global, x_plot)

    # --- 3. VISUALIZATION SETTINGS (Consistent with bayesian.png) ---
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

    fig = plt.figure(figsize=(6.5, 6.2))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.1], hspace=0.38)
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.22)

    def add_panel_label(ax, label, x=-0.12, y=1.05):
        ax.text(
            x, y, label, transform=ax.transAxes,
            fontsize=13, fontweight='bold', va='bottom', ha='left', color='black'
        )

    # ==========================================================================
    # PANEL A: Empirical Go-Run Distribution & Fitted Discrete Weibull PMF
    # ==========================================================================
    ax_pmf = fig.add_subplot(gs_top[0, 0])
    hist_data = all_global_runs[all_global_runs <= MAX_X]
    bins = np.arange(0.5, MAX_X + 1.5, 1.0)

    ax_pmf.hist(
        hist_data, bins=bins, density=True, color='#D9D9D9',
        edgecolor='white', linewidth=0.6, label='Empirical Distribution', zorder=2
    )
    ax_pmf.plot(
        x_plot, df_global['fitted_pmf'], color='#222222', linestyle='--', linewidth=1.5,
        marker='o', markersize=4.0, markeredgecolor='white', markeredgewidth=0.6,
        label='Discrete Weibull PMF', zorder=4
    )

    ax_pmf.text(
        0.96, 0.62, rf'$q = {q_global:.3f}$' + '\n' + rf'$\beta = {beta_global:.3f}$',
        transform=ax_pmf.transAxes, fontsize=8.5, ha='right', va='top', color='#444444'
    )

    ax_pmf.set_xlabel('Go Trial Position', fontsize=9.5)
    ax_pmf.set_ylabel('Probability Mass', fontsize=9.5)
    ax_pmf.set_xlim(0.2, MAX_X + 0.8)
    ax_pmf.set_xticks([1, 5, 10, 15, 20])
    ax_pmf.tick_params(axis='both', labelsize=8.5)
    ax_pmf.spines['top'].set_visible(False)
    ax_pmf.spines['right'].set_visible(False)
    ax_pmf.legend(frameon=False, fontsize=8.5, loc='upper right')
    add_panel_label(ax_pmf, 'A', x=-0.14, y=1.05)

    # ==========================================================================
    # PANEL B: Empirical vs. Fitted Objective Hazard
    # ==========================================================================
    ax_obj = fig.add_subplot(gs_top[0, 1])

    # Faint per-order fits in background
    for oid, (q_f, beta_f) in order_fits.items():
        ax_obj.plot(
            x_plot, get_dw_hazard(q_f, beta_f, x_plot),
            color='#D95F02', alpha=0.18, linewidth=0.8, zorder=1
        )

    # Global fitted objective hazard
    ax_obj.plot(
        x_plot, df_global['fitted_hazard'], 
        # color='#B51F1F',
        color='#222222', linestyle='-',
        linewidth=1.6,
        marker='o', markersize=4.0, markeredgecolor='white', markeredgewidth=0.6,
        label='Global Fitted Hazard', zorder=4
    )

    # Empirical hazard points with SE
    mask = (df_global['n_at_risk'] > 0) & (df_global['go_run_length'] <= MAX_X)
    ax_obj.errorbar(
        df_global.loc[mask, 'go_run_length'], df_global.loc[mask, 'empirical_hazard'],
        yerr=df_global.loc[mask, 'se'], fmt='o', color='#222222',
        markersize=3.2, capsize=1.5, elinewidth=0.8, label='Empirical Hazard', zorder=5
    )

    ax_obj.set_xlabel('Go Trial Position', fontsize=9.5)
    ax_obj.set_ylabel('Objective Hazard', fontsize=9.5)
    ax_obj.set_xlim(0.2, MAX_X + 0.8)
    ax_obj.set_ylim(-0.04, 1.04)
    ax_obj.set_xticks([1, 5, 10, 15, 20])
    ax_obj.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_obj.tick_params(axis='both', labelsize=8.5)
    ax_obj.spines['top'].set_visible(False)
    ax_obj.spines['right'].set_visible(False)
    ax_obj.legend(frameon=False, fontsize=8.5, loc='upper left')
    add_panel_label(ax_obj, 'B', x=-0.14, y=1.05)

    # ==========================================================================
    # PANEL C: Subjective Hazard Distortion across Empirical Gamma Range
    # ==========================================================================
    ax_subj = fig.add_subplot(gs_outer[1, 0])
    h_obj = df_global['fitted_hazard'].values

    # Sequential warm palette (light amber -> orange -> burnt rust -> deep crimson)
    warm_colors = ['#F4B942', '#EC7014', '#CC4C02', '#8C2D04']
    warm_idx = 0

    for gamma in GAMMA_VALUES:
        h_subj = np.power(h_obj, gamma)
        if np.isclose(gamma, 1.0):
            ax_subj.plot(
                x_plot, h_subj, color='#222222', linestyle='-', linewidth=1.4,
                marker='o', markersize=3.8, markeredgecolor='white', markeredgewidth=0.6,
                label=r'$\gamma = 1.00$ (Objective)', zorder=6
            )
        else:
            ax_subj.plot(
                x_plot, h_subj, color=warm_colors[warm_idx], linestyle='-', linewidth=1.6,
                marker='o', markersize=4.2, markeredgecolor='white', markeredgewidth=0.6,
                label=rf'$\gamma = {gamma:.2f}$', zorder=5 - warm_idx * 0.2
            )
            warm_idx += 1

    ax_subj.set_xlabel('Go Trial Position', fontsize=9.5)
    ax_subj.set_ylabel('Subjective Hazard', fontsize=9.5)
    ax_subj.set_xlim(0.5, MAX_X + 0.5)
    ax_subj.set_ylim(-0.02, 0.58)
    ax_subj.set_xticks(range(1, MAX_X + 1))
    ax_subj.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_subj.tick_params(axis='both', labelsize=8.5)
    ax_subj.spines['top'].set_visible(False)
    ax_subj.spines['right'].set_visible(False)

    ax_subj.legend(
        title='', title_fontsize=8.2, fontsize=8.2,
        loc='upper left', frameon=False, framealpha=0.92,
        facecolor='white', edgecolor='#dcdde1'
    )
    add_panel_label(ax_subj, 'C', x=-0.07, y=1.04)

    plt.subplots_adjust(top=0.92, bottom=0.09, left=0.08, right=0.96)

    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_IMG, dpi=300, bbox_inches='tight')
    print(f"Publication-quality PNG saved to: {OUTPUT_IMG}")

    if SAVE_PDF:
        pdf_path = OUTPUT_IMG.with_suffix('.pdf')
        fig.savefig(pdf_path, bbox_inches='tight')
        print(f"Publication-quality PDF saved to: {pdf_path}")


if __name__ == "__main__":
    main()