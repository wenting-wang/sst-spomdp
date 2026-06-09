import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import traceback

# --- Directory Setup ---
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(PROJECT_ROOT)) 

from core.models import POMDP
from core import simulation

# --- PLOS CB STYLING SETUP ---
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

STYLE = {
    "label_fontsize": 9,
    "title_fontsize": 10,
    "tick_fontsize": 8,
    "legend_fontsize": 10,   
    "panel_label_size": 12,
    "mean_lw": 1.5,        
    "sim_trace_lw": 0.6,
    "axis_lw": 0.8,
    "marker_size": 2.5,     
}

# --- Configuration & Paths ---
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
RAW_DATA_DIR = DATA_DIR / "example_processed_data"  

OUT_DIR.mkdir(parents=True, exist_ok=True)

FILTER_CSV = DATA_DIR / "example_clinical_behavior.csv"
PARAMS_CSV = DATA_DIR / "example_params_posteriors.csv"
PPC_METRICS_CSV = DATA_DIR / "example_ppc_metrics.csv" 
OUTPUT_IMAGE = OUT_DIR / "fig_ppc_pomdp_vs_rdex.png"

# --- Colors ---
COLOR_OBS = '#808080'      # Grey for Observed
COLOR_POMDP = '#D81B60'    # Pink/Red for POMDP (Mechanistic)
COLOR_RDEX = '#1E88E5'     # Blue for RDEX (Parametric)

N_REPEAT = 30              
N_TRACES_HIGHLIGHT = 3     

# ==========================================
# RDEX STAIRCASE SIMULATOR
# ==========================================
def run_rdex_staircase_multi(n_repeat=30):
    """Simulates the ABCD 360-trial task using RDEX group-average parameters."""
    params = {
        't0': 0.137, 'B': 1.417, 'v_plus': 3.285, 'v_minus': 0.401, 
        'v0': 2.713, 'g': 2.953, 'mu': 0.229, 'sigma': 0.076, 
        'tau': 0.030, 'p_gf': 0.027, 'p_tf': 0.037
    }
    
    all_rows = []
    
    for sim_id in range(n_repeat):
        ssd_sec = 0.050 # Start at 50ms
        
        for t in range(360):
            is_stop = np.random.rand() < (1.0 / 6.0)
            
            # Go Process Accumulation
            v_m = min(params['v0'] + params['g'] * ssd_sec, params['v_plus']) if is_stop else params['v0']
            v_mm = max(params['v0'] - params['g'] * ssd_sec, params['v_minus']) if is_stop else params['v0']
            
            if np.random.rand() < params['p_gf']:
                go_time_m, go_time_mm = np.inf, np.inf
            else:
                go_time_m = np.random.wald(params['B'] / v_m, params['B']**2)
                go_time_mm = np.random.wald(params['B'] / v_mm, params['B']**2)
            
            go_rt_raw = min(go_time_m, go_time_mm)
            is_correct_go = go_time_m < go_time_mm
            final_go_rt = params['t0'] + go_rt_raw
            
            if final_go_rt > 1.0:
                final_go_rt = np.inf
                
            current_ssd = ssd_sec if is_stop else np.nan
                
            if is_stop:
                # Stop process
                if np.random.rand() < params['p_tf']:
                    stop_runner_time = np.inf
                else:
                    stop_runner_time = max(0.05, np.random.normal(params['mu'], params['sigma']) + np.random.exponential(params['tau']))
                
                if final_go_rt <= ssd_sec + stop_runner_time:
                    result = 'SE'
                    rt = final_go_rt / 0.025 # Convert to steps for plotting compatibility
                    ssd_sec = max(0.05, ssd_sec - 0.05) # Staircase down
                else:
                    result = 'SS'
                    rt = np.nan
                    ssd_sec = min(0.85, ssd_sec + 0.05) # Staircase up
            else:
                # Go trial
                if final_go_rt == np.inf:
                    result = 'GM'
                    rt = np.nan
                else:
                    result = 'GS' if is_correct_go else 'GE'
                    rt = final_go_rt / 0.025
                    
            all_rows.append({
                'result': result, 'rt': rt, 'ssd': current_ssd / 0.025 if not np.isnan(current_ssd) else np.nan, 
                'sim_id': sim_id, 'trial': t + 1
            })
            
    return pd.DataFrame(all_rows)

# ==========================================
# POMDP DATA PREP & STATS
# ==========================================
def select_representative_subjects(ppc_file, filter_file):
    df_dist = pd.read_csv(ppc_file)
    df_filter = pd.read_csv(filter_file)
    df_filter['year'] = df_filter['year'].astype(str)
    valid_ids = df_filter[df_filter['year'] == 'baseline']['subject_id'].values
    df_dist = df_dist[df_dist['subject_id'].isin(valid_ids)].copy()

    dis_cols = [col for col in df_dist.columns if col.startswith('dis_')]
    df_z = df_dist.copy()
    for col in dis_cols:
        mean = df_dist[col].mean()
        std = df_dist[col].std()
        df_z[col] = (df_dist[col] - mean) / std if std != 0 else 0
            
    df_dist['composite_cost'] = df_z[dis_cols].sum(axis=1)
    df_sorted = df_dist.sort_values(by='composite_cost').reset_index(drop=True)
    n = len(df_sorted)
    
    selection = [
        (int(n * 0.05), "Good Fit (95th Percentile)"),
        (int(n * 0.50), "Moderate Fit (50th Percentile)"),
        (int(n * 0.95), "Poor Fit (5th Percentile)")
    ]
    
    subjects = []
    for idx, label in selection:
        subjects.append({"sid": df_sorted.iloc[idx]['subject_id'], "label": label})
    return subjects

def get_subject_params(params_file, subject_id, year='baseline'):
    df = pd.read_csv(params_file)
    year_col = 'subject_year' if 'subject_year' in df.columns else 'year'
    df[year_col] = df[year_col].astype(str)
    mask = (df["subject_id"] == subject_id) & (df[year_col] == str(year))
    if not mask.any(): return None
    idx_col = 'index' if 'index' in df.columns else 'param'
    return df.loc[mask, [idx_col, "mean"]].set_index(idx_col)["mean"].to_dict()

def run_simulation_multi(params, n_repeat=30):
    pomdp = POMDP(**params)
    pomdp.value_iteration_tensor()
    all_rows = []
    for i in range(n_repeat):
        out = simulation.simu_task(pomdp)
        for t, row in enumerate(out):
            all_rows.append({'result': row[0], 'rt': row[1], 'ssd': row[2], 'sim_id': i, 'trial': t + 1})
    return pd.DataFrame(all_rows)

def get_outcome_stats(df_sim):
    outcomes = ['GS', 'GE', 'GM', 'SS', 'SE']
    rates = df_sim.groupby('sim_id')['result'].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=outcomes, fill_value=0)
    return rates.mean(), rates.std()

def get_rt_dist_stats(df_sim, outcome, bins):
    sub_all = df_sim[df_sim['result'] == outcome]
    if sub_all.empty: return np.zeros(len(bins)-1), np.zeros(len(bins)-1)
    grouped = sub_all.groupby('sim_id')
    densities = [np.histogram(grouped.get_group(i)['rt'] * 25, bins=bins, density=True)[0] if i in grouped.groups else np.zeros(len(bins)-1) for i in df_sim['sim_id'].unique()]
    return np.mean(densities, axis=0), np.std(densities, axis=0)

def get_inhibition_stats(df_sim):
    stop_trials = df_sim[df_sim['result'].isin(['SS', 'SE'])].copy()
    if stop_trials.empty: return pd.Series(dtype=float), pd.Series(dtype=float)
    stop_trials['is_ss'] = (stop_trials['result'] == 'SS').astype(int)
    prob_per_sim = stop_trials.pivot_table(index='sim_id', columns='ssd', values='is_ss', aggfunc='mean')
    return prob_per_sim.mean(axis=0), prob_per_sim.std(axis=0).fillna(0)

def _clean_spines(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(STYLE['axis_lw'])
    ax.spines['bottom'].set_linewidth(STYLE['axis_lw'])
    ax.tick_params(width=STYLE['axis_lw'], labelsize=STYLE['tick_fontsize'])

# ==========================================
# PLOTTING
# ==========================================
def plot_comparison(subjects, raw_data_dir, params_file, output_path):
    fig, axs = plt.subplots(5, 3, figsize=(8.5, 10), constrained_layout=True)
    step_size_ms = 25
    panel_labels = ['A', 'B', 'C', 'D', 'E']

    print("\nGenerating RDEX Group-Average baseline...")
    df_rdex = run_rdex_staircase_multi(n_repeat=N_REPEAT)

    for col_idx, subj_info in enumerate(subjects):
        sid = subj_info['sid']
        print(f"Processing Subject: {sid}...")
        
        params = get_subject_params(params_file, sid)
        df_obs = pd.read_csv(raw_data_dir / f"{sid}.csv")
        df_pomdp = run_simulation_multi(params, n_repeat=N_REPEAT)

        # --- Row 0 (A): Outcome Rates ---
        ax = axs[0, col_idx]
        outcomes = ['GS', 'GE', 'GM', 'SS', 'SE']
        rates_obs = [df_obs['result'].value_counts(normalize=True).get(o, 0) for o in outcomes]
        mean_p, std_p = get_outcome_stats(df_pomdp)
        mean_r, std_r = get_outcome_stats(df_rdex)
        
        x = np.arange(len(outcomes))
        width = 0.25
        
        ax.bar(x - width, rates_obs, width, label='Obs', color=COLOR_OBS, alpha=0.7)
        ax.bar(x, mean_r, width, yerr=std_r, color=COLOR_RDEX, alpha=0.8, error_kw={'elinewidth': 0.8})
        ax.bar(x + width, mean_p, width, yerr=std_p, color=COLOR_POMDP, alpha=0.8, error_kw={'elinewidth': 0.8})
        
        ax.set_xticks(x)
        ax.set_xticklabels(outcomes, fontsize=STYLE['tick_fontsize'])
        ax.set_ylim(0, 1.05)
        ax.set_title(subj_info['label'], fontsize=STYLE['title_fontsize'], pad=4)
        if col_idx == 0: 
            ax.set_ylabel("Probability", fontsize=STYLE['label_fontsize'])
            ax.text(-0.35, 1.05, panel_labels[0], transform=ax.transAxes, fontsize=STYLE['panel_label_size'], fontweight='bold')
        _clean_spines(ax)

        # --- Row 1 & 2 (B & C): RT Distributions ---
        bins_ms = np.linspace(0, 1000, 41)
        bin_centers = (bins_ms[:-1] + bins_ms[1:]) / 2
        
        for row_offset, res_type in enumerate(['GS', 'SE']):
            row_idx = 1 + row_offset
            ax = axs[row_idx, col_idx]
            
            # Obs
            obs_data = df_obs[df_obs['result'] == res_type]['rt'] * step_size_ms
            ax.hist(obs_data, bins=bins_ms, density=True, alpha=0.3, color=COLOR_OBS)
            
            # Helper to plot smooth lines
            def plot_smooth(df_sim, color):
                mean_dens, std_dens = get_rt_dist_stats(df_sim, res_type, bins_ms)
                smooth_mean = gaussian_filter1d(mean_dens, sigma=1.0)
                ax.plot(bin_centers, smooth_mean, color=color, linewidth=STYLE['mean_lw'])
                ax.fill_between(bin_centers, gaussian_filter1d(np.maximum(0, mean_dens-std_dens), sigma=1), 
                                gaussian_filter1d(mean_dens+std_dens, sigma=1), color=color, alpha=0.15, lw=0)

            plot_smooth(df_rdex, COLOR_RDEX)
            plot_smooth(df_pomdp, COLOR_POMDP)

            ax.set_xlim(0, 1000)
            if col_idx == 0: 
                ax.set_ylabel(f"{res_type} RT Density", fontsize=STYLE['label_fontsize'])
                ax.text(-0.35, 1.05, panel_labels[row_idx], transform=ax.transAxes, fontsize=STYLE['panel_label_size'], fontweight='bold')
            _clean_spines(ax)

        # --- Row 3 (D): SSD Trajectory ---
        ax = axs[3, col_idx]
        ax.scatter(df_obs.index + 1, df_obs['ssd'] * step_size_ms, color=COLOR_OBS, s=STYLE['marker_size'], alpha=0.6, zorder=10)
        
        for df_sim, color in zip([df_rdex, df_pomdp], [COLOR_RDEX, COLOR_POMDP]):
            df_sim['ssd_filled'] = df_sim.groupby('sim_id')['ssd'].ffill() * step_size_ms
            for i, sub in df_sim.groupby('sim_id'):
                if i < N_TRACES_HIGHLIGHT:
                    ax.step(sub['trial'], sub['ssd_filled'], color=color, alpha=0.7, linewidth=STYLE['sim_trace_lw'], where='post')

        ax.set_xlim(0, 360)
        ax.set_ylim(-25, 850)
        if col_idx == 0: 
            ax.set_ylabel("SSD (ms)", fontsize=STYLE['label_fontsize'])
            ax.text(-0.35, 1.05, panel_labels[3], transform=ax.transAxes, fontsize=STYLE['panel_label_size'], fontweight='bold')
        _clean_spines(ax)

        # --- Row 4 (E): Inhibition Function ---
        ax = axs[4, col_idx]
        
        # Obs
        prob_obs = df_obs[df_obs['result'].isin(['SS', 'SE'])].copy()
        if not prob_obs.empty:
            prob_obs['is_ss'] = (prob_obs['result'] == 'SS').astype(int)
            po = prob_obs.groupby('ssd')['is_ss'].mean()
            ax.plot(po.index * step_size_ms, po.values, 'o-', color=COLOR_OBS, markersize=4)
        
        for df_sim, color in zip([df_rdex, df_pomdp], [COLOR_RDEX, COLOR_POMDP]):
            mean_p, std_p = get_inhibition_stats(df_sim)
            ax.plot(mean_p.index * step_size_ms, mean_p.values, 'o-', color=color, markersize=4, lw=STYLE['mean_lw'])
            ax.fill_between(mean_p.index * step_size_ms, np.clip(mean_p-std_p, 0, 1), np.clip(mean_p+std_p, 0, 1), color=color, alpha=0.15, lw=0)

        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(-25, 850)
        ax.set_xlabel("SSD (ms)", fontsize=STYLE['label_fontsize'])
        if col_idx == 0: 
            ax.set_ylabel("P(Stop Success)", fontsize=STYLE['label_fontsize'])
            ax.text(-0.35, 1.05, panel_labels[4], transform=ax.transAxes, fontsize=STYLE['panel_label_size'], fontweight='bold')
        _clean_spines(ax)

    # --- Legend ---
    legend_elements = [
        Patch(facecolor=COLOR_OBS, alpha=0.7, label='Observed Data'),
        Patch(facecolor=COLOR_RDEX, alpha=0.8, label='RDEX (Group Parametric)'),
        Patch(facecolor=COLOR_POMDP, alpha=0.8, label='POMDP (Mechanistic)')
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved to {output_path}")

if __name__ == "__main__":
    subjects = select_representative_subjects(PPC_METRICS_CSV, FILTER_CSV)
    plot_comparison(subjects, RAW_DATA_DIR, PARAMS_CSV, OUTPUT_IMAGE)
    