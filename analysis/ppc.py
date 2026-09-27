import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from pathlib import Path
import sys

from sklearn.preprocessing import StandardScaler

# Add your project paths to import the core simulation modules
BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
sys.path.append(str(BASE_DIR))

# Import simulation components based on tesbi_hdbm_8p_v5.py
from core.simulation import precompute_pomdp_grid, simu_task_hdbm
from core.hdbm import HDBM

N_SAMPLES = 10

# ==========================================
# 0. Output Paths Configuration
# ==========================================
ORDERS_FILE = Path('/kyb/agpd/wwang/sst-spomdp/hpc_ablation/orders.csv')
REAL_DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_CSV = BASE_DIR / 'simulated_ppc_data.csv'
OUTPUT_PLOT = BASE_DIR / 'simulated_ppc_plot_individual.png'

# ==========================================
# 1. Dictionary, Data Loading and Projection
# ==========================================
PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$", 
    'q_s': r"$\delta$",
    'tau': r"$\tau$", 
    'cost_go_error': r"$c_{\mathrm{ge}}$", 
    'alpha': r"$\alpha$",
    'gamma': r"$\gamma$",
    'rt_shift_ss': r"$\Delta_{\mathrm{ss}}$",
    'rt_shift_se': r"$\Delta_{\mathrm{se}}$"
}

RESULTS_DIR = BASE_DIR / 'outputs_run_11943503_tesbi_hdbm_8p_v5'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df_params = pd.read_csv(RESULTS_DIR / 'params_posteriors_hdbm_8p_v5_mask_aux.csv')
df_clin = pd.read_csv(BASE_DIR / 'data' / 'clinical_behavior.csv')

target_params = list(PARAM_DISPLAY_NAMES.keys())

df_pivot = df_params[df_params['index'].isin(target_params)].pivot(index='subject_id', columns='index', values='mean').reset_index()
df_clean = pd.merge(df_pivot, df_clin[['subject_id', 'adhd']], on='subject_id', how='inner').dropna(subset=target_params + ['adhd'])


# ==========================================
# 2. Configuration & Fixed Parameters
# ==========================================
FIXED_PARAMS = {
    "inv_temp": 44.6534,
    "q_s_n": 0.0787,
    "q_d_n": 0.0798,
    "cost_stop_error": 19.0271,
    "cost_go_missing": 15.7821,
    "rho": 6.0,
    "cost_time": 0.3
}


# ==========================================
# 3. Simulation Function
# ==========================================
def run_ppc_simulation_with_orders(df_params, n_subjects=N_SAMPLES, grid_points=31):
    print(f">>> Loading fixed sequences from {ORDERS_FILE}...")
    orders_df = pd.read_csv(ORDERS_FILE, dtype={'order_seq': str})
    fixed_sequences = [np.array([int(x) for x in str(seq_str)]) for seq_str in orders_df["order_seq"]]
    
    print(f">>> Sampling {n_subjects} subjects for PPC validation...")
    sampled_df = df_params.sample(n=n_subjects, random_state=42)
    
    simulated_data = []
    
    for idx, row in sampled_df.iterrows():
        subj_id = row['subject_id']
        print(f"Simulating Subject: {subj_id} across {len(fixed_sequences)} orders...")
        
        base_params = {k: FIXED_PARAMS[k] for k in FIXED_PARAMS if k != "rho"}
        for k in ["q_d", "q_s", "tau", "cost_go_error"]:
            base_params[k] = row[k]
            
        r_values, model_grid = precompute_pomdp_grid(base_params, r_grid_points=grid_points)
        
        hdbm_model = HDBM(
            alpha=row["alpha"], 
            rt_shift_ss=row["rt_shift_ss"],
            rt_shift_se=row["rt_shift_se"],
            rho=FIXED_PARAMS["rho"], 
            gamma=row["gamma"]
        )
        
        for order_idx, sequence in enumerate(fixed_sequences):
            outcomes, r_traj, prior_traj, h_subj_traj = simu_task_hdbm(
                r_values, model_grid, sequence, hdbm_model, verbose=False
            )
            
            df_out = pd.DataFrame(outcomes, columns=["result", "rt", "ssd"])
            
            current_run = 0
            run_counter = 0 
            
            for i, res in enumerate(df_out["result"]):
                if pd.isna(res):
                    continue
                    
                if res in ["SS", "SE"]:
                    current_run = 0
                    run_counter += 1 
                else:
                    current_run += 1 
                    
                    if res in ["GS", "GE"] and df_out.at[i, "rt"] > 0:
                        simulated_data.append({
                            'subject_id': subj_id,
                            'order_idx': order_idx,
                            'run_id': f"{subj_id}_{order_idx}_{run_counter}", 
                            'go_position': current_run,
                            'rt': float(df_out.at[i, "rt"])
                        })

    df_sim = pd.DataFrame(simulated_data)
    
    print(">>> Calculating Global Z-scores for simulated data...")
    subj_global_stats = df_sim.groupby('subject_id')['rt'].agg(global_mean='mean', global_std='std').reset_index()
    df_sim = df_sim.merge(subj_global_stats, on='subject_id')
    df_sim['rt_zscore'] = (df_sim['rt'] - df_sim['global_mean']) / df_sim['global_std']
    
    df_sim = df_sim[df_sim['go_position'] <= 20]
    
    return df_sim

# ==========================================
# 4. Execution & Subplot Visualization
# ==========================================
if __name__ == "__main__":
    try:
        # --- 1. Load or Generate Simulated Data ---
        if OUTPUT_CSV.exists():
            print(f">>> Found existing simulated data at {OUTPUT_CSV}. Loading...")
            df_sim_results = pd.read_csv(OUTPUT_CSV)
        else:
            df_sim_results = run_ppc_simulation_with_orders(df_clean, n_subjects=N_SAMPLES)
            print(f">>> Saving simulated data to {OUTPUT_CSV}...")
            df_sim_results.to_csv(OUTPUT_CSV, index=False)
        
        sampled_subjects = df_sim_results['subject_id'].unique()

        # --- 2. Load Real Data ---
        has_real_data = False
        if REAL_DATA_FILE.exists():
            print(f">>> Loading real empirical data from {REAL_DATA_FILE}...")
            df_real = pd.read_csv(REAL_DATA_FILE)
            df_real = df_real[df_real['subject_id'].isin(sampled_subjects)].copy()
            
            if not df_real.empty:
                df_real = df_real.dropna(subset=['rt'])
                
                # Z-scoring for real data
                subj_global_stats_real = df_real.groupby('subject_id')['rt'].agg(global_mean='mean', global_std='std').reset_index()
                df_real = df_real.merge(subj_global_stats_real, on='subject_id')
                df_real['rt_zscore'] = (df_real['rt'] - df_real['global_mean']) / df_real['global_std']
                df_real = df_real[df_real['go_position'] <= 20]
                
                # Create a unique run identifier for real data using block and run_index
                if 'block' in df_real.columns and 'run_index' in df_real.columns:
                    df_real['real_run_id'] = df_real['subject_id'].astype(str) + "_" + df_real['block'].astype(str) + "_" + df_real['run_index'].astype(str)
                else:
                    # Fallback if those columns are missing
                    df_real['real_run_id'] = df_real['subject_id'].astype(str) + "_fallback"
                
                has_real_data = True
        
        # --- 3. Plotting Individual Grids ---
        print(">>> Generating individual grid plots...")
        sns.set_theme(style="ticks")
        
        n_cols = 5
        n_rows = math.ceil(len(sampled_subjects) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), sharex=True, sharey=True)
        axes = axes.flatten()
        
        for i, subj_id in enumerate(sampled_subjects):
            ax = axes[i]
            
            sim_subj_data = df_sim_results[df_sim_results['subject_id'] == subj_id]
            sim_mean_data = sim_subj_data.groupby('go_position')['rt_zscore'].mean().reset_index()
            
            # [Simulation] Background Trajectories (Gray)
            sns.lineplot(
                data=sim_subj_data, x='go_position', y='rt_zscore',
                units='run_id', estimator=None, alpha=0.02, color='#7f8c8d', linewidth=0.5, ax=ax, zorder=1
            )
            
            if has_real_data:
                real_subj_data = df_real[df_real['subject_id'] == subj_id]
                if not real_subj_data.empty:
                    # [Empirical] Background Trajectories (Light Blue)
                    sns.lineplot(
                        data=real_subj_data, x='go_position', y='rt_zscore',
                        units='real_run_id', estimator=None, alpha=0.05, color='#3498db', linewidth=0.8, ax=ax, zorder=2
                    )
                    
                    real_mean_data = real_subj_data.groupby('go_position')['rt_zscore'].mean().reset_index()
                    # [Empirical] Mean Trajectory (Dark Blue)
                    sns.lineplot(
                        data=real_mean_data, x='go_position', y='rt_zscore',
                        color='#2980b9', marker='s', markersize=6, linewidth=2.5, 
                        label='Empirical Mean' if i == 0 else None, ax=ax, zorder=10
                    )
            
            # [Simulation] Mean Trajectory (Black)
            sns.lineplot(
                data=sim_mean_data, x='go_position', y='rt_zscore',
                color='black', marker='o', markersize=6, linewidth=2.5, 
                label='Simulated Mean' if i == 0 else None, ax=ax, zorder=11
            )
            
            ax.axvline(x=0.5, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.8, zorder=5)
            ax.set_title(f'Subject: {subj_id}', fontweight='bold')
            
            if i >= (n_rows - 1) * n_cols:
                ax.set_xlabel('Go Position (0 = Baseline)')
            else:
                ax.set_xlabel('')
                
            if i % n_cols == 0:
                ax.set_ylabel('Z-Scored RT')
            else:
                ax.set_ylabel('')
                
            ax.set_xticks(range(0, 21, 2))
        
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=12)
        
        sns.despine()
        plt.tight_layout()
        
        print(f">>> Saving plot to {OUTPUT_PLOT}...")
        plt.savefig(OUTPUT_PLOT, dpi=300, bbox_inches='tight')
        plt.close()
        print(">>> Process completed.")

    except Exception as e:
        print(f"Error during execution: {e}")