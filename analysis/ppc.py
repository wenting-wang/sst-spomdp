import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from pathlib import Path
import sys

from sklearn.preprocessing import StandardScaler

# Add your project paths to import the core simulation modules
BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
sys.path.append(str(BASE_DIR))

# Import simulation components based on tesbi_hdbm_8p_v5.py
from core.simulation import precompute_pomdp_grid, simu_task_hdbm
from core.hdbm import HDBM

N_SAMPLES = 1

# ==========================================
# 0. Output Paths Configuration
# ==========================================
ORDERS_FILE = Path('/kyb/agpd/wwang/sst-spomdp/hpc_ablation/orders.csv')
OUTPUT_CSV = BASE_DIR / 'simulated_ppc_data.csv'
OUTPUT_PLOT = BASE_DIR / 'simulated_ppc_plot.png'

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
n_params = len(target_params)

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
# 3. Simulation Function for PPC (With Orders)
# ==========================================
def run_ppc_simulation_with_orders(df_params, n_subjects=N_SAMPLES, grid_points=31):
    """
    Randomly sample subjects, use their fitted parameters to simulate data across 
    ALL sequences defined in orders.csv, and calculate Z-scored RTs.
    """
    print(f">>> Loading fixed sequences from {ORDERS_FILE}...")
    # Add dtype={'order_seq': str} to fix int too large error
    orders_df = pd.read_csv(ORDERS_FILE, dtype={'order_seq': str})
    
    # Ensure seq_str is treated as a string
    fixed_sequences = [np.array([int(x) for x in str(seq_str)]) for seq_str in orders_df["order_seq"]]
    
    print(f">>> Sampling {n_subjects} subjects for PPC validation...")
    sampled_df = df_params.sample(n=n_subjects, random_state=42)
    
    simulated_data = []
    
    for idx, row in sampled_df.iterrows():
        subj_id = row['subject_id']
        print(f"Simulating Subject: {subj_id} across {len(fixed_sequences)} orders...")
        
        # 1. Setup Base Parameters for Grid Precomputation
        base_params = {k: FIXED_PARAMS[k] for k in FIXED_PARAMS if k != "rho"}
        for k in ["q_d", "q_s", "tau", "cost_go_error"]:
            base_params[k] = row[k]
            
        # 2. Precompute Grid
        r_values, model_grid = precompute_pomdp_grid(base_params, r_grid_points=grid_points)
        
        # 3. Setup HDBM Model Parameters
        hdbm_model = HDBM(
            alpha=row["alpha"], 
            rt_shift_ss=row["rt_shift_ss"],
            rt_shift_se=row["rt_shift_se"],
            rho=FIXED_PARAMS["rho"], 
            gamma=row["gamma"]
        )
        
        # 4. Iterate over all orders for the current subject
        for order_idx, sequence in enumerate(fixed_sequences):
            outcomes, r_traj, prior_traj, h_subj_traj = simu_task_hdbm(
                r_values, model_grid, sequence, hdbm_model, verbose=False
            )
            
            # Process Outcomes
            df_out = pd.DataFrame(outcomes, columns=["result", "rt", "ssd"])
            
            current_run = 0
            for i, res in enumerate(df_out["result"]):
                if pd.isna(res):
                    continue
                    
                if res in ["SS", "SE"]:
                    current_run = 0
                else:
                    current_run += 1 
                    
                    if res in ["GS", "GE"] and df_out.at[i, "rt"] > 0:
                        simulated_data.append({
                            'subject_id': subj_id,
                            'order_idx': order_idx,
                            'go_position': current_run,
                            'rt': float(df_out.at[i, "rt"])
                        })

    df_sim = pd.DataFrame(simulated_data)
    
    # 5. Global Z-Scoring per Subject (aggregating across all their orders)
    print(">>> Calculating Global Z-scores for simulated data...")
    subj_global_stats = df_sim.groupby('subject_id')['rt'].agg(global_mean='mean', global_std='std').reset_index()
    df_sim = df_sim.merge(subj_global_stats, on='subject_id')
    df_sim['rt_zscore'] = (df_sim['rt'] - df_sim['global_mean']) / df_sim['global_std']
    
    # Filter to max position 20
    df_sim = df_sim[df_sim['go_position'] <= 20]
    
    return df_sim

# ==========================================
# 4. Execution & Visualization
# ==========================================
if __name__ == "__main__":
    try:
        # Check if the output CSV already exists to skip simulation
        if OUTPUT_CSV.exists():
            print(f">>> Found existing data at {OUTPUT_CSV}. Loading data instead of re-simulating...")
            df_sim_results = pd.read_csv(OUTPUT_CSV)
        else:
            # Run the validation
            df_sim_results = run_ppc_simulation_with_orders(df_clean, n_subjects=N_SAMPLES)
            
            print(f">>> Saving simulated data to {OUTPUT_CSV}...")
            df_sim_results.to_csv(OUTPUT_CSV, index=False)
        
        # Aggregate mean RTs by go_position for visualization
        print(">>> Generating plot...")
        sim_pos_summary = df_sim_results.groupby('go_position')['rt_zscore'].mean().reset_index()

        # Create a unique subject-order identifier for plotting to prevent zigzag lines
        df_sim_results['subj_order'] = df_sim_results['subject_id'].astype(str) + "_" + df_sim_results['order_idx'].astype(str)

        # Plotting the result
        sns.set_theme(style="ticks")
        plt.figure(figsize=(10, 6))
        
        # For lineplot with multiple orders, we group by subj_order
        sns.lineplot(
            data=df_sim_results, x='go_position', y='rt_zscore',
            units='subj_order', estimator=None, alpha=0.05, color='gray', linewidth=0.5
        )
        sns.lineplot(
            data=sim_pos_summary, x='go_position', y='rt_zscore',
            color='black', marker='o', linewidth=3, label='Simulated Mean Trajectory'
        )
        
        plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, alpha=0.8, label='Stop Signal Baseline')
        plt.title(f'Simulated Z-Scored RT Trajectories ({N_SAMPLES} Subjects x All Orders)', fontweight='bold')
        plt.xlabel('Go Trial Position')
        plt.ylabel('Simulated Z-Scored RT')
        plt.xticks(range(0, 21))
        plt.legend()
        plt.tight_layout()
        
        # Save plot and close
        print(f">>> Saving plot to {OUTPUT_PLOT}...")
        plt.savefig(OUTPUT_PLOT, dpi=300)
        plt.close()
        print(">>> Process completed.")

    except Exception as e:
        print(f"Error during simulation setup: {e}")