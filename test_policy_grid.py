import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

# Path Setup
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))

# Adjust imports based on your exact file structure
from core.pomdp import POMDP
from core.simulation import simu_trial
# Assuming you added precompute_pomdp_grid and simu_task_hdbm to core/simulation.py
from core.simulation import precompute_pomdp_grid, simu_task_hdbm
from core.hdbm import HDBM  

def main():
    print("1. Loading a real subject's parameters from CSV or using NDAR_INVRUVFBX1L as fallback...")
    csv_path = CURRENT_DIR / "data" / "params_posteriors_6p_v1.csv"
    
    try:
        df = pd.read_csv(csv_path)
        # Select a random subject to preserve parameter correlation structure
        random_subject = np.random.choice(df['subject_id'].unique())
        subject_df = df[df['subject_id'] == random_subject].set_index('index')
        real_params = subject_df['mean'].to_dict()
        print(f"Successfully loaded parameters for real subject: {random_subject}")
    except Exception as e:
        print(f"Warning: Could not read CSV ({e}). Using fallback values for real subject NDAR_INVRUVFBX1L.")
        real_params = {}

    # Merge real subject parameters with fixed parameters
    base_params = {
        "inv_temp": 44.6534,
        "q_s_n": 0.0787,
        "q_d_n": 0.0798,
        "cost_go_missing": 15.7821,
        # NDAR_INVRUVFBX1L parameters are used as the default fallback
        "q_d": real_params.get('q_d', 0.7010),
        "q_s": real_params.get('q_s', 0.9009),
        "tau": real_params.get('tau', 7.1960), 
        "cost_stop_error": real_params.get('cost_stop_error', 4.7050),
        "cost_go_error": real_params.get('cost_go_error', 1.6470),
        "cost_time": real_params.get('cost_time', 0.0460)
    }
    
    print("Base Parameters prepared:")
    for k, v in base_params.items():
        print(f"  {k}: {v:.4f}")
    
    print("\n2. Precomputing POMDP Policy Grid (10 points)...")
    start_time = time.time()
    r_values, model_grid = precompute_pomdp_grid(base_params, r_grid_points=10)
    print(f"Grid generation completed in {time.time() - start_time:.2f} seconds.")
    
    print("\n3. Generating behavioral sequence and HDBM trajectory...")
    n_trials = 360
    # Generate trial sequence (0: Go, 1: Stop)
    sequence = np.random.choice([0, 1], size=n_trials, p=[5/6, 1/6])
    
    # Initialize HDBM with identical alpha for Go and Stop
    shared_alpha = 0.85
    hdbm_model = HDBM(alpha_go=shared_alpha, alpha_stop=shared_alpha, omega=15.0, gamma=3.0)
    r_traj = hdbm_model.simu_task(sequence)
    
    print("\n4. Running HDBM-guided sequential task simulation...")
    start_time = time.time()
    outcomes = simu_task_hdbm(r_values, model_grid, sequence, r_traj, verbose=False)
    print(f"Simulation completed in {time.time() - start_time:.2f} seconds.")
    
    # Calculate and display basic behavioral metrics
    results = [out[0] for out in outcomes]
    go_trials = [res for res in results if res in ['GS', 'GE', 'GM']]
    stop_trials = [res for res in results if res in ['SS', 'SE']]
    
    go_acc = go_trials.count('GS') / len(go_trials) if go_trials else 0
    stop_acc = stop_trials.count('SS') / len(stop_trials) if stop_trials else 0
    
    print("\n--- Simulation Summary ---")
    print(f"Total Trials Simulated: {len(outcomes)}")
    print(f"Go Trials: {len(go_trials)} (Accuracy: {go_acc:.2%})")
    print(f"Stop Trials: {len(stop_trials)} (Accuracy: {stop_acc:.2%})")

if __name__ == "__main__":
    main()