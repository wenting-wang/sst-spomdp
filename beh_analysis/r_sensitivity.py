import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import time

# --- Path Setup (matching your project structure) ---
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(PROJECT_ROOT))

from core.pomdp import POMDP
from core import simulation

# =============================================================================
# 1. CONFIGURATION & PATHS
# =============================================================================
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Path to the parameter posteriors
PARAMS_CSV = DATA_DIR / "params_posteriors_6p_v1.csv"
SUBJECT_ID = 'NDAR_INVRUVFBX1L'

FIXED_PARAMS = {
    "inv_temp": 44.6534,
    "q_s_n": 0.0787,
    "q_d_n": 0.0798,
    "cost_go_missing": 15.7821,
    # "rate_stop_trial" will be dynamically swept
}

DYNAMIC_PARAMS = [
    "q_d", "q_s", "tau", "cost_stop_error", "cost_go_error", "cost_time"
]

def get_subject_params(subject_id, csv_path, fixed_params=FIXED_PARAMS):
    """Loads parameters for a specific subject from a CSV."""
    if not csv_path.exists():
        # Fallback to a mock dictionary if running in a detached environment
        print(f"Warning: CSV not found at {csv_path}. Using fallback parameters for {subject_id}.")
        mock_params = {
            "q_d": 0.85, "q_s": 0.90, "tau": 0, 
            "cost_stop_error": 50.0, "cost_go_error": 10.0, "cost_time": 0.5
        }
        return {**mock_params, **fixed_params}

    df = pd.read_csv(csv_path)
    subject_df = df[df['subject_id'] == subject_id]
    
    if subject_df.empty:
        raise ValueError(f"Subject ID {subject_id} not found.")

    param_dict = subject_df.set_index('index')['mean'].to_dict()
    clean_params = {k: param_dict[k] for k in DYNAMIC_PARAMS if k in param_dict}
    return {**clean_params, **fixed_params}

# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    print(f"Loading parameters for Subject: {SUBJECT_ID}...")
    base_params = get_subject_params(SUBJECT_ID, PARAMS_CSV)
    
    print("Base Parameters prepared:")
    for k, v in base_params.items():
        print(f"  {k}: {v:.4f}")
    
    # We set tau to 0 as in your fig_dynamics.py script for isolated testing
    base_params['tau'] = 0 
    
    # Define the range of prior stop probabilities (r) to sweep
    # Typically, r ranges from very low up to 0.5 (above 0.5, agents might just wait indefinitely)
    r_values = np.linspace(0.01, 0.95, 12)
    
    # Simulation settings
    n_trials_per_condition = 1000
    fixed_ssd = 7 # Use a fixed SSD to evaluate Stop Accuracy consistently
    
    # Storage for behavioral metrics
    results_rt = []
    results_go_acc = []
    results_stop_acc = []

    print(f"Sweeping over {len(r_values)} values of rate_stop_trial...")
    
    for i, r in enumerate(r_values):
        start_time = time.time()
        
        # 1. Update parameter and initialize POMDP
        current_params = base_params.copy()
        current_params['rate_stop_trial'] = r
        
        pomdp = POMDP(**current_params)
        
        # 2. Run value iteration (computationally expensive step)
        pomdp.value_iteration_tensor()
        
        # 3. Simulate Go Trials (nonstop)
        out_go = simulation.simu_trial_batch(
            model=pomdp,
            true_go_state='right',
            true_stop_state='nonstop',
            ssd=None,
            batch_size=n_trials_per_condition,
            verbose=False # verbose=False returns (result, rt, ssd)
        )
        
        # Calculate Go Trial metrics
        # Result codes: 'GS' = Go Success, 'GE' = Go Error, 'GM' = Go Missing
        gs_trials = [t for t in out_go if t[0] == 'GS']
        rts = [t[1] for t in gs_trials if t[1] is not None]
        
        mean_rt = np.mean(rts) if len(rts) > 0 else np.nan
        go_acc = len(gs_trials) / n_trials_per_condition
        
        # 4. Simulate Stop Trials
        out_stop = simulation.simu_trial_batch(
            model=pomdp,
            true_go_state='right',
            true_stop_state='stop',
            ssd=fixed_ssd,
            batch_size=n_trials_per_condition,
            verbose=False
        )
        
        # Calculate Stop Trial metrics
        # Result codes: 'SS' = Stop Success, 'SE' = Stop Error
        ss_trials = [t for t in out_stop if t[0] == 'SS']
        stop_acc = len(ss_trials) / n_trials_per_condition
        
        results_rt.append(mean_rt)
        results_go_acc.append(go_acc)
        results_stop_acc.append(stop_acc)
        
        elapsed = time.time() - start_time
        print(f"Step {i+1}/{len(r_values)} | r: {r:.3f} | RT: {mean_rt:.2f} | Go Acc: {go_acc:.2f} | Stop Acc: {stop_acc:.2f} | Time: {elapsed:.1f}s")

    # =========================================================================
    # PLOTTING
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. Reaction Time Plot
    axes[0].plot(r_values, results_rt, marker='o', color='blue')
    axes[0].set_title('Proactive Slowing (Mean Go RT)')
    axes[0].set_xlabel('r = p(stop)')
    axes[0].set_ylabel('Reaction Time (time steps)')
    axes[0].grid(True, linestyle='--', alpha=0.6)

    # 2. Go Accuracy Plot
    axes[1].plot(r_values, results_go_acc, marker='s', color='green')
    axes[1].set_title('Go Accuracy')
    axes[1].set_xlabel('r = p(stop)')
    axes[1].set_ylabel('P(Go Success)')
    axes[1].set_ylim([-0.05, 1.05])
    axes[1].grid(True, linestyle='--', alpha=0.6)

    # 3. Stop Accuracy Plot (at fixed SSD)
    axes[2].plot(r_values, results_stop_acc, marker='^', color='red')
    axes[2].set_title(f'Stop Accuracy (fixed SSD={fixed_ssd})')
    axes[2].set_xlabel('r = p(stop)')
    axes[2].set_ylabel('P(Stop Success)')
    axes[2].set_ylim([-0.05, 1.05])
    axes[2].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plot_path = OUT_DIR / f'fig_r_behavior_nonlinearity_{SUBJECT_ID}.png'
    plt.savefig(plot_path, dpi=300)
    print(f"\nPlot saved to {plot_path}")

if __name__ == "__main__":
    main()