import numpy as np
import pandas as pd
import sys
from pathlib import Path

# --- Path Setup ---
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

# Set up paths to import local modules (e.g., from sst-pomdp-main/core/)
sys.path.append(str(PROJECT_ROOT))

from core.models import POMDP
from core import simulation
from talk import plotting_v2

# =============================================================================
# CONFIGURATION
# =============================================================================

# Define base directories relative to the project root
DATA_DIR = PROJECT_ROOT / "data"
# DATA_DIR = Path('/Users/w/Desktop/data/sst_valid_base')

OUT_DIR = PROJECT_ROOT / "talk"

# Ensure the output directory exists
OUT_DIR.mkdir(parents=True, exist_ok=True) 

# Input Files
# Points to the example dummy data provided in the repository
# PARAMS_CSV = DATA_DIR / "example_params_posteriors.csv"
PARAMS_CSV = DATA_DIR / "params_posteriors_6p_v3.csv"

# Simulation Settings
# Use an example subject ID that matches the dummy data
# SUBJECT_ID = 'EXAMPLE_SUB_001'
SUBJECT_ID = 'NDAR_INV4HYKF068'

# Fixed parameters (Constants that do not vary by subject)
FIXED_PARAMS = {
    "inv_temp": 59.93,
    "q_s_n": 0.22,
    "rate_stop_trial": 1.0 / 6.0,
    "q_d_n": 0.1370,
    "cost_go_missing": 2.2687
}

# Parameters to extract from the CSV
DYNAMIC_PARAMS = [
    "q_d",
    "q_s",
    "tau",
    "cost_stop_error",
    "cost_go_error",
    "cost_time"
]

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_subject_params(subject_id, csv_path, fixed_params=FIXED_PARAMS):
    """
    Loads parameters for a specific subject from a CSV and merges them 
    with fixed constants.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Parameter file not found: {csv_path}\n"
                                f"Please ensure you have placed the example data in the correct directory.")

    # Load data
    df = pd.read_csv(csv_path)

    # Filter for the specific subject
    subject_df = df[df['subject_id'] == subject_id]

    if subject_df.empty:
        raise ValueError(f"Subject ID {subject_id} not found in {csv_path}")

    # Convert the subject's rows to a dictionary: {param_name: mean_value}
    param_dict = subject_df.set_index('index')['mean'].to_dict()
    clean_params = {k: param_dict[k]
                    for k in DYNAMIC_PARAMS if k in param_dict}

    # Merge with fixed parameters
    final_params = {**clean_params, **fixed_params}

    return final_params

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print(f"Loading parameters for Subject: {SUBJECT_ID}...")

    # 1. Load Parameters
    try:
        params = get_subject_params(SUBJECT_ID, PARAMS_CSV)
        print('tau before:', params['tau'])
        # params['tau'] = int(params['tau']) 
        params['tau'] = 0
        print("Parameters loaded successfully:")
        for k, v in params.items():
            print(f"  {k}: {v}")

    except Exception as e:
        print(f"Error loading parameters: {e}")
        return

    # 2. Initialize POMDP
    print("\nInitializing POMDP Model...")

    pomdp = POMDP(**params)
    pomdp.value_iteration_tensor()

    # 3. Run Simulations
    print("Running Simulations...")

    # ---------------------------------------------------------
    # 1. Run Simulations
    # ---------------------------------------------------------
    out_go = simulation.simu_trial_batch(
        model=pomdp,
        true_go_state='right',
        true_stop_state='nonstop',
        ssd=None,
        batch_size=300,
        verbose=True
    )     

    ssd_val = 10
    out_stop = simulation.simu_trial_batch(
        model=pomdp,
        true_go_state='right',
        true_stop_state='stop',
        ssd=ssd_val,
        batch_size=60,
        verbose=True
    )     

    # ---------------------------------------------------------
    # 2. Plotting Step-by-Step Trajectories
    # ---------------------------------------------------------
    # 2. Plot a Go Success (GS) trial
    # The function will automatically stop drawing panels once the decision is made.
    # plotting_v2.plot_belief_steps(
    #     sim_data=out_go, 
    #     condition='GS', 
    #     steps=[1, 5, 15, 20, 25, 30, 35, 40], 
    #     ssd=None, 
    #     saveto=OUT_DIR / 'fig_belief_steps_GS.png'
    # )
    
    # plotting_v2.plot_belief_steps(
    #     sim_data=out_go, 
    #     condition='GE', 
    #     steps=[1, 5, 15, 20, 25, 30, 35, 40], 
    #     ssd=None, 
    #     saveto=OUT_DIR / 'fig_belief_steps_GE.png'
    # )
    
    # plotting_v2.plot_belief_steps(
    #     sim_data=out_go, 
    #     condition='GM', 
    #     steps=[1, 5, 15, 20, 25, 30, 35, 40], 
    #     ssd=None, 
    #     saveto=OUT_DIR / 'fig_belief_steps_GM.png'
    # )

    # 3. Plot a Stop Error (SE) trial
    # Make sure to pass the same ssd_value used in the simulation so the shading matches.
    plotting_v2.plot_belief_steps(
        sim_data=out_stop, 
        condition='SE', 
        steps=[1, 5, 15, 20, 25, 30, 35, 40], 
        ssd=ssd_val, 
        saveto=OUT_DIR / 'fig_belief_steps_SE.png'
    )

    # 4. Plot a Stop Success (SS) trial
    # plotting_v2.plot_belief_steps(
    #     sim_data=out_stop, 
    #     condition='SS', 
    #     steps=[1, 5, 15, 20, 25, 30, 35, 40], 
    #     ssd=ssd_val, 
    #     saveto=OUT_DIR / 'fig_belief_steps_SS.png'
    # )
    
    
    
    print("Done.")


if __name__ == "__main__":
    main()