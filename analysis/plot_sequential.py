# TODO
# 1. the relation of p(stop) and RT. show pomdp. non-linear?
# to solve the convex/concave issue.

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
from matplotlib.ticker import MaxNLocator
from pathlib import Path
import string

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_HIST = BASE_DIR / 'outputs' / 'sequential.png'

# ==========================================
# 1. HDBM Model Definition
# ==========================================
class HDBM:
    """
    Hybrid Dynamic Belief Model (HDBM)
    Simplified version with additive_1 fusion and pre-fitted Discrete Weibull hazard.
    """
    def __init__(self, alpha_go=0.85, alpha_stop=0.85, rho=0.6, a0=5.0, b0=1.0):
        self.alpha_go = alpha_go
        self.alpha_stop = alpha_stop
        self.rho = rho
        self.a0 = a0
        self.b0 = b0

        self.hazard_values = np.array([
            0.07252758332373088, 0.14257722468970535, 0.1895734673061642, 
            0.227324974738488, 0.2594647269947937, 0.28769287782116837, 
            0.31298041466296533, 0.335947863891351, 0.3570220441051599, 
            0.3765122697214067, 0.3946516400170571, 0.4116212474807469,
            0.4275652539495114, 0.4426007386426758, 0.4568243856174501, 
            0.4703171735810452, 0.48314775536348675, 0.49537495043153557, 
            0.5070496205964743, 0.5182161066073958
        ])

    def _get_hazard(self, run_length):
        idx = min(run_length, len(self.hazard_values) - 1)
        return self.hazard_values[idx]

    def simu_task(self, sequence, return_details=False):
        a, b = self.a0, self.b0
        run_length = 0
        r_traj, Er_traj, h_traj = [], [], []

        for trial in sequence:
            Er = b / (a + b)
            h = self._get_hazard(run_length)
            
            r_raw = (1.0 - self.rho) * Er + self.rho * h
            r_final = np.clip(r_raw, 1e-6, 1.0 - 1e-6)

            r_traj.append(r_final)
            Er_traj.append(Er)
            h_traj.append(h)

            if trial == 0:  
                a = (1.0 - self.alpha_go) * self.a0 + self.alpha_go * (a + 1.0)
                b = (1.0 - self.alpha_go) * self.b0 + self.alpha_go * b
                run_length += 1
            else:           
                a = (1.0 - self.alpha_stop) * self.a0 + self.alpha_stop * a
                b = (1.0 - self.alpha_stop) * self.b0 + self.alpha_stop * (b + 1.0)
                run_length = 0  

        if return_details:
            return np.array(r_traj), np.array(Er_traj), np.array(h_traj)
        return np.array(r_traj)

# ==========================================
# 2. Plotting Script
# ==========================================
def main():
    # --- Formatting for Publication ---
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    
    plt.rcParams['axes.linewidth'] = 0.8
    sns.set_theme(style="ticks", rc={"axes.linewidth": 0.8})

    # --- Task Sequence ---
    sequence = [0] * 20 + [1] + [0] * 4 + [1] + [0]
    trials_x = np.arange(1, len(sequence) + 1)
    stop_indices = [i + 1 for i, trial in enumerate(sequence) if trial == 1]

    # --- Parameter Grid ---
    alpha_go_vals = [0.2, 0.8]
    alpha_stop_vals = [0.2, 0.8]
    rho_vals = [0.2, 0.8]

    combinations = list(itertools.product(alpha_go_vals, alpha_stop_vals, rho_vals))

    fig, axes = plt.subplots(2, 4, figsize=(7.5, 4.0), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.45, wspace=0.15, top=0.82)
    axes = axes.flatten()

    for i, (a_go, a_stop, rho) in enumerate(combinations):
        ax = axes[i]
        
        model = HDBM(alpha_go=a_go, alpha_stop=a_stop, rho=rho)
        r_final, Er, h = model.simu_task(sequence, return_details=True)

        line_er, = ax.plot(trials_x, Er, color='#1f77b4', linestyle='-', linewidth=1.2, label=r'Bayesian $E[r]$')
        line_h,  = ax.plot(trials_x, h, color='#b51f1f', linestyle='-', linewidth=1.2, label=r'Hazard $h(k)$')
        line_r,  = ax.plot(trials_x, r_final, color='black', linestyle='-', linewidth=1.2, label=r'Fused $r=p(\text{stop})$')

        # Formatting Stop signal lines and annotations
        for stop_idx in stop_indices:
            ax.axvline(x=stop_idx, color='grey', linestyle='--', linewidth=0.8, alpha=0.8, zorder=0)
            ax.text(stop_idx - 0.3, 0.82, 'Stop', fontsize=6, color='grey', 
                    ha='right', va='top', alpha=0.9, zorder=0)
            
        offset_x = -0.15 if i % 4 == 0 else -0.05
        panel_label = string.ascii_uppercase[i]
        ax.text(offset_x, 1.15, panel_label, transform=ax.transAxes, 
                fontsize=11, fontweight='bold', va='bottom', ha='right')

        title_str = rf"$\alpha_g={a_go}, \alpha_s={a_stop}, \rho={rho}$"
        ax.set_title(title_str, fontweight='bold', fontsize=7, pad=5)
        
        ax.set_ylim(0, 0.85)
        ax.set_yticks([0.0, 0.4, 0.8])
        
        ax.set_xlim(0.5, len(sequence) + 0.5)
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        
        # Added length=2.5 to shorten the ticks
        ax.tick_params(axis='both', which='major', labelsize=7, width=0.8, length=2.5)
        
        if i >= 4:
            ax.set_xlabel('Trial Number', fontsize=8)
        if i % 4 == 0:
            # Updated to LaTeX rendering
            ax.set_ylabel(r'$r=p(\text{stop})$', fontsize=8)

    sns.despine()
    
    handles = [line_er, line_h, line_r]
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.98), 
               ncol=3, frameon=False, fontsize=8)

    OUTPUT_HIST.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_HIST, dpi=300, bbox_inches='tight')
    print(f">>> Grid plot saved to {OUTPUT_HIST}")

if __name__ == "__main__":
    main()