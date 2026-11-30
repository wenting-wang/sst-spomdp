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
# 1. HDBM Model Definition (New Version)
# ==========================================
class HDBM:
    """
    Hybrid Dynamic Belief Model (HDBM)
    Updated version with logit-space fusion, subjective hazard (gamma), and fixed rho.
    """
    def __init__(self, alpha=0.85, rt_shift_ss=-2.0, rt_shift_se=5.0, a0=0.833, b0=0.167, rho=6.0, gamma=2.0):
        self.alpha = alpha
        self.rt_shift_ss = rt_shift_ss
        self.rt_shift_se = rt_shift_se
        self.a0 = a0
        self.b0 = b0
        self.rho = rho
        self.gamma = gamma

        self.a = self.a0
        self.b = self.b0
        self.run_length = 0
        self.current_rt_shift = 0.0  
        self._last_stop_shift = 0.0  

        self.hazard_values = np.array([
            0.07252758, 0.14257722, 0.18957347, 0.22732497, 0.25946473, 
            0.28769288, 0.31298041, 0.33594786, 0.35702204, 0.37651227, 
            0.39465164, 0.41162125, 0.42756525, 0.44260074, 0.45682439, 
            0.47031717, 0.48314776, 0.49537495, 0.50704962, 0.51821611
        ])

    def _get_hazard(self):
        idx = min(self.run_length, len(self.hazard_values) - 1)
        return self.hazard_values[idx]

    def step(self, trial_type, prev_outcome):
        # 1. Bayesian belief update
        if prev_outcome in ['GS', 'GE', 'GM']:
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * (self.a + 1.0)
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * self.b
        elif prev_outcome in ['SS', 'SE']:
            self.a = (1.0 - self.alpha) * self.a0 + self.alpha * self.a
            self.b = (1.0 - self.alpha) * self.b0 + self.alpha * (self.b + 1.0)
        
        Er = self.b / (self.a + self.b)
        Er_clip = np.clip(Er, 1e-6, 1.0 - 1e-6)
        prior_logit = np.log(Er_clip / (1.0 - Er_clip))
        
        h_obj = self._get_hazard()
        h_subj = h_obj ** self.gamma
        
        posterior_logit = prior_logit + self.rho * h_subj
        r_final = 1.0 / (1.0 + np.exp(-posterior_logit))

        # 2. Reactive control (kept for state tracking, though unused in plot)
        if prev_outcome == 'SS':
            self.current_rt_shift = self.rt_shift_ss
            self._last_stop_shift = self.rt_shift_ss
        elif prev_outcome == 'SE':
            self.current_rt_shift = self.rt_shift_se
            self._last_stop_shift = self.rt_shift_se
        elif self.run_length == 1:
            self.current_rt_shift = -self._last_stop_shift
        else:
            self.current_rt_shift = 0.0
            self._last_stop_shift = 0.0

        # 3. Update run_length for the NEXT trial
        if trial_type == 0:  
            self.run_length += 1
        else:           
            self.run_length = 0  

        return r_final, Er, h_subj

    def simu_task(self, sequence, return_details=False):
        """
        Simulate a sequence of trials to extract trajectories.
        Assumes optimal performance for simplicity (0 -> GS, 1 -> SS).
        """
        r_traj, Er_traj, h_traj = [], [], []
        prev_outcome = None
        
        for trial in sequence:
            r_final, Er, h_subj = self.step(trial, prev_outcome)
            
            r_traj.append(r_final)
            Er_traj.append(Er)
            h_traj.append(h_subj)

            # Assign previous outcome for the next iteration
            prev_outcome = 'GS' if trial == 0 else 'SS'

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
    alpha_vals = [0.2, 0.8]
    gamma_vals = [0.5, 1.0, 2.0, 4.0]
    rho_fixed = 6.0

    combinations = list(itertools.product(alpha_vals, gamma_vals))

    fig, axes = plt.subplots(2, 4, figsize=(7.5, 4.0), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.45, wspace=0.15, top=0.82)
    axes = axes.flatten()

    for i, (alpha, gamma) in enumerate(combinations):
        ax = axes[i]
        
        model = HDBM(alpha=alpha, gamma=gamma, rho=rho_fixed)
        r_final, Er, h = model.simu_task(sequence, return_details=True)

        line_er, = ax.plot(trials_x, Er, color='#1f77b4', linestyle='-', linewidth=1.2, label=r'Bayesian $\mu^{\nu}$')
        line_h,  = ax.plot(trials_x, h, color='#b51f1f', linestyle='-', linewidth=1.2, label=r'Subj. Hazard $h^{\gamma}$')
        line_r,  = ax.plot(trials_x, r_final, color='black', linestyle='-', linewidth=1.2, label=r'Fused $r^{\nu}$')

        # Formatting Stop signal lines and annotations
        for stop_idx in stop_indices:
            ax.axvline(x=stop_idx, color='grey', linestyle='--', linewidth=0.8, alpha=0.8, zorder=0)
            ax.text(stop_idx - 0.3, 0.95, 'Stop', fontsize=6, color='grey', 
                    ha='right', va='top', alpha=0.9, zorder=0)
            
        offset_x = -0.15 if i % 4 == 0 else -0.05
        panel_label = string.ascii_uppercase[i]
        ax.text(offset_x, 1.15, panel_label, transform=ax.transAxes, 
                fontsize=11, fontweight='bold', va='bottom', ha='right')

        title_str = rf"$\alpha={alpha}, \gamma={gamma}$"
        ax.set_title(title_str, fontweight='bold', fontsize=7, pad=5)
        
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.0, 0.5, 1.0])
        
        ax.set_xlim(0.5, len(sequence) + 0.5)
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        
        ax.tick_params(axis='both', which='major', labelsize=7, width=0.8, length=2.5)
        
        if i >= 4:
            ax.set_xlabel('Trial Number', fontsize=8)
        if i % 4 == 0:
            ax.set_ylabel(r'$r^{\nu}$', fontsize=8)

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