import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import warnings

def plot_linear_probing_comparison(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading data from {pt_path} for Linear Probing...")
    data = torch.load(pt_path, weights_only=False)
    
    agent_idx = 0
    num_trials = 360
    
    conditions = {
        "mask_aux": {"title": "Mask + Aux", "color": "teal", "style": "-"},
        "nomask_aux": {"title": "NoMask + Aux", "color": "darkorange", "style": "-"},
        "mask_noaux": {"title": "Mask + NoAux", "color": "royalblue", "style": "--"},
        "nomask_noaux": {"title": "NoMask + NoAux", "color": "firebrick", "style": "--"}
    }
    
    variables = [
        ("r_traj", "Execution Belief (r / P(stop))"),
        ("prior_traj", "Prior Expectation (prior)"),
        ("h_subj_traj", "Subjective Hazard Rate (h_subj)")
    ]
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    
    for i, (gt_key, title) in enumerate(variables):
        ax = axes[i]
        
        # Ground Truth (Target Y)
        y_true = data[f"gt_{gt_key}"][agent_idx]
        ax.plot(y_true, label="Ground Truth", color="black", linewidth=3, zorder=5)
        
        # Linear Probing for each condition
        for cond_key, style_dict in conditions.items():
            h_key = f"{cond_key}_h"
            if h_key not in data:
                continue
                
            # X features: 128D Embedding [360, 128]
            X_raw = data[h_key][agent_idx]
            X_std = StandardScaler().fit_transform(X_raw)
            
            # Train a simple Ridge Regression (Linear Probe)
            probe = Ridge(alpha=1.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                probe.fit(X_std, y_true)
            
            y_pred = probe.predict(X_std)
            r2 = r2_score(y_true, y_pred)
            
            label_str = f"{style_dict['title']} (R² = {r2:.2f})"
            ax.plot(
                y_pred, 
                label=label_str, 
                color=style_dict["color"], 
                linestyle=style_dict["style"], 
                linewidth=2, 
                alpha=0.85
            )
            
        # Draw Stop Trials markers
        behav_feats = data["behavior_features"][agent_idx]
        is_stop = behav_feats[:, 3] + behav_feats[:, 4]
        stop_indices = np.where(is_stop > 0)[0]
        
        for stop_idx in stop_indices:
            ax.axvspan(stop_idx - 0.5, stop_idx + 0.5, color='red', alpha=0.1, zorder=0)
            
        ax.set_title(title, fontsize=15, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.set_xlim(0, num_trials)
        
        if i == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=11, framealpha=1.0)

    axes[2].set_xlabel("Trial Index (Time)", fontsize=14, fontweight='bold')
    
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
    plt.tight_layout()
    save_path = Path(pt_path).parent / "linear_probing_trajectories_4conds.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Linear probing plot saved to {save_path}")

if __name__ == "__main__":
    plot_linear_probing_comparison()