import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_rsa_rsm(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading features from {pt_path} for RSA (Similarity)...")
    data = torch.load(pt_path, weights_only=False)
    
    conditions = [
        ("mask_aux", "Mask + Aux"),
        ("mask_noaux", "Mask + NoAux"),
        ("nomask_aux", "NoMask + Aux"),
        ("nomask_noaux", "NoMask + NoAux")
    ]
    
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    
    for i, (cond_key, title) in enumerate(conditions):
        ax = axes[i]
        h_key = f"{cond_key}_h"
        
        if h_key not in data:
            ax.set_title(f"Missing {h_key}")
            continue
            
        h_tensor = data[h_key]
        num_agents, num_trials, _ = h_tensor.shape
        
        # Changed from rdm_sum to rsm_sum
        rsm_sum = np.zeros((num_trials, num_trials))
        
        for a in range(num_agents):
            h_agent = h_tensor[a]  
            
            # Mean-centering
            h_centered = h_agent - np.mean(h_agent, axis=0)
            
            # Calculate Pearson correlation (Similarity)
            corr_matrix = np.corrcoef(h_centered)
            # Directly use correlation matrix instead of subtracting from 1.0
            rsm_agent = corr_matrix 
            rsm_sum += rsm_agent
            
        rsm_avg = rsm_sum / num_agents
        
        # Dynamic color range
        vmin = np.percentile(rsm_avg, 1)
        vmax = np.percentile(rsm_avg, 99)
        
        # Fallback to standard correlation range if values are too close
        if vmax - vmin < 1e-3:
            vmin, vmax = -1.0, 1.0
            
        im = ax.imshow(rsm_avg, cmap='viridis', vmin=vmin, vmax=vmax)
        
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Trial Index")
        if i == 0:
            ax.set_ylabel("Trial Index")
            
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Centered Representational Similarity Matrices (RSMs) across 20 Agents", fontsize=18)
    
    # Updated output file name
    save_path = Path(pt_path).parent / "rsa_rsm_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"RSA plot saved successfully to {save_path}")

if __name__ == "__main__":
    plot_rsa_rsm()