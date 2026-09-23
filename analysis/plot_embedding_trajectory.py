import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path
import matplotlib.cm as cm
from matplotlib.colors import Normalize

def plot_runlength_trajectories_3d(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading extracted features from {pt_path}...")
    data = torch.load(pt_path, weights_only=False)
    
    conditions = [
        ("mask_aux", "Mask + Aux"),
        ("mask_noaux", "Mask + NoAux"),
        ("nomask_aux", "NoMask + Aux"),
        ("nomask_noaux", "NoMask + NoAux")
    ]
    
    behav_feats = data["behavior_features"]
    num_agents, num_trials, _ = behav_feats.shape
    
    all_run_lengths = []
    
    # Calculate exact run_length starting from 1
    for a in range(num_agents):
        is_stop = behav_feats[a, :, 3] + behav_feats[a, :, 4]
        run_lengths = np.zeros(num_trials, dtype=int)
        current_run = 1
        for t in range(num_trials):
            run_lengths[t] = current_run
            if is_stop[t] > 0:
                current_run = 1 
            else:
                current_run += 1
        all_run_lengths.append(run_lengths)
        
    all_run_lengths = np.concatenate(all_run_lengths) 
    
    # Set up 3D figure
    fig = plt.figure(figsize=(24, 6))
    
    for i, (cond_key, title) in enumerate(conditions):
        ax = fig.add_subplot(1, 4, i+1, projection='3d')
        h_key = f"{cond_key}_h"
        
        if h_key not in data:
            ax.set_title(f"Missing {h_key}")
            continue
            
        h_matrix = data[h_key].reshape(num_agents * num_trials, -1)
        
        # Fit PCA with 3 components
        pca = PCA(n_components=3)
        h_pca = pca.fit_transform(h_matrix)
        var_explained = pca.explained_variance_ratio_
        
        unique_rl = np.sort(np.unique(all_run_lengths))
        mean_pc1, mean_pc2, mean_pc3 = [], [], []
        valid_rl = []
        
        for rl in unique_rl:
            mask = (all_run_lengths == rl)
            if np.sum(mask) < 15: 
                continue
                
            pts = h_pca[mask]
            valid_rl.append(rl)
            mean_pc1.append(np.mean(pts[:, 0]))
            mean_pc2.append(np.mean(pts[:, 1]))
            mean_pc3.append(np.mean(pts[:, 2]))
            
        # Draw gradient line segments
        norm = Normalize(vmin=min(valid_rl), vmax=max(valid_rl))
        cmap = cm.magma 
        
        for j in range(len(valid_rl) - 1):
            x_seg = [mean_pc1[j], mean_pc1[j+1]]
            y_seg = [mean_pc2[j], mean_pc2[j+1]]
            z_seg = [mean_pc3[j], mean_pc3[j+1]]
            
            # Map color based on the starting node of the segment
            color = cmap(norm(valid_rl[j])) 
            
            ax.plot(x_seg, y_seg, z_seg, color=color, linewidth=3.5, alpha=0.9)
            
        ax.set_title(
            f"{title}\n"
            f"PC1:{var_explained[0]:.1%} | PC2:{var_explained[1]:.1%} | PC3:{var_explained[2]:.1%}", 
            fontsize=12
        )
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_zlabel("PC 3")
        
        # Optimize viewing angle
        ax.view_init(elev=20, azim=45)

    # Add a global colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, shrink=0.7, pad=0.02)
    cbar.set_label('Go Run Length (Number of consecutive Go trials)', fontsize=12)

    plt.suptitle("3D Latent Manifold Evolution by Go Run Length (Aggregated across 20 Agents)", fontsize=18, y=1.05)
    
    save_path = Path(pt_path).parent / "embedding_runlength_evolution_3d.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {save_path}")

if __name__ == "__main__":
    plot_runlength_trajectories_3d()