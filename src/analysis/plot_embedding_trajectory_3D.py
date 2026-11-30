import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path
from matplotlib.colors import Normalize
import matplotlib.cm as cm

def plot_matplotlib_trajectory_final(
    base_dir="outputs_run_11943503_tesbi_hdbm_8p_v5",
    data_mode="agent",  # Options: "agent" or "subject"
    target_idx=0,       # The index of the agent or subject
    mode="MODE0"        # Options: "MODE0", "MODE1", "MODE2"
):
    base_path = Path(base_dir)
    
    # Determine file path and naming conventions based on data_mode
    if data_mode == "subject":
        pt_path = base_path / "ablation_features_real_subjects.pt"
        entity_label = "Subject"
    else:
        pt_path = base_path / "ablation_features_20agents.pt"
        entity_label = "Agent"
        
    print(f"Loading features from {pt_path} for optimized 3D visualization...")
    data = torch.load(pt_path, weights_only=False)
    
    conditions = [
        ("mask_aux", "Mask + Aux"),
        ("mask_noaux", "Mask + NoAux"),
        ("nomask_aux", "NoMask + Aux"),
        ("nomask_noaux", "NoMask + NoAux")
    ]
    
    num_trials = 360
    
    fig = plt.figure(figsize=(24, 6))
    
    outcome_styles = {
        "GS": {"color": "#2ca02c", "marker": "o", "label": "GS"},
        "GE": {"color": "#1f77b4", "marker": "o", "label": "GE"},
        "GM": {"color": "#9467bd", "marker": "o", "label": "GM"},
        "SS": {"color": "#ff7f0e", "marker": "s", "label": "SS"},
        "SE": {"color": "#d62728", "marker": "X", "label": "SE"}
    }
    
    X_target = data["behavior_features"][target_idx]
    result_levels = ["GS", "GE", "GM", "SS", "SE"]
    
    if mode == "MODE0":
        traj_lw = 1.8
        traj_alpha = 0.9
    else:
        traj_lw = 0.5
        traj_alpha = 0.3
    
    for i, (cond_key, title) in enumerate(conditions):
        ax = fig.add_subplot(1, 4, i+1, projection='3d')
        h_key = f"{cond_key}_h"
        
        if h_key not in data:
            continue
            
        h_target = data[h_key][target_idx]
        pca = PCA(n_components=3)
        h_pca = pca.fit_transform(h_target)
        
        norm = Normalize(vmin=1, vmax=num_trials)
        cmap = cm.plasma
        
        for t in range(num_trials - 1):
            x_seg = [h_pca[t, 0], h_pca[t+1, 0]]
            y_seg = [h_pca[t, 1], h_pca[t+1, 1]]
            z_seg = [h_pca[t, 2], h_pca[t+1, 2]]
            
            color = cmap(norm(t + 1))
            ax.plot(x_seg, y_seg, z_seg, color=color, linewidth=traj_lw, alpha=traj_alpha, zorder=1)
            
        start_color = cmap(norm(1))
        end_color = cmap(norm(num_trials))
        
        ax.scatter(*h_pca[0], color=start_color, s=100, marker='*', edgecolors='black', linewidth=0.5, zorder=10)
        ax.scatter(*h_pca[-1], color=end_color, s=100, marker='P', edgecolors='black', linewidth=0.5, zorder=10)

        if mode == "MODE1":
            is_stop_flags = (X_target[:, 3] == 1.0) | (X_target[:, 4] == 1.0)
            
            stop_indices = np.where(is_stop_flags)[0]
            go_indices = np.where(~is_stop_flags)[0]
            
            if len(go_indices) > 0:
                ax.scatter(h_pca[go_indices, 0], h_pca[go_indices, 1], h_pca[go_indices, 2], 
                           color='#A0A0A0', marker='o', alpha=0.25, s=15, edgecolors='none', label='Go Trial', zorder=3)
            
            if len(stop_indices) > 0:
                ax.scatter(h_pca[stop_indices, 0], h_pca[stop_indices, 1], h_pca[stop_indices, 2], 
                           color='red', marker='o', alpha=0.9, s=45, edgecolors='white', linewidth=0.5, label='Stop Trial', zorder=6)
                
            ax.legend(loc='best')
                    
        elif mode == "MODE2":
            outcome_idx = np.argmax(X_target[:, :5], axis=1)
            outcomes = [result_levels[idx] for idx in outcome_idx]
            plotted_labels = set()
            
            for t_idx, outcome_val in enumerate(outcomes):
                if outcome_val in outcome_styles:
                    style = outcome_styles[outcome_val]
                    label = style["label"] if outcome_val not in plotted_labels else None
                    
                    ax.scatter(
                        h_pca[t_idx, 0], h_pca[t_idx, 1], h_pca[t_idx, 2],
                        color=style["color"], marker=style["marker"], 
                        s=35, alpha=0.75, edgecolors='white', linewidth=0.3, label=label, zorder=6
                    )
                    plotted_labels.add(outcome_val)
            
            if plotted_labels:
                ax.legend(loc='best')
        
        ax.grid(False)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('grey')
        ax.yaxis.pane.set_edgecolor('grey')
        ax.zaxis.pane.set_edgecolor('grey')

        ax.set_title(title, fontsize=13, pad=10)
        
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_zlabel("PC 3")
        
        ax.view_init(elev=20, azim=45)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, shrink=0.7, pad=0.02)
    cbar.set_label('Trial Index (Time)', fontsize=12)

    title_mode_suffix = f" | {mode}" if mode else ""
    plt.suptitle(f"3D Trajectory in Embedding Space ({entity_label} {target_idx}){title_mode_suffix}", fontsize=18, y=1.05)
    
    save_name = f"trajectory_{data_mode}_{target_idx}_{mode}_3D.png"
    save_path = base_path / save_name
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', transparent=False)
    print(f"Plot saved successfully to {save_path}")

if __name__ == "__main__":
    # Example 1: Plot Agent 0 in MODE0
    # plot_matplotlib_trajectory_final(data_mode="agent", target_idx=0, mode="MODE0")
    
    # Example 2: Plot Real Subject 1 in MODE0
    plot_matplotlib_trajectory_final(data_mode="subject", target_idx=2, mode="MODE0")
    
    # Example 3: Plot Real Subject 2 in MODE2
    plot_matplotlib_trajectory_final(data_mode="subject", target_idx=2, mode="MODE1")
    plot_matplotlib_trajectory_final(data_mode="subject", target_idx=2, mode="MODE2")
    