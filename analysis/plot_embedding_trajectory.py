import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path
from matplotlib.colors import Normalize
import matplotlib.cm as cm

# def plot_matplotlib_trajectory_final(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
def plot_matplotlib_trajectory_final(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_real_subjects.pt"):

    print(f"Loading features from {pt_path} for final Matplotlib visualization...")
    data = torch.load(pt_path, weights_only=False)
    
    conditions = [
        ("mask_aux", "Mask + Aux"),
        ("mask_noaux", "Mask + NoAux"),
        ("nomask_aux", "NoMask + Aux"),
        ("nomask_noaux", "NoMask + NoAux")
    ]
    
    agent_idx = 2
    num_trials = 360
    
    fig = plt.figure(figsize=(24, 6))
    
    for i, (cond_key, title) in enumerate(conditions):
        ax = fig.add_subplot(1, 4, i+1, projection='3d')
        h_key = f"{cond_key}_h"
        
        if h_key not in data:
            continue
            
        h_agent = data[h_key][agent_idx]
        pca = PCA(n_components=3)
        h_pca = pca.fit_transform(h_agent)
        
        # 将 Trial 映射范围设定为 1 到 360
        norm = Normalize(vmin=1, vmax=num_trials)
        cmap = cm.plasma
        
        # 逐段绘制渐变色线条，稍微调低透明度让空间感更强
        for t in range(num_trials - 1):
            x_seg = [h_pca[t, 0], h_pca[t+1, 0]]
            y_seg = [h_pca[t, 1], h_pca[t+1, 1]]
            z_seg = [h_pca[t, 2], h_pca[t+1, 2]]
            
            # 使用 t+1 作为当前 trial 的颜色映射
            color = cmap(norm(t + 1))
            ax.plot(x_seg, y_seg, z_seg, color=color, linewidth=1.8, alpha=0.85)
            
        # 提取起点 (Trial 1) 和终点 (Trial 360) 的绝对颜色
        start_color = cmap(norm(1))
        end_color = cmap(norm(num_trials))
        
        # 绘制起点和终点圆点，加入白色 edge 避免融入线条
        ax.scatter(*h_pca[0], color=start_color, s=60, marker='o', edgecolor='white', linewidth=1.2, zorder=5)
        ax.scatter(*h_pca[-1], color=end_color, s=60, marker='o', edgecolor='white', linewidth=1.2, zorder=5)

        ax.set_title(title, fontsize=13, pad=10)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_zlabel("PC 3")
        
        # 统一设置为最利于观察碗状流形的视角
        ax.view_init(elev=20, azim=45)

    # 添加全局 Colorbar，刻度显示为 1 到 360
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, shrink=0.7, pad=0.02)
    cbar.set_label('Trial Index (Time)', fontsize=12)

    plt.suptitle(f"Trajectory in trial embedding space (Agent {agent_idx})", fontsize=18, y=1.05)
    
    save_path = Path(pt_path).parent / "trajectory_360_trials.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {save_path}")

if __name__ == "__main__":
    plot_matplotlib_trajectory_final()