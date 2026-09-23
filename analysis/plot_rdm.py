import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_rsa_rdm(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading features from {pt_path} for RSA...")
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
        
        rdm_sum = np.zeros((num_trials, num_trials))
        
        for a in range(num_agents):
            h_agent = h_tensor[a]  # [360, 128]
            
            # 【修复 1】Mean-centering: 减去这 360 个 trial 的全局均值基线
            # 这样网络在计算相关性时，只关注“偏离平均状态的波动”
            h_centered = h_agent - np.mean(h_agent, axis=0)
            
            # 计算皮尔逊相关距离
            corr_matrix = np.corrcoef(h_centered)
            rdm_agent = 1.0 - corr_matrix
            rdm_sum += rdm_agent
            
        rdm_avg = rdm_sum / num_agents
        
        # 【修复 2】动态色彩范围: 排除极端异常值，拉伸对比度
        vmin = np.percentile(rdm_avg, 1)
        vmax = np.percentile(rdm_avg, 99)
        
        # 为了美观，防止 vmin 和 vmax 靠得太近导致全屏噪点
        if vmax - vmin < 1e-3:
            vmin, vmax = 0, 0.1
            
        im = ax.imshow(rdm_avg, cmap='viridis', vmin=vmin, vmax=vmax)
        
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Trial Index")
        if i == 0:
            ax.set_ylabel("Trial Index")
            
        # 为每个子图单独加一个迷你的 colorbar，因为范围不同了
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Centered Representational Dissimilarity Matrices (RDMs) across 20 Agents", fontsize=18)
    
    save_path = Path(pt_path).parent / "rsa_rdm_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"RSA plot saved successfully to {save_path}")

if __name__ == "__main__":
    plot_rsa_rdm()