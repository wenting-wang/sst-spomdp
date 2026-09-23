import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_aux_predictions_vs_gt(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading data from {pt_path} to compare Aux Heads predictions...")
    data = torch.load(pt_path, weights_only=False)
    
    # 随机选择第一个 Agent 观察
    agent_idx = 0
    num_trials = 360
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    
    # 定义 3 个核心认知变量
    variables = [
        ("r_traj", "Execution Belief (r / P(stop))", "pred_r"),
        ("prior_traj", "Prior Expectation (prior)", "pred_prior"),
        ("h_subj_traj", "Subjective Hazard Rate (h_subj)", "pred_h_subj")
    ]
    
    for i, (gt_key, title, pred_suffix) in enumerate(variables):
        ax = axes[i]
        
        # 1. 提取 Ground Truth (黑线)
        gt_line = data[f"gt_{gt_key}"][agent_idx]
        
        # 2. 提取 两个带有 Aux 头的模型的预测轨迹 (蓝绿线 vs 橘虚线)
        pred_mask = data[f"mask_aux_{pred_suffix}"][agent_idx]
        pred_nomask = data[f"nomask_aux_{pred_suffix}"][agent_idx]
        
        ax.plot(gt_line, label="Ground Truth (Actual Simulation)", color="black", linewidth=2.5, zorder=3)
        ax.plot(pred_mask, label="Mask + Aux (Causal Prediction)", color="teal", alpha=0.85, linewidth=2)
        ax.plot(pred_nomask, label="NoMask + Aux (Global Prediction)", color="darkorange", alpha=0.85, linewidth=2, linestyle='--')
        
        # 标记 Stop Trials 所在的位置，用作视觉参考
        behav_feats = data["behavior_features"][agent_idx]
        is_stop = behav_feats[:, 3] + behav_feats[:, 4]
        stop_indices = np.where(is_stop > 0)[0]
        
        # 在 Stop 发生的地方画垂直阴影
        for stop_idx in stop_indices:
            ax.axvspan(stop_idx - 0.5, stop_idx + 0.5, color='red', alpha=0.15, zorder=0)
            
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.set_xlim(0, num_trials)
        
        if i == 0:
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)
            
    axes[2].set_xlabel("Trial Index (Time)", fontsize=14, fontweight='bold')
    
    # 美化边框
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
    plt.tight_layout()
    save_path = Path(pt_path).parent / "aux_heads_predictions_vs_gt.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {save_path}")

if __name__ == "__main__":
    plot_aux_predictions_vs_gt()