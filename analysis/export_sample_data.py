import torch
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from pathlib import Path

def export_sample_data(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt", num_trials=50):
    print(f"Loading data from {pt_path}...")
    data = torch.load(pt_path, weights_only=False)
    
    agent_idx = 0
    
    # 1. 提取前 50 个 trial 的行为特征
    behav = data["behavior_features"][agent_idx][:num_trials]
    
    # 还原 Trial 结果标签
    trial_types = []
    for i in range(num_trials):
        if behav[i, 0] == 1: trial_types.append("GS")
        elif behav[i, 1] == 1: trial_types.append("GE")
        elif behav[i, 2] == 1: trial_types.append("GM")
        elif behav[i, 3] == 1: trial_types.append("SS")
        elif behav[i, 4] == 1: trial_types.append("SE")
        else: trial_types.append("Unknown")
        
    rt = behav[:, 5]
    ssd = behav[:, 6]
    
    # 2. 提取真实的认知轨迹
    gt_r = data["gt_r_traj"][agent_idx][:num_trials]
    gt_prior = data["gt_prior_traj"][agent_idx][:num_trials]
    gt_h_subj = data["gt_h_subj_traj"][agent_idx][:num_trials]
    
    # 3. 计算 Mask+Aux 模型的 3D PCA 坐标
    # 注意：必须用全部 360 个 trial fit PCA，再截取前 50 个，以保证坐标和绘图完全一致
    h_agent = data["mask_aux_h"][agent_idx]
    pca = PCA(n_components=3)
    h_pca = pca.fit_transform(h_agent)
    pca_x = h_pca[:num_trials, 0]
    pca_y = h_pca[:num_trials, 1]
    pca_z = h_pca[:num_trials, 2]
    
    # 4. 组装为 DataFrame
    df = pd.DataFrame({
        "Trial": np.arange(1, num_trials + 1),
        "Result": trial_types,
        "RT": rt,
        "SSD": ssd,
        "gt_P(stop)": gt_r,
        "gt_prior": gt_prior,
        "gt_h_subj": gt_h_subj,
        "PCA_X": pca_x,
        "PCA_Y": pca_y,
        "PCA_Z": pca_z
    })
    
    # 保存为 CSV
    out_path = Path(pt_path).parent / "sample_data_agent0.csv"
    df.to_csv(out_path, index=False)
    
    print(f"\n✅ 数据已保存至: {out_path}")
    print("\n--- Agent 0 前 15 个 Trial 数据预览 ---")
    print(df.head(15).to_string(index=False))

if __name__ == "__main__":
    export_sample_data()