import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from matplotlib.gridspec import GridSpec
import warnings

def plot_all_features_cca_crossloadings(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading data from {pt_path} for 4-Condition Full Feature CCA...")
    data = torch.load(pt_path, weights_only=False)
    
    # 定义 4 种条件
    conditions = {
        "mask_aux": "Mask + Aux (Causal & Structured)",
        "mask_noaux": "Mask + NoAux (Causal & Entangled)",
        "nomask_aux": "NoMask + Aux (Non-Causal & Structured)",
        "nomask_noaux": "NoMask + NoAux (Non-Causal & Baseline)"
    }
    
    # 严格按照 tesbi_hdbm_8p_v5_2.py 中的 build_per_trial_features 顺序定义 25 个特征名称
    feature_names = [
        "OH: Go Success", "OH: Go Error", "OH: Go Missing", "OH: Stop Success", "OH: Stop Error",
        "RT", "SSD", "RT is NaN", "SSD is NaN",
        "Prev OH: Go Succ", "Prev OH: Go Err", "Prev OH: Go Miss", "Prev OH: Stop Succ", "Prev OH: Stop Err",
        "Prev RT", "Prev SSD", "Delta SSD", "Delta RT",
        "Go Run Length", "Z-scored RT", "Objective Hazard", "Cumul. Stop Rate",
        "Is Post-Stop Trial", "Is Post-Go Trial", "Trial Index (Time/Session)"
    ]
    
    # 提取 25D Behavior Features
    behav_feats = data["behavior_features"].reshape(-1, 25) # Shape: [7200, 25]
    
    # 过滤掉方差极小（或全为 0）的无效特征（例如可能没有 Go Missing 导致全是 0）
    std_y = behav_feats.std(axis=0)
    valid_cols = np.where(std_y > 1e-6)[0]
    Y_clean = behav_feats[:, valid_cols]
    final_Y_names = [feature_names[i] for i in valid_cols]
    
    Y_std = StandardScaler().fit_transform(Y_clean)
    
    # 遍历 4 种架构
    for cond_key, title in conditions.items():
        h_key = f"{cond_key}_h"
        if h_key not in data:
            print(f"[Warning] Missing {h_key} in data, skipping...")
            continue
            
        print(f"\n--- Processing: {cond_key} ---")
        X_raw = data[h_key].reshape(-1, 128) # Shape: [7200, 128]
        X_std = StandardScaler().fit_transform(X_raw)
        
        # 运行 CCA
        cca = CCA(n_components=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore") # 忽略潜在的共线性警告
            cca.fit(X_std, Y_std)
        X_c, Y_c = cca.transform(X_std, Y_std)
        
        x_variate = X_c[:, 0]
        y_variate = Y_c[:, 0]
        
        # 计算 Cross-Loadings
        y_cross_loadings = np.array([np.corrcoef(Y_std[:, i], x_variate)[0, 1] for i in range(Y_std.shape[1])])
        x_cross_loadings = np.array([np.corrcoef(X_std[:, i], y_variate)[0, 1] for i in range(X_std.shape[1])])
        
        sort_idx_Y = np.argsort(y_cross_loadings)[::-1]
        sort_idx_X = np.argsort(x_cross_loadings)[::-1]
        
        y_cross_sorted = y_cross_loadings[sort_idx_Y]
        x_cross_sorted = x_cross_loadings[sort_idx_X]
        sorted_Y_names = [final_Y_names[i] for i in sort_idx_Y]
        
        X_std_sorted = X_std[:, sort_idx_X]
        Y_std_sorted = Y_std[:, sort_idx_Y]
        
        cross_corr_matrix = np.dot(Y_std_sorted.T, X_std_sorted) / (X_std_sorted.shape[0] - 1)

        # =============================================================================
        # 开始画图
        # =============================================================================
        plt.rcParams['font.size'] = 9
        fig = plt.figure(figsize=(12, 10)) 
        gs = GridSpec(2, 2, height_ratios=[1.5, 1], width_ratios=[1, 1.5], hspace=0.35, wspace=0.35)
        COLOR = '#4d4d4d'

        # Panel A: Heatmap
        axA = fig.add_subplot(gs[0, :])
        cax = axA.imshow(cross_corr_matrix, cmap='BrBG', vmin=-0.6, vmax=0.6, aspect='auto')
        axA.set_yticks(np.arange(len(sorted_Y_names)))
        axA.set_yticklabels(sorted_Y_names, fontsize=8)
        axA.text(-0.15, 1.03, 'Trial-Level Behavioral Features (All 25D)', transform=axA.transAxes, ha='left', va='bottom', fontsize=11)
        
        axA.set_xticks([0, 31, 63, 95, 127])
        axA.set_xticklabels(['1', '32', '64', '96', '128'])
        axA.set_xlabel('Latent Embeddings (128D, Sorted by Loading)', weight='regular')
        
        cbar = fig.colorbar(cax, ax=axA, orientation='vertical', fraction=0.02, pad=0.02)
        cbar.ax.set_title('Pearson r', pad=10, fontsize=10) 
        axA.set_title(f"Architecture: {title}", fontsize=14, fontweight='bold', pad=20)

        # Panel B: Behavior Cross-Loadings
        axB = fig.add_subplot(gs[1, 0])
        y_pos = np.arange(len(sorted_Y_names))
        axB.barh(y_pos, y_cross_sorted[::-1], color=COLOR, height=0.7)
        axB.set_yticks(y_pos)
        axB.set_yticklabels(sorted_Y_names[::-1], fontsize=8)
        axB.set_xlabel('Cross-Loading with Embeddings Variate', weight='regular')
        axB.spines['top'].set_visible(False)
        axB.spines['right'].set_visible(False)
        axB.axvline(0, color='black', linewidth=1)

        # Panel C: Embedding Cross-Loadings
        axC = fig.add_subplot(gs[1, 1])
        x_pos = np.arange(len(x_cross_sorted))
        axC.bar(x_pos, x_cross_sorted, color=COLOR, width=1.0)
        axC.set_ylabel('Cross-Loading with Behavior Variate', weight='regular')
        axC.set_xlabel('Latent Embeddings (128D, Sorted)', weight='regular')
        axC.spines['top'].set_visible(False)
        axC.spines['right'].set_visible(False)
        axC.set_xticks([0, 31, 63, 95, 127])
        axC.set_xticklabels(['1', '32', '64', '96', '128'])
        axC.axhline(0, color='black', linewidth=1)

        save_path = Path(pt_path).parent / f"cca_all_features_{cond_key}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
        plt.close(fig) # 关闭画布防止内存泄漏

if __name__ == "__main__":
    plot_all_features_cca_crossloadings()