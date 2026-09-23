import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import warnings

def plot_crossloadings_comparison(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading data from {pt_path} for Cross-Loading Comparison...")
    data = torch.load(pt_path, weights_only=False)
    
    conditions = {
        "mask_aux": "Mask + Aux",
        "mask_noaux": "Mask + NoAux",
        "nomask_aux": "NoMask + Aux",
        "nomask_noaux": "NoMask + NoAux"
    }
    
    feature_names = [
        "OH: Go Success", "OH: Go Error", "OH: Go Missing", "OH: Stop Success", "OH: Stop Error",
        "RT", "SSD", "RT is NaN", "SSD is NaN",
        "Prev OH: Go Succ", "Prev OH: Go Err", "Prev OH: Go Miss", "Prev OH: Stop Succ", "Prev OH: Stop Err",
        "Prev RT", "Prev SSD", "Delta SSD", "Delta RT",
        "Go Run Length", "Z-scored RT", "Objective Hazard", "Cumul. Stop Rate",
        "Is Post-Stop Trial", "Is Post-Go Trial", "Trial Index (Time/Session)"
    ]
    
    behav_feats = data["behavior_features"].reshape(-1, 25)
    
    # 过滤掉全局方差接近 0 的无效特征
    std_y = behav_feats.std(axis=0)
    valid_cols = np.where(std_y > 1e-6)[0]
    Y_clean = behav_feats[:, valid_cols]
    final_Y_names = [feature_names[i] for i in valid_cols]
    
    Y_std = StandardScaler().fit_transform(Y_clean)
    
    # 我们选择一个在时序和认知中都非常重要的特征作为 "符号对齐基准" (例如 Go Run Length)
    align_feature_name = "Go Run Length"
    align_idx = final_Y_names.index(align_feature_name) if align_feature_name in final_Y_names else 0
    
    results = []
    
    for cond_key, title in conditions.items():
        h_key = f"{cond_key}_h"
        if h_key not in data:
            print(f"[Warning] Missing {h_key}, skipping.")
            continue
            
        X_raw = data[h_key].reshape(-1, 128)
        X_std = StandardScaler().fit_transform(X_raw)
        
        cca = CCA(n_components=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cca.fit(X_std, Y_std)
        X_c, Y_c = cca.transform(X_std, Y_std)
        
        x_variate = X_c[:, 0]
        
        # 计算行为特征与隐状态典型变量的 Cross-loadings (Pearson r)
        cross_loadings = np.array([np.corrcoef(Y_std[:, i], x_variate)[0, 1] for i in range(Y_std.shape[1])])
        
        # 统一符号：如果基准特征的 loading 是负的，整体翻转符号以保持对齐
        if cross_loadings[align_idx] < 0:
            cross_loadings = -cross_loadings
            
        for name, loading in zip(final_Y_names, cross_loadings):
            results.append({
                "Feature": name,
                "Cross-Loading (Pearson r)": loading,
                "Condition": title
            })
            
    df_results = pd.DataFrame(results)
    
    # 提取 mask_aux 的结果作为排序基准（按绝对值降序）
    mask_aux_data = df_results[df_results["Condition"] == "Mask + Aux"]
    mask_aux_data = mask_aux_data.copy()
    mask_aux_data["abs_loading"] = mask_aux_data["Cross-Loading (Pearson r)"].abs()
    sorted_features = mask_aux_data.sort_values(by="abs_loading", ascending=False)["Feature"].tolist()
    
    # 按排序后的特征列表重排 DataFrame
    df_results["Feature"] = pd.Categorical(df_results["Feature"], categories=sorted_features, ordered=True)
    df_results = df_results.sort_values("Feature")
    
    # =============================================================================
    # 绘图：分组水平条形图 (Grouped Horizontal Barplot)
    # =============================================================================
    plt.figure(figsize=(12, 16))
    sns.set_theme(style="whitegrid")
    
    # 使用色彩区分 4 种条件
    ax = sns.barplot(
        data=df_results,
        x="Cross-Loading (Pearson r)",
        y="Feature",
        hue="Condition",
        palette="Set2",
        edgecolor="black",
        linewidth=0.8
    )
    
    plt.axvline(0, color='black', linewidth=1.5, zorder=3)
    plt.title("Behavioral Features Cross-Loadings across Architectures", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Cross-Loading with Latent Embeddings (Pearson r)", fontsize=14, fontweight='bold')
    plt.ylabel("Trial-Level Features (Sorted by Mask+Aux Importance)", fontsize=14, fontweight='bold')
    
    # 优化图例
    plt.legend(title="Architecture", title_fontsize='13', fontsize='12', loc='lower right', frameon=True, shadow=True)
    
    # 调整坐标轴字体大小
    ax.tick_params(axis='y', labelsize=11)
    ax.tick_params(axis='x', labelsize=12)
    
    sns.despine(left=True, bottom=True)
    plt.tight_layout()
    
    save_path = Path(pt_path).parent / "cca_crossloadings_comparison_4conds.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved successfully to {save_path}")

if __name__ == "__main__":
    plot_crossloadings_comparison()