import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns

# ==========================================
# 1. 字典、数据加载与投影
# ==========================================
PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$", 
    'q_s': r"$\delta$",
    'tau': r"$\tau$", 
    'cost_go_error': r"$c_{\mathrm{ge}}$", 
    'alpha': r"$\alpha$",
    'gamma': r"$\gamma$",
    'rt_shift_ss': r"$\Delta_{\mathrm{ss}}$",
    'rt_shift_se': r"$\Delta_{\mathrm{se}}$"
}

BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
RESULTS_DIR = BASE_DIR / 'outputs_run_11943503_tesbi_hdbm_8p_v5'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df_params = pd.read_csv(RESULTS_DIR / 'params_posteriors_hdbm_8p_v5_mask_aux.csv')
df_clin = pd.read_csv(BASE_DIR / 'data' / 'clinical_behavior.csv')

target_params = list(PARAM_DISPLAY_NAMES.keys())
n_params = len(target_params)

df_pivot = df_params[df_params['index'].isin(target_params)].pivot(index='subject_id', columns='index', values='mean').reset_index()
df_clean = pd.merge(df_pivot, df_clin[['subject_id', 'adhd']], on='subject_id', how='inner').dropna(subset=target_params + ['adhd'])

# 1. 数据标准化与 PCA 计算
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[target_params])

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df_clean['pca_1'] = X_pca[:, 0]
df_clean['pca_2'] = X_pca[:, 1]

# ==========================================
# 2. 扩大底座聚类并提取 50% 核心样本
# ==========================================
# 降低阈值以获取更稳健的质心
high_adhd_threshold = 8
high_adhd_mask = df_clean['adhd'] > high_adhd_threshold
X_high_adhd = X_scaled[high_adhd_mask]

# 8 维空间聚类
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_high_adhd)

# 计算高分受试者到所属质心的距离
distances = kmeans.transform(X_high_adhd)
core_mask_high_adhd = np.zeros(len(cluster_labels), dtype=bool)

# 对每个簇提取前 50% (中位数距离以内) 的核心样本
for c in range(3):
    idx_c = np.where(cluster_labels == c)[0]
    dist_c = distances[idx_c, c]
    dist_threshold = np.median(dist_c)  # 前 50% 的分界线
    
    core_idx = idx_c[dist_c <= dist_threshold]
    core_mask_high_adhd[core_idx] = True

# 初始化 df_clean 的 cluster 列为 NaN，只为核心样本赋值
df_clean['cluster'] = np.nan
high_adhd_indices = df_clean[high_adhd_mask].index
core_indices = high_adhd_indices[core_mask_high_adhd]
df_clean.loc[core_indices, 'cluster'] = cluster_labels[core_mask_high_adhd]

# ==========================================
# 3. 创建 1x2 绘图网格
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={'width_ratios': [1.2, 1]})

# --- 子图 1: 纯净版 PCA 散点图 ---
# 绘制背景人群：包括低分者 (ADHD <= 8) 以及高分但处于边缘地带的非核心样本
bg_mask = df_clean['cluster'].isna()
ax1.scatter(
    df_clean.loc[bg_mask, 'pca_1'], 
    df_clean.loc[bg_mask, 'pca_2'], 
    color='#E0E0E0', alpha=0.5, s=25, label=f'Background (ADHD <= {high_adhd_threshold} or Non-core)', zorder=1
)

# 绘制高分人群的 3 个核心聚类簇
palette = sns.color_palette("Set1", n_colors=3)
for c in range(3):
    cluster_mask = df_clean['cluster'] == c
    ax1.scatter(
        df_clean.loc[cluster_mask, 'pca_1'], 
        df_clean.loc[cluster_mask, 'pca_2'], 
        color=palette[c], alpha=0.9, s=60, edgecolor='black', linewidth=0.8,
        label=f'Core Archetype - Cluster {c}', zorder=5
    )

ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=14)
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=14)
ax1.axhline(0, color='gray', linestyle='--', linewidth=0.8, zorder=0)
ax1.axvline(0, color='gray', linestyle='--', linewidth=0.8, zorder=0)
ax1.legend(loc='best', fontsize=12, framealpha=0.9)
ax1.set_title('PCA of Subject Parameter Space (Core Top 50%)', fontsize=16)

# --- 子图 2: 聚类特征热力图 ---
# 仅提取核心样本的高维参数均值
cluster_means = []
for c in range(3):
    cluster_data = X_scaled[df_clean['cluster'] == c]
    cluster_means.append(cluster_data.mean(axis=0))

cluster_means_df = pd.DataFrame(
    cluster_means, 
    columns=[PARAM_DISPLAY_NAMES[p] for p in target_params],
    index=['Cluster 0', 'Cluster 1', 'Cluster 2']
)

# 绘制热力图，使用冷暖双色调以 0 为中心
sns.heatmap(
    cluster_means_df.T, 
    cmap='vlag', 
    center=0, 
    annot=True, fmt=".2f", 
    cbar_kws={'label': 'Z-scored Parameter Mean (Core Samples)'},
    ax=ax2
)
ax2.set_title('Parameter Profiles by Core Archetypes', fontsize=16)

plt.tight_layout()

plt.savefig(RESULTS_DIR / 'pca_params_adhd.png', dpi=300, bbox_inches='tight')

# 纯抑制缺陷型 (Cluster 2)：这一群体的核心特征是极低的 $\delta$ (-1.01)。这是最经典的“刹车失灵”，即停止信号的累积速率极慢，属于基础执行功能的硬件受损。   

# 策略性过度补偿型 (Cluster 0)：这一组的 $\delta$ 其实很高 (0.71)，说明他们具备停止能力，但同时伴随着高 $c_{ge}$ (0.89) 和高 $\Delta_{se}$ (0.53)。
# 这描绘了一个高度谨慎、极为害怕犯错的系统，在一次错误后会产生强烈的过度刹车。他们的高分可能源于策略失调，而非绝对的抑制无力。   

# 基础传导迟滞型 (Cluster 1)：被极高的非决策时间 $\tau$ (0.65) 和高 $\chi$ (0.79) 主导。这指向了全局的信息处理延迟或信噪比问题，与单纯的抑制控制关系较弱。

# 一个刹车失灵，一个超级紧张怕犯错，一个拖拖拉拉...