import umap
import seaborn as sns
from sklearn.cluster import KMeans
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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


scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[target_params])

# ==========================================
# 1. UMAP 降维与聚类
# ==========================================
# n_neighbors 和 min_dist 可根据你的样本量微调
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
X_umap = reducer.fit_transform(X_scaled)

df_clean['umap_x'] = X_umap[:, 0]
df_clean['umap_y'] = X_umap[:, 1]

# 假设我们在高分人群 (ADHD > 10) 中寻找 3 个子表型
high_adhd_mask = df_clean['adhd'] > 10
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean.loc[high_adhd_mask, 'cluster'] = kmeans.fit_predict(X_scaled[high_adhd_mask])

# ==========================================
# 2. 绘制可视化组合 (1x2 网格)
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={'width_ratios': [1.2, 1]})

# --- 子图 1: UMAP 拓扑图 ---
# 先画所有人的背景图
sns.scatterplot(
    x='umap_x', y='umap_y', data=df_clean[~high_adhd_mask],
    color='#DDDDDD', alpha=0.5, s=20, ax=ax1, label='Low ADHD (<=10)'
)
# 再画高分人群的聚类
sns.scatterplot(
    x='umap_x', y='umap_y', hue='cluster', data=df_clean[high_adhd_mask],
    palette='Set2', s=50, edgecolor='black', alpha=0.9, ax=ax1
)
ax1.set_title('UMAP Projection of Parameter Space', fontsize=16)
ax1.set_xlabel('UMAP 1')
ax1.set_ylabel('UMAP 2')
ax1.legend()

# --- 子图 2: 簇特征热力图 ---
# 提取高分人群的标准化参数，计算每个簇的均值
cluster_means = []
for c in range(3):
    cluster_data = X_scaled[high_adhd_mask][df_clean.loc[high_adhd_mask, 'cluster'] == c]
    cluster_means.append(cluster_data.mean(axis=0))

cluster_means_df = pd.DataFrame(
    cluster_means, 
    columns=[PARAM_DISPLAY_NAMES[p] for p in target_params],
    index=['Cluster 0', 'Cluster 1', 'Cluster 2']
)

# 绘制热力图
sns.heatmap(
    cluster_means_df.T, 
    cmap='vlag', # 使用冷暖双色调，蓝代表低于平均，红代表高于平均
    center=0, 
    annot=True, fmt=".2f", 
    cbar_kws={'label': 'Z-scored Parameter Mean'},
    ax=ax2
)
ax2.set_title('Parameter Profiles by Cluster', fontsize=16)

plt.tight_layout()
# plt.show()

# save
plt.savefig(RESULTS_DIR / 'umap_params_adhd.png', dpi=300, bbox_inches='tight')