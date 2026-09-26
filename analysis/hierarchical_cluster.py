import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from pathlib import Path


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

# 提取高分人群 (ADHD > 8)
high_adhd_threshold = 8
high_adhd_mask = df_clean['adhd'] > high_adhd_threshold
X_high_adhd = X_scaled[high_adhd_mask]

# 转换回带列名的 DataFrame 方便聚类图显示标签
df_high_adhd = pd.DataFrame(
    X_high_adhd, 
    columns=[PARAM_DISPLAY_NAMES[p] for p in target_params],
    index=df_clean[high_adhd_mask].index
)

# ==========================================
# 绘制层次聚类热力图 (Clustermap)
# ==========================================
# metric='euclidean' 和 method='ward' 是最经典的最小化方差聚类法
g = sns.clustermap(
    df_high_adhd, 
    method='ward', 
    metric='euclidean',
    cmap='vlag', 
    center=0,
    figsize=(12, 10),
    col_cluster=True, # 允许参数之间也进行聚类，看看哪些参数总是协同变化
    row_cluster=True, # 对受试者进行聚类（生成侧边树状图）
    yticklabels=False, # 受试者太多，隐藏 y 轴的具体 ID
    cbar_kws={'label': 'Z-scored Parameter'},
    dendrogram_ratio=(0.2, 0.2)
)

g.fig.suptitle('Hierarchical Clustering Dendrogram of High ADHD Subjects', fontsize=16, y=1.02)
# plt.show()
plt.savefig(RESULTS_DIR / 'hierarchical_cluster.png', dpi=300, bbox_inches='tight')

