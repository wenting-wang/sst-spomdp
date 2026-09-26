import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from pathlib import Path

# ==========================================
# 1. 数据加载与解耦空间构建
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
RESULTS_DIR = BASE_DIR / 'outputs_run_11943503_tesbi_hdbm_8p_v5'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PARAMS_CSV = RESULTS_DIR / 'params_posteriors_hdbm_8p_v5_mask_aux.csv'
CLIN_FILE = BASE_DIR / 'data' / 'clinical_behavior.csv'

df_params = pd.read_csv(PARAMS_CSV)
df_clin = pd.read_csv(CLIN_FILE)

target_params = ['q_d', 'q_s', 'tau', 'alpha', 'gamma', 'rt_shift_ss', 'rt_shift_se', 'cost_go_error']
n_params = len(target_params)

df_pivot = df_params[df_params['index'].isin(target_params)].pivot(index='subject_id', columns='index', values='mean').reset_index()
df_clean = pd.merge(df_pivot, df_clin[['subject_id', 'adhd']], on='subject_id', how='inner').dropna(subset=target_params + ['adhd'])

# 确保得分排序，让高分实心点画在最上层
df_clean = df_clean.sort_values(by='adhd', ascending=True)

# 8D 聚类特征空间
scaler_8d = StandardScaler()
X_scaled_8d_sorted = scaler_8d.fit_transform(df_clean[target_params])

# 2D RadViz 投影空间 (保持 4 次方引力放大)
scaler_rad = MinMaxScaler()
X_rad_scaled = scaler_rad.fit_transform(df_clean[target_params]) ** 4

angles = np.linspace(0, 2 * np.pi, n_params, endpoint=False)
anchor_x = np.cos(angles)
anchor_y = np.sin(angles)

row_sums = X_rad_scaled.sum(axis=1) + 1e-8
df_clean['rad_x'] = np.dot(X_rad_scaled, anchor_x) / row_sums
df_clean['rad_y'] = np.dot(X_rad_scaled, anchor_y) / row_sums

# ==========================================
# 2. 绘制和谐配色的星云图
# ==========================================
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

# 使用更深邃、和谐的调色板替代亮色
palette = sns.color_palette("deep", 6)

for k in range(1, 7):
    ax = axes[k-1]
    
    # 极简外框
    circle = plt.Circle((0, 0), 1, color='#DDDDDD', fill=False, linewidth=1, zorder=0)
    ax.add_patch(circle)
    
    for i in range(n_params):
        ax.scatter(anchor_x[i], anchor_y[i], color='#333333', s=10, zorder=5)
        ax.text(anchor_x[i] * 1.15, anchor_y[i] * 1.15, target_params[i], 
                ha='center', va='center', fontsize=11, fontweight='bold', color='#333333')
    
    if k == 1:
        clusters = np.zeros(len(df_clean), dtype=int)
    else:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled_8d_sorted)
        
    df_clean['cluster'] = clusters
    
    for c in range(k):
        subset = df_clean[df_clean['cluster'] == c]
        base_color = palette[c]
        
        # 1. 无边界晕染领地
        try:
            sns.kdeplot(
                x=subset['rad_x'], 
                y=subset['rad_y'], 
                ax=ax, 
                fill=True, 
                alpha=0.15,          # 降低底色透明度，凸显点阵
                color=base_color, 
                levels=[0.05, 1.0],  
                linewidths=0,        # 彻底移除边界线
                zorder=1             
            )
        except Exception:
            pass

        # 2. 动态透明度点阵 (Opacity mapping)
        # 将 ADHD 得分 (0-14) 线性映射为透明度 (0.1 到 0.95)
        alphas = 0.1 + 0.85 * (subset['adhd'] / 14.0)
        
        # 构建 RGBA 颜色矩阵
        rgba_colors = np.zeros((len(subset), 4))
        rgba_colors[:, :3] = base_color
        rgba_colors[:, 3] = alphas
        
        ax.scatter(
            subset['rad_x'], 
            subset['rad_y'], 
            c=rgba_colors,       # 使用带透明度的同色系阵列
            s=8,                 # 统一小尺寸
            edgecolors='none',
            zorder=3                
        )

    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f'K = {k} Subtypes', fontsize=16, fontweight='bold', pad=15)

# 图表说明文字，替代传统的 Colorbar
fig.text(0.5, 0.02, 'Opacity indicates clinical severity: Transparent = Baseline (0), Opaque = Severe ADHD (14)', 
         ha='center', fontsize=14, fontstyle='italic', color='#555555')

plt.suptitle('Harmonic RadViz: Subtype Emergence in High-Dimensional Space', fontsize=22, y=1.02)
plt.tight_layout(rect=[0, 0.05, 1, 1]) # 为底部的说明文字留出空间

save_path = RESULTS_DIR / 'spectrum_radviz_harmonic.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()