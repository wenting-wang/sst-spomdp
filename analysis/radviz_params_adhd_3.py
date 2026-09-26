import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cluster import KMeans
from scipy.ndimage import gaussian_filter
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

# filter adhd > 8
# df_clean = df_clean[df_clean['adhd'] > 5].copy()

# 特征缩放到 [0, 1] 用于计算引力
scaler_rad = MinMaxScaler()
# 我们依然保存一份未经次幂放大的线性缩放数据，用于等下画说明书里的“真实线宽”
X_rad_linear = scaler_rad.fit_transform(df_clean[target_params])
# 实际投影用 4 次方放大离心力
X_rad_scaled = X_rad_linear ** 4
# X_rad_scaled = X_rad_linear

angles = np.linspace(0, 2 * np.pi, n_params, endpoint=False)
anchor_x = np.cos(angles)
anchor_y = np.sin(angles)

row_sums = X_rad_scaled.sum(axis=1) + 1e-8
df_clean['rad_x'] = np.dot(X_rad_scaled, anchor_x) / row_sums
df_clean['rad_y'] = np.dot(X_rad_scaled, anchor_y) / row_sums

# ==========================================
# 2. 生成平滑地形与高分聚类准备
# ==========================================
grid_res = 400
x_grid = np.linspace(-1.15, 1.15, grid_res)
y_grid = np.linspace(-1.15, 1.15, grid_res)
xx, yy = np.meshgrid(x_grid, y_grid)
grid_points = np.c_[xx.ravel(), yy.ravel()]

knn = KNeighborsRegressor(n_neighbors=5, weights='distance')
knn.fit(df_clean[['rad_x', 'rad_y']].values, df_clean['adhd'])
zz_raw = knn.predict(grid_points).reshape(xx.shape)

zz_smooth = gaussian_filter(zz_raw, sigma=6)

distance_from_center = np.sqrt(xx**2 + yy**2)
zz_smooth[distance_from_center > 1.0] = np.nan

# 【修改1：将聚类样本阈值提高到 adhd > 5，减少轮廓重叠】
df_symptomatic = df_clean[df_clean['adhd'] > 5].copy()
scaler_8d = StandardScaler()
X_scaled_8d_symptomatic = scaler_8d.fit_transform(df_symptomatic[target_params])

# ==========================================
# 3. 绘制 1x4 网格 (学术排版)
# ==========================================
fig, axes = plt.subplots(1, 4, figsize=(20, 6))
axes = axes.flatten()

norm = plt.Normalize(vmin=0, vmax=14)

for idx in range(4):
    ax = axes[idx]
    
    circle = plt.Circle((0, 0), 1, color='#DDDDDD', fill=False, linewidth=1.5, zorder=0)
    ax.add_patch(circle)
    
    for i in range(n_params):
        display_name = PARAM_DISPLAY_NAMES[target_params[i]]
        ax.scatter(anchor_x[i], anchor_y[i], color='#333333', s=25, zorder=5)
        ax.text(anchor_x[i] * 1.25, anchor_y[i] * 1.25, display_name, 
                ha='center', va='center', fontsize=18, color='#333333')

    contour_fill = ax.contourf(
        xx, yy, zz_smooth, 
        levels=np.linspace(0, 14, 150), 
        cmap='Purples',         
        norm=norm,
        alpha=0.95, 
        zorder=1
    )
    
    ax.contour(xx, yy, zz_smooth, levels=8, colors='black', alpha=0.08, linewidths=0.5, zorder=2)

    if idx > 0:
        k = idx 
        if k == 1:
            clusters = np.zeros(len(df_symptomatic), dtype=int)
        else:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(X_scaled_8d_symptomatic)
            
        df_symptomatic['cluster'] = clusters
        
        for c in range(k):
            subset = df_symptomatic[df_symptomatic['cluster'] == c]
            try:
                sns.kdeplot(
                    x=subset['rad_x'], y=subset['rad_y'], ax=ax, 
                    fill=False, color='#111111', linewidths=2.5, levels=[0.10], zorder=3
                )
            except Exception:
                pass
        
        ax.set_title(f'K = {k}', fontsize=20, pad=20)
        
    else:
        ax.set_title('', fontsize=20, pad=20)
        
        example_candidates = df_clean[(df_clean['rad_x'] > 0.1) & (df_clean['rad_y'] < 0.1)]
        if not example_candidates.empty:
            example_idx = example_candidates['adhd'].idxmax()
            ex_x = df_clean.loc[example_idx, 'rad_x']
            ex_y = df_clean.loc[example_idx, 'rad_y']
            adhd_score = df_clean.loc[example_idx, 'adhd']
            
            # 获取该点在各个维度上的纯归一化数值，用于控制线宽
            iloc_idx = df_clean.index.get_loc(example_idx)
            ex_params = X_rad_linear[iloc_idx] 
            
            dot_color = plt.cm.Purples(norm(adhd_score))
            
            ax.scatter(ex_x, ex_y, color=dot_color, s=80, edgecolor='black', linewidth=1.0, zorder=10)
            
            # 【修改4：添加 shrinkB=10，让箭头和圆点保持安全距离，防止遮挡】
            ax.annotate('High ADHD Subject', xy=(ex_x, ex_y), xytext=(1.05, -1.35), 
                        arrowprops=dict(arrowstyle="-|>", color='black', lw=1.0, alpha=0.8, shrinkB=20),
                        color='black', fontsize=14, ha='center', va='center', zorder=11)
            
            # 【修改3：改为实线，线宽和透明度依据真实参数数值大小正比例变化】
            for i in range(n_params):
                weight = ex_params[i]
                if weight > 0.02: 
                    ax.plot([ex_x, anchor_x[i]], [ex_y, anchor_y[i]], 
                            color='black', linestyle='-', 
                            linewidth=weight * 3.5, alpha=0.2 + weight * 0.6, zorder=9)

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect('equal')
    ax.axis('off')

# ==========================================
# 4. 全局 Colorbar 与布局
# ==========================================
# 【修改2：wspace 缩小到 0.05，让四个图挨得更近】
plt.subplots_adjust(left=0.02, right=0.92, wspace=0.05, hspace=0.1) 

cbar_ax = fig.add_axes([0.94, 0.2, 0.012, 0.6]) 
cbar = fig.colorbar(contour_fill, cax=cbar_ax, ticks=[0, 2, 4, 6, 8, 10, 12, 14]) 
# 【修改2：更改 Colorbar 标题】
cbar.set_label('ADHD Scores', fontsize=16, labelpad=20, rotation=270)
cbar.ax.tick_params(labelsize=14)
cbar.outline.set_visible(True)

save_path = RESULTS_DIR / 'spectrum_radviz_final.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()