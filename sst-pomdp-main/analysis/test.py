from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# --- Directory Setup ---
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"

# Ensure output directory exists
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Input Files ---
PARAMS_CSV = DATA_DIR / "params_posteriors_6p_v3.csv"
STATS_CSV = DATA_DIR / "clinical_behavior.csv"

# --- Output ---
# OUTPUT_PLOT = OUT_DIR / "fig_param_adhd.png"

# --- 1. 参数与展示配置 ---
PLOT_PARAMS = [
    'q_d', 'q_s', 'cost_stop_error', 
    'cost_go_error', 'cost_time', 'tau'
]

PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$ (Go Precision)",
    'q_s': r"$\delta$ (Stop Precision)",
    'cost_stop_error': r"$c_{\mathrm{se}}$ (Stop Error Cost)",
    'cost_go_error': r"$c_{\mathrm{ge}}$ (Go Error Cost)",
    'cost_time': r"$c_{\mathrm{t}}$ (Time Cost)",
    'tau': r"$\tau$ (Non-decision Time)"
}

# 全局画图字体设置 (匹配 PLOS CB)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 10         


def load_and_merge_data(params_path, stats_path, params_to_keep):
    """
    Loads and merges parameter data with behavioral stats, safely filtering for baseline.
    """
    missing_files = [p.name for p in [params_path, stats_path] if not p.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing input files in 'data' folder: {', '.join(missing_files)}")

    # 1. Load Parameters
    df_param = pd.read_csv(params_path)
    
    if 'subject_year' in df_param.columns:
        df_param = df_param.rename(columns={"subject_year": "year"})
    
    # Force string for merging
    df_param['year'] = df_param['year'].astype(str)
    
    # Pivot logic using pivot_table to handle duplicates gracefully
    if 'index' in df_param.columns:
        df_pivot = df_param.pivot_table(index=['subject_id', 'year'], columns='index', values='mean').reset_index()
    elif 'param' in df_param.columns:
        df_pivot = df_param.pivot_table(index=['subject_id', 'year'], columns='param', values='mean').reset_index()
    else:
        raise ValueError("Cannot figure out pivot column (expected 'index' or 'param').")
        
    df_pivot['subject_id'] = df_pivot['subject_id'].str.replace('NDAR_', '', regex=False)
    df_pivot.columns.name = None
    
    # 2. Load Stats
    df_stats = pd.read_csv(stats_path)
    df_stats['year'] = df_stats['year'].astype(str)
    
    # 3. Merge
    df_merged = pd.merge(df_stats, df_pivot, on=['subject_id', 'year'], how='inner')
    
    # 4. Filter for Baseline
    df_baseline = df_merged[df_merged['year'] == 'baseline'].copy()
    
    # 5. Drop NA only across parameters we actually want to plot
    avail_cols = [c for c in params_to_keep if c in df_baseline.columns]
    df_final = df_baseline.dropna(subset=avail_cols).copy()
    
    print(f"Data Loaded. Subjects (Baseline): {len(df_final)}")
    return df_final



# --- 假设你的合并数据已经存在了 df 中 ---
df = load_and_merge_data(PARAMS_CSV, STATS_CSV, PLOT_PARAMS)


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 1. 录入 Table 4 的完整数据 ---
data = {
    'Parameter': [
        r'$\chi$ (Go Precision)', r'$\delta$ (Stop Precision)', 
        r'$c_{\mathrm{se}}$ (Stop Error Cost)', r'$c_{\mathrm{ge}}$ (Go Error Cost)', 
        r'$c_{\mathrm{t}}$ (Time Cost)', r'$\tau$ (Non-decision Time)'
    ] * 3,  # 每个参数重复3次（分别对应3个Predictor）
    
    'Predictor': 
        ['ADHD'] * 6 + 
        ['Sex (Male)'] * 6 + 
        ['IQ'] * 6,
        
    'Beta': [
        # ADHD
        -0.0371, -0.0286, -0.0711, -0.0517, -0.0615, 0.0169,
        # Sex (Male)
        -0.0777, 0.0495, 0.2385, -0.1136, 0.1418, -0.2241,
        # IQ
        0.0657, 0.0280, 0.1149, 0.0661, 0.1061, -0.0831
    ],
    
    'SE': [
        # ADHD
        0.0184, 0.0184, 0.0181, 0.0183, 0.0182, 0.0182,
        # Sex (Male)
        0.0339, 0.0340, 0.0335, 0.0339, 0.0337, 0.0337,
        # IQ
        0.0168, 0.0168, 0.0166, 0.0167, 0.0167, 0.0167
    ]
}

df = pd.DataFrame(data)

# 计算 95% 置信区间误差 (1.96 * SE)
df['Error'] = 1.96 * df['SE']

# --- 2. 图表全局设置 (PLOS CB 风格) ---
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 11

fig, ax = plt.subplots(figsize=(8, 6.5))

# --- 3. 核心绘图逻辑 ---
# 极简配色：ADHD 用警示红强调，Sex 用钢蓝，IQ 用深绿
colors = {'ADHD': '#B03A2E', 'Sex (Male)': '#21618C', 'IQ': '#117A65'}
markers = {'ADHD': 'o', 'Sex (Male)': 's', 'IQ': '^'}

# 微微错开 Y 轴的位移，防止三个点完全重叠在一起
offsets = {'ADHD': -0.18, 'Sex (Male)': 0, 'IQ': 0.18}

# 获取 Y 轴的基准位置 (逆序排列，让 \chi 在最上面)
y_labels = df['Parameter'].unique()[::-1] 
y_pos = np.arange(len(y_labels))

for predictor in ['ADHD', 'Sex (Male)', 'IQ']:
    subset = df[df['Predictor'] == predictor]
    # 根据 Y 轴标签重新排序对齐
    subset = subset.set_index('Parameter').reindex(y_labels).reset_index()
    
    # 画误差线和中心点
    ax.errorbar(
        subset['Beta'], 
        y_pos + offsets[predictor], 
        xerr=subset['Error'], 
        fmt=markers[predictor], 
        color=colors[predictor], 
        label=predictor,
        capsize=3,       # 误差线两端的短竖线
        linewidth=1.8,   # 误差线粗细
        markersize=7,    # 点的大小
        alpha=0.85
    )

# --- 4. 装饰与排版 ---
# 极其重要的 0 刻度参考线
ax.axvline(0, color='#534F57', linestyle='--', linewidth=1.2, zorder=0, alpha=0.7)

# 设置 Y 轴刻度与标签
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontweight='bold')

# 设置 X 轴标签
ax.set_xlabel(r'Standardized Regression Coefficient ($\beta$)', fontsize=12, labelpad=10)

# 图例设置 (放在左下角或右下角空白处)
ax.legend(title="Predictors", frameon=True, edgecolor='white', loc='lower right', fontsize=10, title_fontsize=11)

# 去除右侧和顶部的边框线，符合顶刊审美
sns.despine()

# 调整布局并保存
plt.tight_layout()
output_filename = 'fig_coefficient_forest.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"Forest plot successfully saved as {output_filename}!")