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

def plot_stratified_kde(df, output_path="fig_stratified_kde.png"):
    """
    绘制 6x3 的分组 KDE 山峰图
    """
    # --- 2. 数据分组预处理 ---
    # (1) IQ: 按分位数切分为三等份
    df['iq_group'] = pd.qcut(df['iq'].dropna(), q=3, labels=['Low', 'Average', 'High'])
    
    # (2) ADHD: 按临床关注度切分 (0-1: 低风险, 2-4: 中等, >=5: 高风险)
    df['adhd_group'] = pd.cut(df['adhd'].dropna(), bins=[-1, 1, 4, 100], labels=['Low (0-1)', 'Moderate (2-4)', 'High (>=5)'])
    
    # (3) Sex: 假设原本是 1/2 或 'M'/'F'，如果需要重命名可以在这里处理
    # df['sex_group'] = df['sex'].map({1: 'Male', 2: 'Female'}) # 如果是数字
    df['sex_group'] = df['sex'] # 如果已经是直观的字符则直接使用

    groups = [
        {'col': 'sex_group', 'title': 'Stratified by Sex'},
        {'col': 'iq_group', 'title': 'Stratified by IQ'},
        {'col': 'adhd_group', 'title': 'Stratified by ADHD'}
    ]

    # --- 3. 初始化画板 ---
    fig, axes = plt.subplots(nrows=6, ncols=3, figsize=(10, 14), sharex='row')
    
    # 高级极简配色：低分组用浅灰，中分组中灰，高分组/特定组用你的专属红/蓝点缀
    palettes = {
        'sex_group': ['#A6ACAF', '#21618C'],               # 灰 vs 钢蓝
        'iq_group': ['#D5D8DC', '#85929E', '#117A65'],     # 浅灰, 中灰, 深绿
        'adhd_group': ['#D5D8DC', '#85929E', '#B03A2E']    # 浅灰, 中灰, 深红
    }

    # --- 4. 循环画图 ---
    for row_idx, param in enumerate(PLOT_PARAMS):
        for col_idx, group_info in enumerate(groups):
            ax = axes[row_idx, col_idx]
            group_col = group_info['col']
            
            # 清理含 NA 的数据以防画图报错
            temp_df = df.dropna(subset=[param, group_col])
            
            if temp_df.empty:
                ax.axis('off')
                continue

            # 核心画图：KDE 半透明山峰
            # 对于 tau (离散变量)，可以加一点 bw_adjust 让山峰更平滑连贯
            bw = 1.5 if param == 'tau' else 1
            
            sns.kdeplot(
                data=temp_df, 
                x=param, 
                hue=group_col, 
                fill=True, 
                common_norm=False,  # 极其重要：确保每座山峰独立计算高度
                alpha=0.4,          # 半透明，能看到后面的山峰
                linewidth=1.5,
                palette=palettes[group_col],
                bw_adjust=bw,
                ax=ax,
                legend=(row_idx == 0) # 只在第一行显示图例
            )

            # --- 5. 坐标轴与文字装饰 ---
            # 顶部标题 (只在第一行显示)
            if row_idx == 0:
                ax.set_title(group_info['title'], pad=15, fontweight='bold')
                
            # X 轴标签 (只在最后一行显示)
            if row_idx == 5:
                ax.set_xlabel(PARAM_DISPLAY_NAMES.get(param, param), fontsize=11)
            else:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)

            # Y 轴 (只在第一列显示参数名)
            ax.set_ylabel("")
            ax.set_yticks([]) # 去除密集的 Y 轴刻度，因为重点是看"错位"而不是具体密度值
            if col_idx == 0:
                ax.set_ylabel(PARAM_DISPLAY_NAMES.get(param, param), fontsize=12, fontweight='bold')

            sns.despine(ax=ax, left=True) # 顶刊风格：去掉 Y 轴线和上/右边框

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.1, hspace=0.3)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot perfectly generated and saved to {output_path}")

# --- 假设你的合并数据已经存在了 df 中 ---
df = load_and_merge_data(PARAMS_CSV, STATS_CSV, PLOT_PARAMS)
plot_stratified_kde(df, OUT_DIR / "fig_stratified_kde.png")