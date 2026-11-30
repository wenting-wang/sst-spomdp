import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import warnings

warnings.simplefilter('ignore')

BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
sys.path.append(str(BASE_DIR))

from src.core.simulation import precompute_pomdp_grid, simu_task_hdbm
from core.hdbm import HDBM

# ==========================================
# 0. Output Paths & Configuration
# ==========================================
REAL_DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
TRENDS_CSV = BASE_DIR / 'empirical_strategy.csv'
OUTPUT_CSV = BASE_DIR / 'simulated_ppc.csv'
OUTPUT_PLOT = BASE_DIR / 'ppc_matched.png'
SCATTER_PLOT = BASE_DIR / 'strategy_scatter.png'

# === 新增控制开关 ===
# RUN_MODE = 'empirical_only'  # 可选: 'empirical_only' 或 'full'
RUN_MODE = 'full'  # 可选: 'empirical_only' 或 'full'

MIN_FIT_LEN = 8              # 强迫算法只在长序列受试者中寻找特征

# ==========================================
# 1. Dictionary, Data Loading
# ==========================================
PARAM_DISPLAY_NAMES = {
    'q_d': r"$\chi$", 'q_s': r"$\delta$", 'tau': r"$\tau$", 
    'cost_go_error': r"$c_{\mathrm{ge}}$", 'alpha': r"$\alpha$",
    'gamma': r"$\gamma$", 'rt_shift_ss': r"$\Delta_{\mathrm{ss}}$",
    'rt_shift_se': r"$\Delta_{\mathrm{se}}$"
}

RESULTS_DIR = BASE_DIR / 'outputs_run_11943503_tesbi_hdbm_8p_v5'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df_params = pd.read_csv(RESULTS_DIR / 'params_posteriors_hdbm_8p_v5_mask_aux.csv')
df_clin = pd.read_csv(BASE_DIR / 'data' / 'clinical_behavior.csv')
target_params = list(PARAM_DISPLAY_NAMES.keys())

df_pivot = df_params[df_params['index'].isin(target_params)].pivot(index='subject_id', columns='index', values='mean').reset_index()
df_clean = pd.merge(df_pivot, df_clin[['subject_id', 'adhd']], on='subject_id', how='inner').dropna(subset=target_params + ['adhd'])

FIXED_PARAMS = {
    "inv_temp": 44.6534, "q_s_n": 0.0787, "q_d_n": 0.0798,
    "cost_stop_error": 19.0271, "cost_go_missing": 15.7821,
    "rho": 6.0, "cost_time": 0.3
}

# ==========================================
# 2. Sequence Extraction & Percentile Selection
# ==========================================
def extract_subject_sequence_and_ssd(df_subj_raw):
    df_sorted = df_subj_raw.sort_values(['block', 'run_index', 'go_position'])
    seq = []
    ssd_seq = []
    
    possible_ssd_cols = ['stop_ssd', 'ssd', 'stop_signal_delay', 'SSD', 'delay']
    ssd_col = next((col for col in possible_ssd_cols if col in df_sorted.columns), None)
    
    if ssd_col is None:
        raise KeyError(f"Missing SSD column. Available columns: {df_sorted.columns.tolist()}")

    current_block = None
    
    for _, row in df_sorted.iterrows():
        pos = row['go_position']
        block = row['block']
        
        if block != current_block:
            current_block = block
            is_first_trial_of_block = True
        else:
            is_first_trial_of_block = False
            
        if pos == -1:
            if is_first_trial_of_block:
                seq.append(0)
                ssd_seq.append(np.nan)
        elif pos == 0:
            seq.append(1)
            
            raw_ssd = row[ssd_col]
            if pd.isna(raw_ssd):
                ssd_steps = 2
            else:
                ssd_steps = int(round(float(raw_ssd) / 25.0))
                ssd_steps = max(2, min(ssd_steps, 34))
                
            ssd_seq.append(ssd_steps)
            
        elif pos > 0:
            seq.append(0) 
            ssd_seq.append(np.nan)
            
    return np.array(seq, dtype=int), np.array(ssd_seq, dtype=np.float32)


def plot_strategy_scatter(df_classified, selected_subjs=None, labels=None):
    print(">>> Generating Dual-Panel Scatter Plot (Slope, Curve, Vertex)...")
    # 创建 1x2 的双子图，拉长画布
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.set_theme(style="ticks")
    
    pal = {
        'Stable': '#7f8c8d',
        'Slowing Down': '#e74c3c',
        'Speeding Up': '#2ecc71',
        'U-Shape': '#f39c12',
        'Inv-U': '#9b59b6'
    }
    
    df_plot = df_classified[df_classified['vertex'] != -999].copy()
    df_plot['vertex_clipped'] = df_plot['vertex'].clip(lower=-10, upper=30)
    
    # ================= Panel 1: Slope vs Curve =================
    sns.scatterplot(
        data=df_plot, x='slope', y='curve', hue='strategy',
        palette=pal, alpha=0.3, s=30, edgecolor='w', linewidth=0.5, ax=axes[0], legend=False
    )
    axes[0].axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    axes[0].axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    axes[0].set_title('Linear Slope vs Quadratic Curve', fontweight='bold')
    axes[0].set_xlabel('Linear Slope')
    axes[0].set_ylabel('Quadratic Curve Coefficient (a)')

    # ================= Panel 2: Vertex vs Curve =================
    sns.scatterplot(
        data=df_plot, x='vertex_clipped', y='curve', hue='strategy',
        palette=pal, alpha=0.3, s=30, edgecolor='w', linewidth=0.5, ax=axes[1]
    )
    axes[1].axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].axvspan(3, 20, color='gray', alpha=0.1, zorder=0, label='Valid U-Shape Zone')
    axes[1].set_title('Vertex Position vs Quadratic Curve', fontweight='bold')
    axes[1].set_xlabel('Vertex Position (Clipped to [-10, 30])')
    axes[1].set_ylabel('') # 省略右图的 Y 轴标签使画面更干净

    # ================= 标注选中的 15 个人 =================
    if selected_subjs and labels:
        selected_df = df_plot[df_plot['subject_id'].isin(selected_subjs)]
        
        for _, row in selected_df.iterrows():
            subj = row['subject_id']
            strat = row['strategy']
            strat_color = pal.get(strat, 'black')
            pct_label = labels[subj].split('\n')[-1] 
            
            # 在左图 (Slope) 标注
            axes[0].scatter(row['slope'], row['curve'], 
                            facecolor=strat_color, marker='X', s=120, zorder=10, edgecolor='black', linewidth=1.2)
            axes[0].text(row['slope'] + 0.006, row['curve'], pct_label, 
                         fontsize=9, color='black', fontweight='bold', zorder=11, va='center')

            # 在右图 (Vertex) 标注
            axes[1].scatter(row['vertex_clipped'], row['curve'], 
                            facecolor=strat_color, marker='X', s=120, zorder=10, edgecolor='black', linewidth=1.2)
            axes[1].text(row['vertex_clipped'] + 0.6, row['curve'], pct_label, 
                         fontsize=9, color='black', fontweight='bold', zorder=11, va='center')
    
    # 强制在右图的 X 轴标出 3
    current_xticks = list(axes[1].get_xticks())
    if 3 not in current_xticks:
        current_xticks.append(3)
    current_xticks = sorted([t for t in current_xticks if -10 <= t <= 30])
    axes[1].set_xticks(current_xticks)
    
    # 处理图例，挂在最右侧
    handles, legend_labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, legend_labels, bbox_to_anchor=(1.02, 1), loc='upper left')
    
    sns.despine()
    plt.tight_layout()
    plt.savefig(SCATTER_PLOT, dpi=300)
    plt.close()
    print(f">>> Scatter plot saved to {SCATTER_PLOT}")


def select_percentile_subjects(df_real_clean, valid_subjects):
    print(">>> Classifying empirical data using strict feature isolation...")
    
    if TRENDS_CSV.exists():
        trends = pd.read_csv(TRENDS_CSV)
    else:
        subj_stats = df_real_clean.groupby('subject_id')['rt'].agg(g_mean='mean', g_std='std').reset_index()
        df = df_real_clean.merge(subj_stats, on='subject_id')
        df['rt_zscore'] = (df['rt'] - df['g_mean']) / df['g_std']

        df_filt = df[(df['go_position'] >= 3) & (df['go_position'] <= 20)]
        subj_pos = df_filt.groupby(['subject_id', 'go_position']).agg(
            rt_zscore=('rt_zscore', 'mean'), count=('rt_zscore', 'count')
        ).reset_index()

        results = []
        for subj, g in subj_pos.groupby('subject_id'):
            g_valid = g.dropna(subset=['rt_zscore', 'count'])
            g_valid = g_valid[g_valid['count'] > 1] 
            
            x = g_valid['go_position'].values
            y = g_valid['rt_zscore'].values
            w = np.sqrt(g_valid['count'].values)
            
            if len(x) >= MIN_FIT_LEN:  
                z1 = np.polyfit(x, y, 1, w=w)
                z2 = np.polyfit(x, y, 2, w=w)
                a = z2[0]
                vertex = -z2[1]/(2*a) if a != 0 else -999
                results.append({'subject_id': subj, 'slope': z1[0], 'curve': a, 'vertex': vertex})
                
        trends = pd.DataFrame(results)
        trends.to_csv(TRENDS_CSV, index=False)

    pool = trends[trends['subject_id'].isin(valid_subjects)].copy()
    
    # ==========================================
    # 核心修改：基于特征的纯粹隔离分类
    # ==========================================
    CURVE_THRES = 0.005
    SLOPE_THRES = 0.02
    
    # 1. 纯粹的 U-Shape / Inv-U (必须有足够的弯曲度，且顶点在合法区间)
    u_pool = pool[(pool['vertex'] >= 3) & (pool['vertex'] <= 20) & (pool['curve'] >= CURVE_THRES)]
    ushapes = u_pool.copy()
    ushapes['strategy'] = 'U-Shape'
    ushapes['sort_metric'] = ushapes['curve']
    
    invu_pool = pool[(pool['vertex'] >= 3) & (pool['vertex'] <= 20) & (pool['curve'] <= -CURVE_THRES)]
    invus = invu_pool.copy()
    invus['strategy'] = 'Inv-U'
    invus['sort_metric'] = invus['curve'].abs() 
    
    # 2. 纯粹的线性群体 (限制 curve 极小，彻底杜绝大弯曲混入，保证是一条直线)
    linear_pool = pool[pool['curve'].abs() < CURVE_THRES]
    
    slows = linear_pool[linear_pool['slope'] >= SLOPE_THRES].copy()
    slows['strategy'] = 'Slowing Down'
    slows['sort_metric'] = slows['slope']
    
    speeds = linear_pool[linear_pool['slope'] <= -SLOPE_THRES].copy()
    speeds['strategy'] = 'Speeding Up'
    speeds['sort_metric'] = speeds['slope'].abs()
    
    stables = linear_pool[linear_pool['slope'].abs() < SLOPE_THRES].copy()
    stables['strategy'] = 'Stable'
    stables['sort_metric'] = -(stables['slope'].abs() + stables['curve'].abs())

    all_classified = pd.concat([ushapes, invus, slows, speeds, stables])

    def get_extreme_percentiles(df_group, label):
        if len(df_group) == 0:
            return [(None, ""), (None, ""), (None, "")]
        df_sorted = df_group.sort_values(by='sort_metric').reset_index(drop=True)
        n = len(df_sorted)
        
        # 提取 90%, 95%, 99% 的极值人群
        i_90, i_95, i_99 = int(n * 0.90), int(n * 0.95), int(n * 0.99)
        
        if n < 3:
            i_90, i_95, i_99 = 0, min(1, n-1), n-1
            
        return [
            (df_sorted.iloc[i_95]['subject_id'], f"{label}\n(95%)"),
            (df_sorted.iloc[i_90]['subject_id'], f"{label}\n(90%)"),
            (df_sorted.iloc[i_99]['subject_id'], f"{label}\n(99%)")
        ]

    st_res = get_extreme_percentiles(stables, 'Stable')
    sl_res = get_extreme_percentiles(slows, 'Slowing Down')
    sp_res = get_extreme_percentiles(speeds, 'Speeding Up')
    u_res = get_extreme_percentiles(ushapes, 'U-Shape')
    iu_res = get_extreme_percentiles(invus, 'Inv-U')
    
    row1_99pct = [st_res[2], sl_res[2], sp_res[2], u_res[2], iu_res[2]]
    row2_95pct = [st_res[1], sl_res[1], sp_res[1], u_res[1], iu_res[1]]
    row3_90pct = [st_res[0], sl_res[0], sp_res[0], u_res[0], iu_res[0]]
    
    final_list = row1_99pct + row2_95pct + row3_90pct
    selected_subjs = [x[0] for x in final_list if x[0] is not None]
    labels = {x[0]: x[1] for x in final_list if x[0] is not None}

    # 画图并标记选出的这 15 个人
    plot_strategy_scatter(all_classified, selected_subjs, labels)

    return selected_subjs, labels

# ==========================================
# 3. Simulation Function (Matched Sequence)
# ==========================================
def run_ppc_simulation_matched(df_params, target_subjects, df_real_raw, grid_points=31):
    sampled_df = df_params[df_params['subject_id'].isin(target_subjects)]
    simulated_data = []
    
    for idx, row in sampled_df.iterrows():
        subj_id = row['subject_id']
        
        df_subj_raw = df_real_raw[df_real_raw['subject_id'] == subj_id]
        sequence, ssd_sequence = extract_subject_sequence_and_ssd(df_subj_raw)
        
        print(f"Simulating Subject: {subj_id} with MATCHED empirical sequence (Length: {len(sequence)})...")
        
        base_params = {k: FIXED_PARAMS[k] for k in FIXED_PARAMS if k != "rho"}
        for k in ["q_d", "q_s", "tau", "cost_go_error"]:
            base_params[k] = row[k]
            
        r_values, model_grid = precompute_pomdp_grid(base_params, r_grid_points=grid_points)
        hdbm_model = HDBM(alpha=row["alpha"], rt_shift_ss=row["rt_shift_ss"], rt_shift_se=row["rt_shift_se"], rho=FIXED_PARAMS["rho"], gamma=row["gamma"])
        
        outcomes, r_traj, prior_traj, h_subj_traj = simu_task_hdbm(r_values, model_grid, sequence, ssd_sequence, hdbm_model, verbose=False)
        df_out = pd.DataFrame(outcomes, columns=["result", "rt", "ssd"])
        
        stops = df_out[df_out['result'].isin(['SS', 'SE'])].index.tolist()
        
        for i, s_idx in enumerate(stops):
            pre_idx = s_idx - 1
            if pre_idx >= 0 and df_out.at[pre_idx, 'result'] in ['GS', 'GE', 'GM'] and df_out.at[pre_idx, 'rt'] > 0:
                rt_val = float(df_out.at[pre_idx, 'rt'])
                simulated_data.append({
                    'subject_id': subj_id, 'go_position': -1, 'rt': np.nan if rt_val > 1000 else rt_val
                })
            
            end_idx = stops[i+1] if i + 1 < len(stops) else len(df_out)
            pos = 1
            for j in range(s_idx + 1, end_idx):
                res = df_out.at[j, 'result']
                if pd.isna(res): continue
                if res in ['GS', 'GE', 'GM'] and df_out.at[j, 'rt'] > 0:
                    rt_val = float(df_out.at[j, 'rt'])
                    simulated_data.append({
                        'subject_id': subj_id, 'go_position': pos, 'rt': np.nan if rt_val > 1000 else rt_val
                    })
                pos += 1

    df_sim = pd.DataFrame(simulated_data)
    
    print(">>> Calculating Global Z-scores for simulated data...")
    subj_global_stats = df_sim.dropna(subset=['rt']).groupby('subject_id')['rt'].agg(global_mean='mean', global_std='std').reset_index()
    df_sim = df_sim.merge(subj_global_stats, on='subject_id')
    df_sim['rt_zscore'] = (df_sim['rt'] - df_sim['global_mean']) / df_sim['global_std']
    
    return df_sim[df_sim['go_position'] <= 20]

# ==========================================
# 4. Execution & 3x5 Subplot Visualization
# ==========================================
if __name__ == "__main__":
    try:
        df_real_raw = pd.read_csv(REAL_DATA_FILE)
        
        df_real_raw.loc[df_real_raw['rt'] > 1000, 'rt'] = np.nan
        df_real_clean = df_real_raw[df_real_raw['go_position'] != 0].copy()

        # === 核心逻辑：极端长尾受试者过滤 ===
        pos20_data = df_real_clean[(df_real_clean['go_position'] == 20) & (df_real_clean['rt'].notna())]
        subj_pos20_counts = pos20_data.groupby('subject_id').size()
        
        valid_long_subjs = subj_pos20_counts[subj_pos20_counts >= 1].index
        
        df_real_clean = df_real_clean[df_real_clean['subject_id'].isin(valid_long_subjs)]
        df_real_raw = df_real_raw[df_real_raw['subject_id'].isin(valid_long_subjs)]
        
        print(f">>> Filtered full-length (pos=20) subjects: {len(valid_long_subjs)} remaining.")
        
        valid_param_subjs = set(df_clean['subject_id'].unique())
        
        target_subjects, subj_labels = select_percentile_subjects(df_real_clean, valid_param_subjs)
        
        # --- 1. Simulation (受 RUN_MODE 控制) ---
        if RUN_MODE == 'full':
            if OUTPUT_CSV.exists():
                print(f">>> Found existing simulated data at {OUTPUT_CSV}. Loading...")
                df_sim_results = pd.read_csv(OUTPUT_CSV)
            else:
                df_sim_results = run_ppc_simulation_matched(df_clean, target_subjects, df_real_raw)
                df_sim_results.to_csv(OUTPUT_CSV, index=False)
        else:
            print(f">>> RUN_MODE is '{RUN_MODE}'. Skipping simulation process.")
            # 创建一个空的 df，让下游画图逻辑正常运行但不画 simu 线
            df_sim_results = pd.DataFrame(columns=['subject_id', 'go_position', 'rt', 'rt_zscore'])        

        # --- 2. Real Data Preparation ---
        df_real = df_real_clean[df_real_clean['subject_id'].isin(target_subjects)].copy()
        subj_stats = df_real.dropna(subset=['rt']).groupby('subject_id')['rt'].agg(g_mean='mean', g_std='std').reset_index()
        df_real = df_real.merge(subj_stats, on='subject_id')
        df_real['rt_zscore'] = (df_real['rt'] - df_real['g_mean']) / df_real['g_std']
        df_real = df_real[df_real['go_position'] <= 20]
        
        # --- 3. Plotting 3x5 SEM Grids with Background Histogram ---
        print(">>> Generating 15-subject matched SEM errorband grid plots with frequency histograms...")
        sns.set_theme(style="ticks")
        
        n_cols = 5
        n_rows = 3
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4 * n_rows), sharex=True, sharey=True)
        axes = axes.flatten()
        
        for i, subj_id in enumerate(target_subjects):
            ax = axes[i]
            strategy_name = subj_labels.get(subj_id, "Unknown")
            
            sim_subj_data = df_sim_results[df_sim_results['subject_id'] == subj_id]
            real_subj_data = df_real[df_real['subject_id'] == subj_id]
            
            if not real_subj_data.empty:
                pos_counts = real_subj_data.dropna(subset=['rt'])['go_position'].value_counts().sort_index()
                ax2 = ax.twinx()
                ax2.bar(pos_counts.index, pos_counts.values, alpha=0.15, color='gray', width=0.7, zorder=1)
                max_count = pos_counts.max() if not pos_counts.empty else 10
                ax2.set_ylim(0, max_count * 3)
                
                if i % n_cols == n_cols - 1:
                    ax2.set_ylabel('Trial Frequency', fontsize=9, color='gray', alpha=0.8)
                    ax2.tick_params(axis='y', colors='gray', labelsize=8)
                else:
                    ax2.set_yticks([])
            
            # if not real_subj_data.empty:
            #     sns.lineplot(
            #         data=real_subj_data, x='go_position', y='rt_zscore',
            #         errorbar='se', color='#2980b9', marker='s', markersize=5, linewidth=2.5, 
            #         err_kws={'alpha': 0.15}, label='Empirical Mean ± SEM' if i == 0 else None, ax=ax, zorder=5
            #     )
            #     pre_points = real_subj_data[real_subj_data['go_position'] < 3].dropna(subset=['rt']).groupby('go_position')['rt_zscore'].mean()
            #     if not pre_points.empty:
            #         ax.scatter(pre_points.index, pre_points.values, facecolor='white', edgecolor='#2980b9', 
            #                    marker='s', s=35, zorder=6, linewidth=1.5)
            
            # if not sim_subj_data.empty:
            #     sns.lineplot(
            #         data=sim_subj_data, x='go_position', y='rt_zscore',
            #         errorbar='se', color='#2c3e50', marker='o', markersize=5, linewidth=2.5, 
            #         err_kws={'alpha': 0.15}, label='Simulated Mean ± SEM' if i == 0 else None, ax=ax, zorder=10
            #     )
            #     pre_sim_points = sim_subj_data[sim_subj_data['go_position'] < 3].dropna(subset=['rt']).groupby('go_position')['rt_zscore'].mean()
            #     if not pre_sim_points.empty:
            #         ax.scatter(pre_sim_points.index, pre_sim_points.values, facecolor='white', edgecolor='#2c3e50', 
            #                    marker='o', s=35, zorder=11, linewidth=1.5)
            
            
            
            # --- 叠加上层的均值和 SEM 曲线 ---
            if not real_subj_data.empty:
                # 1. 原始连线 + 误差棒 (降低透明度，作为背景基底)
                sns.lineplot(
                    data=real_subj_data, x='go_position', y='rt_zscore',
                    errorbar='se', color='#2980b9', alpha=0.3, marker='s', markersize=4, linewidth=1.5, 
                    err_kws={'alpha': 0.1}, label='Empirical Raw' if i == 0 else None, ax=ax, zorder=4
                )
                
                # 2. 提取数据，复现选人时的带权重多项式拟合
                emp_agg = real_subj_data.groupby('go_position').agg(rt_mean=('rt_zscore', 'mean'), count=('rt_zscore', 'count')).reset_index()
                emp_fit = emp_agg[(emp_agg['go_position'] >= 3) & (emp_agg['count'] > 1)]
                
                if len(emp_fit) >= 3:
                    x_val = emp_fit['go_position'].values
                    y_val = emp_fit['rt_mean'].values
                    w_val = np.sqrt(emp_fit['count'].values)
                    
                    z = np.polyfit(x_val, y_val, 2, w=w_val)
                    p = np.poly1d(z)
                    
                    # 生成连续的平滑曲线点
                    x_trend = np.linspace(3, x_val.max(), 50)
                    ax.plot(x_trend, p(x_trend), color='#2980b9', linewidth=3, zorder=5, label='Empirical Trend' if i == 0 else None)
                
                # 补全前置点 (空心标记)
                pre_points = emp_agg[emp_agg['go_position'] < 3]
                if not pre_points.empty:
                    ax.scatter(pre_points['go_position'], pre_points['rt_mean'], facecolor='white', edgecolor='#2980b9', 
                               marker='s', s=30, zorder=6, linewidth=1.2)
            
            if not sim_subj_data.empty:
                # 1. 模拟原始连线 (背景基底)
                sns.lineplot(
                    data=sim_subj_data, x='go_position', y='rt_zscore',
                    errorbar='se', color='#2c3e50', alpha=0.3, marker='o', markersize=4, linewidth=1.5, 
                    err_kws={'alpha': 0.1}, label='Simulated Raw' if i == 0 else None, ax=ax, zorder=9
                )
                
                # 2. 模拟多项式拟合趋势线
                sim_agg = sim_subj_data.groupby('go_position').agg(rt_mean=('rt_zscore', 'mean'), count=('rt_zscore', 'count')).reset_index()
                sim_fit = sim_agg[(sim_agg['go_position'] >= 3) & (sim_agg['count'] > 1)]
                
                if len(sim_fit) >= 3:
                    x_val = sim_fit['go_position'].values
                    y_val = sim_fit['rt_mean'].values
                    w_val = np.sqrt(sim_fit['count'].values)
                    
                    z = np.polyfit(x_val, y_val, 2, w=w_val)
                    p = np.poly1d(z)
                    
                    x_trend = np.linspace(3, x_val.max(), 50)
                    ax.plot(x_trend, p(x_trend), color='#2c3e50', linewidth=3, zorder=10, label='Simulated Trend' if i == 0 else None)
                
                pre_sim_points = sim_agg[sim_agg['go_position'] < 3]
                if not pre_sim_points.empty:
                    ax.scatter(pre_sim_points['go_position'], pre_sim_points['rt_mean'], facecolor='white', edgecolor='#2c3e50', 
                               marker='o', s=30, zorder=11, linewidth=1.2)
            
            
            ax.axvline(x=0, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.8, zorder=3)
            ax.set_title(f'{subj_id}\n{strategy_name}', fontweight='bold', fontsize=11)
            
            if i >= (n_rows - 1) * n_cols:
                ax.set_xlabel('Go Trial Position')
            else:
                ax.set_xlabel('')
                
            if i % n_cols == 0:
                ax.set_ylabel('Global Z-Scored RT')
            else:
                ax.set_ylabel('')
                
            ax.set_xticks([-1, 0, 1, 3, 5, 10, 15, 20])
            ax.set_xticklabels(['-1', '0', '1', '3', '5', '10', '15', '20'])
            ax.set_xlim(-1.5, 21)
        
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.05), frameon=False, fontsize=13)
        
        sns.despine(right=False) 
        plt.tight_layout()
        
        print(f">>> Saving plot to {OUTPUT_PLOT}...")
        plt.savefig(OUTPUT_PLOT, dpi=300, bbox_inches='tight')
        plt.close()
        print(">>> Process completed.")

    except Exception as e:
        print(f"Error during execution: {e}")