import sys
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import warnings

# 忽略 pandas 读 csv 时的 DtypeWarning
warnings.filterwarnings('ignore')

# ==========================================
# 0. 路径与核心参数配置 (请在此处修改为你的真实路径)
# ==========================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(PROJECT_ROOT)) 

from core.models import POMDP
from core import simulation

# 原始 .csv.zip 文件存放的文件夹
RAW_DATA_DIR = Path('/Users/w/Desktop/data/sst_valid_base') 
# 你的 M6.2 模型的后验参数 CSV
# PARAMS_CSV = Path('/Users/w/sst-hdbm-mac/params_posteriors_6p_v2.csv')
PARAMS_CSV = Path('/Users/w/sst-hdbm-mac/pomdp_v2/params_posteriors_6p_v3.csv')
# 你的 PPC 距离评估结果 (用来挑选 3 个代表性被试，如果没有请设为 None，代码会随机挑)
# PPC_METRICS_CSV = Path('/Users/w/sst-hdbm-mac/ppc_metrics_6p_v2.csv') 
PPC_METRICS_CSV = Path('/Users/w/sst-hdbm-mac/pomdp_v2/ppc_metrics_6p_v3.csv')

OUTPUT_IMAGE = Path('./fig_ppc_pomdp_vs_rdex_old.png')

# 绘图样式
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
STYLE = {
    "label_fontsize": 9, "title_fontsize": 10, "tick_fontsize": 8,
    "legend_fontsize": 10, "panel_label_size": 12,
    "mean_lw": 1.5, "sim_trace_lw": 0.6, "axis_lw": 0.8, "marker_size": 2.5,     
}
COLOR_OBS = '#808080'      # 灰色 (真实数据)
COLOR_POMDP = '#D81B60'    # 玫红 (POMDP)
COLOR_RDEX = '#1E88E5'     # 蓝色 (RDEX)

N_REPEAT = 30              
N_TRACES_HIGHLIGHT = 3     

# ==========================================
# 1. 直接从 .csv.zip 提取真实行为数据 (兼容 SE_analysis 逻辑)
# ==========================================
def extract_empirical_data(sid, raw_data_dir):
    zip_files = glob.glob(os.path.join(raw_data_dir, '*.csv.zip'))
    target_file = None
    
    # 模糊匹配被试 ID
    for file in zip_files:
        basename = os.path.basename(file)
        parts = basename.split('_')
        for p in parts:
            if 'INV' in p and (p == sid or p == f"NDAR_{sid}"):
                target_file = file
                break
        if target_file: break
        
    if not target_file:
        print(f"❌ 找不到被试 {sid} 的原始压缩包！")
        return None
        
    print(f"   📥 正在提取 {sid} 的真实行为数据...")
    df_raw = pd.read_csv(target_file, low_memory=False)
    
    obs_rows = []
    trial_counter = 1
    
    for _, row in df_raw.iterrows():
        expcon = str(row.get('sst_expcon', ''))
        if expcon not in ['GoTrial', 'VariableStopTrial']:
            continue
            
        ssd_ms = row.get('sst_ssd_dur', np.nan)
        ssd_steps = np.round(ssd_ms / 25.0) if not pd.isna(ssd_ms) else np.nan
        
        # 提取真实 RT
        rt_ms = row.get('sst_primaryrt', np.nan)
        if pd.isna(rt_ms) and 'sst_go_rt' in df_raw.columns:
            rt_ms = row.get('sst_go_rt', np.nan)
            
        rt_steps = (rt_ms / 25.0) if pd.notna(rt_ms) and rt_ms > 0 else np.nan
        
        # 分类 Result
        if expcon == 'GoTrial':
            if pd.isna(rt_steps):
                result = 'GM'
            else:
                result = 'GS' if row.get('sst_choiceacc') == 1.0 else 'GE'
        else:
            if row.get('sst_inhibitacc') == 1.0:
                result = 'SS'
                rt_steps = np.nan # SS 强制无 RT
            else:
                result = 'SE'
                
        obs_rows.append({'result': result, 'rt': rt_steps, 'ssd': ssd_steps, 'trial': trial_counter})
        trial_counter += 1
        
    return pd.DataFrame(obs_rows)

# ==========================================
# 2. RDEX-ABCD 模拟器
# ==========================================
def run_rdex_staircase_multi(n_repeat=30):
    params = {
        't0': 0.137, 'B': 1.417, 'v_plus': 3.285, 'v_minus': 0.401, 
        'v0': 2.713, 'g': 2.953, 'mu': 0.229, 'sigma': 0.076, 
        'tau': 0.030, 'p_gf': 0.027, 'p_tf': 0.037
    }
    all_rows = []
    
    for sim_id in range(n_repeat):
        ssd_sec = 0.050 
        for t in range(360):
            is_stop = np.random.rand() < (1.0 / 6.0)
            
            v_m = min(params['v0'] + params['g'] * ssd_sec, params['v_plus']) if is_stop else params['v0']
            v_mm = max(params['v0'] - params['g'] * ssd_sec, params['v_minus']) if is_stop else params['v_minus']
            
            if np.random.rand() < params['p_gf']:
                go_time_m, go_time_mm = np.inf, np.inf
            else:
                go_time_m = np.random.wald(params['B'] / v_m, params['B']**2)
                go_time_mm = np.random.wald(params['B'] / v_mm, params['B']**2)
            
            go_rt_raw = min(go_time_m, go_time_mm)
            is_correct_go = go_time_m < go_time_mm
            final_go_rt = params['t0'] + go_rt_raw
            if final_go_rt > 1.0: final_go_rt = np.inf
                
            current_ssd = ssd_sec if is_stop else np.nan
                
            if is_stop:
                if np.random.rand() < params['p_tf']:
                    stop_runner_time = np.inf
                else:
                    stop_runner_time = max(0.05, np.random.normal(params['mu'], params['sigma']) + np.random.exponential(params['tau']))
                
                if final_go_rt <= ssd_sec + stop_runner_time:
                    result, rt = 'SE', final_go_rt / 0.025
                    ssd_sec = max(0.05, ssd_sec - 0.05)
                else:
                    result, rt = 'SS', np.nan
                    ssd_sec = min(0.85, ssd_sec + 0.05)
            else:
                if final_go_rt == np.inf:
                    result, rt = 'GM', np.nan
                else:
                    result, rt = ('GS' if is_correct_go else 'GE'), final_go_rt / 0.025
                    
            all_rows.append({'result': result, 'rt': rt, 'ssd': current_ssd / 0.025 if not np.isnan(current_ssd) else np.nan, 'sim_id': sim_id, 'trial': t + 1})
            
    return pd.DataFrame(all_rows)

# ==========================================
# 3. 辅助函数 (参数加载与聚合统计)
# ==========================================
def select_representative_subjects(ppc_file, params_file):
    if ppc_file and os.path.exists(ppc_file):
        df_dist = pd.read_csv(ppc_file)
        dis_cols = [c for c in df_dist.columns if c.startswith('dis_')]
        df_z = df_dist.copy()
        for col in dis_cols:
            mean, std = df_dist[col].mean(), df_dist[col].std()
            df_z[col] = (df_dist[col] - mean) / std if std != 0 else 0
        df_dist['composite_cost'] = df_z[dis_cols].sum(axis=1)
        df_sorted = df_dist.sort_values(by='composite_cost').reset_index(drop=True)
        n = len(df_sorted)
        selection = [(int(n * 0.05), "Good Fit"), (int(n * 0.50), "Moderate Fit"), (int(n * 0.95), "Poor Fit")]
        return [{"sid": df_sorted.iloc[idx]['subject_id'], "label": label} for idx, label in selection]
    else:
        # 如果没有 ppc metrics，随机挑 3 个
        df = pd.read_csv(params_file)
        sids = df['subject_id'].unique()
        chosen = np.random.choice(sids, 3, replace=False)
        return [{"sid": sid, "label": f"Subject {sid}"} for sid in chosen]

def get_subject_params(params_file, subject_id):
    df = pd.read_csv(params_file)
    
    # 核心修补：强行脱去目标 ID 和 CSV 里 ID 的 'NDAR_' 外衣，做纯粹的后缀比对
    clean_target = str(subject_id).replace('NDAR_', '').strip()
    df['clean_id'] = df['subject_id'].astype(str).str.replace('NDAR_', '').str.strip()
    
    mask = (df["clean_id"] == clean_target)
    if not mask.any(): 
        return None  # 如果真的没有，返回 None
        
    idx_col = 'index' if 'index' in df.columns else 'param'
    p_dict = df.loc[mask, [idx_col, "mean"]].set_index(idx_col)["mean"].to_dict()
    
    # M6.2 模型的固定参数
    fixed_params = {
        "rate_stop_trial": 1.0 / 6.0,
        "q_s_n": 0.1984,                 
        "cost_go_missing": 14.6324,      
        "q_d_n": 0.1061,                 
        "inv_temp": 38.9977 
    }
    for k, v in fixed_params.items():
        if k not in p_dict: p_dict[k] = v
        
    return p_dict

def run_pomdp_multi(params, n_repeat=30):
    pomdp = POMDP(**params)
    pomdp.value_iteration_tensor()
    all_rows = []
    for i in range(n_repeat):
        out = simulation.simu_task(pomdp)
        for t, row in enumerate(out):
            all_rows.append({'result': row[0], 'rt': row[1], 'ssd': row[2], 'sim_id': i, 'trial': t + 1})
    return pd.DataFrame(all_rows)

def _clean_spines(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(STYLE['axis_lw'])
    ax.spines['bottom'].set_linewidth(STYLE['axis_lw'])

# ==========================================
# 4. 核心绘图函数
# ==========================================
def plot_comparison(subjects, raw_data_dir, params_file, output_path):
    fig, axs = plt.subplots(5, 3, figsize=(9.5, 12), constrained_layout=True)
    step_size_ms = 25
    panel_labels = ['A', 'B', 'C', 'D', 'E']

    print("\n🚀 正在生成 RDEX Group-Average 预测曲线...")
    df_rdex = run_rdex_staircase_multi(n_repeat=N_REPEAT)

    for col_idx, subj_info in enumerate(subjects):
        sid = subj_info['sid']
        print(f"\n--- 处理被试: {sid} ---")
        
        df_obs = extract_empirical_data(sid, raw_data_dir)
        if df_obs is None: continue
        
        params = get_subject_params(params_file, sid)
        print(f"   🤖 正在生成 POMDP (M6.2) 预测曲线...")
        df_pomdp = run_pomdp_multi(params, n_repeat=N_REPEAT)

        # A: 行为比例
        ax = axs[0, col_idx]
        outcomes = ['GS', 'GE', 'GM', 'SS', 'SE']
        rates_obs = [df_obs['result'].value_counts(normalize=True).get(o, 0) for o in outcomes]
        rates_p = df_pomdp.groupby('sim_id')['result'].value_counts(normalize=True).unstack().reindex(columns=outcomes, fill_value=0)
        rates_r = df_rdex.groupby('sim_id')['result'].value_counts(normalize=True).unstack().reindex(columns=outcomes, fill_value=0)
        
        x = np.arange(len(outcomes))
        ax.bar(x - 0.25, rates_obs, 0.25, label='Obs', color=COLOR_OBS, alpha=0.7)
        ax.bar(x, rates_r.mean(), 0.25, yerr=rates_r.std(), color=COLOR_RDEX, alpha=0.8)
        ax.bar(x + 0.25, rates_p.mean(), 0.25, yerr=rates_p.std(), color=COLOR_POMDP, alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels(outcomes)
        ax.set_title(f"{subj_info['label']}\n{sid}", fontsize=STYLE['title_fontsize'], pad=4)
        if col_idx == 0: ax.set_ylabel("Probability")
        _clean_spines(ax)

        # B & C: GS & SE RT 分布
        bins_ms = np.linspace(0, 1000, 41)
        for row_offset, res_type in enumerate(['GS', 'SE']):
            ax = axs[1 + row_offset, col_idx]
            obs_data = df_obs[df_obs['result'] == res_type]['rt'] * step_size_ms
            ax.hist(obs_data.dropna(), bins=bins_ms, density=True, alpha=0.3, color=COLOR_OBS)
            
            def plot_smooth(df_sim, color):
                subs = df_sim[df_sim['result'] == res_type]
                if subs.empty: return
                densities = [np.histogram(grp['rt']*step_size_ms, bins=bins_ms, density=True)[0] for _, grp in subs.groupby('sim_id')]
                mean_dens = np.mean(densities, axis=0)
                ax.plot((bins_ms[:-1]+bins_ms[1:])/2, gaussian_filter1d(mean_dens, 1.0), color=color, lw=2)

            plot_smooth(df_rdex, COLOR_RDEX)
            plot_smooth(df_pomdp, COLOR_POMDP)
            ax.set_xlim(0, 1000)
            if col_idx == 0: ax.set_ylabel(f"{res_type} RT Density")
            _clean_spines(ax)

        # D: SSD 轨迹
        ax = axs[3, col_idx]
        ax.scatter(df_obs.index + 1, df_obs['ssd'] * step_size_ms, color=COLOR_OBS, s=3, alpha=0.5)
        for df_sim, color in zip([df_rdex, df_pomdp], [COLOR_RDEX, COLOR_POMDP]):
            df_sim['ssd_filled'] = df_sim.groupby('sim_id')['ssd'].ffill() * step_size_ms
            for i, (_, sub) in enumerate(df_sim.groupby('sim_id')):
                if i < 3: ax.step(sub['trial'], sub['ssd_filled'], color=color, alpha=0.6, lw=0.8, where='post')
        ax.set_ylim(-25, 850)
        if col_idx == 0: ax.set_ylabel("SSD (ms)")
        _clean_spines(ax)

        # E: 抑制函数
        ax = axs[4, col_idx]
        def plot_inhibition(df, color, is_sim=True):
            stops = df[df['result'].isin(['SS', 'SE'])].copy()
            if stops.empty: return
            stops['is_ss'] = (stops['result'] == 'SS').astype(int)
            if is_sim:
                mean_p = stops.pivot_table(index='sim_id', columns='ssd', values='is_ss').mean()
                ax.plot(mean_p.index * step_size_ms, mean_p.values, 'o-', color=color, lw=2, markersize=4)
            else:
                p = stops.groupby('ssd')['is_ss'].mean()
                ax.plot(p.index * step_size_ms, p.values, 'o--', color=color, alpha=0.7)

        plot_inhibition(df_obs, COLOR_OBS, False)
        plot_inhibition(df_rdex, COLOR_RDEX)
        plot_inhibition(df_pomdp, COLOR_POMDP)
        ax.set_ylim(-0.05, 1.05); ax.set_xlim(-25, 850)
        ax.set_xlabel("SSD (ms)")
        if col_idx == 0: ax.set_ylabel("P(Stop Success)")
        _clean_spines(ax)

    # 全局图例
    legend_elements = [
        Patch(facecolor=COLOR_OBS, alpha=0.7, label='Observed Data'),
        Patch(facecolor=COLOR_RDEX, alpha=0.8, label='RDEX (Continuous Accumulator)'),
        Patch(facecolor=COLOR_POMDP, alpha=0.8, label='POMDP (Mechanistic Value-based)')
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False, fontsize=12)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n🎉 大功告成！超清三方对比图已保存至: {output_path}")

if __name__ == "__main__":
    subjects = select_representative_subjects(PPC_METRICS_CSV, PARAMS_CSV)
    plot_comparison(subjects, RAW_DATA_DIR, PARAMS_CSV, OUTPUT_IMAGE)