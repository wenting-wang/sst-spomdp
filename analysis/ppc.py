import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from pathlib import Path
import sys
import warnings

# Suppress polyfit RankWarnings for short sequences
warnings.simplefilter('ignore')

# Add your project paths to import the core simulation modules
BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
sys.path.append(str(BASE_DIR))

# Import simulation components based on tesbi_hdbm_8p_v5.py
from core.simulation import precompute_pomdp_grid, simu_task_hdbm
from core.hdbm import HDBM

# ==========================================
# 0. Output Paths Configuration
# ==========================================
REAL_DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
TRENDS_CSV = BASE_DIR / 'empirical_strategy_trends_len6.csv' 
OUTPUT_CSV = BASE_DIR / 'simulated_ppc_percentile15_matched_data.csv'
OUTPUT_PLOT = BASE_DIR / 'simulated_ppc_percentile15_matched_plot.png'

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
def extract_subject_sequence(df_subj_raw):
    """
    Reconstruct the EXACT empirical binary sequence (0=Go, 1=Stop) 
    by resolving overlapping contextual trials (e.g., duplicated pos=-1).
    """
    df_sorted = df_subj_raw.sort_values(['block', 'run_index', 'go_position'])
    seq = []
    current_block = None
    
    for _, row in df_sorted.iterrows():
        pos = row['go_position']
        block = row['block']
        
        # 判断是否是该 block 的第一个物理试次
        if block != current_block:
            current_block = block
            is_first_trial_of_block = True
        else:
            is_first_trial_of_block = False
            
        if pos == -1:
            # 去重逻辑：只有在每个 block 起始的第一个 -1 才是全新的 Go trial
            # 后续的 -1 都是前一个 run 末尾 Go trial 的重复上下文，必须剔除
            if is_first_trial_of_block:
                seq.append(0)
        elif pos == 0:
            seq.append(1) # Stop trial
        elif pos > 0:
            seq.append(0) # Post-stop Go trials
            
    return np.array(seq, dtype=int)

def select_percentile_subjects(df_real_clean, valid_subjects):
    print(">>> Classifying empirical data to find 15 representative percentile subjects...")
    
    if TRENDS_CSV.exists():
        print(f">>> Found existing trends at {TRENDS_CSV}. Loading...")
        trends = pd.read_csv(TRENDS_CSV)
    else:
        print(">>> Calculating trends (slope, curve, vertex) from scratch (len >= 6)...")
        subj_stats = df_real_clean.groupby('subject_id')['rt'].agg(g_mean='mean', g_std='std').reset_index()
        df = df_real_clean.merge(subj_stats, on='subject_id')
        df['rt_zscore'] = (df['rt'] - df['g_mean']) / df['g_std']

        df_filt = df[(df['go_position'] >= 3) & (df['go_position'] <= 20)]
        subj_pos = df_filt.groupby(['subject_id', 'go_position']).agg(
            rt_zscore=('rt_zscore', 'mean'), count=('rt_zscore', 'count')
        ).reset_index()

        results = []
        for subj, g in subj_pos.groupby('subject_id'):
            x = g['go_position'].values
            y = g['rt_zscore'].values
            w = np.sqrt(g['count'].values)
            if len(x) >= 6:  
                z1 = np.polyfit(x, y, 1, w=w)
                z2 = np.polyfit(x, y, 2, w=w)
                a = z2[0]
                vertex = -z2[1]/(2*a) if a != 0 else -999
                results.append({'subject_id': subj, 'slope': z1[0], 'curve': a, 'vertex': vertex})
                
        trends = pd.DataFrame(results)
        print(f">>> Saving computed trends to {TRENDS_CSV}...")
        trends.to_csv(TRENDS_CSV, index=False)

    pool = trends[trends['subject_id'].isin(valid_subjects)].copy()
    STABLE_SLOPE = 0.03
    STABLE_CURVE = 0.01

    stables = pool[(pool['slope'].abs() < STABLE_SLOPE) & (pool['curve'].abs() < STABLE_CURVE)].copy()
    stables['sort_metric'] = stables['slope'].abs() + stables['curve'].abs() 

    non_stables = pool[~pool['subject_id'].isin(stables['subject_id'])]
    
    ushapes = non_stables[(non_stables['curve'] >= STABLE_CURVE) & (non_stables['vertex'] >= 2.5) & (non_stables['vertex'] <= 19.5)].copy()
    ushapes['sort_metric'] = ushapes['curve'] 
    
    invus = non_stables[(non_stables['curve'] <= -STABLE_CURVE) & (non_stables['vertex'] >= 2.5) & (non_stables['vertex'] <= 19.5)].copy()
    invus['sort_metric'] = invus['curve'].abs() 
    
    non_u = non_stables[~non_stables['subject_id'].isin(ushapes['subject_id']) & ~non_stables['subject_id'].isin(invus['subject_id'])]
    
    slows = non_u[non_u['slope'] >= STABLE_SLOPE].copy()
    slows['sort_metric'] = slows['slope'] 
    
    speeds = non_u[non_u['slope'] <= -STABLE_SLOPE].copy()
    speeds['sort_metric'] = speeds['slope'].abs() 

    def get_3_percentiles(df_group, label):
        if len(df_group) == 0:
            return [(None, ""), (None, ""), (None, "")]
        df_sorted = df_group.sort_values(by='sort_metric').reset_index(drop=True)
        n = len(df_sorted)
        i_5, i_50, i_95 = int(n * 0.05), int(n * 0.50), int(n * 0.95)
        
        if n < 3:
            i_5, i_50, i_95 = 0, min(1, n-1), n-1
            
        return [
            (df_sorted.iloc[i_5]['subject_id'], f"{label}\n(5%)"),
            (df_sorted.iloc[i_50]['subject_id'], f"{label}\n(50%)"),
            (df_sorted.iloc[i_95]['subject_id'], f"{label}\n(95%)")
        ]

    st_res = get_3_percentiles(stables, 'Stable')
    sl_res = get_3_percentiles(slows, 'Slowing Down')
    sp_res = get_3_percentiles(speeds, 'Speeding Up')
    u_res = get_3_percentiles(ushapes, 'U-Shape')
    iu_res = get_3_percentiles(invus, 'Inv-U')
    
    row1_5pct = [st_res[0], sl_res[0], sp_res[0], u_res[0], iu_res[0]]
    row2_50pct = [st_res[1], sl_res[1], sp_res[1], u_res[1], iu_res[1]]
    row3_95pct = [st_res[2], sl_res[2], sp_res[2], u_res[2], iu_res[2]]
    
    final_list = row1_5pct + row2_50pct + row3_95pct
    selected_subjs = [x[0] for x in final_list if x[0] is not None]
    labels = {x[0]: x[1] for x in final_list if x[0] is not None}

    return selected_subjs, labels

# ==========================================
# 3. Simulation Function (Matched Sequence)
# ==========================================
def run_ppc_simulation_matched(df_params, target_subjects, df_real_raw, grid_points=31):
    sampled_df = df_params[df_params['subject_id'].isin(target_subjects)]
    simulated_data = []
    
    for idx, row in sampled_df.iterrows():
        subj_id = row['subject_id']
        
        # 核心：重构该受试者真实经历的物理 0/1 序列
        df_subj_raw = df_real_raw[df_real_raw['subject_id'] == subj_id]
        sequence = extract_subject_sequence(df_subj_raw)
        
        print(f"Simulating Subject: {subj_id} with MATCHED empirical sequence (Length: {len(sequence)})...")
        
        base_params = {k: FIXED_PARAMS[k] for k in FIXED_PARAMS if k != "rho"}
        for k in ["q_d", "q_s", "tau", "cost_go_error"]:
            base_params[k] = row[k]
            
        r_values, model_grid = precompute_pomdp_grid(base_params, r_grid_points=grid_points)
        hdbm_model = HDBM(alpha=row["alpha"], rt_shift_ss=row["rt_shift_ss"], rt_shift_se=row["rt_shift_se"], rho=FIXED_PARAMS["rho"], gamma=row["gamma"])
        
        # 只跑这 1 条量身定制的序列
        outcomes, r_traj, prior_traj, h_subj_traj = simu_task_hdbm(r_values, model_grid, sequence, hdbm_model, verbose=False)
        df_out = pd.DataFrame(outcomes, columns=["result", "rt", "ssd"])
        
        stops = df_out[df_out['result'].isin(['SS', 'SE'])].index.tolist()
        
        for i, s_idx in enumerate(stops):
            pre_idx = s_idx - 1
            if pre_idx >= 0 and df_out.at[pre_idx, 'result'] in ['GS', 'GE', 'GM'] and df_out.at[pre_idx, 'rt'] > 0:
                simulated_data.append({
                    'subject_id': subj_id, 'go_position': -1, 'rt': float(df_out.at[pre_idx, 'rt'])
                })
            
            end_idx = stops[i+1] if i + 1 < len(stops) else len(df_out)
            pos = 1
            for j in range(s_idx + 1, end_idx):
                res = df_out.at[j, 'result']
                if pd.isna(res): continue
                if res in ['GS', 'GE', 'GM'] and df_out.at[j, 'rt'] > 0:
                    simulated_data.append({
                        'subject_id': subj_id, 'go_position': pos, 'rt': float(df_out.at[j, 'rt'])
                    })
                pos += 1

    df_sim = pd.DataFrame(simulated_data)
    
    print(">>> Calculating Global Z-scores for simulated data...")
    subj_global_stats = df_sim.groupby('subject_id')['rt'].agg(global_mean='mean', global_std='std').reset_index()
    df_sim = df_sim.merge(subj_global_stats, on='subject_id')
    df_sim['rt_zscore'] = (df_sim['rt'] - df_sim['global_mean']) / df_sim['global_std']
    
    return df_sim[df_sim['go_position'] <= 20]

# ==========================================
# 4. Execution & 3x5 Subplot Visualization
# ==========================================
if __name__ == "__main__":
    try:
        # 1. 保留包含所有的 trial 的 Raw 数据，专门用于提供序列蓝本
        df_real_raw = pd.read_csv(REAL_DATA_FILE)
        
        # 2. 清洗出可供计算趋势和画图的数据（剔除 Stop 和缺失的 RT）
        df_real_clean = df_real_raw[df_real_raw['go_position'] != 0].dropna(subset=['rt'])
        
        valid_param_subjs = set(df_clean['subject_id'].unique())
        
        target_subjects, subj_labels = select_percentile_subjects(df_real_clean, valid_param_subjs)
        
        # --- 1. Simulation ---
        if OUTPUT_CSV.exists():
            print(f">>> Found existing data at {OUTPUT_CSV}. Loading...")
            df_sim_results = pd.read_csv(OUTPUT_CSV)
        else:
            # 传入 raw 数据进行序列定制
            df_sim_results = run_ppc_simulation_matched(df_clean, target_subjects, df_real_raw)
            df_sim_results.to_csv(OUTPUT_CSV, index=False)
            
        # --- 2. Real Data Preparation ---
        df_real = df_real_clean[df_real_clean['subject_id'].isin(target_subjects)].copy()
        
        subj_stats = df_real.groupby('subject_id')['rt'].agg(g_mean='mean', g_std='std').reset_index()
        df_real = df_real.merge(subj_stats, on='subject_id')
        df_real['rt_zscore'] = (df_real['rt'] - df_real['g_mean']) / df_real['g_std']
        df_real = df_real[df_real['go_position'] <= 20]
        
        # --- 3. Plotting 3x5 SEM Grids ---
        print(">>> Generating 15-subject matched SEM errorband grid plots...")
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
                sns.lineplot(
                    data=real_subj_data, x='go_position', y='rt_zscore',
                    errorbar='se', color='#2980b9', marker='s', markersize=5, linewidth=2.5, 
                    err_kws={'alpha': 0.15}, label='Empirical Mean ± SEM' if i == 0 else None, ax=ax, zorder=5
                )
            
            if not sim_subj_data.empty:
                sns.lineplot(
                    data=sim_subj_data, x='go_position', y='rt_zscore',
                    errorbar='se', color='#2c3e50', marker='o', markersize=5, linewidth=2.5, 
                    err_kws={'alpha': 0.15}, label='Simulated Mean ± SEM' if i == 0 else None, ax=ax, zorder=10
                )
            
            ax.axvline(x=0, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.8, zorder=1)
            ax.set_title(f'{subj_id}\n{strategy_name}', fontweight='bold', fontsize=11)
            
            if i >= (n_rows - 1) * n_cols:
                ax.set_xlabel('Go Trial Position')
            else:
                ax.set_xlabel('')
                
            if i % n_cols == 0:
                ax.set_ylabel('Global Z-Scored RT')
            else:
                ax.set_ylabel('')
                
            ax.set_xticks([-1, 1, 5, 10, 15, 20])
            ax.set_xticklabels(['Pre-Stop\n(-1)', '1', '5', '10', '15', '20'])
            ax.set_xlim(-2, 21)
        
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=13)
        
        sns.despine()
        plt.tight_layout()
        
        print(f">>> Saving plot to {OUTPUT_PLOT}...")
        plt.savefig(OUTPUT_PLOT, dpi=300, bbox_inches='tight')
        plt.close()
        print(">>> Process completed.")

    except Exception as e:
        print(f"Error during execution: {e}")