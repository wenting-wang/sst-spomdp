import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from core.models import POMDP
from core import simulation

# ==========================================
# 1. RDEX-ABCD 模拟器
# ==========================================
def simulate_rdex_group_average(n_sims=30, n_trials_per_ssd=200):
    params = {
        't0': 0.137, 'B': 1.417, 'v_plus': 3.285, 'v_minus': 0.401, 
        'v0': 2.713, 'g': 2.953, 'mu': 0.229, 'sigma': 0.076, 
        'tau': 0.030, 'p_gf': 0.027, 'p_tf': 0.037
    }
    ssds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
    results = []

    for sim_id in range(n_sims):
        for ssd in ssds:
            for _ in range(n_trials_per_ssd):
                v_m = min(params['v0'] + params['g'] * ssd, params['v_plus'])
                v_mm = max(params['v0'] - params['g'] * ssd, params['v_minus'])
                
                if np.random.rand() < params['p_gf']:
                    go_time_m, go_time_mm = np.inf, np.inf
                else:
                    go_time_m = np.random.wald(params['B'] / v_m, params['B']**2)
                    go_time_mm = np.random.wald(params['B'] / v_mm, params['B']**2)
                
                go_rt_raw = min(go_time_m, go_time_mm)
                choice = 'correct' if go_time_m < go_time_mm else ('error' if go_time_mm < go_time_m else 'omission')
                final_go_rt = params['t0'] + go_rt_raw if choice != 'omission' else np.inf
                
                if final_go_rt > 1.0:
                    choice = 'omission'
                    final_go_rt = np.inf
                
                if np.random.rand() < params['p_tf']:
                    stop_runner_time = np.inf
                else:
                    stop_runner_time = max(0.05, np.random.normal(params['mu'], params['sigma']) + np.random.exponential(params['tau']))
                
                if final_go_rt <= ssd + stop_runner_time:
                    response, rt = choice, final_go_rt
                else:
                    response, rt = 'inhibited', np.nan
                    
                results.append({'sim_id': sim_id, 'ssd': ssd, 'response': response, 'rt': rt})
                
    return pd.DataFrame(results)


# ==========================================
# 2. POMDP 真实个体聚合模拟
# ==========================================
def get_pomdp_robust_group_data(csv_path, n_subjects=20, n_trials_per_subj=200):
    df_all = pd.read_csv(csv_path)
    all_subject_ids = df_all['subject_id'].unique()
    
    # 确保采样人数不超过实际存在的人数
    n_sampled = min(n_subjects, len(all_subject_ids))
    sampled_ids = np.random.choice(all_subject_ids, n_sampled, replace=False)
    
    all_rows = []
    step_size_sec = 0.025
    ssds_sec = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
    
    print(f"正在从 CSV 加载 {n_sampled} 个个体的参数并模拟...")
    
    for sid in sampled_ids:
        subj_params_df = df_all[df_all['subject_id'] == sid]
        p_dict = subj_params_df.set_index('index')['mean'].to_dict()
        
        # 补充 FIXED_PARAMS (CSV中已包含，这步作为安全兜底)
        pomdp = POMDP(**p_dict)
        pomdp.value_iteration_tensor()
        
        for ssd_sec in ssds_sec:
            ssd_steps = int(round(ssd_sec / step_size_sec))
            for _ in range(n_trials_per_subj):
                true_go_state = np.random.choice(['left', 'right'])
                out = simulation.simu_trial(pomdp, true_go_state, 'stop', ssd=ssd_steps, verbose=False)
                
                result, rt_steps, _, is_correct = out
                rt_sec = rt_steps * step_size_sec if rt_steps is not None else np.nan
                
                # 【修复陷阱1】：使用 np.isnan
                if (not np.isnan(rt_sec)) and (rt_sec > 1.0):
                    result = 'SS'
                    rt_sec = np.nan
                
                if result == 'SS': 
                    response = 'inhibited'
                elif result == 'SE': 
                    response = 'correct' if is_correct else 'error'
                else: 
                    continue
                    
                all_rows.append({'sim_id': sid, 'ssd': ssd_sec, 'response': response, 'rt': rt_sec})
                
    return pd.DataFrame(all_rows)


# ==========================================
# 3. 画出带 Error Bars 的综合对比图
# ==========================================
def plot_comprehensive_ppc(rdex_df, pomdp_df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    plt.rcParams['font.sans-serif'] = ['Arial']
    
    def calc_metrics_with_error(df):
        grouped = df.groupby(['sim_id', 'ssd'])
        
        acc_sim = df[df['response'].isin(['correct', 'error'])].groupby(['sim_id', 'ssd']).apply(
            lambda x: (x['response'] == 'correct').mean()
        ).unstack('sim_id')
        
        presp_sim = 1 - grouped.apply(lambda x: (x['response'] == 'inhibited').mean()).unstack('sim_id')
        
        rt_sim = df[df['response'].isin(['correct', 'error'])].groupby(['sim_id', 'ssd'])['rt'].median().unstack('sim_id')
        
        return {
            'acc': (acc_sim.mean(axis=1), acc_sim.sem(axis=1)),
            'presp': (presp_sim.mean(axis=1), presp_sim.sem(axis=1)),
            'rt': (rt_sim.mean(axis=1), rt_sim.sem(axis=1))
        }
    
    rdex_metrics = calc_metrics_with_error(rdex_df)
    pomdp_metrics = calc_metrics_with_error(pomdp_df) 
    
    # 【修复陷阱2】：让每条线使用自己真实的 index (SSD)，防止因缺失 SSD 导致报错
    def plot_with_error(ax, mean_series, sem_series, color, marker, label, ls='-'):
        # 丢掉可能存在的全是 NaN 的点
        valid_mean = mean_series.dropna()
        valid_sem = sem_series.loc[valid_mean.index]
        ax.errorbar(valid_mean.index.values, valid_mean.values, yerr=valid_sem.values, 
                    marker=marker, color=color, linestyle=ls, 
                    linewidth=2 if ls=='-' else 1.5, capsize=3, label=label, markersize=6)

    # 图 1: Choice accuracy
    plot_with_error(axes[0], rdex_metrics['acc'][0], rdex_metrics['acc'][1], 'gray', 'o', 'RDEX-ABCD (Parametric)', '--')
    plot_with_error(axes[0], pomdp_metrics['acc'][0], pomdp_metrics['acc'][1], '#D81B60', 's', 'POMDP (Mechanistic)')
    axes[0].set_title("Choice Accuracy by SSD", fontweight='bold')
    axes[0].set_ylabel("Accuracy Rate")
    axes[0].set_ylim(0.45, 1.05)
    
    # 图 2: Inhibition Function
    plot_with_error(axes[1], rdex_metrics['presp'][0], rdex_metrics['presp'][1], 'gray', 'o', '', '--')
    plot_with_error(axes[1], pomdp_metrics['presp'][0], pomdp_metrics['presp'][1], '#D81B60', 's', '')
    axes[1].set_title("Absolute Inhibition Function", fontweight='bold')
    axes[1].set_ylabel("p(respond)")
    axes[1].set_ylim(0.0, 1.05)
    
    # 图 3: Signal-Respond RT
    plot_with_error(axes[2], rdex_metrics['rt'][0], rdex_metrics['rt'][1], 'gray', 'o', '', '--')
    plot_with_error(axes[2], pomdp_metrics['rt'][0], pomdp_metrics['rt'][1], '#D81B60', 's', '')
    axes[2].set_title("Signal-Respond RTs", fontweight='bold')
    axes[2].set_ylabel("Median RT (s)")
    
    for ax in axes:
        ax.set_xlabel("SSD (seconds)")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlim(-0.02, 0.65)
    
    fig.legend(loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False, fontsize=12)
    plt.tight_layout()
    plt.savefig('PPC_Comparison_POMDP_vs_RDEX_Final.png', dpi=300, bbox_inches='tight')
    print("\n图表已保存: PPC_Comparison_POMDP_vs_RDEX_Final.png")

# --- 执行 ---
file = '/Users/w/sst-hdbm-mac/sst-pomdp-main/data/params_posteriors_6p_v3.csv'
rdex_data = simulate_rdex_group_average(n_sims=30, n_trials_per_ssd=200)
# 取 20 个个体进行聚合
pomdp_data = get_pomdp_robust_group_data(file, n_subjects=20, n_trials_per_subj=200)
plot_comprehensive_ppc(rdex_data, pomdp_data)