import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import warnings

# --- 导入核心模块 ---
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))
from core.pomdp import POMDP
from core.hdbm import HDBM
from core.simulation import precompute_pomdp_grid, simu_task_hdbm

# --- 配置 ---
DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
POSTERIOR_FILE = BASE_DIR / 'data' / 'params_posteriors_hdbm_8p_v1.csv'
OUTPUT_IMG = BASE_DIR / 'outputs' / 'ppc_individual_exact_replay.png'

# 真实序列数据的存放路径
SEQ_DIR = Path('/Users/w/Desktop/data/sst_valid_base_detrend/')

MIN_POS = 0
MAX_POS = 20
STEP_SIZE_MS = 25.0
N_SIMS = 5  

FIXED_PARAMS = {
    "inv_temp": 44.6534, "q_s_n": 0.0787, "q_d_n": 0.0798,
    "cost_go_missing": 15.7821, "cost_time": 0.3, "omega": 6.0
}

def load_true_sequence(subj_id):
    """读取受试者的真实序列，严格按照 GoTrial=0, VariableStopTrial=1 转换"""
    file_path = SEQ_DIR / f"{subj_id}.csv"
    if not file_path.exists():
        warnings.warn(f"True sequence file for {subj_id} not found. Falling back to random sequence.")
        return np.random.choice([0, 1], size=360, p=[5/6, 1/6])
        
    df = pd.read_csv(file_path)
    if 'sst_expcon' not in df.columns:
        warnings.warn(f"'sst_expcon' not found in {subj_id}.csv. Falling back to random sequence.")
        return np.random.choice([0, 1], size=360, p=[5/6, 1/6])
        
    # 严格映射：GoTrial 为 0，VariableStopTrial 为 1
    # 过滤掉可能存在的其他 trial type (比如 instruction, null 等)
    df_filtered = df[df['sst_expcon'].isin(['GoTrial', 'VariableStopTrial'])].copy()
    
    sequence = np.where(df_filtered['sst_expcon'] == 'VariableStopTrial', 1, 0)
    
    return sequence

def get_subject_params(subj_id, params_df):
    subj_params = params_df[params_df['subject_id'] == subj_id].set_index('index')['50%'].to_dict()
    subj_params.update(FIXED_PARAMS)
    return subj_params

def run_simulation_exact(subj_params, true_sequence, n_sims=N_SIMS):
    pomdp_keys = ["q_d_n", "q_d", "q_s_n", "q_s", "cost_go_error", 
                  "cost_go_missing", "cost_stop_error", "cost_time", "inv_temp", "tau"]
    pomdp_params = {k: subj_params[k] for k in pomdp_keys if k in subj_params}
    
    r_values, model_grid = precompute_pomdp_grid(pomdp_params, r_grid_points=21)
    
    all_sim_rts = []
    for sim_idx in range(n_sims):
        hdbm_model = HDBM(alpha=subj_params["alpha"], w_err=subj_params["w_err"],
                          omega=subj_params["omega"], gamma=subj_params["gamma"])
        
        # 使用精确的真实序列喂给模型
        outcomes, _ = simu_task_hdbm(r_values, model_grid, true_sequence, hdbm_model, verbose=False)
        
        stop_indices = [i for i, out in enumerate(outcomes) if out[0] in ['SS', 'SE']]
        for stop_idx in stop_indices:
            # 提取 0 (Prev Go)
            prev_go_rt = None
            for j in range(stop_idx - 1, -1, -1):
                if outcomes[j][0] in ['GS', 'GE']:
                    if outcomes[j][1] is not None:
                        prev_go_rt = outcomes[j][1] * STEP_SIZE_MS
                        break
                elif outcomes[j][0] in ['SS', 'SE']:
                    break 
            
            if prev_go_rt is not None:
                all_sim_rts.append({'go_position': 0, 'rt': prev_go_rt, 'source': 'Simulated'})
            
            # 提取 1, 2, 3... (Post Go)
            current_pos = 1
            for j in range(stop_idx + 1, len(outcomes)):
                res, rt_steps, _ = outcomes[j]
                if res in ['SS', 'SE']:
                    break
                
                if res in ['GS', 'GE'] and rt_steps is not None:
                    rt_ms = rt_steps * STEP_SIZE_MS 
                    all_sim_rts.append({'go_position': current_pos, 'rt': rt_ms, 'source': 'Simulated'})
                    current_pos += 1
                    if current_pos > MAX_POS:
                        break
                        
    return pd.DataFrame(all_sim_rts)

def main():
    print(">>> Loading Data...")
    df_beh = pd.read_csv(DATA_FILE).dropna(subset=['rt'])
    df_post = pd.read_csv(POSTERIOR_FILE)
    
    params_wide = df_post.pivot(index='subject_id', columns='index', values='50%').reset_index()
    
    # 选出 6 个极端受试者：Gamma min/max, W_err min/max, Alpha min/max
    extremes = [
        ('gamma', 'idxmin', 'Min Gamma'), ('gamma', 'idxmax', 'Max Gamma'),
        ('w_err', 'idxmin', 'Min W_err'), ('w_err', 'idxmax', 'Max W_err'),
        ('alpha', 'idxmin', 'Min Alpha'), ('alpha', 'idxmax', 'Max Alpha')
    ]
    
    target_subjs = []
    titles_prefix = []
    used_subjs = set()
    
    # 确保提取出 6 个不重复的受试者
    for param, agg_func, prefix in extremes:
        if agg_func == 'idxmin':
            sorted_subjs = params_wide.sort_values(param)['subject_id'].tolist()
        else:
            sorted_subjs = params_wide.sort_values(param, ascending=False)['subject_id'].tolist()
            
        for subj in sorted_subjs:
            if subj not in used_subjs:
                used_subjs.add(subj)
                target_subjs.append(subj)
                titles_prefix.append(prefix)
                break
                
    fig, axes = plt.subplots(3, 2, figsize=(16, 16)) # 3 行 2 列，高度拉长
    axes = axes.flatten()
    sns.set_theme(style="ticks")
    
    for i, subj in enumerate(target_subjs):
        print(f"--- Exact Replay Diagnosing [{titles_prefix[i]}]: Subject {subj} ---")
        ax = axes[i]
        
        real_data = df_beh[(df_beh['subject_id'] == subj) & 
                           (df_beh['go_position'] >= MIN_POS) & (df_beh['go_position'] <= MAX_POS)].copy()
        real_data['source'] = 'Real Behavior'
        
        # 加载真实序列并运行
        true_sequence = load_true_sequence(subj)
        subj_params = get_subject_params(subj, df_post)
        sim_data = run_simulation_exact(subj_params, true_sequence, n_sims=N_SIMS)
        
        combined_data = pd.concat([real_data[['go_position', 'rt', 'source']], sim_data])
        
        sns.lineplot(data=combined_data, x='go_position', y='rt', hue='source', 
                     style='source', markers=True, dashes=False, errorbar=('ci', 95), 
                     ax=ax, linewidth=2.5, palette=['black', '#3498db'])
        
        # 按照要求，仅保留 alpha, gamma, w_err
        p_str = (f"$\\alpha$={subj_params['alpha']:.2f}, $\\gamma$={subj_params['gamma']:.2f}, "
                 f"$w_{{err}}$={subj_params['w_err']:.2f}")
        ax.set_title(f"[{titles_prefix[i]}] {subj}\n{p_str}", fontweight='bold', fontsize=12)
        ax.set_xlabel('Go Trial Position (0 = Baseline)')
        ax.set_ylabel('Raw Reaction Time (ms)')
        
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, zorder=0)
        ax.set_xticks(range(MIN_POS, MAX_POS + 1, 2))
        ax.legend(title='')

    sns.despine()
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300)
    print(f"\n>>> Saved Exact Replay diagnostic plots to {OUTPUT_IMG}")

if __name__ == "__main__":
    main()