import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# --- 导入核心模块 ---
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))
from core.pomdp import POMDP
from core.hdbm import HDBM
from core.simulation import precompute_pomdp_grid, simu_task_hdbm

# --- 配置 ---
DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
POSTERIOR_FILE = BASE_DIR / 'data' / 'params_posteriors_hdbm_8p_v1.csv'
IMG_HIGH = BASE_DIR / 'outputs' / 'ppc_pure_high_archetypes_werr_split.png'
IMG_LOW = BASE_DIR / 'outputs' / 'ppc_pure_low_archetypes_werr_split.png'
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
    file_path = SEQ_DIR / f"{subj_id}.csv"
    if not file_path.exists():
        return np.random.choice([0, 1], size=360, p=[5/6, 1/6])
    df = pd.read_csv(file_path)
    if 'sst_expcon' not in df.columns:
        return np.random.choice([0, 1], size=360, p=[5/6, 1/6])
    df_filtered = df[df['sst_expcon'].isin(['GoTrial', 'VariableStopTrial'])].copy()
    return np.where(df_filtered['sst_expcon'] == 'VariableStopTrial', 1, 0)

def get_subject_params(subj_id, params_df):
    subj_params = params_df[params_df['subject_id'] == subj_id].set_index('index')['50%'].to_dict()
    subj_params.update(FIXED_PARAMS)
    return subj_params

def run_simulation(subj_params, true_sequence):
    """提取所有的 runs，并打上 prev_stop_type 的标签 (SS 或 SE)"""
    pomdp_keys = ["q_d_n", "q_d", "q_s_n", "q_s", "cost_go_error", 
                  "cost_go_missing", "cost_stop_error", "cost_time", "inv_temp", "tau"]
    pomdp_params = {k: subj_params[k] for k in pomdp_keys if k in subj_params}
    r_values, model_grid = precompute_pomdp_grid(pomdp_params, r_grid_points=21)
    
    all_sim_rts = []
    for sim_idx in range(N_SIMS):
        hdbm_model = HDBM(alpha=subj_params["alpha"], w_err=subj_params["w_err"],
                          omega=subj_params["omega"], gamma=subj_params["gamma"])
        
        outcomes, _ = simu_task_hdbm(r_values, model_grid, true_sequence, hdbm_model, verbose=False)
        
        stop_indices = [i for i, out in enumerate(outcomes) if out[0] in ['SS', 'SE']]
            
        for stop_idx in stop_indices:
            stop_type = outcomes[stop_idx][0] # 记录当前 Stop 的结果 (SS or SE)
            
            prev_go_rt = None
            for j in range(stop_idx - 1, -1, -1):
                if outcomes[j][0] in ['GS', 'GE']:
                    if outcomes[j][1] is not None:
                        prev_go_rt = outcomes[j][1] * STEP_SIZE_MS
                        break
                elif outcomes[j][0] in ['SS', 'SE']:
                    break 
            
            if prev_go_rt is not None:
                all_sim_rts.append({'go_position': 0, 'rt': prev_go_rt, 'source': 'Simulated', 'stop_type': stop_type})
            
            current_pos = 1
            for j in range(stop_idx + 1, len(outcomes)):
                res, rt_steps, _ = outcomes[j]
                if res in ['SS', 'SE']: 
                    break
                if res in ['GS', 'GE'] and rt_steps is not None:
                    rt_ms = rt_steps * STEP_SIZE_MS 
                    all_sim_rts.append({'go_position': current_pos, 'rt': rt_ms, 'source': 'Simulated', 'stop_type': stop_type})
                    current_pos += 1
                    if current_pos > MAX_POS:
                        break
                        
    return pd.DataFrame(all_sim_rts)


def plot_archetypes(target_subjs, titles_prefix, df_beh, df_post, img_out_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    sns.set_theme(style="ticks")
    
    for i, subj in enumerate(target_subjs):
        ax = axes[i]
        
        # 加载真实数据并映射 stop_type
        real_data = df_beh[(df_beh['subject_id'] == subj) & (df_beh['go_position'] >= MIN_POS) & (df_beh['go_position'] <= MAX_POS)].copy()
        real_data['source'] = 'Real Behavior'
        if 'prev_stop_acc' in real_data.columns:
            real_data['stop_type'] = real_data['prev_stop_acc'].map({1: 'SS', 0: 'SE'})
        
        # 运行模拟数据
        true_sequence = load_true_sequence(subj)
        subj_params = get_subject_params(subj, df_post)
        sim_data = run_simulation(subj_params, true_sequence)
        
        combined_data = pd.concat([real_data[['go_position', 'rt', 'source', 'stop_type']], sim_data])
        
        if not combined_data.empty:
            if i < 3:
                # 前三个图：只画 All Trials。显式使用 marker='o' 强制画点
                sns.lineplot(data=combined_data, x='go_position', y='rt', hue='source', 
                             marker='o', dashes=False, errorbar=('ci', 95), 
                             ax=ax, linewidth=2.5, palette=['black', '#3498db'])
            else:
                # 第四个图 (W_err)：区分 SS 和 SE，一虚一实
                combined_werr = combined_data.dropna(subset=['stop_type']).copy()
                combined_werr['condition'] = combined_werr['stop_type'].apply(lambda x: f"Post-{x}")
                
                # 强制两种 condition 都使用圆点 markers=['o', 'o']
                sns.lineplot(data=combined_werr, x='go_position', y='rt', hue='source', style='condition',
                             markers=['o', 'o'], 
                             dashes={'Post-SE': '', 'Post-SS': (4, 3)}, # SE 实线，SS 虚线
                             errorbar=('ci', 95), 
                             ax=ax, linewidth=2.5, palette=['black', '#3498db'])

        # 设置参数文本
        p_str = (f"$\\alpha$={subj_params['alpha']:.2f}, $\\gamma$={subj_params['gamma']:.2f}, "
                 f"$w_{{err}}$={subj_params['w_err']:.2f}")
        
        # 对于第四个图，在标题上标明已拆分
        title_suffix = " (Post-SE vs SS)" if i == 3 else ""
        ax.set_title(f"[{titles_prefix[i]}]{title_suffix} {subj}\n{p_str}", fontweight='bold', fontsize=12)
        
        ax.set_xlabel('Go Trial Position (0 = Baseline)')
        ax.set_ylabel('Raw Reaction Time (ms)')
        
        # 统一 Y 轴比例
        ax.set_ylim(0, 1000)
        
        # 画出 Stop Divider
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, zorder=0)
        ax.set_xticks(range(MIN_POS, MAX_POS + 1, 2))
        
        # 整理 Legend
        if ax.get_legend() is not None:
            if i < 3:
                ax.legend(title='')
            else:
                # 第四个图的 legend 稍微移一下防止遮挡线
                ax.legend(title='', loc='upper right', fontsize=9)

    sns.despine()
    plt.tight_layout()
    plt.savefig(img_out_path, dpi=300)
    print(f">>> Saved {img_out_path}")


def main():
    print(">>> Loading Data & Calculating Archetypes...")
    df_beh = pd.read_csv(DATA_FILE).dropna(subset=['rt'])
    df_post = pd.read_csv(POSTERIOR_FILE)
    
    params_wide = df_post.pivot(index='subject_id', columns='index', values='50%').reset_index()
    for p in ['alpha', 'gamma', 'w_err']:
        params_wide[f'{p}_rank'] = params_wide[p].rank(pct=True)
        
    # --- 组合 1：Baseline All Low vs Pure High ---
    params_wide['score_all_low'] = -params_wide['alpha_rank'] - params_wide['gamma_rank'] - params_wide['w_err_rank']
    params_wide['score_high_alpha'] = params_wide['alpha_rank'] - params_wide['gamma_rank'] - params_wide['w_err_rank']
    params_wide['score_high_gamma'] = -params_wide['alpha_rank'] + params_wide['gamma_rank'] - params_wide['w_err_rank']
    params_wide['score_high_werr'] = -params_wide['alpha_rank'] - params_wide['gamma_rank'] + params_wide['w_err_rank']
    
    subjs_high = [
        params_wide.loc[params_wide['score_all_low'].idxmax(), 'subject_id'],
        params_wide.loc[params_wide['score_high_alpha'].idxmax(), 'subject_id'],
        params_wide.loc[params_wide['score_high_gamma'].idxmax(), 'subject_id'],
        params_wide.loc[params_wide['score_high_werr'].idxmax(), 'subject_id']
    ]
    titles_high = [
        r"Baseline (All Low)", 
        r"Pure High $\alpha$ (Low $\gamma, w_{err}$)", 
        r"Pure High $\gamma$ (Low $\alpha, w_{err}$)", 
        r"Pure High $w_{err}$ (Low $\alpha, \gamma$)"
    ]
    
    print("\n>>> Generating Plot 1: Pure High Archetypes...")
    plot_archetypes(subjs_high, titles_high, df_beh, df_post, IMG_HIGH)

    # --- 组合 2：Baseline All High vs Pure Low ---
    params_wide['score_all_high'] = params_wide['alpha_rank'] + params_wide['gamma_rank'] + params_wide['w_err_rank']
    params_wide['score_low_alpha'] = -params_wide['alpha_rank'] + params_wide['gamma_rank'] + params_wide['w_err_rank']
    params_wide['score_low_gamma'] = params_wide['alpha_rank'] - params_wide['gamma_rank'] + params_wide['w_err_rank']
    params_wide['score_low_werr'] = params_wide['alpha_rank'] + params_wide['gamma_rank'] - params_wide['w_err_rank']
    
    subjs_low = [
        params_wide.loc[params_wide['score_all_high'].idxmax(), 'subject_id'],
        params_wide.loc[params_wide['score_low_alpha'].idxmax(), 'subject_id'],
        params_wide.loc[params_wide['score_low_gamma'].idxmax(), 'subject_id'],
        params_wide.loc[params_wide['score_low_werr'].idxmax(), 'subject_id']
    ]
    titles_low = [
        r"Baseline (All High)", 
        r"Pure Low $\alpha$ (High $\gamma, w_{err}$)", 
        r"Pure Low $\gamma$ (High $\alpha, w_{err}$)", 
        r"Pure Low $w_{err}$ (High $\alpha, \gamma$)"
    ]
    
    print("\n>>> Generating Plot 2: Pure Low Archetypes...")
    plot_archetypes(subjs_low, titles_low, df_beh, df_post, IMG_LOW)
    
    print("\n>>> All analysis complete.")

if __name__ == "__main__":
    main()