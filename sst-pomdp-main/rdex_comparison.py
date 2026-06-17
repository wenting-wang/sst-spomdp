import sys
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 0. Configuration & Paths
# ==========================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(PROJECT_ROOT)) 

from core.models import POMDP
from core import simulation

# Import your newly saved RDEX class
from rdex import RDEX

# Using M6.3 Posterior Parameters
PARAMS_CSV = Path('/Users/w/sst-hdbm-mac/sst-pomdp-main/data/params_posteriors_6p_v3.csv')
RAW_DATA_DIR = Path('/Users/w/Desktop/data/sst_valid_base') 

COLOR_OBS = '#2c3e50'
COLOR_RDEX = '#e74c3c'
COLOR_POMDP = '#3498db'

# ==========================================
# 1. Data Generation & Loading
# ==========================================
def generate_pomdp_data(n_subjects=10, sessions_per_sub=3):
    print(f"Loading POMDP M6.3 params and sampling {n_subjects} subjects...")
    df_params = pd.read_csv(PARAMS_CSV)
    unique_subs = df_params['subject_id'].unique()
    sampled_subs = np.random.choice(unique_subs, n_subjects, replace=False)
    
    all_trials = []
    for sub in sampled_subs:
        sub_df = df_params[df_params['subject_id'] == sub]
        p_dict = sub_df.set_index('index')['mean'].to_dict()
        model = POMDP(**p_dict)
        model.value_iteration_tensor()
        
        for _ in range(sessions_per_sub):
            session_outcomes = simulation.simu_task(model, verbose=False)
            all_trials.extend(session_outcomes)
            
    # Explicitly mapping model outputs to steps, then multiplying by 25ms
    df = pd.DataFrame(all_trials, columns=['result', 'rt_steps', 'ssd_steps', 'is_correct'])
    df['rt_ms'] = df['rt_steps'] * 25.0
    df['ssd_ms'] = df['ssd_steps'] * 25.0 
    df['model'] = 'POMDP'
    
    return df, sampled_subs

def generate_rdex_data(n_sessions=30):
    print(f"Simulating {n_sessions} sessions for RDEX group average...")
    model = RDEX()
    all_trials = []
    for _ in range(n_sessions):
        all_trials.extend(model.simu_task())
        
    # Mapping RDEX outputs to steps as well
    df = pd.DataFrame(all_trials, columns=['result', 'rt_ms', 'ssd_ms', 'is_correct'])
    df['model'] = 'RDEX'
    return df

def extract_empirical_data(sid, raw_data_dir):
    file_pattern = os.path.join(raw_data_dir, f"{sid}*.csv*")
    matched_files = glob.glob(file_pattern)
    
    if not matched_files:
        print(f"Warning: Could not find raw file for subject {sid}")
        return None
        
    target_file = matched_files[0]
    print(f"   Extracting empirical data for {sid}...")
    df_raw = pd.read_csv(target_file, low_memory=False)
    
    obs_rows = []
    
    for _, row in df_raw.iterrows():
        expcon = str(row.get('sst_expcon', ''))
        if expcon not in ['GoTrial', 'VariableStopTrial']:
            continue
            
        ssd_ms_raw = row.get('sst_ssd_dur', np.nan)
        
        rt_ms_raw = row.get('sst_primaryrt', np.nan)
        if pd.isna(rt_ms_raw) and 'sst_go_rt' in df_raw.columns:
            rt_ms_raw = row.get('sst_go_rt', np.nan)
            
        is_correct = row.get('sst_choiceacc', np.nan)
        is_sst_go_resp = row.get('sst_go_resp', np.nan)
        
        if expcon == 'GoTrial':
            if pd.isna(is_sst_go_resp):
                result = 'GM'
            else:
                result = 'GS' if is_correct == 1.0 else 'GE'
        else:
            if row.get('sst_inhibitacc') == 1.0:
                result = 'SS'
            else:
                result = 'SE'
                        
        obs_rows.append({
            'result': result, 
            'rt_ms': rt_ms_raw, 
            'ssd_ms': ssd_ms_raw, 
            'is_correct': is_correct
        })
        
    return pd.DataFrame(obs_rows)

def load_observed_data(sampled_subs):
    all_obs = []
    for sid in sampled_subs:
        df_sub = extract_empirical_data(sid, RAW_DATA_DIR)
        if df_sub is not None and not df_sub.empty:
            all_obs.append(df_sub)
            
    if all_obs:
        df_obs = pd.concat(all_obs, ignore_index=True)
        df_obs['model'] = 'Observed'
        return df_obs
    return None

# ==========================================
# 2. Plotting Functions
# ==========================================
def clean_spines(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def plot_comparison(df_pomdp, df_rdex, df_obs=None):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    datasets = [('POMDP', df_pomdp, COLOR_POMDP), ('RDEX', df_rdex, COLOR_RDEX)]
    if df_obs is not None:
        datasets.insert(0, ('Observed', df_obs, COLOR_OBS))
        
    # Plot 1: Inhibition Function
    ax = axes[0]
    for name, df, color in datasets:
        df_stop = df[df['result'].isin(['SS', 'SE'])].copy()
        df_stop['is_se'] = (df_stop['result'] == 'SE').astype(int)
        p_respond = df_stop.groupby('ssd_ms')['is_se'].mean()
        # Filter sparse bins for cleaner plots
        counts = df_stop.groupby('ssd_ms').size()
        p_respond = p_respond[counts > 5]
        ax.plot(p_respond.index, p_respond.values, marker='o', color=color, label=name, lw=2)
    ax.set_title("Inhibition Function")
    ax.set_xlabel("SSD (ms)")
    ax.set_ylabel("P(Signal Respond)")
    ax.legend()
    clean_spines(ax)

    # Plot 2: Stop Error RT across SSD
    ax = axes[1]
    for name, df, color in datasets:
        df_se = df[df['result'] == 'SE']
        se_rt = df_se.groupby('ssd_ms')['rt_ms'].mean()
        counts = df_se.groupby('ssd_ms').size()
        se_rt = se_rt[counts > 5] 
        ax.plot(se_rt.index, se_rt.values, marker='s', linestyle='--', color=color, lw=2)
    ax.set_title("Stop Error RT across SSD")
    ax.set_xlabel("SSD (ms)")
    ax.set_ylabel("Mean RT (ms)")
    clean_spines(ax)

    # Plot 3: Choice Accuracy on Signal-Respond Trials
    ax = axes[2]
    for name, df, color in datasets:
        df_se = df[df['result'] == 'SE']
        acc = df_se.groupby('ssd_ms')['is_correct'].mean()
        counts = df_se.groupby('ssd_ms').size()
        acc = acc[counts > 5]
        ax.plot(acc.index, acc.values, marker='^', color=color, lw=2)
    ax.set_title("Choice Accuracy on SE Trials")
    ax.set_xlabel("SSD (ms)")
    ax.set_ylabel("P(Correct Choice | Respond)")
    clean_spines(ax)

    # Plot 4: RT Distributions
    ax = axes[3]
    for name, df, color in datasets:
        sns.kdeplot(data=df[df['result'] == 'GS'], x='rt_ms', color=color, label=f"{name} Go", ax=ax, lw=2)
        sns.kdeplot(data=df[df['result'] == 'SE'], x='rt_ms', color=color, linestyle='--', ax=ax, lw=1.5)
    ax.set_title("RT Distributions (Solid=Go, Dash=SE)")
    ax.set_xlabel("RT (ms)")
    ax.set_ylabel("Density")
    clean_spines(ax)

    # Plot 5: SSD Tracking Distribution
    ax = axes[4]
    for name, df, color in datasets:
        sns.kdeplot(data=df[df['result'].isin(['SS', 'SE'])], x='ssd_ms', color=color, ax=ax, lw=2)
    ax.set_title("SSD Distribution (Staircase)")
    ax.set_xlabel("SSD (ms)")
    ax.set_ylabel("Density")
    clean_spines(ax)

    # Plot 6: Global Trial Metrics
    ax = axes[5]
    metrics = []
    for name, df, color in datasets:
        go_trials = df[df['result'].isin(['GS', 'GE', 'GM'])]
        stop_trials = df[df['result'].isin(['SS', 'SE'])]
        
        go_acc = (go_trials['result'] == 'GS').mean() if len(go_trials) > 0 else np.nan
        omission_rate = (go_trials['result'] == 'GM').mean() if len(go_trials) > 0 else np.nan
        stop_acc = (stop_trials['result'] == 'SS').mean() if len(stop_trials) > 0 else np.nan
        
        metrics.append({'Model': name, 'Metric': 'Go Acc', 'Value': go_acc})
        metrics.append({'Model': name, 'Metric': 'Omission', 'Value': omission_rate})
        metrics.append({'Model': name, 'Metric': 'Stop Acc', 'Value': stop_acc})
        
    df_metrics = pd.DataFrame(metrics)
    sns.barplot(data=df_metrics, x='Metric', y='Value', hue='Model', palette=[c for _, _, c in datasets], ax=ax)
    ax.set_title("Global Task Metrics")
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.05)
    clean_spines(ax)

    plt.tight_layout()
    plt.savefig('rdex_comparison.png', dpi=300)
    print("Success: Plot saved as 'rdex_comparison.png'")

# ==========================================
# Main Execution
# ==========================================
if __name__ == '__main__':
    df_pomdp, sampled_subs = generate_pomdp_data(n_subjects=10, sessions_per_sub=3)
    df_rdex = generate_rdex_data(n_sessions=30)
    
    print(f"\nMatching observed data for {len(sampled_subs)} POMDP sampled subjects...")
    df_obs = load_observed_data(sampled_subs)
    
    print("\nGenerating comparative plots...")
    plot_comparison(df_pomdp, df_rdex, df_obs)