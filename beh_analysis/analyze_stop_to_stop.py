import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import zipfile
import warnings

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
LIST_FILE = BASE_DIR / 'data' / 'clinical_behavior.csv'
DATA_ROOT = Path('/Users/w/Desktop/data/sst_valid_base/')

OUTPUT_CSV = BASE_DIR / 'data' / 'stop_to_stop_transitions.csv'
OUTPUT_IMG = BASE_DIR / 'outputs' / 'sequential_stop.png'

def extract_data(file_path: Path, original_fname: str):
    try:
        use_cols = ['sst_expcon', 'sst_inhibitacc', 'sst_ssd_dur']
        
        if file_path.suffix.lower() == '.zip':
            csv_name = original_fname.replace('.zip', '')
            internal_path = f"SST/baseline_year_1_arm_1/{csv_name}"
            
            with zipfile.ZipFile(file_path, 'r') as z:
                if internal_path in z.namelist():
                    with z.open(internal_path) as f:
                        df = pd.read_csv(f, usecols=use_cols)
                else:
                    csv_files = [name for name in z.namelist() if name.endswith('.csv')]
                    if not csv_files: return None, None, None
                    with z.open(csv_files[0]) as f:
                        df = pd.read_csv(f, usecols=use_cols)
        else:
            df = pd.read_csv(file_path, usecols=use_cols)
            
        if df is None or df.empty:
            return None, None, None
            
        is_go = df['sst_expcon'].astype(str).str.strip().str.lower() == 'gotrial'
        is_go = is_go.to_numpy()
        
        stop_accs = pd.to_numeric(df['sst_inhibitacc'], errors='coerce').to_numpy()
        ssds = pd.to_numeric(df['sst_ssd_dur'], errors='coerce').to_numpy()
        
        return is_go, stop_accs, ssds
    except Exception:
        return None, None, None

def process_stop_transitions(is_go, stop_accs, ssds, subject_id, block):
    stop_indices = np.where(~is_go)[0]
    transitions = []
    
    for i in range(1, len(stop_indices)):
        prev_idx = stop_indices[i-1]
        curr_idx = stop_indices[i]
        
        intervening_goes = curr_idx - prev_idx - 1
        
        prev_acc = stop_accs[prev_idx]
        prev_ssd = ssds[prev_idx]
        curr_acc = stop_accs[curr_idx]
        curr_ssd = ssds[curr_idx] # EXPLICITLY EXTRACT CURRENT SSD
        
        if pd.notna(prev_acc) and pd.notna(curr_acc) and pd.notna(prev_ssd) and pd.notna(curr_ssd):
            transitions.append({
                'subject_id': subject_id,
                'block': block,
                'intervening_goes': int(intervening_goes),
                'prev_stop_acc': int(prev_acc),
                'prev_stop_ssd': int(round(prev_ssd)),
                'curr_stop_acc': int(curr_acc),
                'curr_stop_ssd': int(round(curr_ssd))
            })
            
    return transitions

def main():
    print(">>> Scanning subjects for Stop-to-Stop transitions...")
    
    if not LIST_FILE.exists():
        print(f"Error: Could not find {LIST_FILE}")
        return
        
    df_list = pd.read_csv(LIST_FILE)
    file_list = df_list['filename'].tolist()
    
    all_transitions = []
    
    for i, fname in enumerate(file_list):
        full_path = DATA_ROOT / fname
        if not full_path.exists():
            clean_fname = fname.replace('.zip', '')
            extracted_path = DATA_ROOT / 'SST' / 'baseline_year_1_arm_1' / clean_fname
            if extracted_path.exists(): full_path = extracted_path
            else: continue
                
        is_go, stop_accs, ssds = extract_data(full_path, fname)
        
        if is_go is not None and len(is_go) == 360:
            subject_id = fname.replace('.zip', '').split('_baseline_')[0].replace('NDAR_', '')
            
            trans_b1 = process_stop_transitions(is_go[:180], stop_accs[:180], ssds[:180], subject_id, 1)
            trans_b2 = process_stop_transitions(is_go[180:], stop_accs[180:], ssds[180:], subject_id, 2)
            
            all_transitions.extend(trans_b1)
            all_transitions.extend(trans_b2)
            
        if (i + 1) % 500 == 0: print(f"Processed {i + 1}/{len(file_list)}...")

    df_trans = pd.DataFrame(all_transitions)
    
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_trans.to_csv(OUTPUT_CSV, index=False)
    print(f"\n>>> Saved transitions data to {OUTPUT_CSV}")

    # ================= VISUALIZATION =================
    print(">>> Generating Sequential Stop analysis plots...")
    
    df_trans['prev_outcome'] = df_trans['prev_stop_acc'].map({1: 'Prev Stop Success (SS)', 0: 'Prev Stop Error (SE)'})
    
    # 1. Controlled Main Effect (Grouped by CURRENT SSD)
    subj_curr_ssd = df_trans.groupby(['subject_id', 'prev_outcome', 'curr_stop_ssd'])['curr_stop_acc'].mean().reset_index()
    
    # 2. Distance Effect (Filter strictly from 1 to 20 intervening goes)
    df_dist_filtered = df_trans[(df_trans['intervening_goes'] >= 1) & (df_trans['intervening_goes'] <= 20)].copy()
    subj_dist = df_dist_filtered.groupby(['subject_id', 'prev_outcome', 'intervening_goes'])['curr_stop_acc'].mean().reset_index()
    
    # 3. Previous SSD Effect (Error attribution)
    subj_prev_ssd = df_trans.groupby(['subject_id', 'prev_outcome', 'prev_stop_ssd'])['curr_stop_acc'].mean().reset_index()

    sns.set_theme(style="ticks")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    pal = {'Prev Stop Success (SS)': '#2ecc71', 'Prev Stop Error (SE)': '#e74c3c'}

    # [Plot 1] Apples-to-Apples Comparison: Accuracy across CURRENT SSD
    sns.lineplot(
        data=subj_curr_ssd, x='curr_stop_ssd', y='curr_stop_acc', hue='prev_outcome',
        palette=pal, marker='o', errorbar=('ci', 95), ax=axes[0]
    )
    axes[0].set_title('Accuracy controlled by Current Task Difficulty', fontweight='bold')
    axes[0].set_xlabel('Current Stop Signal Delay (ms)')
    axes[0].set_ylabel('Mean Current Stop Accuracy (0 to 1)')
    axes[0].set_ylim(0, 1.05)

    # [Plot 2] Distance Effect (1 to 20 trials)
    sns.lineplot(
        data=subj_dist, x='intervening_goes', y='curr_stop_acc', hue='prev_outcome',
        palette=pal, marker='o', errorbar=('ci', 95), ax=axes[1]
    )
    axes[1].set_title('Decay of Sequential State (Distance)', fontweight='bold')
    axes[1].set_xlabel('Intervening Go Trials (1 to 20)')
    axes[1].set_ylabel('Mean Current Stop Accuracy')
    axes[1].set_xticks(range(1, 21, 2)) 
    axes[1].set_xlim(1, 20)
    axes[1].set_ylim(0, 1.05)

    # [Plot 3] Error Attribution: Accuracy across PREVIOUS SSD
    sns.lineplot(
        data=subj_prev_ssd, x='prev_stop_ssd', y='curr_stop_acc', hue='prev_outcome',
        palette=pal, marker='o', errorbar=('ci', 95), ax=axes[2]
    )
    axes[2].set_title('Impact of Previous Objective Difficulty', fontweight='bold')
    axes[2].set_xlabel('Previous Stop Signal Delay (ms)')
    axes[2].set_ylabel('Mean Current Stop Accuracy')
    axes[2].set_ylim(0, 1.05)

    sns.despine()
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300)
    print(f">>> Analysis complete! Plot saved to: {OUTPUT_IMG}")

if __name__ == "__main__":
    main()