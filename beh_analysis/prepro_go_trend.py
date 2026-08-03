import sys
import pandas as pd
import numpy as np
from pathlib import Path
import zipfile
import warnings

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
LIST_FILE = BASE_DIR / 'data' / 'clinical_behavior.csv'
DATA_ROOT = Path('/Users/w/Desktop/data/sst_valid_base/')

OUTPUT_FILE_DETAILED = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_FILE_SUMMARY = BASE_DIR / 'data' / 'subject_go_runs_summary.csv'

def extract_go_runs(is_go_array, rt_array, acc_array, stop_acc_array, ssd_array):
    """
    Extracts consecutive go trials (runs) after a stop trial.
    Records the accuracy (1=SS, 0=SE) and the SSD of the preceding Stop trial.
    """
    runs = []
    current_run_rts = []
    current_run_accs = []
    seen_first_stop = False 
    
    last_go_rt = np.nan
    last_go_acc = np.nan
    current_pos0_rt = np.nan
    current_pos0_acc = np.nan
    
    current_prev_stop_acc = np.nan
    current_prev_stop_ssd = np.nan
    
    for go_flag, rt, acc, stop_acc, ssd in zip(is_go_array, rt_array, acc_array, stop_acc_array, ssd_array):
        if not go_flag: # It's a Stop trial
            seen_first_stop = True
            if current_run_rts: 
                runs.append({
                    'run_length': len(current_run_rts),
                    'rts': [float(x) for x in current_run_rts],
                    'accs': [float(x) for x in current_run_accs],
                    'pos0_rt': float(current_pos0_rt) if pd.notna(current_pos0_rt) else np.nan,
                    'pos0_acc': float(current_pos0_acc) if pd.notna(current_pos0_acc) else np.nan,
                    'prev_stop_acc': float(current_prev_stop_acc) if pd.notna(current_prev_stop_acc) else np.nan,
                    'prev_stop_ssd': float(current_prev_stop_ssd) if pd.notna(current_prev_stop_ssd) else np.nan
                })
                current_run_rts = []
                current_run_accs = []
            
            current_pos0_rt = last_go_rt
            current_pos0_acc = last_go_acc
            
            # Update the Stop parameters that triggered this upcoming run
            if pd.notna(stop_acc):
                current_prev_stop_acc = stop_acc
            if pd.notna(ssd):
                current_prev_stop_ssd = ssd
            
        else: # It's a Go trial
            if seen_first_stop:
                current_run_rts.append(rt)
                current_run_accs.append(acc)
                
            last_go_rt = rt
            last_go_acc = acc
                
    if current_run_rts:
        runs.append({
            'run_length': len(current_run_rts),
            'rts': [float(x) for x in current_run_rts],
            'accs': [float(x) for x in current_run_accs],
            'pos0_rt': float(current_pos0_rt) if pd.notna(current_pos0_rt) else np.nan,
            'pos0_acc': float(current_pos0_acc) if pd.notna(current_pos0_acc) else np.nan,
            'prev_stop_acc': float(current_prev_stop_acc) if pd.notna(current_prev_stop_acc) else np.nan,
            'prev_stop_ssd': float(current_prev_stop_ssd) if pd.notna(current_prev_stop_ssd) else np.nan
        })
        
    return runs

def extract_data(file_path: Path, original_fname: str):
    """
    Loads raw CSV data directly from a ZIP archive or a CSV file.
    """
    try:
        df = None
        # Added 'sst_ssd_dur' to use_cols
        use_cols = ['sst_expcon', 'sst_primaryrt', 'sst_choiceacc', 'sst_inhibitacc', 'sst_ssd_dur']
        
        if file_path.suffix.lower() == '.zip':
            csv_name = original_fname.replace('.zip', '')
            internal_path = f"SST/baseline_year_1_arm_1/{csv_name}"
            
            with zipfile.ZipFile(file_path, 'r') as z:
                if internal_path in z.namelist():
                    with z.open(internal_path) as f:
                        df = pd.read_csv(f, usecols=use_cols)
                else:
                    csv_files = [name for name in z.namelist() if name.endswith('.csv')]
                    if not csv_files: return None, None, None, None, None
                    with z.open(csv_files[0]) as f:
                        df = pd.read_csv(f, usecols=use_cols)
        else:
            df = pd.read_csv(file_path, usecols=use_cols)
            
        if df is None or df.empty:
            return None, None, None, None, None
            
        is_go = df['sst_expcon'].astype(str).str.strip().str.lower() == 'gotrial'
        is_go = is_go.to_numpy()
        
        rts = pd.to_numeric(df['sst_primaryrt'], errors='coerce').to_numpy()
        accs = pd.to_numeric(df['sst_choiceacc'], errors='coerce').to_numpy()
        stop_accs = pd.to_numeric(df['sst_inhibitacc'], errors='coerce').to_numpy()
        ssds = pd.to_numeric(df['sst_ssd_dur'], errors='coerce').to_numpy()
        
        return is_go, rts, accs, stop_accs, ssds
    except Exception as e:
        return None, None, None, None, None

def main():
    print(">>> Scanning subjects to calculate go runs...")
    
    if not LIST_FILE.exists():
        print(f"Error: Could not find {LIST_FILE}")
        return
        
    df_list = pd.read_csv(LIST_FILE)
    if 'filename' not in df_list.columns:
        print("Error: 'filename' column not found in clinical_behavior.csv")
        return
        
    file_list = df_list['filename'].tolist()
    
    detailed_results = []
    summary_results = []
    
    for i, fname in enumerate(file_list):
        full_path = DATA_ROOT / fname
        
        if not full_path.exists():
            clean_fname = fname.replace('.zip', '')
            extracted_path = DATA_ROOT / 'SST' / 'baseline_year_1_arm_1' / clean_fname
            if extracted_path.exists():
                full_path = extracted_path
            else:
                continue
                
        is_go, rts, accs, stop_accs, ssds = extract_data(full_path, fname)
        
        if is_go is not None and len(is_go) == 360:
            subject_id = fname.replace('.zip', '').split('_baseline_')[0].replace('NDAR_', '')
            
            # Split Blocks
            is_go_b1, rts_b1, accs_b1, stop_accs_b1, ssds_b1 = is_go[:180], rts[:180], accs[:180], stop_accs[:180], ssds[:180]
            is_go_b2, rts_b2, accs_b2, stop_accs_b2, ssds_b2 = is_go[180:], rts[180:], accs[180:], stop_accs[180:], ssds[180:]
            
            runs_b1 = extract_go_runs(is_go_b1, rts_b1, accs_b1, stop_accs_b1, ssds_b1)
            runs_b2 = extract_go_runs(is_go_b2, rts_b2, accs_b2, stop_accs_b2, ssds_b2)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                
                for block_idx, runs in enumerate([runs_b1, runs_b2], start=1):
                    for run_idx, run in enumerate(runs, start=1):
                        
                        mean_rt = np.nanmean(run['rts']) if run['rts'] else np.nan
                        mean_acc = np.nanmean(run['accs']) if run['accs'] else np.nan
                        prev_stop_acc = run['prev_stop_acc']
                        prev_stop_ssd = run['prev_stop_ssd']
                        
                        summary_results.append({
                            'subject_id': subject_id,
                            'block': block_idx,
                            'run_index': run_idx,
                            'run_length_sum': run['run_length'],
                            'prev_stop_acc': int(prev_stop_acc) if pd.notna(prev_stop_acc) else "",
                            'prev_stop_ssd': int(round(prev_stop_ssd)) if pd.notna(prev_stop_ssd) else "",
                            'mean_rt': int(round(mean_rt)) if pd.notna(mean_rt) else "",
                            'mean_acc': mean_acc
                        })
                        
                        detailed_results.append({
                            'subject_id': subject_id,
                            'block': block_idx,
                            'run_index': run_idx,
                            'prev_stop_acc': int(prev_stop_acc) if pd.notna(prev_stop_acc) else "",
                            'prev_stop_ssd': int(round(prev_stop_ssd)) if pd.notna(prev_stop_ssd) else "",
                            'go_position': 0,
                            'rt': int(round(run['pos0_rt'])) if pd.notna(run['pos0_rt']) else "",
                            'go_acc': int(run['pos0_acc']) if pd.notna(run['pos0_acc']) else ""
                        })
                        
                        for pos_idx, (rt, acc) in enumerate(zip(run['rts'], run['accs']), start=1):
                            detailed_results.append({
                                'subject_id': subject_id,
                                'block': block_idx,
                                'run_index': run_idx,
                                'prev_stop_acc': int(prev_stop_acc) if pd.notna(prev_stop_acc) else "",
                                'prev_stop_ssd': int(round(prev_stop_ssd)) if pd.notna(prev_stop_ssd) else "",
                                'go_position': pos_idx,
                                'rt': int(round(rt)) if pd.notna(rt) else "",
                                'go_acc': int(acc) if pd.notna(acc) else ""
                            })

        if (i + 1) % 500 == 0: print(f"Processed {i + 1}/{len(file_list)}...")

    df_detailed = pd.DataFrame(detailed_results)
    if not df_detailed.empty:
        OUTPUT_FILE_DETAILED.parent.mkdir(parents=True, exist_ok=True)
        df_detailed.to_csv(OUTPUT_FILE_DETAILED, index=False)
        print(f"\n>>> Done! Saved detailed stats to {OUTPUT_FILE_DETAILED}")
        
    df_summary = pd.DataFrame(summary_results)
    if not df_summary.empty:
        OUTPUT_FILE_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        df_summary.to_csv(OUTPUT_FILE_SUMMARY, index=False)
        print(f">>> Done! Saved summary stats to {OUTPUT_FILE_SUMMARY}")

if __name__ == "__main__":
    main()