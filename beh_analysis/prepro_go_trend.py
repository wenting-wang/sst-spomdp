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

# Request 4: Generate two separate output tables
OUTPUT_FILE_DETAILED = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_FILE_SUMMARY = BASE_DIR / 'data' / 'subject_go_runs_summary.csv'

def extract_go_runs(is_go_array, rt_array, acc_array):
    """
    Extracts consecutive go trials (runs) after a stop trial.
    Returns a list of dictionaries containing the length, RTs, and Accuracies for each run.
    """
    runs = []
    current_run_rts = []
    current_run_accs = []
    seen_first_stop = False 
    
    for go_flag, rt, acc in zip(is_go_array, rt_array, acc_array):
        if not go_flag: 
            seen_first_stop = True
            if current_run_rts: 
                runs.append({
                    'run_length': len(current_run_rts),
                    # Request 2: Cast numpy floats to native Python floats to avoid 'np.float64()' in output
                    'rts': [float(x) for x in current_run_rts],
                    'accs': [float(x) for x in current_run_accs]
                })
                current_run_rts = []
                current_run_accs = []
        else: 
            if seen_first_stop:
                current_run_rts.append(rt)
                current_run_accs.append(acc)
                
    if current_run_rts:
        runs.append({
            'run_length': len(current_run_rts),
            'rts': [float(x) for x in current_run_rts],
            'accs': [float(x) for x in current_run_accs]
        })
        
    return runs

def extract_data(file_path: Path, original_fname: str):
    """
    Loads raw CSV data directly from a ZIP archive or a CSV file.
    Converts target columns to NumPy arrays.
    """
    try:
        df = None
        if file_path.suffix.lower() == '.zip':
            csv_name = original_fname.replace('.zip', '')
            internal_path = f"SST/baseline_year_1_arm_1/{csv_name}"
            
            with zipfile.ZipFile(file_path, 'r') as z:
                if internal_path in z.namelist():
                    with z.open(internal_path) as f:
                        df = pd.read_csv(f, usecols=['sst_expcon', 'sst_primaryrt', 'sst_choiceacc'])
                else:
                    csv_files = [name for name in z.namelist() if name.endswith('.csv')]
                    if not csv_files:
                        return None, None, None
                    with z.open(csv_files[0]) as f:
                        df = pd.read_csv(f, usecols=['sst_expcon', 'sst_primaryrt', 'sst_choiceacc'])
        else:
            df = pd.read_csv(file_path, usecols=['sst_expcon', 'sst_primaryrt', 'sst_choiceacc'])
            
        if df is None or df.empty:
            return None, None, None
            
        is_go = df['sst_expcon'].astype(str).str.strip().str.lower() == 'gotrial'
        is_go = is_go.to_numpy()
        
        rts = pd.to_numeric(df['sst_primaryrt'], errors='coerce').to_numpy()
        accs = pd.to_numeric(df['sst_choiceacc'], errors='coerce').to_numpy()
        
        return is_go, rts, accs
    except Exception as e:
        return None, None, None

def main():
    print(">>> Scanning subjects to calculate go run statistics...")
    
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
                
        is_go, rts, accs = extract_data(full_path, fname)
        
        if is_go is not None and len(is_go) == 360:
            # Request 1: Extract pure Subject ID (e.g., 'INV003RTV85')
            subject_id = fname.replace('.zip', '').split('_baseline_')[0].replace('NDAR_', '')
            
            is_go_b1, rts_b1, accs_b1 = is_go[:180], rts[:180], accs[:180]
            is_go_b2, rts_b2, accs_b2 = is_go[180:], rts[180:], accs[180:]
            
            runs_b1 = extract_go_runs(is_go_b1, rts_b1, accs_b1)
            runs_b2 = extract_go_runs(is_go_b2, rts_b2, accs_b2)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                
                # Iterate through blocks and runs to populate both tables
                for block_idx, runs in enumerate([runs_b1, runs_b2], start=1):
                    for run_idx, run in enumerate(runs, start=1):
                        
                        # --- Table 2: SUMMARY (Mean values only) ---
                        mean_rt = np.nanmean(run['rts']) if run['rts'] else np.nan
                        mean_acc = np.nanmean(run['accs']) if run['accs'] else np.nan
                        
                        summary_results.append({
                            'subject_id': subject_id,
                            'block': block_idx,
                            'run_index': run_idx,
                            'run_length_sum': run['run_length'],
                            'mean_rt': int(round(mean_rt)) if pd.notna(mean_rt) else "",
                            'mean_acc': mean_acc
                        })
                        
                        # --- Table 1: DETAILED (Individual Go trial positions) ---
                        # Request 3: Record 'go_position' (1st go, 2nd go, etc.) and individual RT/ACC
                        for pos_idx, (rt, acc) in enumerate(zip(run['rts'], run['accs']), start=1):
                            detailed_results.append({
                                'subject_id': subject_id,
                                'block': block_idx,
                                'run_index': run_idx,
                                'go_position': pos_idx,
                                'rt': int(rt) if pd.notna(rt) else "",
                                'acc': int(acc) if pd.notna(acc) else ""
                            })

        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1}/{len(file_list)}...")

    # Save Detailed Table
    df_detailed = pd.DataFrame(detailed_results)
    if not df_detailed.empty:
        OUTPUT_FILE_DETAILED.parent.mkdir(parents=True, exist_ok=True)
        df_detailed.to_csv(OUTPUT_FILE_DETAILED, index=False)
        print(f"\n>>> Done! Saved detailed trial stats to {OUTPUT_FILE_DETAILED}")
        
    # Save Summary Table
    df_summary = pd.DataFrame(summary_results)
    if not df_summary.empty:
        OUTPUT_FILE_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        df_summary.to_csv(OUTPUT_FILE_SUMMARY, index=False)
        print(f">>> Done! Saved summary run stats to {OUTPUT_FILE_SUMMARY}")

if __name__ == "__main__":
    main()