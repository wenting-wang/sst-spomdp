import sys
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import re

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
LIST_FILE = BASE_DIR / 'data' / 'clinical_behavior.csv'

# Set to the directory containing the independent subject CSVs generated previously
DATA_ROOT = Path('/Users/w/Desktop/data/sst_valid_base_detrend/')

OUTPUT_FILE_DETAILED = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_FILE_SUMMARY = BASE_DIR / 'data' / 'subject_go_runs_summary.csv'

# --- MODE SELECTION ---
# Options: 'raw' for original RT, 'detrended' for exponentially detrended RT
RT_MODE = 'detrended' 

def extract_go_runs(is_go_array, rt_array, acc_array, stop_acc_array, ssd_array):
    """
    Extracts consecutive go trials (runs) around a stop trial.
    Records the accuracy (1=SS, 0=SE) and the SSD of the Stop trial.
    go_position -1: Go trial right before Stop
    go_position  0: The Stop trial itself
    go_position >0: Go trials after the Stop trial
    """
    runs = []
    
    # 状态变量初始化
    current_run_rts = []
    current_run_accs = []
    
    # 跟踪紧挨着 Stop 前的那个 Go 试次
    last_go_rt = np.nan
    last_go_acc = np.nan
    
    # 初始化第一个序列的前置属性
    current_pos_minus1_rt = np.nan
    current_pos_minus1_acc = np.nan
    current_stop_acc = np.nan
    current_stop_ssd = np.nan
    current_stop_rt = np.nan
    
    # 用来判断是否是 Block 的第一个试次就是 Stop
    is_first_trial = True
    
    for go_flag, rt, acc, stop_acc, ssd in zip(is_go_array, rt_array, acc_array, stop_acc_array, ssd_array):
        if not go_flag: # 遇到 Stop Trial
            # 1. 遇到 Stop 时，说明上一段的 Go 序列已经结束，应该把它封存并加入 runs
            # 即使 current_run_rts 是空的（比如连续遇到两次 Stop），也需要生成一个只有 Stop 记录的 Run
            if not is_first_trial or (is_first_trial and go_flag == False):
                runs.append({
                    'run_length': len(current_run_rts),
                    'rts': [float(x) for x in current_run_rts],
                    'accs': [float(x) for x in current_run_accs],
                    'pos_minus1_rt': float(current_pos_minus1_rt) if pd.notna(current_pos_minus1_rt) else np.nan,
                    'pos_minus1_acc': float(current_pos_minus1_acc) if pd.notna(current_pos_minus1_acc) else np.nan,
                    'stop_acc': float(current_stop_acc) if pd.notna(current_stop_acc) else np.nan,
                    'stop_ssd': float(current_stop_ssd) if pd.notna(current_stop_ssd) else np.nan,
                    'stop_rt': float(current_stop_rt) if pd.notna(current_stop_rt) else np.nan
                })
            
            # 2. 清空并准备开启下一段 Go 序列
            current_run_rts = []
            current_run_accs = []
            
            # 3. 核心修复：更新【当前】这个 Stop trial 的属性，为下一个 run 的打包做准备
            # 这个 Stop 前面的那一个 Go，就是刚刚在前面循环里存下来的 last_go
            current_pos_minus1_rt = last_go_rt
            current_pos_minus1_acc = last_go_acc
            
            # Stop trial might have an RT (e.g., failed inhibition)
            current_stop_rt = rt
            current_stop_acc = stop_acc if pd.notna(stop_acc) else np.nan
            current_stop_ssd = ssd if pd.notna(ssd) else np.nan
            
        else: # 遇到 Go Trial
            current_run_rts.append(rt)
            current_run_accs.append(acc)
            
            # 永远保持对最后一个 Go 的记忆，以备下一个 Stop 使用
            last_go_rt = rt
            last_go_acc = acc
            
        is_first_trial = False
                
    # 循环结束后，收尾打包最后一段 Go 序列（因为最后一段后面没有 Stop 来触发打包了）
    if current_run_rts:
        runs.append({
            'run_length': len(current_run_rts),
            'rts': [float(x) for x in current_run_rts],
            'accs': [float(x) for x in current_run_accs],
            'pos_minus1_rt': float(current_pos_minus1_rt) if pd.notna(current_pos_minus1_rt) else np.nan,
            'pos_minus1_acc': float(current_pos_minus1_acc) if pd.notna(current_pos_minus1_acc) else np.nan,
            'stop_acc': float(current_stop_acc) if pd.notna(current_stop_acc) else np.nan,
            'stop_ssd': float(current_stop_ssd) if pd.notna(current_stop_ssd) else np.nan,
            'stop_rt': float(current_stop_rt) if pd.notna(current_stop_rt) else np.nan
        })
        
    return runs

def extract_data_from_csv(file_path: Path, mode: str):
    """
    Loads processed CSV data directly.
    """
    try:
        df = pd.read_csv(file_path)
            
        if df.empty or len(df) != 360:
            return None, None, None, None, None
            
        is_go = df['sst_expcon'].astype(str).str.strip().str.lower() == 'gotrial'
        is_go = is_go.to_numpy()
        
        # Select RT column based on the configuration mode
        target_rt_col = 'sst_primaryrt_detrended' if mode == 'detrended' else 'sst_primaryrt'
        
        rts = pd.to_numeric(df[target_rt_col], errors='coerce').to_numpy()
        accs = pd.to_numeric(df['sst_choiceacc'], errors='coerce').to_numpy()
        stop_accs = pd.to_numeric(df['sst_inhibitacc'], errors='coerce').to_numpy()
        ssds = pd.to_numeric(df['sst_ssd_dur'], errors='coerce').to_numpy()
        
        return is_go, rts, accs, stop_accs, ssds
    except Exception as e:
        print(f"Error reading {file_path.name}: {e}")
        return None, None, None, None, None

def main():
    print(f">>> Scanning subjects to calculate go runs (Mode: {RT_MODE})...")
    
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
        # Extract ID and construct new path
        match = re.search(r'INV[A-Z0-9]+', fname)
        if not match:
            continue
            
        subject_id = match.group(0)
        full_path = DATA_ROOT / f"{subject_id}.csv"
        
        if not full_path.exists():
            continue
                
        is_go, rts, accs, stop_accs, ssds = extract_data_from_csv(full_path, RT_MODE)
        
        if is_go is not None and len(is_go) == 360:
            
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
                        stop_acc = run['stop_acc']
                        stop_ssd = run['stop_ssd']
                        stop_rt = run['stop_rt']
                        
                        summary_results.append({
                            'subject_id': subject_id,
                            'block': block_idx,
                            'run_index': run_idx,
                            'run_length_sum': run['run_length'],
                            'stop_acc': int(stop_acc) if pd.notna(stop_acc) else "",
                            'stop_ssd': int(round(stop_ssd)) if pd.notna(stop_ssd) else "",
                            'mean_rt': int(round(mean_rt)) if pd.notna(mean_rt) else "",
                            'mean_acc': mean_acc
                        })
                        
                        # Go trial before stop (go_position = -1) - Only if it actually exists!
                        if pd.notna(run['pos_minus1_rt']) or pd.notna(run['pos_minus1_acc']):
                            detailed_results.append({
                                'subject_id': subject_id,
                                'block': block_idx,
                                'run_index': run_idx,
                                'stop_acc': int(stop_acc) if pd.notna(stop_acc) else "",
                                'stop_ssd': int(round(stop_ssd)) if pd.notna(stop_ssd) else "",
                                'go_position': -1,
                                'rt': int(round(run['pos_minus1_rt'])) if pd.notna(run['pos_minus1_rt']) else "",
                                'go_acc': int(run['pos_minus1_acc']) if pd.notna(run['pos_minus1_acc']) else ""
                            })

                        # Stop trial itself (go_position = 0)
                        # We should only output the stop trial if this run was triggered by an actual stop trial
                        # The very first run of a block might just be leading Go trials without a prior stop
                        if pd.notna(stop_ssd) or pd.notna(stop_rt):
                            detailed_results.append({
                                'subject_id': subject_id,
                                'block': block_idx,
                                'run_index': run_idx,
                                'stop_acc': int(stop_acc) if pd.notna(stop_acc) else "",
                                'stop_ssd': int(round(stop_ssd)) if pd.notna(stop_ssd) else "",
                                'go_position': 0,
                                'rt': int(round(stop_rt)) if pd.notna(stop_rt) else "",
                                'go_acc': "" # ACC is already recorded in stop_acc
                            })
                        
                        # Go trials after stop (go_position = 1, 2, 3...)
                        for pos_idx, (rt, acc) in enumerate(zip(run['rts'], run['accs']), start=1):
                            detailed_results.append({
                                'subject_id': subject_id,
                                'block': block_idx,
                                'run_index': run_idx,
                                'stop_acc': int(stop_acc) if pd.notna(stop_acc) else "",
                                'stop_ssd': int(round(stop_ssd)) if pd.notna(stop_ssd) else "",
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