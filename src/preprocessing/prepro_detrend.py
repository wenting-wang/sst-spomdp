import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path
import warnings
import re

# ================= CONFIGURATION =================
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

LIST_FILE = BASE_DIR / 'data' / 'clinical_behavior.csv'
DATA_ROOT = Path('/Users/w/Desktop/data/sst_valid_base/')

OUTPUT_CSV_STATS = BASE_DIR / 'data' / 'rt_trend_stats.csv'
OUTPUT_CSV_PARAMS = BASE_DIR / 'data' / 'subject_fit_params.csv'
OUTPUT_PLOT = BASE_DIR / 'outputs' / 'rt_block_detrend.png'

# Output DIRECTORY for detailed individual subject data
OUTPUT_DIR_DETAILED = Path('/Users/w/Desktop/data/sst_valid_base_detrend')

USE_COLS = ['sst_expcon', 'sst_primaryrt', 'sst_choiceacc', 'sst_inhibitacc', 'sst_ssd_dur', 'sst_go_resp', 'sst_stim']
# ===============================================

def exp_func(x, a, b, c):
    """Exponential function for marginally decreasing trend."""
    return a + b * np.exp(-c * x)

def fit_and_detrend_block(y_series):
    """
    Fits an exponential trend to a single block's data.
    Returns the detrended array and a dictionary of the fitted parameters.
    """
    y_vals = y_series.values
    valid_idx = ~np.isnan(y_vals)
    y_valid = y_vals[valid_idx]
    x_valid = np.arange(len(y_vals))[valid_idx]
    
    result_array = np.full_like(y_vals, np.nan, dtype=float)
    params = {'fit_type': 'none', 'a': np.nan, 'b': np.nan, 'c': np.nan}
    
    if len(y_valid) < 10:
        result_array[valid_idx] = y_valid
        return result_array, params
        
    x_fit = x_valid - x_valid[0]
    
    try:
        a_guess = np.mean(y_valid[-max(1, len(y_valid)//5):])
        b_guess = y_valid[0] - a_guess
        c_guess = 0.05
        
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            popt, _ = curve_fit(exp_func, x_fit, y_valid, p0=[a_guess, b_guess, c_guess], maxfev=2000)
            
        trend_line = exp_func(x_fit, *popt)
        params.update({'fit_type': 'exponential', 'a': popt[0], 'b': popt[1], 'c': popt[2]})
        
    except Exception:
        # If exponential fit fails, fallback to raw valid data
        result_array[valid_idx] = y_valid
        return result_array, params
            
    detrended_valid = y_valid - trend_line + np.mean(y_valid)
    result_array[valid_idx] = detrended_valid
    
    return result_array, params

def extract_and_process_subject(file_path: Path):
    """
    Processes a single subject, detrends their blocks, and extracts fit parameters.
    Returns a tuple: (processed_df, list_of_params_dicts)
    """
    try:
        df = pd.read_csv(file_path, usecols=USE_COLS)
        if len(df) != 360:
            return None, None
            
        df['sst_primaryrt'] = pd.to_numeric(df['sst_primaryrt'], errors='coerce')
        
        match = re.search(r'INV[A-Z0-9]+', file_path.name)
        subject_id = match.group(0) if match else file_path.stem
        df['subject_id'] = subject_id
        
        df['trial'] = pd.Series(np.arange(1, 361), dtype='Int64')
        df['block'] = pd.Series(np.where(df['trial'] <= 180, 1, 2), dtype='Int64')
        
        detrended_col = np.full(len(df), np.nan, dtype=float)
        subject_params = []
        
        for block_num in [1, 2]:
            block_mask = df['block'] == block_num
            y_series = df.loc[block_mask, 'sst_primaryrt']
            
            detrended_vals, params = fit_and_detrend_block(y_series)
            detrended_col[block_mask] = detrended_vals
            
            # Tag parameters with metadata
            params['subject_id'] = subject_id
            params['block'] = block_num
            subject_params.append(params)
            
        df['sst_primaryrt_detrended'] = detrended_col
        
        return df, subject_params
        
    except (FileNotFoundError, KeyError, pd.errors.EmptyDataError):
        return None, None
    except Exception as e:
        print(f"Error processing {file_path.name}: {e}")
        return None, None

def fit_and_detrend_exp_aggregate(x, y):
    """Fits the Exponential model for the aggregate plotting."""
    x_fit = x - x[0] 
    try:
        a_guess = np.mean(y[-max(1, len(y)//5):])
        b_guess = y[0] - a_guess
        c_guess = 0.02
        
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            popt, _ = curve_fit(exp_func, x_fit, y, p0=[a_guess, b_guess, c_guess], maxfev=5000)
            
        trend_line = exp_func(x_fit, *popt)
        detrended = y - trend_line + np.mean(y)
        return trend_line, detrended
    except Exception as e:
        print(f"Aggregate exponential fit failed: {e}")
        return np.full_like(x, np.nan), np.full_like(x, np.nan)

def main():
    print(">>> Starting Subject-level Processing and Aggregate Detrending...")
    
    try:
        df_list = pd.read_csv(LIST_FILE)
        file_list = df_list['filename'].tolist() if 'filename' in df_list.columns else df_list.iloc[:, 0].tolist()
    except Exception as e:
        print(f"Failed to read the list file: {e}")
        return

    OUTPUT_DIR_DETAILED.mkdir(parents=True, exist_ok=True)
    
    all_rts = []
    all_fit_params = []
    total_files = len(file_list)
    valid_files_processed = 0
    print(f"Processing {total_files} files and saving individual CSVs to {OUTPUT_DIR_DETAILED} ...")
    
    for i, fname in enumerate(file_list):
        full_path = DATA_ROOT / fname
        if not full_path.exists():
            full_path = DATA_ROOT / 'SST' / 'baseline_year_1_arm_1' / fname
            if not full_path.exists(): 
                continue
        
        subject_df, subject_params = extract_and_process_subject(full_path)
        
        if subject_df is not None:
            subject_id = subject_df['subject_id'].iloc[0]
            out_csv_path = OUTPUT_DIR_DETAILED / f"{subject_id}.csv"
            subject_df.to_csv(out_csv_path, index=False)
            
            all_rts.append(subject_df['sst_primaryrt'].values)
            all_fit_params.extend(subject_params)
            valid_files_processed += 1
            
        if (i + 1) % 500 == 0: 
            print(f"Processed {i + 1}/{total_files}...")

    if not all_rts:
        print("No valid files processed. Exiting.")
        return

    print(f">>> Successfully saved {valid_files_processed} individual subject CSVs.")
    
    # Save the parameters dataframe
    if all_fit_params:
        OUTPUT_CSV_PARAMS.parent.mkdir(parents=True, exist_ok=True)
        df_params_out = pd.DataFrame(all_fit_params)
        # Rearrange columns for clarity
        cols_order = ['subject_id', 'block', 'fit_type', 'a', 'b', 'c']
        df_params_out = df_params_out[[c for c in cols_order if c in df_params_out.columns]]
        df_params_out.to_csv(OUTPUT_CSV_PARAMS, index=False)
        print(f">>> Saved fit parameters for all subjects to: {OUTPUT_CSV_PARAMS}")

    print(">>> Calculating aggregate statistics for visualization...")
    rt_matrix = np.array(all_rts)
    
    mean_rt = np.nanmean(rt_matrix, axis=0)
    valid_n_per_trial = np.sum(~np.isnan(rt_matrix), axis=0) 
    std_rt = np.nanstd(rt_matrix, axis=0)
    sem_rt = np.divide(std_rt, np.sqrt(valid_n_per_trial), out=np.zeros_like(std_rt), where=valid_n_per_trial!=0)

    df_stats = pd.DataFrame({
        'trial': np.arange(1, 361),
        'mean_rt': mean_rt,
        'sem_rt': sem_rt,
        'valid_subjects': valid_n_per_trial
    })
    
    df_stats['trial'] = df_stats['trial'].astype('Int64')
    df_stats['valid_subjects'] = df_stats['valid_subjects'].astype('Int64')
    
    OUTPUT_CSV_STATS.parent.mkdir(parents=True, exist_ok=True)
    df_stats.to_csv(OUTPUT_CSV_STATS, index=False)
    print(f">>> Aggregate stats saved to: {OUTPUT_CSV_STATS}")

    trials = df_stats['trial'].to_numpy(dtype=float)

    print(">>> Generating exponential trend and detrend plots...")
    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    valid_idx = ~np.isnan(mean_rt)
    trials_clean = trials[valid_idx]
    mean_rt_clean = mean_rt[valid_idx]
    
    ax1.plot(trials_clean, mean_rt_clean, color='black', alpha=0.3, label='Original Aggregate RT', linewidth=2)
    
    mask_b1 = trials_clean <= 180
    mask_b2 = trials_clean > 180
    
    if np.any(mask_b1):
        t_b1 = trials_clean[mask_b1]
        rt_b1 = mean_rt_clean[mask_b1]
        trend_b1, detrend_b1 = fit_and_detrend_exp_aggregate(t_b1, rt_b1)
        
        ax1.plot(t_b1, trend_b1, color='#d62728', linestyle='--', linewidth=2.5, label='Block 1 Exp Fit')
        ax2.plot(t_b1, detrend_b1, color='#d62728', linestyle='-', linewidth=2, label='Block 1 Detrended', alpha=0.9)
        
    if np.any(mask_b2):
        t_b2 = trials_clean[mask_b2]
        rt_b2 = mean_rt_clean[mask_b2]
        trend_b2, detrend_b2 = fit_and_detrend_exp_aggregate(t_b2, rt_b2)
        
        ax1.plot(t_b2, trend_b2, color='#d62728', linestyle='--', linewidth=2.5, label='Block 2 Exp Fit')
        ax2.plot(t_b2, detrend_b2, color='#d62728', linestyle='-', linewidth=2, label='Block 2 Detrended', alpha=0.9)

    ax1.axvline(180.5, color='gray', linestyle=':', linewidth=2)
    ax1.set_title("Raw Data & Exponential Trends", fontweight='bold')
    ax1.set_xlabel("Trial")
    ax1.set_ylabel("Reaction Time")
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    ax2.axvline(180.5, color='gray', linestyle=':', linewidth=2)
    ax2.axhline(np.nanmean(mean_rt_clean), color='black', linestyle=':', alpha=0.5, label='Global Mean Baseline')
    ax2.set_title("Exponentially Detrended RT", fontweight='bold')
    ax2.set_xlabel("Trial")
    ax2.set_ylabel("Detrended RT")
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    print(f">>> Plot saved successfully to: {OUTPUT_PLOT}")

if __name__ == "__main__":
    main()