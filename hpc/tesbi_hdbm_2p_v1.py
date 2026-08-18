"""
tesbi_hdbm_2p_v1.py

End-to-End TeSBI Pipeline for HDBM Fine-Tuning.
- 8-Parameter Model (6 POMDP + alpha + gamma)
- Omega is fixed to 6.0 empirically to resolve unidentifiability.
- Gamma serves as the Prospect Theory probability weighting function.
- Includes Simulate -> Train -> Recover -> Inference stages.
"""
import sys
import os
import math
import random
import argparse
import warnings
import multiprocessing
import gc
import zipfile
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from joblib import Parallel, delayed
import zuko

# ==============================================================================
# PATH CONFIGURATION & IMPORTS
# ==============================================================================
current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir.parent))

from core.pomdp import POMDP
from core.simulation import precompute_pomdp_grid, simu_task_hdbm
from core.hdbm import HDBM

# Import preprocessing if available
try:
    from utils.preprocessing import preprocessing
    USE_PREPROCESSING = True
except ImportError:
    USE_PREPROCESSING = False
    print("Warning: utils.preprocessing not found. Will read CSVs directly during inference.")

try:
    N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK"))
except (ValueError, TypeError):
    N_JOBS = multiprocessing.cpu_count()

# ==============================================================================
# CONFIGURATION
# ==============================================================================
ART_DIR = Path("outputs/tesbi/")
MODEL_TAG = "hdbm_2p_v1"

CSV_POSTERIORS_PATH = Path("data/params_posteriors_6p_v1.csv")

# 8 Parameters Total
PARAM_RANGES = {
    "q_d": (0.5, 1.0),
    "q_s": (0.5, 1.0),
    "tau": (4.0, 16.0),
    "cost_stop_error": (1.0, 50.0),
    "cost_go_error": (1.0, 50.0),
    "cost_time": (0.01, 0.5),
    "alpha": (0.01, 0.99),
    "gamma": (0.1, 5.0)  # Free gamma for Prospect Theory weighting
}

LINEAR_PARAMS = ["q_d", "q_s", "tau", "alpha", "gamma"]
LOG_PARAMS = ["cost_stop_error", "cost_go_error", "cost_time"]
PARAM_ORDER = LINEAR_PARAMS + LOG_PARAMS

FIXED_PARAMS = {
    "inv_temp": 44.6534,
    "q_s_n": 0.0787,
    "q_d_n": 0.0798,
    "cost_go_missing": 15.7821,
    "omega": 6.0  # Fixed empirically
}

RESULT_LEVELS = ["GS", "GE", "GM", "SS", "SE"]
DATASET_PATH = ART_DIR / f"simulated_dataset_{MODEL_TAG}.pt"
MODEL_PATH = ART_DIR / f"amortized_inference_net_{MODEL_TAG}.pth"
RECOVERY_CSV = ART_DIR / f"params_recovery_{MODEL_TAG}.csv"
POST_SUMMARY_CSV = ART_DIR / f"params_posteriors_{MODEL_TAG}.csv"

# ==============================================================================
# PARAMETER SCALING
# ==============================================================================
_param_min, _param_max = [], []
for k in PARAM_ORDER:
    lo, hi = PARAM_RANGES[k]
    if k in LOG_PARAMS:
        lo, hi = math.log(lo), math.log(hi)
    _param_min.append(lo)
    _param_max.append(hi)

PARAM_TRANSFORMED_MIN = np.array(_param_min, dtype=np.float32)
PARAM_TRANSFORMED_MAX = np.array(_param_max, dtype=np.float32)

def scale_params(raw_array: np.ndarray) -> np.ndarray:
    return (raw_array - PARAM_TRANSFORMED_MIN) / (PARAM_TRANSFORMED_MAX - PARAM_TRANSFORMED_MIN + 1e-8)

def unscale_params(scaled_array: np.ndarray) -> np.ndarray:
    if isinstance(scaled_array, torch.Tensor):
        scaled_array = scaled_array.detach().cpu().numpy()
    scaled_array = np.clip(scaled_array, 0.0, 1.0)
    return scaled_array * (PARAM_TRANSFORMED_MAX - PARAM_TRANSFORMED_MIN) + PARAM_TRANSFORMED_MIN

def scaled_to_dict(scaled_vec: np.ndarray) -> Dict[str, float]:
    unscaled = unscale_params(scaled_vec)
    if unscaled.ndim > 1:
        unscaled = unscaled[0]
    out = {k: (float(np.exp(unscaled[i])) if k in LOG_PARAMS else float(unscaled[i])) for i, k in enumerate(PARAM_ORDER)}
    
    if "tau" in out:
        out["tau"] = int(round(out["tau"]))
        
    out.update(FIXED_PARAMS)
    return out

# ==============================================================================
# DATA LOADING & SIMULATION
# ==============================================================================
def load_empirical_posteriors(csv_path: Path) -> list:
    if not csv_path.exists():
        raise FileNotFoundError(f"Empirical CSV not found at {csv_path}. Cannot perform hybrid sampling.")
    df = pd.read_csv(csv_path)
    df_pivot = df.pivot(index='subject_id', columns='index', values='mean')
    return df_pivot.to_dict('records')

def build_per_trial_features(outcomes: list, use_index=True) -> np.ndarray:
    # Handles both dict-based simulation outcomes and raw Pandas DataFrame from real data
    if isinstance(outcomes, list):
        df = pd.DataFrame(outcomes, columns=["result", "rt", "ssd"])
    else:
        df = outcomes
        
    N = len(df)
    idx_map = {k: i for i, k in enumerate(RESULT_LEVELS)}
    oh = np.zeros((N, len(RESULT_LEVELS)), dtype=np.float32)
    for t, r in enumerate(df["result"].astype(str).values):
        if r in idx_map: oh[t, idx_map[r]] = 1.0

    rt = np.nan_to_num(pd.to_numeric(df["rt"], errors="coerce").values.astype(np.float32), nan=0.0)
    ssd = np.nan_to_num(pd.to_numeric(df["ssd"], errors="coerce").values.astype(np.float32), nan=0.0)
    rt_nan, ssd_nan = (rt == 0.0).astype(np.float32), (ssd == 0.0).astype(np.float32)

    prev_oh = np.roll(oh, 1, axis=0); prev_oh[0, :] = 0.0
    prev_rt = np.roll(rt, 1); prev_rt[0] = 0.0
    prev_ssd = np.roll(ssd, 1); prev_ssd[0] = 0.0
    delta_ssd = ssd - prev_ssd

    cols = [oh, rt[:, None], ssd[:, None], rt_nan[:, None], ssd_nan[:, None], prev_oh, prev_rt[:, None], prev_ssd[:, None], delta_ssd[:, None]]
    if use_index: cols.append(np.linspace(-1.0, 1.0, N, dtype=np.float32)[:, None])
    return np.concatenate(cols, axis=1).astype(np.float32)

def worker_simulate(worker_id: int, empirical_subjects: list, grid_points: int, return_dict: bool = False):
    subject_params = random.choice(empirical_subjects)
    
    # Only sample alpha and gamma
    sampled_hdbm = {
        "alpha": random.uniform(PARAM_RANGES["alpha"][0], PARAM_RANGES["alpha"][1]),
        "gamma": random.uniform(PARAM_RANGES["gamma"][0], PARAM_RANGES["gamma"][1])
    }
    
    gt_array = np.zeros(len(PARAM_ORDER), dtype=np.float32)
    gt_dict = {}
    
    for i, k in enumerate(PARAM_ORDER):
        val = subject_params.get(k, sampled_hdbm.get(k))
        gt_dict[k] = val
        gt_array[i] = math.log(val) if k in LOG_PARAMS else val
            
    gt_scaled = scale_params(gt_array)
    
    base_params = {k: FIXED_PARAMS[k] for k in FIXED_PARAMS if k != "omega"}
    for k in ["q_d", "q_s", "tau", "cost_stop_error", "cost_go_error", "cost_time"]:
        base_params[k] = subject_params[k]
        
    r_values, model_grid = precompute_pomdp_grid(base_params, r_grid_points=grid_points)
    
    sequence = np.random.choice([0, 1], size=360, p=[5/6, 1/6])
    
    # Initialize HDBM with fixed omega=6.0
    hdbm_model = HDBM(alpha_go=sampled_hdbm["alpha"], alpha_stop=sampled_hdbm["alpha"], 
                      omega=FIXED_PARAMS["omega"], gamma=sampled_hdbm["gamma"])
    r_traj = hdbm_model.simu_task(sequence)
    
    outcomes = simu_task_hdbm(r_values, model_grid, sequence, r_traj, verbose=False)
    features = build_per_trial_features(outcomes)
    
    if return_dict:
        return features, gt_scaled, gt_dict
    return features, gt_scaled

# ==============================================================================
# END-TO-END MODEL: TRANSFORMER + ZUKO FLOW
# ==============================================================================
class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x): return x + self.pe[:x.size(1)].unsqueeze(0)

class EndToEndTeSBI(nn.Module):
    def __init__(self, in_dim=18, d_model=128, n_heads=8, n_layers=4, param_dim=8):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pe = SinusoidalPE(d_model)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4, batch_first=True),
            num_layers=n_layers
        )
        self.context_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.flow = zuko.flows.NSF(features=param_dim, context=d_model, hidden_features=[256, 256])

    def forward(self, x_seq, true_params_scaled=None):
        h = self.encoder(self.pe(self.proj(x_seq)))
        context = self.context_head(h.mean(dim=1))
        dist = self.flow(context)
        return dist.log_prob(true_params_scaled) if true_params_scaled is not None else dist

# ==============================================================================
# PIPELINE STAGES
# ==============================================================================
def stage_simulate(n_sims: int, grid_points: int):
    print(f"\n [Simulate] Loading empirical subject data for hybrid prior...")
    empirical_subjects = load_empirical_posteriors(CSV_POSTERIORS_PATH)
    
    print(f" [Simulate] Generating {n_sims} datasets in parallel using {N_JOBS} CPUs...")
    ART_DIR.mkdir(parents=True, exist_ok=True)
    
    results = Parallel(n_jobs=N_JOBS, verbose=1)(
        delayed(worker_simulate)(i, empirical_subjects, grid_points, return_dict=True) for i in range(n_sims)
    )
    
    X_tensor = torch.tensor(np.array([r[0] for r in results]), dtype=torch.float32)
    Y_tensor = torch.tensor(np.array([r[1] for r in results]), dtype=torch.float32)
    
    torch.save(TensorDataset(X_tensor, Y_tensor), DATASET_PATH)
    print(f"[Simulate] Dataset saved to {DATASET_PATH}")

    gt_dicts = [r[2] for r in results]
    df_params = pd.DataFrame(gt_dicts)
    csv_path = ART_DIR / f"simulated_params_{MODEL_TAG}.csv"
    df_params.to_csv(csv_path, index=False)
    print(f"[Simulate] Raw Ground Truth parameters saved to {csv_path}")


def stage_train(epochs: int, batch_size=128, lr=1e-3, patience=25):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n [Train] Starting E2E Joint Training on {str(device).upper()}...")
    
    dataset = torch.load(DATASET_PATH, weights_only=False)
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    model = EndToEndTeSBI(in_dim=18, param_dim=len(PARAM_ORDER)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)
    
    best_loss = float('inf')
    wait = 0
    
    for ep in range(epochs):
        model.train()
        train_loss = 0.0
        for Xb, Yb in train_loader:
            Xb, Yb = Xb.to(device), Yb.to(device)
            optimizer.zero_grad()
            loss = -model(Xb, true_params_scaled=Yb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item() * Xb.size(0)
            
        train_loss /= len(train_ds)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xb, Yb in val_loader:
                Xb, Yb = Xb.to(device), Yb.to(device)
                val_loss += -model(Xb, true_params_scaled=Yb).mean().item() * Xb.size(0)
        val_loss /= len(val_ds)
        
        print(f"Epoch {ep+1:03d}/{epochs} | Train NLL: {train_loss:.4f} | Val NLL: {val_loss:.4f}", end="")
        scheduler.step(val_loss)
        
        if val_loss < best_loss:
            best_loss = val_loss; wait = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print(" * [Saved Best]")
        else:
            wait += 1
            print(f" (Wait {wait})")
            if wait >= patience: break

def stage_recover(K: int, num_post: int, grid_points: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n [Recovery] Checking {K} ground-truth cases on {str(device).upper()}...")
    
    model = EndToEndTeSBI(in_dim=18, param_dim=len(PARAM_ORDER)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    empirical_subjects = load_empirical_posteriors(CSV_POSTERIORS_PATH)
    details = []
    
    for i in range(K):
        X, gt_scaled, gt_dict = worker_simulate(i, empirical_subjects, grid_points, return_dict=True)
        tensor_x = torch.tensor(X[None, ...], dtype=torch.float32).to(device)
        
        with torch.no_grad():
            samples_scaled = model(tensor_x).sample((num_post,))[:, 0, :].cpu().numpy()
            
        row = {"case": i}
        for k_idx, k in enumerate(PARAM_ORDER):
            s_unscaled = unscale_params(samples_scaled)[:, k_idx]
            vals = np.exp(s_unscaled) if k in LOG_PARAMS else s_unscaled
            
            mu, lo, hi = np.mean(vals), np.percentile(vals, 5), np.percentile(vals, 95)
            gt_val = gt_dict[k]
            row[f"gt_{k}"] = gt_val
            row[f"mu_{k}"] = mu
            row[f"hit90_{k}"] = 1.0 if lo <= gt_val <= hi else 0.0
        details.append(row)

    pd.DataFrame(details).to_csv(RECOVERY_CSV, index=False)
    print(f"\n [Recovery] Results saved to {RECOVERY_CSV}")

def stage_inference(sst_folder: str, glob_pat: str, num_samples: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    folder_path = Path(sst_folder).resolve()
    print(f"\n [Inference] Searching for real subject data in: {folder_path}")
    
    zip_files = list(folder_path.rglob("*.zip"))
    csv_files = list(folder_path.rglob(glob_pat))
    
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run training first.")
        
    model = EndToEndTeSBI(in_dim=18, param_dim=len(PARAM_ORDER)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    summaries = []
    
    # Process ZIP files if they exist, otherwise process CSVs
    if zip_files:
        print(f" [Inference] Detected ZIP files. Processing {len(zip_files)} subjects on {str(device).upper()}...")
        with tempfile.TemporaryDirectory() as tmpdir:
            for fp in zip_files:
                try:
                    subject_id = fp.name.split('_baseline_')[0]
                    with zipfile.ZipFile(fp, 'r') as zr:
                        zr.extractall(tmpdir)
                    
                    extracted_csvs = list(Path(tmpdir).rglob(f"*{subject_id}*.csv"))
                    if not extracted_csvs:
                        continue
                        
                    target_csv = extracted_csvs[0]
                    df_obs = preprocessing(str(target_csv)) if USE_PREPROCESSING else pd.read_csv(str(target_csv))
                    
                    X = build_per_trial_features(df_obs)
                    tensor_x = torch.tensor(X[None, ...], dtype=torch.float32).to(device)

                    with torch.no_grad():
                        # 抽取 2000 个后验样本
                        samples_scaled = model(tensor_x).sample((num_samples,))[:, 0, :].cpu().numpy()
                    
                    # 还原参数并计算该被试每个参数的 mean, std, 5%, 50%, 95%
                    rows = [scaled_to_dict(s) for s in samples_scaled]
                    post_df = pd.DataFrame(rows)
                    summ = post_df.describe(percentiles=[0.05, 0.5, 0.95]).T[["mean", "std", "5%", "50%", "95%"]]
                    
                    s_row = summ.copy()
                    s_row["subject_id"] = subject_id
                    s_row["subject_year"] = "baseline"
                    
                    # reset_index 自动把参数名作为 'index' 列，完全匹配你的历史格式
                    summaries.append(s_row.reset_index()) 
                    
                    target_csv.unlink()
                except Exception as e:
                    print(f" [Error] {fp.name}: {e}")
    else:
        print(f" [Inference] Processing {len(csv_files)} real subjects from CSV files on {str(device).upper()}...")
        for fp in csv_files:
            try:
                parts = fp.name.split('_')
                sid = parts[1] if len(parts) > 1 else fp.stem
                year = parts[2] if len(parts) > 2 else "unknown"

                df_obs = preprocessing(str(fp)) if USE_PREPROCESSING else pd.read_csv(str(fp))
                
                X = build_per_trial_features(df_obs)
                tensor_x = torch.tensor(X[None, ...], dtype=torch.float32).to(device)

                with torch.no_grad():
                    # 抽取 2000 个后验样本
                    samples_scaled = model(tensor_x).sample((num_samples,))[:, 0, :].cpu().numpy()
                
                # 还原参数并计算该被试每个参数的 mean, std, 5%, 50%, 95%
                rows = [scaled_to_dict(s) for s in samples_scaled]
                post_df = pd.DataFrame(rows)
                summ = post_df.describe(percentiles=[0.05, 0.5, 0.95]).T[["mean", "std", "5%", "50%", "95%"]]
                
                s_row = summ.copy()
                s_row["subject_id"] = sid
                s_row["subject_year"] = year
                summaries.append(s_row.reset_index())
            except Exception as e:
                print(f" [Error] {fp.name}: {e}")

    # 直接将所有被试的汇总表拼接并保存为一个庞大的 Master CSV
    if summaries:
        final_df = pd.concat(summaries)
        final_df.to_csv(POST_SUMMARY_CSV, index=False)
        print(f"\n [Inference] All individual summaries combined and safely saved to {POST_SUMMARY_CSV}")
    else:
        print("\n [Inference] No summaries generated. Check if files were properly read.")
# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    
    SEED = 42
    np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)

    parser = argparse.ArgumentParser(description="TeSBI 8-Parameter Fine-Tuning & Inference")
    parser.add_argument("--stage", choices=["all", "simulate", "train", "recover", "inference"], required=True)
    parser.add_argument("--n_sims", type=int, default=100000)
    parser.add_argument("--grid_points", type=int, default=51)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--K", type=int, default=200, help="Recovery test cases")
    parser.add_argument("--num_post", type=int, default=2000, help="Samples per recovery/inference")
    
    # Inference specific arguments
    parser.add_argument("--sst_folder", type=str, default=None, help="Folder containing real subject CSVs/ZIPs")
    parser.add_argument("--glob_pat", type=str, default="*.csv", help="File pattern for inference matching")

    args = parser.parse_args()
    
    if args.stage in ["all", "simulate"]:
        stage_simulate(args.n_sims, args.grid_points)
        
    if args.stage == "all":
        gc.collect()
        
    if args.stage in ["all", "train"]:
        stage_train(args.epochs, args.batch_size)

    if args.stage in ["all", "recover"]:
        stage_recover(args.K, args.num_post, args.grid_points)
        
    if args.stage in ["all", "inference"]:
        if args.sst_folder is None:
            print(" [WARNING] Skipping inference: Please provide --sst_folder.")
        else:
            stage_inference(args.sst_folder, args.glob_pat, args.num_post)