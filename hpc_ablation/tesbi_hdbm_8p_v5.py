"""
tesbi_hdbm_8p_v5.py

End-to-End TeSBI Pipeline for HDBM Fine-Tuning.
Phase 1 Updates: 
- Added Regression Head for r_traj (P(stop) trajectory).
- Added run_length and local_avg_rt features.
- in_dim expanded to 25.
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
MODEL_TAG = "hdbm_8p_v5" # Updated Tag

PARAM_RANGES = {
    "q_d": (0.5, 1.0),
    "q_s": (0.5, 1.0),
    "tau": (3.0, 15.0),
    # "cost_stop_error": (1.0, 50.0),
    "cost_go_error": (1.0, 50.0),
    "alpha": (0.05, 0.95),
    "gamma": (0.1, 3.0),
    "rt_shift_ss": (-5.0, 5.0), 
    "rt_shift_se": (-5.0, 5.0)  
}

LINEAR_PARAMS = ["q_d", "q_s", "tau", "alpha", "gamma", "rt_shift_ss", "rt_shift_se"]
LOG_PARAMS = ["cost_go_error"]
PARAM_ORDER = LINEAR_PARAMS + LOG_PARAMS

FIXED_PARAMS = {
    "inv_temp": 44.6534,
    "q_s_n": 0.0787,
    "q_d_n": 0.0798,
    "cost_stop_error": 19.0271,
    "cost_go_missing": 15.7821,
    "omega": 6.0,
    "cost_time": 0.3
}

RESULT_LEVELS = ["GS", "GE", "GM", "SS", "SE"]
DATASET_PATH = ART_DIR / f"simulated_dataset_{MODEL_TAG}.pt"
# MODEL_PATH = ART_DIR / f"amortized_inference_net_{MODEL_TAG}.pth"
# RECOVERY_CSV = ART_DIR / f"params_recovery_{MODEL_TAG}.csv"
# POST_SUMMARY_CSV = ART_DIR / f"params_posteriors_{MODEL_TAG}.csv"

ORDERS_DF = pd.read_csv("orders.csv")
FIXED_SEQUENCES = []
for seq_str in ORDERS_DF["order_seq"]:
    FIXED_SEQUENCES.append(np.array([int(x) for x in seq_str]))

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
def build_per_trial_features(outcomes: list, use_index=True) -> np.ndarray:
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
    delta_rt = rt - prev_rt

    # --- NEW FEATURE 1: run_length ---
    run_length = np.zeros(N, dtype=np.float32)
    current_run = 0
    for i in range(N):
        run_length[i] = current_run
        # If it's a stop trial, reset the run length for the NEXT trial
        if df["result"].iloc[i] in ["SS", "SE"]:
            current_run = 0
        else:
            current_run += 1
            
    # --- NEW FEATURE 2: local_avg_rt ---
    # Calculate causal expanding z_rt
    rt_series = pd.Series(rt).replace(0.0, np.nan)
    
    # Use expanding window to prevent future data leakage
    expanding_mean = rt_series.expanding(min_periods=1).mean()
    expanding_std = rt_series.expanding(min_periods=2).std().fillna(1.0)
    expanding_std[expanding_std == 0] = 1e-6
    
    z_rt_series = (rt_series - expanding_mean) / expanding_std
    z_rt = z_rt_series.fillna(0.0).values.astype(np.float32)
    

    # --- NEW FEATURE 3: is_pos_1 and is_pos_2 ---
    is_pos_1 = np.zeros(N, dtype=np.float32)
    is_pos_2 = np.zeros(N, dtype=np.float32)
    
    for i in range(1, N):
        prev_res = str(df["result"].iloc[i-1])
        if prev_res in ["SS", "SE"]:
            is_pos_1[i] = 1.0
        elif prev_res in ["GS", "GE", "GM"] and run_length[i] == 1:
            is_pos_2[i] = 1.0
    
    # Scaling to keep network inputs stable
    run_length = run_length / 20.0

    # --- NEW FEATURE 3: h_obj (Objective Hazard) ---
    hazard_values = np.array([
        0.07252758, 0.14257722, 0.18957347, 0.22732497, 0.25946473, 
        0.28769288, 0.31298041, 0.33594786, 0.35702204, 0.37651227, 
        0.39465164, 0.41162125, 0.42756525, 0.44260074, 0.45682439, 
        0.47031717, 0.48314776, 0.49537495, 0.50704962, 0.51821611
    ])
    h_obj_feat = np.zeros(N, dtype=np.float32)
    for i in range(N):
        idx = min(int(run_length[i] * 20.0), len(hazard_values) - 1)
        h_obj_feat[i] = hazard_values[idx]


    # 客观的累积 Stop 比例 (最纯粹的历史信息)
    is_stop = df["result"].isin(["SS", "SE"]).astype(np.float32).values
    cum_stop = np.cumsum(is_stop)
    trial_idx = np.arange(1, N + 1, dtype=np.float32)
    cumulative_stop_rate = np.zeros(N, dtype=np.float32)
    cumulative_stop_rate[1:] = cum_stop[:-1] / trial_idx[:-1] # 严格使用当前 trial 之前的信息
    
    # ---------------- 之前的 h_obj 计算保持不变 ----------------

    cols = [
        oh, rt[:, None], ssd[:, None], rt_nan[:, None], ssd_nan[:, None], 
        prev_oh, prev_rt[:, None], prev_ssd[:, None], delta_ssd[:, None],
        delta_rt[:, None],
        run_length[:, None], 
        z_rt[:, None],  # 【关键】用 z_rt 完美平替 local_avg_rt
        h_obj_feat[:, None],
        cumulative_stop_rate[:, None],
        is_pos_1[:, None], is_pos_2[:, None]
    ]
    
    if use_index: cols.append(np.linspace(-1.0, 1.0, N, dtype=np.float32)[:, None])
    
    return np.concatenate(cols, axis=1).astype(np.float32)


def worker_simulate(worker_id: int, grid_points: int, return_dict: bool = False):
    random.seed(999 + worker_id)
    np.random.seed(999 + worker_id)
    
    while True:
        sampled_params = {}
        for k in PARAM_ORDER:
            lo, hi = PARAM_RANGES[k]
            sampled_params[k] = random.uniform(lo, hi)
        
        gt_array = np.zeros(len(PARAM_ORDER), dtype=np.float32)
        gt_dict = {}
        for i, k in enumerate(PARAM_ORDER):
            val = sampled_params[k]
            gt_dict[k] = val
            gt_array[i] = math.log(val) if k in LOG_PARAMS else val
                
        gt_scaled = scale_params(gt_array)
        
        base_params = {k: FIXED_PARAMS[k] for k in FIXED_PARAMS if k != "omega"}
        for k in ["q_d", "q_s", "tau", "cost_go_error"]:
            base_params[k] = sampled_params[k]
            
        r_values, model_grid = precompute_pomdp_grid(base_params, r_grid_points=grid_points)
        # sequence = np.random.choice([0, 1], size=360, p=[5/6, 1/6])
        
        seq_idx = worker_id % len(FIXED_SEQUENCES)
        sequence = FIXED_SEQUENCES[seq_idx]
    
        hdbm_model = HDBM(
            alpha=sampled_params["alpha"], 
            rt_shift_ss=sampled_params["rt_shift_ss"],
            rt_shift_se=sampled_params["rt_shift_se"],
            omega=FIXED_PARAMS["omega"], 
            gamma=sampled_params["gamma"]
        )

        outcomes, r_traj, prior_traj, h_subj_traj = simu_task_hdbm(r_values, model_grid, sequence, hdbm_model, verbose=False)  
            
        df_out = pd.DataFrame(outcomes, columns=["result", "rt", "ssd"])
        go_trials = df_out[df_out["ssd"].isna() | (df_out["ssd"] == 0)]
        
        if len(go_trials) > 0:
            valid_rts = go_trials[go_trials["rt"] > 0]["rt"]
            if len(valid_rts) > 0:
                go_resp_rate = len(valid_rts) / len(go_trials)
                if go_resp_rate > 0.50 and len(valid_rts) > 10 and valid_rts.std() > 0.01:
                    break  

    features = build_per_trial_features(outcomes)
    
    if return_dict:
        return features, gt_scaled, r_traj.astype(np.float32), prior_traj.astype(np.float32), h_subj_traj.astype(np.float32), gt_dict
    return features, gt_scaled, r_traj.astype(np.float32), prior_traj.astype(np.float32), h_subj_traj.astype(np.float32)

# ==============================================================================
# END-TO-END MODEL: TRANSFORMER + ZUKO FLOW + REGRESSION HEAD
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
    def __init__(self, in_dim=25, d_model=128, n_heads=8, n_layers=4, param_dim=8, use_mask=True, use_aux=True):
        
        super().__init__()
        self.use_mask = use_mask
        self.use_aux = use_aux
        
        self.proj = nn.Linear(in_dim, d_model)
        self.pe = SinusoidalPE(d_model)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4, batch_first=True),
            num_layers=n_layers
        )
        
        # 1. Attention Pooling 模块：保留局部关键轨迹信号
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        
        self.context_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.flow = zuko.flows.NSF(features=param_dim, context=d_model, hidden_features=[256, 256])
        
        # 2. 三个独立的 Regression Head：彻底解耦参数
        self.r_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid() 
        )
        
        self.prior_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid() # E_r (alpha主导) 是概率，约束在 0 到 1
        )
        
        self.h_subj_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.ReLU() # h_subj (gamma主导) 非负，用 ReLU 避免上限截断
        )

    def forward(self, x_seq, true_params_scaled=None, extract_mode=False):
        
        seq_len = x_seq.size(1)
        device = x_seq.device
        
        h = self.proj(x_seq)
        h = self.pe(h)
        
        # Ablation 1: Causal Mask
        if self.use_mask:
            mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)
            h = self.encoder(h, mask=mask, is_causal=True)
        else:
            h = self.encoder(h) # 不加 mask，允许信息穿越
        
        # 传入 mask，阻断未来信息
        # h = self.encoder(h, mask=mask, is_causal=True)
        
        attn_weights = self.attn_pool(h)
        pooled_h = torch.sum(attn_weights * h, dim=1)
        context = self.context_head(pooled_h)
        
        dist = self.flow(context)
        
        # Ablation 2: Auxiliary Heads
        if self.use_aux:
            r_pred = self.r_head(h).squeeze(-1) 
            prior_pred = self.prior_head(h).squeeze(-1)
            h_subj_pred = self.h_subj_head(h).squeeze(-1)
        else:
            r_pred, prior_pred, h_subj_pred = None, None, None
            
        # # 同时预测三条辅助轨迹
        # r_pred = self.r_head(h).squeeze(-1) 
        # prior_pred = self.prior_head(h).squeeze(-1)
        # h_subj_pred = self.h_subj_head(h).squeeze(-1)
        
        if extract_mode:
            return h, pooled_h, r_pred, prior_pred, h_subj_pred
            
        if true_params_scaled is not None:
            if self.use_aux:
                return dist.log_prob(true_params_scaled), r_pred, prior_pred, h_subj_pred
            else:
                return dist.log_prob(true_params_scaled) # 没有 aux loss
        
        return dist
        
        # if true_params_scaled is not None:
        #     return dist.log_prob(true_params_scaled), r_pred, prior_pred, h_subj_pred
        
        # # 推断模式只返回分布对象
        # return dist

# ==============================================================================
# PIPELINE STAGES
# ==============================================================================
def stage_simulate(n_sims: int, grid_points: int):
    print(f"\n [Simulate] Generating {n_sims} datasets in parallel using {N_JOBS} CPUs...")
    ART_DIR.mkdir(parents=True, exist_ok=True)
    
    results = Parallel(n_jobs=N_JOBS, verbose=1)(
        delayed(worker_simulate)(i, grid_points, return_dict=True) for i in range(n_sims)
    )
    
    X_tensor = torch.tensor(np.array([r[0] for r in results]), dtype=torch.float32)
    Y_tensor = torch.tensor(np.array([r[1] for r in results]), dtype=torch.float32)
    R_tensor = torch.tensor(np.array([r[2] for r in results]), dtype=torch.float32) # Added R_tensor
    
    Prior_tensor = torch.tensor(np.array([r[3] for r in results]), dtype=torch.float32)
    Hsubj_tensor = torch.tensor(np.array([r[4] for r in results]), dtype=torch.float32)
    
    torch.save(TensorDataset(X_tensor, Y_tensor, R_tensor, Prior_tensor, Hsubj_tensor), DATASET_PATH)
    print(f"[Simulate] Dataset saved to {DATASET_PATH}")

    gt_dicts = [r[5] for r in results]
    pd.DataFrame(gt_dicts).to_csv(ART_DIR / f"simulated_params_{MODEL_TAG}.csv", index=False)

def stage_train(epochs: int, batch_size=128, lr=1e-3, patience=25, use_mask=True, use_aux=True):
# def stage_train(epochs: int, batch_size=128, lr=1e-3, patience=25):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n [Train] Starting E2E Joint Training on {str(device).upper()}...")
    
    mask_str = "mask" if use_mask else "nomask"
    aux_str = "aux" if use_aux else "noaux"
    custom_model_path = ART_DIR / f"amortized_inference_net_{MODEL_TAG}_{mask_str}_{aux_str}.pth"
    print(f" [Train] Model will be saved to: {custom_model_path}")
    
    dataset = torch.load(DATASET_PATH, weights_only=False)
    # Safety check for new dataset structure
    if len(dataset[0]) < 5:
        raise ValueError("Dataset does not contain r_traj (R_tensor). Please run '--stage simulate' again.")
        
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    model = EndToEndTeSBI(in_dim=25, param_dim=len(PARAM_ORDER), use_mask=use_mask, use_aux=use_aux).to(device)
    # model = EndToEndTeSBI(in_dim=25, param_dim=len(PARAM_ORDER)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)
    mse_criterion = nn.MSELoss()
    
    best_loss = float('inf')
    wait = 0
    alpha_mse = 10.0 # Weight for auxiliary regression loss
    
    for ep in range(epochs):
        model.train()
        train_nll, train_mse = 0.0, 0.0
        
        # ---------- 训练阶段修改 ----------
        for Xb, Yb, Rb, Prior_b, Hsubj_b in train_loader:
            Xb, Yb, Rb = Xb.to(device), Yb.to(device), Rb.to(device)
            Prior_b, Hsubj_b = Prior_b.to(device), Hsubj_b.to(device)
            
            optimizer.zero_grad()
            
            if use_aux:
                log_prob, r_pred, prior_pred, h_subj_pred = model(Xb, true_params_scaled=Yb)
                nll_loss = -log_prob.mean()
                mse_loss = (mse_criterion(r_pred, Rb) + 
                            2.0 * mse_criterion(prior_pred, Prior_b) + 
                            mse_criterion(h_subj_pred, Hsubj_b))
                loss = nll_loss + alpha_mse * mse_loss
            else:
                # 关闭 Aux 时，只接收一个返回值
                log_prob = model(Xb, true_params_scaled=Yb)
                nll_loss = -log_prob.mean()
                mse_loss = torch.tensor(0.0, device=device) # 保持为 0 用于 log
                loss = nll_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            
            train_nll += nll_loss.item() * Xb.size(0)
            train_mse += mse_loss.item() * Xb.size(0)
        
        train_nll /= len(train_ds)
        train_mse /= len(train_ds)
        
        model.eval()
        val_nll, val_mse = 0.0, 0.0
        
        with torch.no_grad():
                        
            for Xb, Yb, Rb, Prior_b, Hsubj_b in val_loader:
                Xb, Yb, Rb = Xb.to(device), Yb.to(device), Rb.to(device)
                Prior_b, Hsubj_b = Prior_b.to(device), Hsubj_b.to(device)
            
                if use_aux:
                    log_prob, r_pred, prior_pred, h_subj_pred = model(Xb, true_params_scaled=Yb)
                    batch_mse = (mse_criterion(r_pred, Rb) + 
                                2.0 * mse_criterion(prior_pred, Prior_b) + 
                                mse_criterion(h_subj_pred, Hsubj_b))
                else:
                    log_prob = model(Xb, true_params_scaled=Yb)
                    batch_mse = torch.tensor(0.0, device=device)
                
                val_nll += -log_prob.mean().item() * Xb.size(0)
                val_mse += batch_mse.item() * Xb.size(0)
                
        val_nll /= len(val_ds)
        val_mse /= len(val_ds)
        val_total = val_nll + alpha_mse * val_mse
        
        print(f"Epoch {ep+1:03d} | Train (NLL:{train_nll:.3f}, MSE:{train_mse:.4f}) | Val (NLL:{val_nll:.3f}, MSE:{val_mse:.4f})", end="")
        scheduler.step(val_total)
        
        if val_total < best_loss:
            best_loss = val_total; wait = 0
            # torch.save(model.state_dict(), MODEL_PATH)
            torch.save(model.state_dict(), custom_model_path)
            print(" * [Saved Best]")
        else:
            wait += 1
            print(f" (Wait {wait})")
            if wait >= patience: break

def stage_recover(K: int, num_post: int, grid_points: int, use_mask=True, use_aux=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n [Recovery] Checking {K} ground-truth cases on {str(device).upper()}...")
    
    # 1. 动态生成对应的模型路径
    mask_str = "mask" if use_mask else "nomask"
    aux_str = "aux" if use_aux else "noaux"
    
    custom_model_path = ART_DIR / f"amortized_inference_net_{MODEL_TAG}_{mask_str}_{aux_str}.pth"
    custom_recovery_csv = ART_DIR / f"params_recovery_{MODEL_TAG}_{mask_str}_{aux_str}.csv"
    custom_post_summary_csv = ART_DIR / f"params_posteriors_{MODEL_TAG}_{mask_str}_{aux_str}.csv"
    
    # 2. 传递参数实例化对应的网络结构
    model = EndToEndTeSBI(
        in_dim=25, 
        param_dim=len(PARAM_ORDER),
        use_mask=use_mask, 
        use_aux=use_aux
    ).to(device)
    
    # 3. 加载消融模型权重
    model.load_state_dict(torch.load(custom_model_path, map_location=device))
    model.eval()
    
    details = []
    
    for i in range(K):
        # 增加 prior_traj 和 h_subj_traj 占位
        X, gt_scaled, r_traj, prior_traj, h_subj_traj, gt_dict = worker_simulate(i, grid_points, return_dict=True)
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

    pd.DataFrame(details).to_csv(custom_recovery_csv, index=False)
    print(f"\n [Recovery] Results saved to {custom_recovery_csv}")
    

def stage_inference(sst_folder: str, glob_pat: str, num_samples: int, use_mask=True, use_aux=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder_path = Path(sst_folder).resolve()
        
    zip_files = list(folder_path.rglob("*.zip"))
    csv_files = list(folder_path.rglob(glob_pat))
    
    mask_str = "mask" if use_mask else "nomask"
    aux_str = "aux" if use_aux else "noaux"
    custom_model_path = ART_DIR / f"amortized_inference_net_{MODEL_TAG}_{mask_str}_{aux_str}.pth"
    custom_post_summary_csv = ART_DIR / f"params_posteriors_{MODEL_TAG}_{mask_str}_{aux_str}.csv"
    
    model = EndToEndTeSBI(
        in_dim=25, 
        param_dim=len(PARAM_ORDER),
        use_mask=use_mask, 
        use_aux=use_aux
    ).to(device)
    
    model.load_state_dict(torch.load(custom_model_path, map_location=device))
    model.eval()
    
    summaries = []
    
    if zip_files:
        print(f" [Inference] Detected ZIP files. Processing {len(zip_files)} subjects on {str(device).upper()}...")
        for fp in zip_files:
            try:
                subject_id = fp.name.split('_baseline_')[0]
                # [关键更新] 将 TemporaryDirectory 放在循环内部，确保每个被试独立干净！
                with tempfile.TemporaryDirectory() as tmpdir:
                    with zipfile.ZipFile(fp, 'r') as zr:
                        zr.extractall(tmpdir)
                    
                    extracted_csvs = [f for f in Path(tmpdir).rglob("*.csv") if not f.name.startswith('.')]
                    if not extracted_csvs: continue
                        
                    target_csv = extracted_csvs[0]
                    df_obs = preprocessing(str(target_csv)) if USE_PREPROCESSING else pd.read_csv(str(target_csv))
                    
                    # [关键更新] 增加鲁棒性检查，跳过脏数据
                    if df_obs is None or df_obs.empty:
                        print(f" [Warning] {subject_id}: DataFrame empty, skipping.")
                        continue
                    if 'result' not in df_obs.columns:
                        print(f" [Warning] {subject_id}: Missing 'result' column, skipping.")
                        continue

                    X = build_per_trial_features(df_obs)
                    tensor_x = torch.tensor(X[None, ...], dtype=torch.float32).to(device)

                    with torch.no_grad():
                        samples_scaled = model(tensor_x).sample((num_samples,))[:, 0, :].cpu().numpy()
                    
                    rows = [scaled_to_dict(s) for s in samples_scaled]
                    post_df = pd.DataFrame(rows)
                    summ = post_df.describe(percentiles=[0.05, 0.5, 0.95]).T[["mean", "std", "5%", "50%", "95%"]]
                    
                    s_row = summ.copy()
                    s_row["subject_id"] = subject_id
                    s_row["subject_year"] = "baseline"
                    summaries.append(s_row.reset_index()) 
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
                
                if df_obs is None or df_obs.empty: continue
                if 'result' not in df_obs.columns: continue

                X = build_per_trial_features(df_obs)
                tensor_x = torch.tensor(X[None, ...], dtype=torch.float32).to(device)

                with torch.no_grad():
                    samples_scaled = model(tensor_x).sample((num_samples,))[:, 0, :].cpu().numpy()
                
                rows = [scaled_to_dict(s) for s in samples_scaled]
                post_df = pd.DataFrame(rows)
                summ = post_df.describe(percentiles=[0.05, 0.5, 0.95]).T[["mean", "std", "5%", "50%", "95%"]]
                
                s_row = summ.copy()
                s_row["subject_id"] = sid
                s_row["subject_year"] = year
                summaries.append(s_row.reset_index())
            except Exception as e:
                print(f" [Error] {fp.name}: {e}")

    if summaries:
        final_df = pd.concat(summaries)
        # 替换 POST_SUMMARY_CSV 为 custom_post_summary_csv
        final_df.to_csv(custom_post_summary_csv, index=False)
        print(f"\n [Inference] All individual summaries combined and safely saved to {custom_post_summary_csv}")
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

    parser = argparse.ArgumentParser(description="TeSBI Fine-Tuning & Inference")
    parser.add_argument("--stage", choices=["all", "simulate", "train", "recover", "inference"], required=True)
    parser.add_argument("--n_sims", type=int, default=50000)
    parser.add_argument("--grid_points", type=int, default=31)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--K", type=int, default=200, help="Recovery test cases")
    parser.add_argument("--num_post", type=int, default=2000, help="Samples per recovery/inference")
    parser.add_argument("--sst_folder", type=str, default=None, help="Folder containing real subject CSVs/ZIPs")
    parser.add_argument("--glob_pat", type=str, default="*.csv", help="File pattern for inference matching")
    parser.add_argument("--no_mask", action="store_true", help="Disable causal mask")
    parser.add_argument("--no_aux", action="store_true", help="Disable auxiliary learning loss")
    

    args = parser.parse_args()
    
    if args.stage in ["all", "simulate"]:
        stage_simulate(args.n_sims, args.grid_points)
        
    if args.stage == "all":
        gc.collect()
        
    if args.stage in ["all", "train"]:
        stage_train(
            epochs=args.epochs, 
            batch_size=args.batch_size, 
            use_mask=not args.no_mask, 
            use_aux=not args.no_aux
        )
        
    if args.stage in ["all", "recover"]:
        stage_recover(
            K=args.K, 
            num_post=args.num_post, 
            grid_points=args.grid_points,
            use_mask=not args.no_mask,
            use_aux=not args.no_aux
        )

    if args.stage in ["all", "inference"]:
        if args.sst_folder is None:
            print(" [WARNING] Skipping inference: Please provide --sst_folder.")
        else:
            stage_inference(
                sst_folder=args.sst_folder, 
                glob_pat=args.glob_pat, 
                num_samples=args.num_post,
                use_mask=not args.no_mask,
                use_aux=not args.no_aux
            )
    