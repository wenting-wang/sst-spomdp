import os
import torch
import numpy as np
from pathlib import Path
from joblib import Parallel, delayed
import random

# 直接从主脚本导入网络、模拟函数和常量
from hpc_ablation.tesbi_8p_v5 import (
    EndToEndTeSBI, 
    worker_simulate, 
    PARAM_ORDER, 
    ART_DIR
)

def extract_features(num_agents=20, grid_points=21):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Extract] 正在生成 {num_agents} 个测试 Agents 的数据...")

    # 1. 固定随机种子，确保提取数据时的 Agent 参数具有可复现性
    torch.manual_seed(999)
    np.random.seed(999)
    random.seed(999)

    # 2. 并行生成测试 Agent
    # 这里会自动调用你在 tesbi_hdbm_8p_v5.py 中修改好的带有 orders.csv 的 worker_simulate
    results = Parallel(n_jobs=max(1, os.cpu_count() // 2))(
        delayed(worker_simulate)(i, grid_points, return_dict=True) for i in range(num_agents)
    )

    extracted_data = {}
    
    # 提取行为特征 X (shape: [20, 360, 25])
    X_tensor = torch.tensor(np.array([r[0] for r in results]), dtype=torch.float32).to(device)
    extracted_data["behavior_features"] = X_tensor.cpu().numpy()

    # 提取真实的隐状态轨迹和参数 (Ground Truth)
    extracted_data["gt_params_scaled"] = np.array([r[1] for r in results])
    extracted_data["gt_r_traj"] = np.array([r[2] for r in results])
    extracted_data["gt_prior_traj"] = np.array([r[3] for r in results])
    extracted_data["gt_h_subj_traj"] = np.array([r[4] for r in results])
    extracted_data["gt_params_dict"] = [r[5] for r in results]

    # 3. 定义 4 个消融模型的配置和权重路径
    models_config = {
        "mask_aux": {"mask": True, "aux": True, "path": ART_DIR / "amortized_inference_net_hdbm_8p_v5_mask_aux.pth"},
        "mask_noaux": {"mask": True, "aux": False, "path": ART_DIR / "amortized_inference_net_hdbm_8p_v5_mask_noaux.pth"},
        "nomask_aux": {"mask": False, "aux": True, "path": ART_DIR / "amortized_inference_net_hdbm_8p_v5_nomask_aux.pth"},
        "nomask_noaux": {"mask": False, "aux": False, "path": ART_DIR / "amortized_inference_net_hdbm_8p_v5_nomask_noaux.pth"}
    }

    # 4. 遍历 4 个模型，提取 Embedding
    for model_name, cfg in models_config.items():
        model_path = cfg["path"]
        if not model_path.exists():
            print(f"[Warning] 找不到模型权重文件: {model_path}，跳过 {model_name}。请确认命名。")
            continue

        print(f"[Extract] 正在加载模型并提取特征: {model_name}...")
        
        # 初始化模型，开启/关闭对应的 mask 和 aux
        model = EndToEndTeSBI(
            in_dim=25,
            param_dim=len(PARAM_ORDER),
            use_mask=cfg["mask"],
            use_aux=cfg["aux"]
        ).to(device)

        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        with torch.no_grad():
            # 调用 extract_mode=True 返回多层特征
            h, pooled_h, pred_r, pred_prior, pred_h_subj = model(X_tensor, extract_mode=True)

        # 保存 Embedding
        extracted_data[f"{model_name}_h"] = h.cpu().numpy()                 # 序列隐状态, shape: [20, 360, 128]
        extracted_data[f"{model_name}_pooled_h"] = pooled_h.cpu().numpy()   # 全局聚合状态, shape: [20, 128]

        # 如果模型带有 Aux 头，保存其预测出的轨迹用于对比
        if cfg["aux"]:
            extracted_data[f"{model_name}_pred_r"] = pred_r.cpu().numpy()
            extracted_data[f"{model_name}_pred_prior"] = pred_prior.cpu().numpy()
            extracted_data[f"{model_name}_pred_h_subj"] = pred_h_subj.cpu().numpy()

    # 5. 打包保存为独立的 .pt 文件
    save_path = ART_DIR / "ablation_features_20agents.pt"
    torch.save(extracted_data, save_path)
    print(f"\n[Done] 提取完成！所有数据已保存至: {save_path}")

if __name__ == "__main__":
    extract_features(num_agents=20)
    