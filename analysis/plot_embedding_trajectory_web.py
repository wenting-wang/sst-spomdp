import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from pathlib import Path

def plot_interactive_360_trials(pt_path="outputs/tesbi/ablation_features_20agents.pt"):
    print(f"Loading features from {pt_path}...")
    data = torch.load(pt_path, weights_only=False)
    
    conditions = [
        ("mask_aux", "Mask + Aux (Causal & Structured)"),
        ("mask_noaux", "Mask + NoAux (Causal & Entangled)"),
        ("nomask_aux", "NoMask + Aux (Non-Causal & Structured)"),
        ("nomask_noaux", "NoMask + NoAux (Non-Causal & Baseline)")
    ]
    
    agent_idx = 0  # 选择第一个 Agent (与静态图保持一致)
    num_trials = 360
    
    # 获取 Stop Trials 的索引
    behav_feats = data["behavior_features"][agent_idx]
    is_stop = behav_feats[:, 3] + behav_feats[:, 4]  # Index 3: SS, Index 4: SE
    stop_indices = np.where(is_stop > 0)[0]
    
    # 创建 1x4 的 3D 子图
    fig = make_subplots(
        rows=1, cols=4, 
        specs=[[{'type': 'scene'}, {'type': 'scene'}, {'type': 'scene'}, {'type': 'scene'}]],
        subplot_titles=[title for _, title in conditions]
    )
    
    for i, (cond_key, _) in enumerate(conditions):
        h_key = f"{cond_key}_h"
        if h_key not in data:
            continue
            
        h_agent = data[h_key][agent_idx]
        
        # PCA 降维至 3D
        pca = PCA(n_components=3)
        h_pca = pca.fit_transform(h_agent)
        
        # 1. 绘制带有时间渐变色的轨迹线
        fig.add_trace(
            go.Scatter3d(
                x=h_pca[:, 0], y=h_pca[:, 1], z=h_pca[:, 2],
                mode='lines',
                line=dict(
                    color=np.arange(num_trials),
                    colorscale='Plasma',
                    width=4,
                    showscale=(i == 3),  # 仅在最后一个子图显示 Colorbar
                    colorbar=dict(title="Trial Index (Time)", x=1.05, thickness=15)
                ),
                name=f'{cond_key} Trajectory',
                hoverinfo='text',
                text=[f"Trial {t}" for t in range(num_trials)],
                showlegend=False
            ),
            row=1, col=i+1
        )
        
        # 2. 标注 Stop Trials (黑点 + 白边)
        fig.add_trace(
            go.Scatter3d(
                x=h_pca[stop_indices, 0], 
                y=h_pca[stop_indices, 1], 
                z=h_pca[stop_indices, 2],
                mode='markers',
                marker=dict(
                    size=5,
                    color='black',
                    symbol='circle',
                    line=dict(color='white', width=1.5)
                ),
                name='Stop Trial',
                hoverinfo='text',
                text=[f"Stop Trial {t}" for t in stop_indices],
                showlegend=(i == 0) # 仅在第一个子图图例中显示一次
            ),
            row=1, col=i+1
        )
        
        # 3. 标注起点 (绿色菱形)
        fig.add_trace(
            go.Scatter3d(
                x=[h_pca[0, 0]], y=[h_pca[0, 1]], z=[h_pca[0, 2]],
                mode='markers', 
                marker=dict(size=7, color='lime', symbol='diamond', line=dict(color='black', width=1)),
                name='Start', 
                showlegend=(i == 0)
            ), 
            row=1, col=i+1
        )

        # 调整视角的默认距离，让轨迹更加居中
        fig.layout.annotations[i].update(y=1.05)

    # 全局布局调整
    fig.update_layout(
        title=dict(text=f"Interactive 3D Latent Trajectory with Stop Markers (Agent {agent_idx})", font=dict(size=18), x=0.5),
        height=600, width=1700,
        margin=dict(l=10, r=10, b=10, t=80),
        legend=dict(yanchor="top", y=0.9, xanchor="left", x=0.01)
    )
    
    # 移除轴背景色使其更加清爽
    for i in range(1, 5):
        fig.update_scenes(
            patch=dict(
                xaxis=dict(showbackground=False),
                yaxis=dict(showbackground=False),
                zaxis=dict(showbackground=False)
            ),
            row=1, col=i
        )
    
    save_path = Path(pt_path).parent / "interactive_360_trajectory.html"
    fig.write_html(str(save_path))
    print(f"Plotly HTML saved to {save_path}. Please open it in your web browser.")

if __name__ == "__main__":
    # 请确保将 pt_path 替换为你真实的本地路径
    plot_interactive_360_trials(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt")