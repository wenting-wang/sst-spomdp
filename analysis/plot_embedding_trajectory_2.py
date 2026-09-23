import torch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from pathlib import Path

def plot_interactive_3d(pt_path="outputs_run_11943503_tesbi_hdbm_8p_v5/ablation_features_20agents.pt"):
    print(f"Loading features from {pt_path}...")
    data = torch.load(pt_path, weights_only=False)
    
    conditions = [
        ("mask_aux", "Mask + Aux"),
        ("mask_noaux", "Mask + NoAux"),
        ("nomask_aux", "NoMask + Aux"),
        ("nomask_noaux", "NoMask + NoAux")
    ]
    
    agent_idx = 0 
    num_trials = 360
    
    # Create 1x4 subplots for 3D scenes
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
        
        # PCA to 3D
        pca = PCA(n_components=3)
        h_pca = pca.fit_transform(h_agent)
        
        # Add trajectory line
        fig.add_trace(
            go.Scatter3d(
                x=h_pca[:, 0], y=h_pca[:, 1], z=h_pca[:, 2],
                mode='lines+markers',
                marker=dict(
                    size=4,
                    color=np.arange(num_trials),
                    colorscale='Plasma',
                    colorbar=dict(title="Trial Index", x=1.05) if i == 3 else None,
                    showscale=(i == 3)
                ),
                line=dict(
                    color=np.arange(num_trials),
                    colorscale='Plasma',
                    width=3
                ),
                name=cond_key,
                hoverinfo='text',
                text=[f"Trial {t}" for t in range(num_trials)]
            ),
            row=1, col=i+1
        )
        
        # Add Start Point
        fig.add_trace(
            go.Scatter3d(
                x=[h_pca[0, 0]], y=[h_pca[0, 1]], z=[h_pca[0, 2]],
                mode='markers', marker=dict(size=8, color='lime', symbol='diamond'),
                name='Start', showlegend=False
            ), row=1, col=i+1
        )

    # Layout adjustments
    fig.update_layout(
        title="Interactive 3D Latent Trajectories (Drag to Rotate)",
        height=600, width=1800,
        margin=dict(l=0, r=0, b=0, t=50)
    )
    
    save_path = Path(pt_path).parent / "interactive_trajectory.html"
    fig.write_html(str(save_path))
    print(f"Interactive HTML saved to {save_path}. Open it in any web browser!")

if __name__ == "__main__":
    plot_interactive_3d()