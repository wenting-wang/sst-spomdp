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
        ("mask_aux", "Mask + Aux"),
        ("mask_noaux", "Mask + NoAux "),
        ("nomask_aux", "NoMask + Aux "),
        ("nomask_noaux", "NoMask + NoAux")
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
        title=dict(text=f"", font=dict(size=18), x=0.5),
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
    
    
    
    
还有就是我导师之前回的信。我也打算一条条处理一下。
For the causal mask: of course if, as an inductive bias, it improves the
fit, then it's a good thing. I can see arguments in both ways : clearly
the parameters have a casual effect, and so a causal embedding makes
sense - however, as I noted before, we are making inferences about the
parameters from the whole trajectory. （一些背景你可能需要知道：我们在transformer encoder上面加了一个causal mask，之后的model fitting好一些了，可能是encoder学到了行为序列的单向因果）确实是，参数表示subject的某种内在特质，参数生成了行为确实是单向因果。而且很重要的是，行为在时间上也是单向的。我觉得可能是环境是随机的（go or stop, left or right signal），所以没办法像successor representation一样学到有规律的状态转移 M(s,s')？但是，假如说是一个不变的环境，如迷宫，或者总是GGGSGGGS..说不定subject慢慢就学会了这个规律，encoder里的信息就是双向的了，因为后面的信息可以传到前面，看到GGG肯定能知道下一个是S。我和Yuzhe在讨论开放系统（随机出现，或者一直变）和封闭系统（已知，或不变但可以习得）的successor representation是不是不同，和caulisity 有没有啥关系..想写点啥。因为她正好在做SR。但是讨论还挺模糊的。。也不知道看什么ref? 另外。确实，是从整个trajectory解出params. 只是加上了causal mask，encoder算出的trajectory embedding是不同的。而实际上是从embedding解出的params。

The improvement in recovery is not huge - mostly for alpha. But it's for
'free' - so fine to use. 是的不是很大的区别，还是希望所有都上r>0.65, 最好r>0.7，而且可以尽可能free params多一些。我正在试8参数和9参数的。

What is the 'attention pooling' step - how are you combining the
trial-level embeddings? trial embedding到subject embedding之间
 trials are not equally important. e.g. stop trials may have lot more info. we shuold not just average everything. Attention Pooling just gets weight for each trial, and weighted average to get a subject embedding. (i put the details to slide 10)
For the 3D embeddings: Do the spirals tend to meet where there is a stop
trial (or maybe one trial later). You should mark the stop trials - that
would make the plot easier to interpret.
是的，非常有意思，stop都在某一侧。我标出五种outcomes, GS,GE,GM,SS,SE, 也在不同的地方（但是图有点乱..）

The structure that you see in the two Mask conditions feels a little
forced - in that you need to have sufficient trials from the past in the
attention buffer to make a stable embedding (i.e., when you have
sufficient information to make inferences about the parameters).

The embedding from the subject's observed behaviours isn't quite the
same as the one from the simulated data - but I guess some of the
structure survives.

Do you see a separation between the model-agnostic clusters of subjects?
Did you separate the recovery simulations by those clusters - do you get
the same phenomena in terms of speeding, etc?