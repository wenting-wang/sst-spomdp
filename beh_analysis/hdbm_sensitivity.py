import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(PROJECT_ROOT))

from core.hdbm import HDBM


# --- PLOS Formatting ---
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
sns.set_theme(style="ticks")

def main():
    # 设定 20个连续Go + 1个Stop 的序列
    seq = [0] * 20 + [1]
    
    # 我们要探索的参数空间
    # alpha_go 决定了局部的短时记忆（对连续Go的适应速度）
    # rho 决定了对全局环境风险 hazard 的警觉程度
    alpha_go_list = [0.1, 0.5, 0.9]
    rho_list = [0.1, 0.5, 0.9]
    
    fig, axes = plt.subplots(len(rho_list), len(alpha_go_list), figsize=(12, 10), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.3, wspace=0.15)
    
    for i, rho in enumerate(rho_list):
        for j, alpha_go in enumerate(alpha_go_list):
            ax = axes[i, j]
            
            # 初始化模型，固定 a0=5.0, b0=1.0
            model = HDBM(alpha_go=alpha_go, alpha_stop=0.85, rho=rho, a0=5.0, b0=1.0)
            
            # 运行模拟
            r_traj, Er_traj, h_traj = model.simu_task(seq, return_details=True)
            
            # 提取前20个点 (对应连续的 20 个 Go trials)
            x = np.arange(20)
            r_plot = r_traj[:20]
            Er_plot = Er_traj[:20]
            h_plot = h_traj[:20]
            
            # 绘图
            ax.plot(x, Er_plot, color='#3498db', linestyle='--', linewidth=2, label=r'Local Belief $E[r]$ (Drops)')
            ax.plot(x, h_plot, color='#e74c3c', linestyle=':', linewidth=2, label=r'Global Hazard $h(k)$ (Rises)')
            ax.plot(x, r_plot, color='black', linestyle='-', linewidth=3, label=r'Final Expectation $p(stop)$')
            
            # 标注形态归属 (人工推断的启发式规则)
            slope = r_plot[-1] - r_plot[0]
            if rho > 0.7 and alpha_go < 0.3:
                shape = "Slowing Down (Hazard Dominated)"
                color = '#e74c3c'
            elif rho < 0.3 and alpha_go > 0.7:
                shape = "Speeding Up (Belief Dominated)"
                color = '#2ecc71'
            elif 0.3 <= rho <= 0.7 and alpha_go >= 0.5:
                shape = "U-Shape (Balanced)"
                color = '#f39c12'
            else:
                shape = "Stable / Shallow"
                color = '#7f8c8d'
                
            ax.set_title(rf'$\rho$={rho}, $\alpha_{{go}}$={alpha_go}' + '\n' + shape, 
                         color=color, fontweight='bold', fontsize=11)
            
            ax.set_xticks(range(0, 21, 4))
            ax.set_ylim(0, 0.6)
            
            if i == len(rho_list) - 1:
                ax.set_xlabel('Go Trial Position')
            if j == 0:
                ax.set_ylabel('Probability')
            
            # 只在第一个图加图例
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=9, loc='upper center')
                
    sns.despine()
    plt.suptitle('HDBM Sensitivity Analysis: Emergence of Proactive Control Strategies', 
                 fontweight='bold', fontsize=16, y=1.02)
    plt.savefig('hdbm_sensitivity.png', dpi=300, bbox_inches='tight')
    print(">>> Sensitivity analysis plot saved to 'hdbm_sensitivity.png'")

if __name__ == "__main__":
    main()