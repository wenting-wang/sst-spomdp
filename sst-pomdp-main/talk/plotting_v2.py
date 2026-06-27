# Standard library imports
import sys
from pathlib import Path

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

def plot_belief_steps(sim_data, condition, steps=[1, 5, 15, 20, 25, 30, 35, 40], ssd=None, saveto=None):
    """
    Generates a step-by-step evolution plot of belief states for a single trial,
    and includes text annotations for the action values (Q-values) at each step.
    The minimum value (lowest cost) at each step is automatically bolded.
    Dynamically halts plotting once the decision is made.
    
    Args:
        sim_data: Simulation output dictionary.
        condition: The result condition to filter (e.g., 'GS', 'GE', 'GM', 'SS', 'SE').
        steps: List of proposed time steps to plot.
        ssd: Stop Signal Delay (int). 
        saveto: Optional filepath to save the output figure.
    """
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    
    df = pd.DataFrame(sim_data)
    df_cond = df[df['result'] == condition]
    
    if len(df_cond) == 0:
        print(f"Warning: No data found for condition '{condition}'.")
        return
        
    np.random.seed(42)
    row = df_cond.sample(1).iloc[0]
    
    # Extract belief sequences
    beta_seq = row['beta_seq']
    sigma_seq = row['sigma_seq']
    policy_seq = row['policy_seq']
    
    # Extract value sequences
    value_left_seq = row['value_left_seq']
    value_right_seq = row['value_right_seq']
    value_wait_seq = row['value_wait_seq']
    
    decision_idx = len(policy_seq) - 1
    for t_idx, act in enumerate(policy_seq):
        if act != 2: 
            decision_idx = t_idx
            break
            
    limit = decision_idx + 1
    
    # Filter the proposed steps to only include those before the decision
    valid_steps = [s for s in steps if s < limit]
    
    # Append the actual decision step at the end
    if limit not in valid_steps:
        valid_steps.append(limit)
        
    n_steps = len(valid_steps)
    
    # Dynamically calculate grid dimensions
    total_requested_steps = len(steps)
    if total_requested_steps <= 5:
        rows = 1
        cols = max(1, total_requested_steps)
    else:
        rows = 2
        cols = (total_requested_steps + 1) // 2
        
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 4 * rows))
    
    if rows == 1 and cols == 1:
        axes_flat = [axes]
    else:
        axes_flat = axes.flatten()
        
    colors = {
        "beta": "#4E7C59",
        "sigma": "#800020"
    }
    
    # Keep the X-axis scale consistent for visual stability in presentations
    max_x = max(40, max(valid_steps)) 
    
    for i, ax in enumerate(axes_flat):
        if i >= n_steps:
            ax.axis('off')
            continue
            
        target_step = valid_steps[i]
        x_vals = np.arange(1, target_step + 1)
        
        ax.plot(x_vals, beta_seq[:target_step], color=colors["beta"], 
                linewidth=3.0, label=r'Go Belief $\beta^\nu_t$')
        ax.plot(x_vals, sigma_seq[:target_step], color=colors["sigma"], 
                linewidth=3.0, label=r'Stop Trial Belief $\sigma^\nu_t$')
        
        ax.scatter(x_vals[-1], beta_seq[target_step-1], color=colors["beta"], 
                   s=80, zorder=3, edgecolors='white')
        ax.scatter(x_vals[-1], sigma_seq[target_step-1], color=colors["sigma"], 
                   s=80, zorder=3, edgecolors='white')
        
        if ssd is not None and condition.startswith('S'):
            ax.axvspan(ssd + 1, ssd + 13, color='lightgray', alpha=0.5, 
                       label='Stop Signal Window', zorder=0, linewidth=0)
            
        ax.set_xlim(0, max_x)
        ax.set_ylim(0, 1.05)
        
        if target_step == limit and condition not in ['GM', 'SS']:
            ax.set_title(f"Time Step: {target_step} (Go Decision)", fontsize=14, pad=10, fontweight='bold')
        else:
            ax.set_title(f"Time Step: {target_step}", fontsize=14, pad=10)
            
        if i % cols == 0:
            ax.set_ylabel("Belief State", fontsize=12)
        else:
            ax.set_yticklabels([])
            
        # Add X-axis label logically to bottom-most subplots
        if rows == 1:
            ax.set_xlabel("Time", fontsize=12)
        else:
            if i >= cols: 
                ax.set_xlabel("Time", fontsize=12)
            elif i + cols >= n_steps: 
                ax.set_xlabel("Time", fontsize=12)
        
        # Format action values and find the minimum to bold it
        val_l = value_left_seq[target_step - 1]
        val_r = value_right_seq[target_step - 1]
        val_w = value_wait_seq[target_step - 1]
        
        vals = {'L': val_l, 'R': val_r, 'W': val_w}
        min_key = min(vals, key=vals.get)
        
        s_l = f"$\\mathbf{{Q(L): {val_l:.2f}}}$" if min_key == 'L' else f"Q(L): {val_l:.2f}"
        s_r = f"$\\mathbf{{Q(R): {val_r:.2f}}}$" if min_key == 'R' else f"Q(R): {val_r:.2f}"
        s_w = f"$\\mathbf{{Q(W): {val_w:.2f}}}$" if min_key == 'W' else f"Q(W): {val_w:.2f}"
        
        value_text = f"{s_l}\n{s_r}\n{s_w}"
        
        # Left-aligned text block placed at the bottom right of each subplot (box removed)
        ax.text(0.72, 0.05, value_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom', horizontalalignment='left', zorder=5)
        
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        
    legend_handles = [
        Line2D([0], [0], color=colors["beta"], lw=3.0, label=r'Go Belief $\beta^\nu_t$'),
        Line2D([0], [0], color=colors["sigma"], lw=3.0, label=r'Stop Trial Belief $\sigma^\nu_t$')
    ]
    
    if ssd is not None and condition.startswith('S'):
        legend_handles.append(Patch(facecolor='lightgray', alpha=0.5, label='Stop Signal Window'))
        
    # Append descriptions with capitalized labels for Q-values into the legend
    legend_handles.extend([
        Patch(visible=False, edgecolor='none', facecolor='none', label='Q(L): Go-Left Cost'),
        Patch(visible=False, edgecolor='none', facecolor='none', label='Q(R): Go-Right Cost'),
        Patch(visible=False, edgecolor='none', facecolor='none', label='Q(W): Wait Cost')
    ])

    fig.legend(handles=legend_handles, 
               loc='upper left', 
               bbox_to_anchor=(0.08, 0.98), 
               ncol=3, 
               frameon=False, 
               fontsize=12,
               columnspacing=2.0)
    
    plt.subplots_adjust(hspace=0.4, wspace=0.15, top=0.84)

    if saveto:
        fig.savefig(saveto, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()