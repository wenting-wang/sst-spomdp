import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from pathlib import Path
import warnings

def plot_recovery_scatter(base_dir="outputs_run_11943503_tesbi_hdbm_8p_v5"):
    base_dir = Path(base_dir)
    model_tag = "hdbm_8p_v5"
    
    # Define the 4 conditions matching the saved CSV names
    conditions = [
        ("mask_aux", "Mask + Aux (Full)"),
        ("mask_noaux", "Mask + NoAux"),
        ("nomask_aux", "NoMask + Aux"),
        ("nomask_noaux", "NoMask + NoAux (Baseline)")
    ]
    
    # Define the exact parameters to visualize
    param_order = [
        "q_d", "q_s", "tau", "alpha", 
        "gamma", "rt_shift_ss", "rt_shift_se", "cost_go_error"
    ]
    
    num_params = len(param_order)
    num_conds = len(conditions)
    
    # Create a grid of subplots: rows = parameters, columns = conditions
    fig, axes = plt.subplots(
        nrows=num_params, 
        ncols=num_conds, 
        figsize=(4 * num_conds, 4 * num_params)
    )
    
    # Suppress specific seaborn warnings for cleaner output
    warnings.filterwarnings('ignore', category=UserWarning)
    
    for col_idx, (cond_file_suffix, cond_title) in enumerate(conditions):
        file_path = base_dir / f"params_recovery_{model_tag}_{cond_file_suffix}.csv"
        
        if not file_path.exists():
            print(f"[Warning] File not found: {file_path}. Skipping this condition.")
            continue
            
        print(f"Processing: {file_path.name}")
        df = pd.read_csv(file_path)
        
        for row_idx, param in enumerate(param_order):
            ax = axes[row_idx, col_idx] if num_params > 1 else axes[col_idx]
            
            gt_col = f"gt_{param}"
            mu_col = f"mu_{param}"
            
            if gt_col not in df.columns or mu_col not in df.columns:
                ax.text(0.5, 0.5, f"Missing data for {param}", ha='center', va='center')
                ax.set_title(cond_title)
                continue
                
            x = df[gt_col]
            y = df[mu_col]
            
            # Calculate Pearson correlation
            # Handle potential edge cases where variance is 0
            if x.std() == 0 or y.std() == 0:
                r, p = 0.0, 1.0
            else:
                r, p = pearsonr(x, y)
            
            # Plot scatter and linear regression line using seaborn
            sns.regplot(
                x=x, y=y, ax=ax, 
                scatter_kws={'alpha': 0.6, 's': 30, 'color': 'steelblue'}, 
                line_kws={'color': 'darkred', 'linewidth': 2}
            )
            
            # Add a 1:1 reference line (y = x) for ideal recovery
            min_val = min(x.min(), y.min())
            max_val = max(x.max(), y.max())
            
            # Expand limits slightly for better visualization
            margin = (max_val - min_val) * 0.05
            if margin == 0:
                margin = 0.1
                
            ax.plot(
                [min_val - margin, max_val + margin], 
                [min_val - margin, max_val + margin], 
                linestyle='--', color='black', alpha=0.5, zorder=0
            )
            
            ax.set_xlim(min_val - margin, max_val + margin)
            ax.set_ylim(min_val - margin, max_val + margin)
            
            # Set titles and labels
            ax.set_title(f"[{cond_title}]\n{param} (r = {r:.3f})", fontsize=12, pad=10)
            
            # Only add x and y labels to the outer edges to keep the grid clean
            if row_idx == num_params - 1:
                ax.set_xlabel("Ground Truth", fontsize=11)
            else:
                ax.set_xlabel("")
                
            if col_idx == 0:
                ax.set_ylabel("Estimated Mean", fontsize=11)
            else:
                ax.set_ylabel("")
                
            ax.grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    
    save_path = base_dir / f"recovery_scatter_comparison_{model_tag}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPlotting completed! The visualization has been saved to: {save_path}")

if __name__ == "__main__":
    plot_recovery_scatter()