import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_IMG = BASE_DIR / 'outputs' / 'reactive_control_1.png'

def main():
    print(">>> Loading detailed data for Reactive Analysis...")
    if not DATA_FILE.exists():
        print(f"Error: Could not find {DATA_FILE}")
        return
        
    df = pd.read_csv(DATA_FILE)
    
    # 1. FILTER & PIVOT
    df_react = df[df['go_position'].isin([0, 1, 2])].copy()
    df_react = df_react.dropna(subset=['prev_stop_acc', 'prev_stop_ssd', 'rt'])
    
    pivot_df = df_react.pivot_table(
        index=['subject_id', 'block', 'run_index', 'prev_stop_acc', 'prev_stop_ssd'],
        columns='go_position',
        values='rt'
    ).reset_index()
    
    if not set([0, 1, 2]).issubset(pivot_df.columns):
        print("Error: Missing required go_positions in the data.")
        return
        
    pivot_df = pivot_df.dropna(subset=[0, 1, 2])
    
    # 2. CALCULATE METRICS PER RUN
    print(">>> Calculating PSS and Recovery metrics...")
    pivot_df['pss'] = pivot_df[1] - pivot_df[0]         # Post-Stop Slowing
    pivot_df['recovery'] = pivot_df[2] - pivot_df[1]    # Reactive Recovery
    
    # Map Stop Accuracy
    pivot_df['stop_outcome'] = pivot_df['prev_stop_acc'].map({1.0: 'Stop Success (SS)', 0.0: 'Stop Error (SE)'})
    
    # --- CREATE "ALL STOP" CONDITION ---
    # Duplicate the data and label it 'All Stop' to create a unified baseline
    df_all_stop = pivot_df.copy()
    df_all_stop['stop_outcome'] = 'All Stop'
    
    # Combine original mapped data with the "All Stop" duplicate
    combined_df = pd.concat([pivot_df, df_all_stop], ignore_index=True)
    
    # 3. AGGREGATE TO SUBJECT LEVEL
    # Group by outcome for overall distributions
    subj_metrics = combined_df.groupby(['subject_id', 'stop_outcome'])[['pss', 'recovery']].mean().reset_index()
    
    # Group by outcome AND raw SSD for the time-series style plots
    subj_ssd_metrics = combined_df.groupby(['subject_id', 'stop_outcome', 'prev_stop_ssd'])[['pss', 'recovery']].mean().reset_index()

    # 4. VISUALIZATION
    print(">>> Generating Reactive Control plots...")
    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    sns.set_theme(style="whitegrid")
    
    # Define color palette (Green: SS, Red: SE, Dark Gray: All Stop)
    pal = {'Stop Success (SS)': '#2ecc71', 'Stop Error (SE)': '#e74c3c', 'All Stop': '#34495e'}
    # Order to ensure 'All Stop' is plotted consistently (e.g., in the middle or end)
    hue_order = ['Stop Success (SS)', 'Stop Error (SE)', 'All Stop']

    # Plot 1: PSS Distribution
    sns.violinplot(
        data=subj_metrics, x='stop_outcome', y='pss', hue='stop_outcome',
        palette=pal, order=hue_order, hue_order=hue_order, inner='quartile', ax=axes[0, 0], legend=False
    )
    axes[0, 0].axhline(0, color='gray', linestyle='--')
    axes[0, 0].set_title('Post-Stop Slowing (PSS)\n[RT(pos=1) - RT(pos=0)]', fontweight='bold')
    axes[0, 0].set_xlabel('')
    axes[0, 0].set_ylabel(r'$\Delta$ PSS (ms) [Positive = Slower]')

    # Plot 2: Recovery Distribution
    sns.violinplot(
        data=subj_metrics, x='stop_outcome', y='recovery', hue='stop_outcome',
        palette=pal, order=hue_order, hue_order=hue_order, inner='quartile', ax=axes[0, 1], legend=False
    )
    axes[0, 1].axhline(0, color='gray', linestyle='--')
    axes[0, 1].set_title('Reactive Recovery\n[RT(pos=2) - RT(pos=1)]', fontweight='bold')
    axes[0, 1].set_xlabel('')
    axes[0, 1].set_ylabel(r'$\Delta$ Recovery (ms) [Negative = Speeding Up]')
    
    # Plot 3: PSS across SSD
    sns.lineplot(
        data=subj_ssd_metrics, x='prev_stop_ssd', y='pss', hue='stop_outcome',
        palette=pal, hue_order=hue_order, marker='o', errorbar=('ci', 95), ax=axes[1, 0]
    )
    axes[1, 0].axhline(0, color='gray', linestyle='--')
    axes[1, 0].set_title('PSS Magnitude across Raw Stop Signal Delays (SSD)', fontweight='bold')
    axes[1, 0].set_xlabel('Stop Signal Delay (ms)')
    axes[1, 0].set_ylabel(r'Mean $\Delta$ PSS (ms)')
    
    # Plot 4: Recovery across SSD
    sns.lineplot(
        data=subj_ssd_metrics, x='prev_stop_ssd', y='recovery', hue='stop_outcome',
        palette=pal, hue_order=hue_order, marker='o', errorbar=('ci', 95), ax=axes[1, 1]
    )
    axes[1, 1].axhline(0, color='gray', linestyle='--')
    axes[1, 1].set_title('Recovery Magnitude across Raw Stop Signal Delays (SSD)', fontweight='bold')
    axes[1, 1].set_xlabel('Stop Signal Delay (ms)')
    axes[1, 1].set_ylabel(r'Mean $\Delta$ Recovery (ms)')

    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=300)
    print(f">>> Reactive analysis complete! Plot saved to: {OUTPUT_IMG}")

if __name__ == "__main__":
    main()