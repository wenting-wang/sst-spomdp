import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / 'data' / 'subject_go_runs_detailed.csv'
OUTPUT_HIST = BASE_DIR / 'outputs' / 'go_pos_hist.png'

def main():
    print(f">>> Loading data from {DATA_FILE}...")
    if not DATA_FILE.exists():
        print(f"Error: Could not find {DATA_FILE}")
        return
        
    df = pd.read_csv(DATA_FILE)
    
    # We only care about actual Go trials (pos >= 1) to determine run length distribution.
    # We exclude pos=0 because it's just the baseline reference point.
    df_go = df[df['go_position'] >= 1].copy()
    
    if df_go.empty:
        print("Error: No valid Go trials found in the dataset.")
        return

    # Count the frequency of each go_position
    pos_counts = df_go['go_position'].value_counts().sort_index()
    
    # Calculate cumulative percentage
    total_trials = pos_counts.sum()
    cumulative_pct = (pos_counts.cumsum() / total_trials * 100).round(1)

    print("\n--- Cumulative Data Retained by MAX_POS ---")
    for pos, pct in cumulative_pct.items():
        if pos <= 15:  # Display up to 15 in console for brevity
            print(f"MAX_POS = {pos:2d} -> Covers {pct}% of all go trials")

    # --- PLOTTING ---
    print("\n>>> Generating histogram...")
    OUTPUT_HIST.parent.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(12, 6))
    
    # Plot histogram bars for frequency
    bars = plt.bar(pos_counts.index, pos_counts.values, color='skyblue', edgecolor='black', alpha=0.8, label='Frequency of Position')
    
    # Plot a secondary axis for the cumulative percentage curve
    ax2 = plt.gca().twinx()
    ax2.plot(pos_counts.index, cumulative_pct.values, color='firebrick', marker='o', linewidth=2, label='Cumulative %')
    ax2.set_ylabel('Cumulative Percentage (%)', color='firebrick', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='firebrick')
    ax2.set_ylim(0, 105)

    # Primary axis labeling
    plt.gca().set_title('Distribution of Go Trial Positions in Runs\n(How much data is retained based on MAX_POS?)', fontsize=14, pad=15)
    plt.gca().set_xlabel('Go Trial Position within Run', fontsize=12)
    plt.gca().set_ylabel('Total Count', fontsize=12)
    
    # Set x-ticks to be integers
    max_x = int(pos_counts.index.max())
    # To keep the plot clean, limit the x-axis view to 15 if the tail is extremely long, 
    # or use the true max if it's short.
    plot_max_x = min(max_x, 20) 
    plt.gca().set_xticks(range(1, plot_max_x + 1))
    plt.gca().set_xlim(0.5, plot_max_x + 0.5)

    # Annotate cumulative percentages on the line plot for key points
    for pos, pct in cumulative_pct.items():
        if pos <= plot_max_x:
            ax2.text(pos, pct + 2, f'{pct}%', ha='center', va='bottom', color='firebrick', fontsize=9, rotation=45)

    # Add legends
    lines, labels = plt.gca().get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='center right')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_HIST, dpi=300)
    print(f">>> Histogram saved to: {OUTPUT_HIST}")

if __name__ == "__main__":
    main()