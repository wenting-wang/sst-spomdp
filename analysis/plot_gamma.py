import numpy as np
import matplotlib.pyplot as plt

def save_subjective_hazard_plot():
    # Objective hazard values
    hazard_values = np.array([
        0.07252758, 0.14257722, 0.18957347, 0.22732497, 0.25946473, 
        0.28769288, 0.31298041, 0.33594786, 0.35702204, 0.37651227, 
        0.39465164, 0.41162125, 0.42756525, 0.44260074, 0.45682439, 
        0.47031717, 0.48314776, 0.49537495, 0.50704962, 0.51821611
    ])
    
    # Updated to 9 values from 0.1 to 5.0
    gammas = np.linspace(0.1, 5.0, 9)
    
    plt.figure(figsize=(10, 6))
    trials = range(1, 21)
    
    # Select a colormap
    cmap = plt.get_cmap('viridis')
    
    # Generate colors based on the length of gammas
    colors = cmap(np.linspace(0, 1, len(gammas)))
    
    # Iterate through gammas and colors
    for gamma, color in zip(gammas, colors):
        h_subj = hazard_values ** gamma
        plt.plot(trials, h_subj, marker='.', color=color, label=f'Gamma = {gamma:.2f}')
        
    # Formatting the plot
    plt.title('Subjective Hazard over 20 Consecutive Go Trials')
    plt.xlabel('Trial Number (Run Length)')
    plt.ylabel('Subjective Hazard')
    plt.xticks(trials)
    
    plt.legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # Save the plot instead of displaying it
    output_filename = 'subjective_hazard_gradient.png'
    plt.savefig(output_filename, dpi=300)
    
    # Close the figure to free up memory
    plt.close()

if __name__ == '__main__':
    save_subjective_hazard_plot()