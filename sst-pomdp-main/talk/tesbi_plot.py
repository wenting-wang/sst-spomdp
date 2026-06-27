import matplotlib.pyplot as plt
import numpy as np

# Create figure with appropriate aspect ratio for 360x18 (20:1)
fig, ax = plt.subplots(figsize=(20, 2))

# Set limits
ax.set_xlim(0, 360)
ax.set_ylim(0, 18)

# Draw horizontal and vertical lines to form the grid
for i in range(19):
    ax.axhline(i, color='black', linewidth=0.5)
for i in range(361):
    ax.axvline(i, color='black', linewidth=0.5)

# Set ticks for reference but avoid cluttering
ax.set_xticks(np.arange(0, 361, 30))
ax.set_yticks(np.arange(0, 19, 3))

# Keep cells square
ax.set_aspect('equal')

# Clean up axes labels
# ax.set_xlabel('Columns (0-360)')
# ax.set_ylabel('Rows (0-18)')
# ax.set_title('18x360 Grid')

plt.tight_layout()
plt.savefig('grid.png', dpi=300)
plt.close()

##################

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set seed for reproducibility
np.random.seed(42)

# Generate a 128-dimensional vector with a mix of structure and randomness
x = np.linspace(0, 4 * np.pi, 128)
base_signal = np.sin(x) + np.linspace(-1, 1, 128) # Sine + trend
noise = np.random.randn(128) * 0.3
vector_data = base_signal + noise

# Reshape into a 1x128 matrix for the heatmap
vector_matrix = vector_data.reshape(1, 128)

# Choose a modern, "simple" (朴素) and attractive color map.
# A custom sequential palette with muted blues, greens, and grays.
# Seaborn's mako or a cubehelix palette works well.
custom_cmap = sns.cubehelix_palette(start=2, rot=0.1, dark=0.2, light=0.9, as_cmap=True)

# Create the figure and plot the heatmap
fig, ax = plt.subplots(figsize=(15, 0.8)) # Wide and short for a 1x128 vector
sns.heatmap(vector_matrix, cmap=custom_cmap, cbar=False, ax=ax,
            xticklabels=False, yticklabels=False, # Y-axis not meaningful for a single vector
            cbar_kws={'label': 'Value'})

# Set title and labels
# ax.set_title('128-Dimensional Vector Heatmap (Modern, Simple Palette)', fontsize=14, fontweight='bold')
# ax.set_xlabel('Element Index (0-127)', fontsize=12)
# ax.set_ylabel('') # No Y label

# Style tweaks for a clean look
plt.tight_layout()

# Save the figure
plt.savefig('vector_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

#########

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

# Set up the figure with 6 subplots
fig, axes = plt.subplots(1, 6, figsize=(24, 3))

# Define the fill color
fill_color = 'lightgray'

# 1. Normal Distribution
x1 = np.linspace(-4, 4, 100)
y1 = stats.norm.pdf(x1, 0, 1)
axes[0].fill_between(x1, y1, color=fill_color, edgecolor='none')

# 2. Gamma Distribution (Replaced the Uniform distribution)
x2 = np.linspace(0, 10, 100)
y2 = stats.gamma.pdf(x2, a=3)
axes[1].fill_between(x2, y2, color=fill_color, edgecolor='none')

# 3. Beta Distribution (Replaced the highly skewed Exponential)
# Using a=2, b=2 to create a symmetric, bounded curve
x3 = np.linspace(0, 1, 100)
y3 = stats.beta.pdf(x3, a=2, b=2)
axes[2].fill_between(x3, y3, color=fill_color, edgecolor='none')

# 4. Logistic Distribution
x4 = np.linspace(-5, 5, 100)
y4 = stats.logistic.pdf(x4, 0, 1)
axes[3].fill_between(x4, y4, color=fill_color, edgecolor='none')

# 5. Lognormal Distribution
x5 = np.linspace(0, 3, 100)
y5 = stats.lognorm.pdf(x5, 0.5)
axes[4].fill_between(x5, y5, color=fill_color, edgecolor='none')

# 6. Weibull Distribution
x6 = np.linspace(0, 2.5, 100)
y6 = stats.weibull_min.pdf(x6, 1.5)
axes[5].fill_between(x6, y6, color=fill_color, edgecolor='none')

# Remove all axes, borders, and ticks
for ax in axes:
    ax.axis('off')

# Adjust layout and save directly without showing
plt.tight_layout()
plt.savefig('distributions.png', bbox_inches='tight', transparent=True)


