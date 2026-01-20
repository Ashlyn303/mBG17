import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.colors import LinearSegmentedColormap

# Read the CSV data
directory = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_001_rosetta'
df = pd.read_csv(directory+'/output_sequence_1-3585.csv')

# Create a figure with subplots
plt.style.use('default')
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Relationships between pLDDT and Various Metrics', fontsize=14)

# Flatten axes for easier iteration
axes = axes.flatten()

# Define the columns to plot against pLDDT
columns_to_plot = [
    'sc_value',
    'dG_separated',
    'dG_separated/dSASAx100',
    'hbonds_int',
    'hbond_E_fraction'
]

# Create custom colormap from blue to red
colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
n_bins = 1000
cmap = LinearSegmentedColormap.from_list("custom", colors, N=n_bins)

# Create hexbin plots
for i, col in enumerate(columns_to_plot):
    # Create hexbin plot
    hb = axes[i].hexbin(df['pLDDT'], df[col], 
                       gridsize=20,  # Adjust this value to change the hex bin size
                       cmap=cmap,
                       mincnt=1,     # Minimum number of points required to create a hexagon
                       bins='log',   # Use logarithmic binning for better color distribution
                       )
    
    axes[i].set_title(f'pLDDT vs {col}')
    axes[i].set_xlabel('pLDDT')
    axes[i].set_ylabel(col)
    axes[i].grid(True, linestyle='--', alpha=0.3)
    
    # Add trend line
    z = np.polyfit(df['pLDDT'], df[col], 1)
    p = np.poly1d(z)
    axes[i].plot(df['pLDDT'], p(df['pLDDT']), "w--", alpha=0.8, linewidth=2)
    
    # Add correlation coefficient
    corr = df['pLDDT'].corr(df[col])
    axes[i].text(0.05, 0.95, f'r = {corr:.3f}', 
                transform=axes[i].transAxes, 
                bbox=dict(facecolor='white', alpha=0.8))
    
    # Add colorbar
    cb = plt.colorbar(hb, ax=axes[i])
    cb.set_label('log10(N points)')

# Remove the extra subplot
axes[-1].remove()

# Adjust layout
plt.tight_layout()

# Define the save path
save_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_001_rosetta'

# Create the directory if it doesn't exist
os.makedirs(save_path, exist_ok=True)

# Save plots in both PNG and SVG formats
png_filename = os.path.join(save_path, 'pLDDT_correlations_density.png')
svg_filename = os.path.join(save_path, 'pLDDT_correlations_density.svg')

# Save as PNG with specified DPI
plt.savefig(png_filename, dpi=300, bbox_inches='tight')

# Save as SVG
plt.savefig(svg_filename, format='svg', bbox_inches='tight')

plt.show()

# Print correlation matrix
correlation_columns = ['pLDDT'] + columns_to_plot
correlation_matrix = df[correlation_columns].corr()['pLDDT'].sort_values(ascending=False)
print("\nCorrelation with pLDDT:")
print(correlation_matrix)

# Save correlation matrix to a text file
correlation_file = os.path.join(save_path, 'pLDDT_correlations.txt')
with open(correlation_file, 'w') as f:
    f.write("Correlation with pLDDT:\n")
    f.write(correlation_matrix.to_string())
