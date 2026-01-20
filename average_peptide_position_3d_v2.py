#%%
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# =============================================================================
# CONFIGURATION: Add your CSV file paths here
# =============================================================================
# csv_files = [
#     '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/BB10-1/all_files/mBG17_BB10-1_combined_data.csv',
#     '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/BB10-2/all_files/mBG17_BB10-2_combined_data.csv',
#     '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/BB10-3/all_files/mBG17_BB10-3_combined_data.csv',
#     '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/BB10-4/all_files/mBG17_BB10-4_combined_data.csv',
#     '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/BB10-5/all_files/mBG17_BB10-5_combined_data.csv'
# ]

csv_files = [
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv'
]

# Optional: Assign labels to each dataset
dataset_labels = [
    'BB10f', 'BB10f2'
]

# =============================================================================
# READ AND COMBINE CSV FILES
# =============================================================================
dataframes = []
for i, csv_file in enumerate(csv_files):
    try:
        df = pd.read_csv(csv_file)
        # Add a column to identify which dataset each point came from
        df['dataset_index'] = i
        df['dataset_label'] = dataset_labels[i] if i < len(dataset_labels) else f'Dataset {i+1}'
        dataframes.append(df)
        print(f"Loaded: {csv_file} ({len(df)} points)")
    except FileNotFoundError:
        print(f"Warning: File not found - {csv_file}")
    except Exception as e:
        print(f"Error loading {csv_file}: {e}")

if not dataframes:
    raise ValueError("No CSV files were successfully loaded!")

# Combine all dataframes
df_combined = pd.concat(dataframes, ignore_index=True)

print(f"\nTotal data points: {len(df_combined)}")
print(f"Number of datasets: {len(dataframes)}")

# =============================================================================
# CREATE THE 3D PLOT
# =============================================================================
fig = plt.figure(figsize=(15, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot all data points with color mapping based on pLDDT
scatter = ax.scatter(df_combined['ave_x'], df_combined['ave_y'], df_combined['ave_z'], 
                    c=df_combined['pLDDT'], cmap='jet', 
                    s=30, alpha=0.8)

# Find and highlight mBG17 reference point from all datasets
mbg17_data = df_combined[df_combined['Name'].str.contains('mBG17', case=False, na=False)]
if not mbg17_data.empty:
    ax.scatter(mbg17_data['ave_x'], mbg17_data['ave_y'], mbg17_data['ave_z'], 
               c='magenta', marker='*', s=600, alpha=1.0, 
               edgecolors='black', linewidth=2, label='mBG17 Reference')
    print(f"\nFound {len(mbg17_data)} mBG17 reference points")

# Set labels and title
ax.set_xlabel('Ave. X Coordinates')
ax.set_ylabel('Ave. Y Coordinates')
ax.set_zlabel('Ave. Z Coordinates')
ax.set_title('3D Scatter Plot: Average Coordinates with pLDDT Color Mapping (Multiple Datasets)')

# Set color range for the scatter plot
scatter.set_clim(0, 100)

# Add color bar
cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, aspect=20)
cbar.set_label('pLDDT Score', rotation=270, labelpad=20)

# Add legend only if mBG17 reference points exist
if not mbg17_data.empty:
    ax.legend(loc='upper right')

# Improve the layout
plt.tight_layout()

# Display the plot
plt.show()

# =============================================================================
# CALCULATE PYMOL ORIENTATION
# =============================================================================
def get_pymol_orientation(ax):
    """Calculate PyMOL orientation parameters from matplotlib 3D axis"""
    elev = ax.elev
    azim = ax.azim
    
    xlim = ax.get_xlim()
    ylim = ax.get_ylim() 
    zlim = ax.get_zlim()
    
    center_x = (xlim[0] + xlim[1]) / 2
    center_y = (ylim[0] + ylim[1]) / 2
    center_z = (zlim[0] + zlim[1]) / 2
    
    return {
        'elev': elev,
        'azim': azim,
        'center': [center_x, center_y, center_z],
        'xlim': xlim,
        'ylim': ylim,
        'zlim': zlim
    }

view_info = get_pymol_orientation(ax)

# =============================================================================
# PRINT STATISTICS
# =============================================================================
print("\n" + "="*70)
print("STATISTICS:")
print("="*70)
for i, df in enumerate(dataframes):
    label = df['dataset_label'].iloc[0]
    print(f"\n{label}:")
    print(f"  Points: {len(df)}")
    print(f"  X range: {df['ave_x'].min():.2f} to {df['ave_x'].max():.2f}")
    print(f"  Y range: {df['ave_y'].min():.2f} to {df['ave_y'].max():.2f}")
    print(f"  Z range: {df['ave_z'].min():.2f} to {df['ave_z'].max():.2f}")
    print(f"  pLDDT range: {df['pLDDT'].min():.2f} to {df['pLDDT'].max():.2f}")

print(f"\nCombined data:")
print(f"  Total points: {len(df_combined)}")
print(f"  X range: {df_combined['ave_x'].min():.2f} to {df_combined['ave_x'].max():.2f}")
print(f"  Y range: {df_combined['ave_y'].min():.2f} to {df_combined['ave_y'].max():.2f}")
print(f"  Z range: {df_combined['ave_z'].min():.2f} to {df_combined['ave_z'].max():.2f}")
print(f"Current matplotlib view - Elevation: {view_info['elev']:.1f}°, Azimuth: {view_info['azim']:.1f}°")

# =============================================================================
# PYMOL COMMANDS
# =============================================================================
print("\n" + "="*70)
print("COPY THESE COMMANDS TO PYMOL:")
print("="*70)
print("# 1. Load and setup structure")
print("load /Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/mBG17_peptide_aligned.pdb")
print("hide everything")
print("show cartoon, chain A")
print("show sticks, chain B")
print("color green, chain A")
print("color purple, chain B")
print("bg_color white")
print()

print("# 2. CENTER AND ORIENT THE STRUCTURE")
print(f"center resi 1-999")
print()

print("# 3. ROTATION METHOD")
print("reset")
print("turn x, 0")
print("turn y, 0")
print("turn z, 0")
print()
print(f"turn x, {-view_info['elev']:.1f}")
print(f"turn y, {view_info['azim'] - 90:.1f}")
print()

print("# 4. ZOOM AND POSITION")
print("zoom center, 15")
print()

print("# 5. SAVE THE IMAGE")
print("ray 1200, 900")
print("png structure_overlay.png, dpi=300")
print()

print("# 6. GET THE FINAL VIEW MATRIX")
print("get_view")
print()

# =============================================================================
# PNG OVERLAY FUNCTION
# =============================================================================
def add_png_overlay(ax, png_file, alpha=0.5):
    """Add a PNG image as an overlay to the 3D plot"""
    try:
        import matplotlib.image as mpimg
        
        img = mpimg.imread(png_file)
        
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        zlim = ax.get_zlim()
        
        xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], img.shape[1]),
                            np.linspace(ylim[0], ylim[1], img.shape[0]))
        
        zz = np.full_like(xx, zlim[0] - (zlim[1] - zlim[0]) * 0.1)
        
        ax.plot_surface(xx, yy, zz, facecolors=img, alpha=alpha, shade=False)
        
        print(f"PNG overlay added successfully: {png_file}")
        plt.show()
        
    except FileNotFoundError:
        print(f"PNG file not found: {png_file}")
    except Exception as e:
        print(f"Error adding PNG overlay: {e}")

print("\n" + "="*70)
print("After saving PNG from PyMOL, run:")
print("add_png_overlay(ax, 'structure_overlay.png', alpha=0.5)")
print("="*70)
# %%
# import pandas as pd
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import numpy as np

# import pandas as pd
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
# import numpy as np

# # Read the CSV file
# df = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/all_files_finenet2/mBG17_BB4_finenet2_combined_data.csv')

# # Create the 3D plot
# fig = plt.figure(figsize=(15, 10))
# ax = fig.add_subplot(111, projection='3d')

# # Create the scatter plot with color mapping based on pLDDT
# # Using 'jet' colormap and high transparency to see overlapping points
# scatter = ax.scatter(df['ave_x'], df['ave_y'], df['ave_z'], 
#                     c=df['pLDDT'], cmap='jet', 
#                     s=30, alpha=0.8)

# # Find and highlight mBG17 reference point from CSV data
# mbg17_data = df[df['Name'].str.contains('mBG17', case=False, na=False)]
# if not mbg17_data.empty:
#     ax.scatter(mbg17_data['ave_x'], mbg17_data['ave_y'], mbg17_data['ave_z'], 
#                c='magenta', marker='*', s=600, alpha=1.0, 
#                edgecolors='black', linewidth=2, label='mBG17 Reference')

# # Set axis limits based on your reference plot
# # ax.set_xlim(-10, 30)
# # ax.set_ylim(-30, 10)
# # ax.set_zlim(-10, 5)

# # Set labels and title
# ax.set_xlabel('Ave. X Coordinates')
# ax.set_ylabel('Ave. Y Coordinates')
# ax.set_zlabel('Ave. Z Coordinates')
# ax.set_title('3D Scatter Plot: Average Coordinates with pLDDT Color Mapping')

# # Set color range for the scatter plot
# scatter.set_clim(0, 100)  # Set color range from 0 to 100

# # Add color bar with specified range (0-100)
# cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, aspect=20)
# cbar.set_label('pLDDT Score', rotation=270, labelpad=20)

# # Add legend
# ax.legend(loc='upper right')

# # Improve the layout
# plt.tight_layout()

# # Display the plot
# plt.show()

# # Calculate PyMOL orientation based on matplotlib 3D plot
# def get_pymol_orientation(ax):
#     """
#     Calculate PyMOL orientation parameters from matplotlib 3D axis
#     """
#     # Get matplotlib viewing angles
#     elev = ax.elev  # elevation angle (up/down rotation)
#     azim = ax.azim  # azimuth angle (left/right rotation)
    
#     # Get data bounds for centering
#     xlim = ax.get_xlim()
#     ylim = ax.get_ylim() 
#     zlim = ax.get_zlim()
    
#     center_x = (xlim[0] + xlim[1]) / 2
#     center_y = (ylim[0] + ylim[1]) / 2
#     center_z = (zlim[0] + zlim[1]) / 2
    
#     return {
#         'elev': elev,
#         'azim': azim,
#         'center': [center_x, center_y, center_z],
#         'xlim': xlim,
#         'ylim': ylim,
#         'zlim': zlim
#     }

# # Get current matplotlib view parameters
# view_info = get_pymol_orientation(ax)

# # Print statistics
# print(f"Data points: {len(df)}")
# print(f"Data ranges - X: {df['ave_x'].min():.2f} to {df['ave_x'].max():.2f}")
# print(f"             Y: {df['ave_y'].min():.2f} to {df['ave_y'].max():.2f}")
# print(f"             Z: {df['ave_z'].min():.2f} to {df['ave_z'].max():.2f}")
# print(f"Current matplotlib view - Elevation: {view_info['elev']:.1f}°, Azimuth: {view_info['azim']:.1f}°")

# # Print PyMOL commands
# print("\n" + "="*70)
# print("COPY THESE COMMANDS TO PYMOL:")
# print("="*70)
# print("# 1. Load and setup structure")
# print("load /Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/mBG17_peptide_aligned.pdb")
# print("hide everything")
# print("show cartoon, chain A")
# print("show sticks, chain B")
# print("color green, chain A")
# print("color purple, chain B")
# print("bg_color white")
# print()

# print("# 2. CENTER AND ORIENT THE STRUCTURE")
# print("# First, center on your data region")
# print(f"center resi 1-999")  # Center on all residues first
# print()

# print("# 3. ROTATION METHOD (try this first - easier to understand)")
# print("reset")
# print("turn x, 0  # Reset rotations")
# print("turn y, 0")
# print("turn z, 0")
# print()
# print("# Apply rotations to match matplotlib view:")
# print(f"# Matplotlib elevation: {view_info['elev']:.1f}° (up/down)")
# print(f"# Matplotlib azimuth: {view_info['azim']:.1f}° (left/right)")
# print()
# print("# Convert to PyMOL rotations (approximate):")
# print(f"turn x, {-view_info['elev']:.1f}  # Negative elevation for x-rotation")
# print(f"turn y, {view_info['azim'] - 90:.1f}  # Adjusted azimuth for y-rotation")
# print()
# print("# Fine-tune manually if needed:")
# print("# turn x, +/-10  # Adjust up/down")
# print("# turn y, +/-10  # Adjust left/right") 
# print("# turn z, +/-10  # Adjust roll")
# print()

# print("# 4. ALTERNATIVE: MANUAL STEP-BY-STEP ROTATION")
# print("# If the above doesn't work, try manually:")
# print("reset")
# print("# Rotate step by step and compare with your matplotlib plot")
# print("turn y, 30   # Start with this")
# print("turn x, -20  # Then this")
# print("turn z, 0    # Usually not needed")
# print()

# print("# 5. ZOOM AND POSITION")
# print("zoom center, 15  # Adjust zoom level")
# print(f"# translate axis, distance  # Use this to fine-tune position")
# print()

# print("# 6. SAVE THE IMAGE")
# print("ray 1200, 900")
# print("png structure_overlay.png, dpi=300")
# print()

# print("# 7. GET THE FINAL VIEW MATRIX (after manual adjustment)")
# print("get_view")
# print("# Copy this output and save it for future use")
# print()

# print("="*70)
# print("MANUAL ALIGNMENT TIPS:")
# print("="*70)
# print("1. Load your PDB in PyMOL")
# print("2. Run the rotation commands above")
# print("3. Compare with your matplotlib plot")
# print("4. Use 'turn x, angle', 'turn y, angle', 'turn z, angle' to fine-tune")
# print("5. Use 'zoom center, distance' to adjust zoom")
# print("6. When satisfied, run 'get_view' to save the view matrix")
# print("7. Save the PNG and use add_png_overlay() function")
# print()

# print("Current matplotlib viewing angles for reference:")
# print(f"- Elevation (up/down): {view_info['elev']:.1f}°")
# print(f"- Azimuth (left/right): {view_info['azim']:.1f}°")
# print()
# print("Try these PyMOL commands and adjust as needed!")

# # Function to add PNG overlay to the plot
# def add_png_overlay(ax, png_file, alpha=0.5):
#     """
#     Add a PNG image as an overlay to the 3D plot
#     """
#     try:
#         import matplotlib.image as mpimg
        
#         # Read the PNG image
#         img = mpimg.imread(png_file)
        
#         # Get current axis limits
#         xlim = ax.get_xlim()
#         ylim = ax.get_ylim()
#         zlim = ax.get_zlim()
        
#         # Position the image in the background
#         xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], img.shape[1]),
#                             np.linspace(ylim[0], ylim[1], img.shape[0]))
        
#         # Place image at the back of the plot
#         zz = np.full_like(xx, zlim[0] - (zlim[1] - zlim[0]) * 0.1)
        
#         # Add the image as a surface
#         ax.plot_surface(xx, yy, zz, facecolors=img, alpha=alpha, shade=False)
        
#         print(f"PNG overlay added successfully: {png_file}")
#         plt.show()
        
#     except FileNotFoundError:
#         print(f"PNG file not found: {png_file}")
#         print("Save the image from PyMOL first using the commands above")
#     except Exception as e:
#         print(f"Error adding PNG overlay: {e}")

# print("\n" + "="*70)
# print("After saving PNG from PyMOL, run:")
# print("add_png_overlay(ax, 'structure_overlay.png', alpha=0.5)")
# print("="*70)
# # %%
