#%%
#!/usr/bin/env python3
"""
PDB Coordinate Range Analysis with Chain B Backbone Reference Point
and 2D Backbone Visualization Plots
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib as mpl
# REFERENCE PDB
REFERENCE_PDB = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_peptide_aligned.pdb"
output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/02_mdtraj_comparison_analysis"

# YOUR GIVEN REFERENCE POINT (Chain B backbone CA average from your script)
REFERENCE_X = 0.2818
REFERENCE_Y = 0.8044
REFERENCE_Z = -1.0569


def set_plot_style(small_size=18, medium_size=22, large_size=26, 
                   figsize=(12, 8), linewidth=3, tick_width=2, tick_length=8,
                   labelpad=10):
    """
    Set comprehensive matplotlib styling. Call this function at the start 
    of any script to apply consistent styling.
    
    Parameters:
    -----------
    small_size : int
        Size for tick labels, legend, general text
    medium_size : int  
        Size for axis labels
    large_size : int
        Size for titles
    figsize : tuple
        Default figure size (width, height)
    linewidth : int
        Default line width
    tick_width : float
        Width/thickness of tick marks
    tick_length : float
        Length of tick marks
    labelpad : float
        Padding between axis labels and axes (in points)
    """
    plt.rc('font', size=small_size)
    plt.rc('axes', titlesize=medium_size)
    plt.rc('axes', labelsize=large_size)
    plt.rc('xtick', labelsize=large_size)
    plt.rc('ytick', labelsize=large_size)
    plt.rc('legend', fontsize=medium_size)
    plt.rc('figure', titlesize=small_size)
    plt.rc('lines', linewidth=linewidth)
    plt.rc('lines', markersize=10)
    plt.rc('axes', linewidth=2)
    
    # Figure settings
    mpl.rcParams['figure.figsize'] = figsize
    mpl.rcParams['figure.dpi'] = 100
    mpl.rcParams['savefig.dpi'] = 300
    
    # Grid settings
    mpl.rcParams['axes.grid'] = True
    mpl.rcParams['grid.alpha'] = 0.3
    
    # Tick settings - thickness, length, and direction
    mpl.rcParams['xtick.major.width'] = tick_width
    mpl.rcParams['ytick.major.width'] = tick_width
    mpl.rcParams['xtick.minor.width'] = tick_width * 0.6
    mpl.rcParams['ytick.minor.width'] = tick_width * 0.6
    mpl.rcParams['xtick.major.size'] = tick_length
    mpl.rcParams['ytick.major.size'] = tick_length
    mpl.rcParams['xtick.minor.size'] = tick_length * 0.6
    mpl.rcParams['ytick.minor.size'] = tick_length * 0.6
    
    # Tick direction: 'in', 'out', or 'inout'
    mpl.rcParams['xtick.direction'] = 'in'
    mpl.rcParams['ytick.direction'] = 'in'
    
    # Only show ticks on left and bottom (standard positioning)
    mpl.rcParams['xtick.top'] = False
    mpl.rcParams['ytick.right'] = False
    
    # Axis label padding - creates space between labels and axes
    mpl.rcParams['axes.labelpad'] = labelpad

def get_backbone_coords_by_chain(pdb_file):
    """Extract backbone CA coordinates organized by chain"""
    chain_coords = {}
    
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                atom_name = line[12:16].strip()
                chain_id = line[21:22].strip()
                
                # Get CA atoms (backbone)
                if atom_name == 'CA':
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    
                    if chain_id not in chain_coords:
                        chain_coords[chain_id] = []
                    chain_coords[chain_id].append([x, y, z])
    
    # Convert to numpy arrays
    for chain_id in chain_coords:
        chain_coords[chain_id] = np.array(chain_coords[chain_id])
    
    return chain_coords

def get_protein_bounds_from_pdb(pdb_file):
    """Extract coordinate bounds from entire PDB file"""
    coords = []
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
                coords.append([x, y, z])
    
    coords = np.array(coords)
    return {
        'x_min': coords[:, 0].min(),
        'x_max': coords[:, 0].max(),
        'y_min': coords[:, 1].min(),
        'y_max': coords[:, 1].max(),
        'z_min': coords[:, 2].min(),
        'z_max': coords[:, 2].max()
    }

def get_chain_b_ca_average(pdb_file):
    """
    Calculate average XYZ position of chain B CA atoms (matching your script).
    This is the reference point you're using.
    """
    ca_coords = []
    
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                atom_name = line[12:16].strip()
                chain_id = line[21:22].strip()
                
                # Get chain B CA atoms (matching your script logic)
                if chain_id == 'B' and atom_name == 'CA':
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    ca_coords.append([x, y, z])
    
    if not ca_coords:
        print("Warning: No chain B CA atoms found!")
        return None
    
    ca_coords = np.array(ca_coords)
    ave_x, ave_y, ave_z = np.mean(ca_coords, axis=0)
    
    return {
        'x': ave_x,
        'y': ave_y,
        'z': ave_z,
        'n_atoms': len(ca_coords)
    }

def plot_backbone_projections(chain_coords, reference_point, output_dir, output_prefix="backbone_plots"):
    """
    Create three 2D plots showing XY, XZ, and YZ projections of backbone atoms
    colored by chain, with magenta star at the reference point (Chain B CA average)
    """
    # Define distinct colors for chains with green for chain B
    chains = sorted(chain_coords.keys())
    # Custom color scheme with more distinctive colors
    color_palette = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd',
                     '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    chain_colors = {}
    for i, chain in enumerate(chains):
        if chain == 'B':
            chain_colors[chain] = '#2ca02c'  # Green for chain B
        elif chain == 'A':
            chain_colors[chain] = '#1f77b4'  # Blue for chain A
        else:
            chain_colors[chain] = color_palette[i % len(color_palette)]
    
    # Collect all coordinates to find minimal limits
    all_coords = np.vstack([chain_coords[chain] for chain in chains])
    
    # Calculate minimal limits for each projection
    print("\n" + "=" * 70)
    print("MINIMAL AXIS LIMITS FOR EACH PROJECTION")
    print("=" * 70)
    
    # XY projection limits
    x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
    y_min, y_max = all_coords[:, 1].min(), all_coords[:, 1].max()
    print(f"\nXY Projection (Top View):")
    print(f"  X-axis: [{x_min:.2f}, {x_max:.2f}] Å (range: {x_max - x_min:.2f} Å)")
    print(f"  Y-axis: [{y_min:.2f}, {y_max:.2f}] Å (range: {y_max - y_min:.2f} Å)")
    
    # XZ projection limits
    z_min, z_max = all_coords[:, 2].min(), all_coords[:, 2].max()
    print(f"\nXZ Projection (Front View):")
    print(f"  X-axis: [{x_min:.2f}, {x_max:.2f}] Å (range: {x_max - x_min:.2f} Å)")
    print(f"  Z-axis: [{z_min:.2f}, {z_max:.2f}] Å (range: {z_max - z_min:.2f} Å)")
    
    # YZ projection limits
    print(f"\nYZ Projection (Side View):")
    print(f"  Y-axis: [{y_min:.2f}, {y_max:.2f}] Å (range: {y_max - y_min:.2f} Å)")
    print(f"  Z-axis: [{z_min:.2f}, {z_max:.2f}] Å (range: {z_max - z_min:.2f} Å)")
    
    print("\n" + "=" * 70)
    
    # Create figure with three subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot XY projection
    ax = axes[0]
    for chain_id in chains:
        coords = chain_coords[chain_id]
        ax.scatter(coords[:, 0], coords[:, 1], c=[chain_colors[chain_id]],
                   label=f'Chain {chain_id}', alpha=0.6, s=30)
    ax.scatter(reference_point[0], reference_point[1], marker='*',
               c='magenta', s=400, edgecolors='black', linewidths=1.5,
               label='Chain B CA Avg', zorder=10)
    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_title('XY Projection (Top View)', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    # Plot XZ projection
    ax = axes[1]
    for chain_id in chains:
        coords = chain_coords[chain_id]
        ax.scatter(coords[:, 0], coords[:, 2], c=[chain_colors[chain_id]],
                   label=f'Chain {chain_id}', alpha=0.6, s=30)
    ax.scatter(reference_point[0], reference_point[2], marker='*',
               c='magenta', s=400, edgecolors='black', linewidths=1.5,
               label='Chain B CA Avg', zorder=10)
    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Z (Å)')
    ax.set_title('XZ Projection (Front View)', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    ax.invert_yaxis()
    
    # Plot YZ projection
    ax = axes[2]
    for chain_id in chains:
        coords = chain_coords[chain_id]
        ax.scatter(coords[:, 1], coords[:, 2], c=[chain_colors[chain_id]],
                   label=f'Chain {chain_id}', alpha=0.6, s=30)
    ax.scatter(reference_point[1], reference_point[2], marker='*',
               c='magenta', s=400, edgecolors='black', linewidths=1.5,
               label='Chain B CA Avg', zorder=10)
    ax.set_xlabel('Y (Å)')
    ax.set_ylabel('Z (Å)')
    ax.set_title('YZ Projection (Side View)', fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    # Save figure
    output_file = f"{output_prefix}.svg"
    
    plt.savefig(os.path.join(output_dir, output_file), dpi=300, bbox_inches='tight')
    print(f"\nBackbone projection plots saved to: {output_file}")
    plt.show()

def calculate_suggested_extents(bounds, reference_x, reference_y, reference_z, padding_factor=1.5):
    """
    Calculate suggested extent values for overlay images centered on given reference point.
    """
    # Calculate widths with padding
    width_x = (bounds['x_max'] - bounds['x_min']) * padding_factor
    width_y = (bounds['y_max'] - bounds['y_min']) * padding_factor
    width_z = (bounds['z_max'] - bounds['z_min']) * padding_factor
    
    # Calculate extents [left, right, bottom, top] centered on reference point
    extents = {
        'XY': [
            reference_x - width_x/2,  # left
            reference_x + width_x/2,  # right
            reference_y - width_y/2,  # bottom
            reference_y + width_y/2   # top
        ],
        'XZ': [
            reference_x - width_x/2,  # left
            reference_x + width_x/2,  # right
            reference_z - width_z/2,  # bottom
            reference_z + width_z/2   # top
        ],
        'YZ': [
            reference_y - width_y/2,  # left
            reference_y + width_y/2,  # right
            reference_z - width_z/2,  # bottom
            reference_z + width_z/2   # top
        ]
    }
    
    return extents

def analyze_reference_pdb(pdb_file):
    """Analyze reference PDB and display coordinate ranges with suggested extents"""
    print("\n" + "=" * 70)
    print("REFERENCE PDB COORDINATE ANALYSIS")
    print("=" * 70)
    
    if not os.path.exists(pdb_file):
        print(f"Error: PDB file not found at {pdb_file}")
        return None
    
    # Get overall PDB bounds
    bounds = get_protein_bounds_from_pdb(pdb_file)
    
    print(f"\nPDB File: {pdb_file}")
    print(f"\nOverall PDB Coordinate Ranges (all atoms):")
    print(f"  X: [{bounds['x_min']:.2f}, {bounds['x_max']:.2f}] Å (width: {bounds['x_max']-bounds['x_min']:.2f} Å)")
    print(f"  Y: [{bounds['y_min']:.2f}, {bounds['y_max']:.2f}] Å (width: {bounds['y_max']-bounds['y_min']:.2f} Å)")
    print(f"  Z: [{bounds['z_min']:.2f}, {bounds['z_max']:.2f}] Å (width: {bounds['z_max']-bounds['z_min']:.2f} Å)")
    
    overall_center = np.array([
        (bounds['x_min'] + bounds['x_max']) / 2,
        (bounds['y_min'] + bounds['y_max']) / 2,
        (bounds['z_min'] + bounds['z_max']) / 2
    ])
    
    print(f"\nOverall PDB Center: ({overall_center[0]:.2f}, {overall_center[1]:.2f}, {overall_center[2]:.2f}) Å")
    
    # Verify the calculated chain B CA average
    print("\n" + "=" * 70)
    print("CHAIN B CA ATOMS ANALYSIS (From PDB)")
    print("=" * 70)
    
    calculated_ref = get_chain_b_ca_average(pdb_file)
    
    if calculated_ref:
        print(f"\nCalculated from PDB file:")
        print(f"  Number of Chain B CA atoms: {calculated_ref['n_atoms']}")
        print(f"  Average X: {calculated_ref['x']:.4f}")
        print(f"  Average Y: {calculated_ref['y']:.4f}")
        print(f"  Average Z: {calculated_ref['z']:.4f}")
        
        print(f"\nYour given reference point (from script):")
        print(f"  REFERENCE_X = {REFERENCE_X:.4f}")
        print(f"  REFERENCE_Y = {REFERENCE_Y:.4f}")
        print(f"  REFERENCE_Z = {REFERENCE_Z:.4f}")
        
        # Check if they match
        diff_x = abs(calculated_ref['x'] - REFERENCE_X)
        diff_y = abs(calculated_ref['y'] - REFERENCE_Y)
        diff_z = abs(calculated_ref['z'] - REFERENCE_Z)
        
        if diff_x < 0.001 and diff_y < 0.001 and diff_z < 0.001:
            print(f"\n✓ Values match! Your reference point is correct.")
        else:
            print(f"\n⚠ Slight differences detected:")
            print(f"  ΔX = {diff_x:.4f} Å")
            print(f"  ΔY = {diff_y:.4f} Å")
            print(f"  ΔZ = {diff_z:.4f} Å")
    
    # Calculate offset from overall center
    offset_x = REFERENCE_X - overall_center[0]
    offset_y = REFERENCE_Y - overall_center[1]
    offset_z = REFERENCE_Z - overall_center[2]
    
    print(f"\nOffset of Chain B CA average from Overall PDB Center:")
    print(f"  ΔX = {offset_x:+.2f} Å")
    print(f"  ΔY = {offset_y:+.2f} Å")
    print(f"  ΔZ = {offset_z:+.2f} Å")
    
    # Calculate suggested extents with different padding factors
    print("\n" + "=" * 70)
    print("SUGGESTED OVERLAY IMAGE EXTENTS")
    print("(Centered on Chain B CA Average Position)")
    print("=" * 70)
    
    for padding_factor in [1.5, 2.0, 2.5, 3.0]:
        extents = calculate_suggested_extents(bounds, REFERENCE_X, REFERENCE_Y, REFERENCE_Z, padding_factor)
        
        print(f"\nWith padding factor {padding_factor}x:")
        print(f"  XY extent: [{extents['XY'][0]:.2f}, {extents['XY'][1]:.2f}, {extents['XY'][2]:.2f}, {extents['XY'][3]:.2f}]")
        print(f"  XZ extent: [{extents['XZ'][0]:.2f}, {extents['XZ'][1]:.2f}, {extents['XZ'][2]:.2f}, {extents['XZ'][3]:.2f}]")
        print(f"  YZ extent: [{extents['YZ'][0]:.2f}, {extents['YZ'][1]:.2f}, {extents['YZ'][2]:.2f}, {extents['YZ'][3]:.2f}]")
    
    print("\n" + "=" * 70)
    print("USAGE IN CODE:")
    print("=" * 70)
    
    # Use 2.0 as the recommended default
    recommended_extents = calculate_suggested_extents(bounds, REFERENCE_X, REFERENCE_Y, REFERENCE_Z, 2.0)
    
    print(f"""
# Reference point (Chain B CA backbone average - matching your script)
REFERENCE_X = {REFERENCE_X:.4f}
REFERENCE_Y = {REFERENCE_Y:.4f}
REFERENCE_Z = {REFERENCE_Z:.4f}

# Overlay configuration (padding factor 2.0x, centered on Chain B CA average)
OVERLAY_CONFIG = {{
    'XY': {{
        'enabled': True,
        'path': IMAGE_PATHS['XY'],
        'alpha': 0.7,
        'extent': [{recommended_extents['XY'][0]:.2f}, {recommended_extents['XY'][1]:.2f}, {recommended_extents['XY'][2]:.2f}, {recommended_extents['XY'][3]:.2f}]
    }},
    'XZ': {{
        'enabled': True,
        'path': IMAGE_PATHS['XZ'],
        'alpha': 0.7,
        'extent': [{recommended_extents['XZ'][0]:.2f}, {recommended_extents['XZ'][1]:.2f}, {recommended_extents['XZ'][2]:.2f}, {recommended_extents['XZ'][3]:.2f}]
    }},
    'YZ': {{
        'enabled': True,
        'path': IMAGE_PATHS['YZ'],
        'alpha': 0.7,
        'extent': [{recommended_extents['YZ'][0]:.2f}, {recommended_extents['YZ'][1]:.2f}, {recommended_extents['YZ'][2]:.2f}, {recommended_extents['YZ'][3]:.2f}]
    }}
}}
""")
    
    print("=" * 70)
    print("\nNote: This matches the reference point calculation from your plotting script")
    print("where you calculate: ave_x = np.mean(CA coords[:,0]) for chain B CA atoms")
    print("=" * 70)
    
    return {'bounds': bounds, 'reference': (REFERENCE_X, REFERENCE_Y, REFERENCE_Z)}

def main():
    """Main analysis function"""
    set_plot_style()
    
    print("Starting PDB Coordinate Analysis...")
    print("=" * 70)
    
    # Analyze reference PDB
    results = analyze_reference_pdb(REFERENCE_PDB)
    
    if results:
        print("\nAnalysis complete!")
        print("\nThe extents are centered on your Chain B CA backbone average position,")
        print("matching the reference point used in your plotting script.")
        
        # Generate 2D backbone projection plots
        print("\n" + "=" * 70)
        print("GENERATING 2D BACKBONE PROJECTION PLOTS")
        print("=" * 70)
        
        chain_coords = get_backbone_coords_by_chain(REFERENCE_PDB)
        print(f"\nFound chains: {sorted(chain_coords.keys())}")
        for chain_id in sorted(chain_coords.keys()):
            print(f"  Chain {chain_id}: {len(chain_coords[chain_id])} CA atoms")
        
        reference_point = (REFERENCE_X, REFERENCE_Y, REFERENCE_Z)
        plot_backbone_projections(chain_coords, reference_point, output_dir=output_folder, output_prefix="backbone_projections")
        
        print("\nPlots show:")
        print("  • XY projection (top view)")
        print("  • XZ projection (front view)")
        print("  • YZ projection (side view)")
        print("  • Each chain is colored differently")
        print("  • Magenta star marks the Chain B CA average position")

if __name__ == "__main__":
    main()


#%%
#!/usr/bin/env python3
"""
Enhanced RFdiffusion Trajectory Analysis Script
Analyzes backbone positions of chain B across multiple trajectory files
and creates a comparison video between hotspot and no-hotspot settings.
Now includes overlay images for XY, XZ, and YZ projections.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
import glob
from tqdm import tqdm
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image

# Configuration
no_hotspot_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/trajs_aligned"
hotspot_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/trajs_aligned"
output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/02_mdtraj_comparison_analysis"

OVERLAY_CONFIG = {
    'XY': {
        'enabled': True,
        'path': '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_XY_transparent.png',
        'alpha': 0.7,
        'extent': [-20.51, 24.70, -43.47, 5.85] # [left, right, bottom, top]
    },
    'XZ': {
        'enabled': True,  # Set to True to enable XZ overlay
        'path': '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_XZ-1_transparent.png',  # UPDATE THIS PATH
        'alpha': 0.7,
        'extent': [-21.51, 23.70, 22.49, -19.93]  # [left, right, bottom, top] - ADJUST AS NEEDED
    },
    'YZ': {
        'enabled': True,  # Set to True to enable YZ overlay
        'path': '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_YZ_transparent.png',  # UPDATE THIS PATH
        'alpha': 0.7,
        'extent': [-43.47, 5.85, -19.93, 22.49]  # [left, right, bottom, top] - ADJUST AS NEEDED
    }
}

# CIRCLE CONFIGURATION
CIRCLE_RADIUS = 8.0  # Distance from reference point
CIRCLE_COLOR = 'red'  # Color of the circle
CIRCLE_LINEWIDTH = 2  # Line width of the circle
CIRCLE_LINESTYLE = '--'  # Line style: '-', '--', '-.', ':'
CIRCLE_ALPHA = 0.7  # Transparency (0 = transparent, 1 = opaque)
SHOW_CIRCLE = True  # Set to False to hide the circle

# Reference point coordinates (you may need to adjust these based on your data)
REFERENCE_X = 0.2818
REFERENCE_Y = 0.8044
REFERENCE_Z = -1.0569

ZORDER_DATA = 1
ZORDER_OVERLAYIMAGE = 2
# Put near other constants
ALTERNATE_DRAW_ORDER = False  # if True, flip who draws "on top" each frame


def create_output_directory(output_dir):
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Output directory created: {output_dir}")

def load_trajectory_files(folder_path, pattern="*.pdb"):
    """Load all trajectory files from folder"""
    folder = Path(folder_path)
    files = list(folder.glob(pattern))
    print(f"Found {len(files)} trajectory files")
    return sorted(files)

def load_rfdiffusion_trajectory(pdb_file):
    """Load RFdiffusion trajectory handling variable atom counts - focus on chain B backbone
    NOTE: RFdiffusion stores frames in reverse order, so we flip them"""
    try:
        with open(pdb_file, 'r') as f:
            lines = f.readlines()
        
        models = []
        current_model = []
        
        for line in lines:
            if line.startswith('MODEL'):
                current_model = []
            elif line.startswith('ENDMDL'):
                if current_model:
                    models.append(current_model)
                current_model = []
            elif line.startswith('ATOM'):
                # Extract chain B backbone atoms (CA, C, N, O)
                atom_name = line[12:16].strip()
                chain_id = line[21:22].strip()
                
                # Look for chain B backbone atoms first
                if chain_id == 'B' and atom_name in ['CA', 'C', 'N', 'O']:
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    current_model.append([x, y, z])
                # Fallback to any backbone atoms if no chain B found
                elif not any('B' in model_line for model_line in lines if model_line.startswith('ATOM')) and atom_name in ['CA', 'C', 'N', 'O']:
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip()) 
                    z = float(line[46:54].strip())
                    current_model.append([x, y, z])
        
        # Add the last model if no ENDMDL
        if current_model:
            models.append(current_model)
        
        if not models:
            return None
        
        # Convert to numpy arrays and ensure consistent dimensions
        coords = []
        for model in models:
            if len(model) > 0:
                model_coords = np.array(model)
                coords.append(model_coords)
        
        if not coords:
            return None
        
        # Use minimum atom count for consistency
        min_atoms = min(len(coord) for coord in coords)
        coords_array = np.array([coord[:min_atoms] for coord in coords])
        
        # FLIP THE ORDER: RFdiffusion stores final→initial, we want initial→final
        coords_array = np.flip(coords_array, axis=0)
        
        return coords_array
        
    except Exception as e:
        print(f"Error processing {pdb_file}: {str(e)}")
        return None

def calculate_center_of_mass(coords):
    """Calculate center of mass for each frame"""
    return np.mean(coords, axis=1)

def draw_reference_circle(ax, center_coords, radius, projection='XY', 
                         color=CIRCLE_COLOR, linewidth=CIRCLE_LINEWIDTH, 
                         linestyle=CIRCLE_LINESTYLE, alpha=CIRCLE_ALPHA, is_3d=False):
    """
    Draw a circle around the reference point for different projections.
    
    Args:
        ax: matplotlib axis object
        center_coords: tuple of (coord1, coord2) for the center
        radius: radius of the circle
        projection: 'XY', 'XZ', or 'YZ'
        color: color of the circle line
        linewidth: width of the circle line
        linestyle: style of the circle line
        alpha: transparency of the circle
        is_3d: whether this is a 3D plot (circles not supported in 3D)
        
    Returns:
        circle: matplotlib Circle patch object (None for 3D plots)
    """
    if not SHOW_CIRCLE or is_3d:
        return None
        
    circle = plt.Circle(center_coords, radius, 
                       fill=False, color=color, linewidth=linewidth, 
                       linestyle=linestyle, alpha=alpha,
                       label=f'Reference Circle (r={radius}Å)')
    ax.add_patch(circle)
    return circle

def add_overlay_image(ax, projection='XY'):
    """
    Add overlay image to the plot based on projection type.
    
    Args:
        ax: matplotlib axis object
        projection: 'XY', 'XZ', or 'YZ'
        
    Returns:
        overlay image object or None
    """
    config = OVERLAY_CONFIG.get(projection, {})
    
    if not config.get('enabled', False):
        return None
    
    image_path = config.get('path')
    if not image_path or not os.path.exists(image_path):
        if config.get('enabled'):
            print(f"Warning: {projection} overlay image not found at {image_path}")
        return None
    
    try:
        overlay_img = Image.open(image_path)
        ax.imshow(overlay_img, 
                 extent=config.get('extent'),
                 alpha=config.get('alpha', 0.7), 
                 aspect='auto',
                 zorder=ZORDER_OVERLAYIMAGE)  # Put image behind data points
        return overlay_img
    except Exception as e:
        print(f"Warning: Could not load {projection} overlay image: {e}")
        return None


from matplotlib.lines import Line2D

def set_fixed_legend(ax, include_reference=True, include_circle=True,
                     circle_label=None, loc='best'):
    """
    Always show legend as: Hotspot (green), No Hotspot (yellow), [Reference star], [Reference circle].
    Use a proxy handle for the circle so it appears even in frames/axes where it's not drawable.
    """
    handles = [
        Line2D([0],[0], marker='o', linestyle='None',
               markerfacecolor='green', markeredgecolor='darkgreen', markersize=8,
               label='Hotspot'),
        Line2D([0],[0], marker='o', linestyle='None',
               markerfacecolor='orange', markeredgecolor='darkorange', markersize=8,
               label='No Hotspot'),
    ]
    if include_reference:
        handles.append(
            Line2D([0],[0], marker='*', linestyle='None',
                   markerfacecolor='magenta', markeredgecolor='black', markersize=12,
                   label='Reference')
        )
    if include_circle:
        handles.append(
            Line2D([0],[0], linestyle=CIRCLE_LINESTYLE, color=CIRCLE_COLOR,
                   label=circle_label or f'Reference Circle (r={CIRCLE_RADIUS}Å)')
        )
    ax.legend(handles=handles, fontsize=12, loc=loc, frameon=True)



def analyze_trajectory_dataset(folder_path, dataset_name, max_files=1250):
    """Analyze a complete dataset of trajectories"""
    files = load_trajectory_files(folder_path)
    
    if max_files:
        files = files[:max_files]
    
    dataset_results = {
        'name': dataset_name,
        'trajectories': [],
        'all_com_trajectories': [],
        'n_frames': 0
    }
    
    all_com_trajectories = []
    
    print(f"Processing {dataset_name} trajectories...")
    for file in tqdm(files, desc=f"Loading {dataset_name}"):
        coords = load_rfdiffusion_trajectory(file)
        if coords is not None and len(coords) > 0:
            com_trajectory = calculate_center_of_mass(coords)
            
            trajectory_data = {
                'filename': file.name,
                'com_trajectory': com_trajectory,
                'n_frames': len(com_trajectory),
                'n_atoms': coords.shape[1]
            }
            
            dataset_results['trajectories'].append(trajectory_data)
            all_com_trajectories.append(com_trajectory)
    
    if all_com_trajectories:
        # Find minimum frame count for consistency
        min_frames = min(len(traj) for traj in all_com_trajectories)
        
        # Standardize all trajectories to same frame count
        standardized_trajectories = []
        for traj in all_com_trajectories:
            standardized_trajectories.append(traj[:min_frames])
        
        dataset_results['all_com_trajectories'] = np.array(standardized_trajectories)
        dataset_results['n_frames'] = min_frames
        
        print(f"{dataset_name}: Successfully processed {len(standardized_trajectories)} trajectories")
        print(f"Each trajectory has {min_frames} frames")
    
    return dataset_results

def create_trajectory_progression_animation(no_hotspot_data, hotspot_data, output_dir):
    """Create animation showing trajectories progressing through frames with overlays and circles"""
    
    if not no_hotspot_data['all_com_trajectories'].size or not hotspot_data['all_com_trajectories'].size:
        print("Cannot create animation: missing trajectory data")
        return
    
    no_hotspot_trajs = no_hotspot_data['all_com_trajectories']
    hotspot_trajs = hotspot_data['all_com_trajectories']
    
    # Use consistent dimensions
    n_trajectories = min(len(no_hotspot_trajs), len(hotspot_trajs))
    n_frames = min(no_hotspot_data['n_frames'], hotspot_data['n_frames'])
    
    # Trim to consistent size
    no_hotspot_trajs = no_hotspot_trajs[:n_trajectories, :n_frames, :]
    hotspot_trajs = hotspot_trajs[:n_trajectories, :n_frames, :]
    
    print(f"Creating animation with {n_trajectories} trajectories, each with {n_frames} frames")
    
    # Calculate bounds across all data ONCE before animation starts
    all_coords = np.concatenate([no_hotspot_trajs.reshape(-1, 3), hotspot_trajs.reshape(-1, 3)])
    margin = 3.0
    x_min, x_max = all_coords[:, 0].min() - margin, all_coords[:, 0].max() + margin
    y_min, y_max = all_coords[:, 1].min() - margin, all_coords[:, 1].max() + margin
    z_min, z_max = all_coords[:, 2].min() - margin, all_coords[:, 2].max() + margin
    
    print(f"Animation bounds: X=[{x_min:.1f}, {x_max:.1f}], Y=[{y_min:.1f}, {y_max:.1f}], Z=[{z_min:.1f}, {z_max:.1f}]")
    
    # Set up the figure ONCE - make it more square
    fig = plt.figure(figsize=(16, 16))
    
    # Create subplot layout (2x2 grid) - Create axes ONCE
    ax1 = fig.add_subplot(221, projection='3d')  # 3D view
    ax2 = fig.add_subplot(222)                   # XY projection
    ax3 = fig.add_subplot(223)                   # XZ projection  
    ax4 = fig.add_subplot(224)                   # YZ projection
    
    # Set fixed limits ONCE for all 2D axes
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(y_min, y_max)
    ax2.set_aspect('equal', adjustable='box')
    
    ax3.set_xlim(x_min, x_max)
    ax3.set_ylim(z_min, z_max)
    ax3.set_aspect('equal', adjustable='box')
    ax3.invert_yaxis()
    
    ax4.set_xlim(y_min, y_max)
    ax4.set_ylim(z_min, z_max)
    ax4.set_aspect('equal', adjustable='box')
    
    def animate(frame):
        print(f"Rendering frame {frame + 1}/{n_frames}", end='\r')
        # at file top
        import random
        random.seed(12345)
        
        # Clear all axes
        ax1.cla()
        ax2.cla() 
        ax3.cla()
        ax4.cla()
        
        # RE-SET fixed limits for 3D (must be done after cla())
        ax1.set_xlim(x_min, x_max)
        ax1.set_ylim(y_min, y_max)
        ax1.set_zlim(z_min, z_max)
        ax1.set_xlabel('X (Å)')
        ax1.set_ylabel('Y (Å)')
        ax1.set_zlabel('Z (Å)')
        ax1.set_title('3D View')
        ax1.set_box_aspect([1,1,1])  # Equal aspect ratio for 3D
        
        # RE-SET fixed limits and properties for 2D axes (must be done after cla())
        # XY projection
        ax2.set_xlim(x_min, x_max)
        ax2.set_ylim(y_min, y_max)
        ax2.set_aspect('equal', adjustable='box')
        ax2.set_xlabel('X (Å)')
        ax2.set_ylabel('Y (Å)')
        ax2.set_title('XY Projection')
        ax2.grid(True, alpha=0.3)
        
        # XZ projection
        ax3.set_xlim(x_min, x_max)
        ax3.set_ylim(z_min, z_max)
        ax3.set_aspect('equal', adjustable='box')
        ax3.invert_yaxis()
        ax3.set_xlabel('X (Å)')
        ax3.set_ylabel('Z (Å)')
        ax3.set_title('XZ Projection')
        ax3.grid(True, alpha=0.3)
        
        # YZ projection
        ax4.set_xlim(y_min, y_max)
        ax4.set_ylim(z_min, z_max)
        ax4.set_aspect('equal', adjustable='box')
        ax4.set_xlabel('Y (Å)')
        ax4.set_ylabel('Z (Å)')
        ax4.set_title('YZ Projection')
        ax4.grid(True, alpha=0.3)
        
        # Get data for current frame
        no_hotspot_frame = no_hotspot_trajs[:, frame, :]
        hotspot_frame = hotspot_trajs[:, frame, :]
        
        # # Plot 3D scatter
        # --- 3D scatter ---
        if (not ALTERNATE_DRAW_ORDER) or (frame % 2 == 0):
            # draw hotspot first, then no-hotspot on top
            ax1.scatter(hotspot_frame[:, 0], hotspot_frame[:, 1], hotspot_frame[:, 2],
                        c='green', alpha=0.7, s=25, label=f'Hotspot ({n_trajectories} trajs)',
                        edgecolors='darkgreen', linewidths=0.3)
            ax1.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 1], no_hotspot_frame[:, 2],
                        c='orange', alpha=0.7, s=25, label=f'No Hotspot ({n_trajectories} trajs)',
                        edgecolors='darkorange', linewidths=0.3)
        else:
            # draw no-hotspot first, then hotspot on top
            ax1.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 1], no_hotspot_frame[:, 2],
                        c='orange', alpha=0.7, s=25, label=f'No Hotspot ({n_trajectories} trajs)',
                        edgecolors='darkorange', linewidths=0.3)
            ax1.scatter(hotspot_frame[:, 0], hotspot_frame[:, 1], hotspot_frame[:, 2],
                        c='green', alpha=0.7, s=25, label=f'Hotspot ({n_trajectories} trajs)',
                        edgecolors='darkgreen', linewidths=0.3)
        
        # Plot reference point in 3D
        ax1.scatter([REFERENCE_X], [REFERENCE_Y], [REFERENCE_Z], 
                   marker='*', s=300, c='magenta', 
                   edgecolors='black', linewidths=1.5,
                   label='Reference', zorder=10)
        
        set_fixed_legend(ax1, include_reference=True, loc='upper right')

        
        # # Plot 2D projections
        # --- XY projection  ---
        if (not ALTERNATE_DRAW_ORDER) or (frame % 2 == 0):
            # hotspot first, yellow on top this frame
            ax2.scatter(hotspot_frame[:, 0], hotspot_frame[:, 1],
                        c='green', alpha=0.7, s=20, label='Hotspot',
                        edgecolors='darkgreen', linewidths=0.3, zorder=ZORDER_DATA)
            ax2.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 1],
                        c='orange', alpha=0.7, s=20, label='No Hotspot',
                        edgecolors='darkorange', linewidths=0.3, zorder=ZORDER_DATA)
        else:
            # no-hotspot first, green on top this frame
            ax2.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 1],
                        c='orange', alpha=0.7, s=20, label='No Hotspot',
                        edgecolors='darkorange', linewidths=0.3, zorder=ZORDER_DATA)
            ax2.scatter(hotspot_frame[:, 0], hotspot_frame[:, 1],
                        c='green', alpha=0.7, s=20, label='Hotspot',
                        edgecolors='darkgreen', linewidths=0.3, zorder=ZORDER_DATA)
        
        add_overlay_image(ax2, projection='XY')
        h_xy = draw_reference_circle(ax2, (REFERENCE_X, REFERENCE_Y), CIRCLE_RADIUS, projection='XY')

        ax2.scatter([REFERENCE_X], [REFERENCE_Y], 
                   marker='*', s=300, c='magenta', 
                   edgecolors='black', linewidths=1.5,
                   label='Reference', zorder=10)
        
        set_fixed_legend(ax2, include_reference=True, include_circle=(h_xy is not None),
                        circle_label=f'Reference Circle (r={CIRCLE_RADIUS}Å)', loc='best')
        
        # --- XZ projection  ---
        if (not ALTERNATE_DRAW_ORDER) or (frame % 2 == 0):
            ax3.scatter(hotspot_frame[:, 0], hotspot_frame[:, 2],
                        c='green', alpha=0.7, s=20, label='Hotspot',
                        edgecolors='darkgreen', linewidths=0.3, zorder=ZORDER_DATA)
            ax3.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 2],
                        c='orange', alpha=0.7, s=20, label='No Hotspot',
                        edgecolors='darkorange', linewidths=0.3, zorder=ZORDER_DATA)
        else:
            ax3.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 2],
                        c='orange', alpha=0.7, s=20, label='No Hotspot',
                        edgecolors='darkorange', linewidths=0.3, zorder=ZORDER_DATA)
            ax3.scatter(hotspot_frame[:, 0], hotspot_frame[:, 2],
                        c='green', alpha=0.7, s=20, label='Hotspot',
                        edgecolors='darkgreen', linewidths=0.3, zorder=ZORDER_DATA)
        
        add_overlay_image(ax3, projection='XZ')
        h_xz = draw_reference_circle(ax3, (REFERENCE_X, REFERENCE_Z), CIRCLE_RADIUS, projection='XZ')

        ax3.scatter([REFERENCE_X], [REFERENCE_Z], 
                   marker='*', s=300, c='magenta', 
                   edgecolors='black', linewidths=1.5,
                   label='Reference', zorder=10)
        
        set_fixed_legend(ax3, include_reference=True, include_circle=(h_xz is not None),
                        circle_label=f'Reference Circle (r={CIRCLE_RADIUS}Å)', loc='best')
        
        # --- YZ projection  ---
        if (not ALTERNATE_DRAW_ORDER) or (frame % 2 == 0):
            ax4.scatter(hotspot_frame[:, 1], hotspot_frame[:, 2],
                        c='green', alpha=0.7, s=20, label='Hotspot',
                        edgecolors='darkgreen', linewidths=0.3, zorder=ZORDER_DATA)
            ax4.scatter(no_hotspot_frame[:, 1], no_hotspot_frame[:, 2],
                        c='orange', alpha=0.7, s=20, label='No Hotspot',
                        edgecolors='darkorange', linewidths=0.3, zorder=ZORDER_DATA)
        else:
            ax4.scatter(no_hotspot_frame[:, 1], no_hotspot_frame[:, 2],
                        c='orange', alpha=0.7, s=20, label='No Hotspot',
                        edgecolors='darkorange', linewidths=0.3, zorder=ZORDER_DATA)
            ax4.scatter(hotspot_frame[:, 1], hotspot_frame[:, 2],
                        c='green', alpha=0.7, s=20, label='Hotspot',
                        edgecolors='darkgreen', linewidths=0.3, zorder=ZORDER_DATA)
        
        add_overlay_image(ax4, projection='YZ')
        h_yz = draw_reference_circle(ax4, (REFERENCE_Y, REFERENCE_Z), CIRCLE_RADIUS, projection='YZ')

        ax4.scatter([REFERENCE_Y], [REFERENCE_Z], 
                   marker='*', s=300, c='magenta', 
                   edgecolors='black', linewidths=1.5,
                   label='Reference', zorder=10)

        set_fixed_legend(ax4, include_reference=True, include_circle=(h_yz is not None),
                        circle_label=f'Reference Circle (r={CIRCLE_RADIUS}Å)', loc='best')
                        # Calculate frame statistics
        distances = np.sqrt(np.sum((no_hotspot_frame - hotspot_frame)**2, axis=1))
        frame_rmsd = np.sqrt(np.mean(distances**2))
        frame_variance_no_hotspot = np.sum(np.var(no_hotspot_frame, axis=0))
        frame_variance_hotspot = np.sum(np.var(hotspot_frame, axis=0))
        
        # Slowly rotate 3D view
        ax1.view_init(elev=20 + 5*np.sin(frame*0.1), azim=frame * 1.5)
            
        # Set comprehensive title
        progress_percent = (frame + 1) / n_frames * 100
        fig.suptitle(f'RFdiffusion Diffusion Process - Step {frame + 1:02d}/{n_frames:02d} ({progress_percent:.1f}%)\n' +
                    f'{n_trajectories} trajectories per condition | From noise → final structure\n' +
                    f'RMSD: {frame_rmsd:.2f} Å | Variance - No Hotspot: {frame_variance_no_hotspot:.1f}, Hotspot: {frame_variance_hotspot:.1f}',
                    y=0.95)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.85)
    
    # Create animation
    print(f"\nCreating {n_frames} frame animation...")
    print("This will show each frame for 400ms...")
    
    anim = animation.FuncAnimation(fig, animate, frames=n_frames, 
                                  interval=400, blit=False, repeat=True)
    
    # Save as MP4
    output_path = os.path.join(output_dir, 'trajectory_progression_enhanced.mp4')
    print(f"\nSaving animation to {output_path}")
    
    try:
        # Try different writers in order of preference
        available_writers = animation.writers.list()
        print(f"Available writers: {available_writers}")
        
        if 'ffmpeg' in available_writers:
            Writer = animation.writers['ffmpeg']
        elif 'pillow' in available_writers:
            Writer = animation.writers['pillow']
            output_path = output_path.replace('.mp4', '.gif')  # Change to GIF
            print("Using Pillow writer - saving as GIF instead of MP4")
        else:
            raise RuntimeError("No suitable animation writer found")
        
        writer = Writer(fps=5, metadata=dict(artist='RFdiffusion Analysis'), bitrate=4000)
        anim.save(output_path, writer=writer)
        print(f"\nEnhanced trajectory progression animation saved successfully!")
        print(f"Animation duration: ~{n_frames/5:.1f} seconds at 5 fps")
        for proj in ['XY', 'XZ', 'YZ']:
            if OVERLAY_CONFIG[proj]['enabled']:
                print(f"{proj} overlay: {OVERLAY_CONFIG[proj]['path']}")
        if SHOW_CIRCLE:
            print(f"Reference circle: radius={CIRCLE_RADIUS}, color={CIRCLE_COLOR}")
    except Exception as e:
        print(f"Error saving animation: {e}")
        print("Trying to save individual frames...")
        
        # Fallback: save frames as images
        frame_dir = os.path.join(output_dir, 'animation_frames')
        os.makedirs(frame_dir, exist_ok=True)
        
        for i in range(min(10, n_frames)):
            animate(i)
            plt.savefig(os.path.join(frame_dir, f'frame_{i:03d}.png'), dpi=150, bbox_inches='tight')
        
        print(f"Saved first 10 frames as images in {frame_dir}")
    
    plt.close()
    
def create_static_comparison(no_hotspot_data, hotspot_data, output_dir):
    """Create static comparison plots with overlays and circles for all projections"""
    
    if not no_hotspot_data['all_com_trajectories'].size or not hotspot_data['all_com_trajectories'].size:
        print("Cannot create static plots: missing data")
        return
    
    # Get final frame data for all trajectories
    no_hotspot_final = no_hotspot_data['all_com_trajectories'][:, -1, :]
    hotspot_final = hotspot_data['all_com_trajectories'][:, -1, :]
    
    fig = plt.figure(figsize=(20, 5))
    
    # 3D plot
    ax1 = fig.add_subplot(141, projection='3d')
    ax1.scatter(no_hotspot_final[:, 0], no_hotspot_final[:, 1], no_hotspot_final[:, 2],
               c='orange', alpha=0.6, s=20, label='No Hotspot (Final Positions)')
    ax1.scatter(hotspot_final[:, 0], hotspot_final[:, 1], hotspot_final[:, 2],
               c='green', alpha=0.6, s=20, label='Hotspot (Final Positions)')
    ax1.scatter([REFERENCE_X], [REFERENCE_Y], [REFERENCE_Z], 
               marker='*', s=300, c='magenta', 
               edgecolors='black', linewidths=1.5,
               label='Reference', zorder=10)
    ax1.set_xlabel('X (Å)')
    ax1.set_ylabel('Y (Å)')
    ax1.set_zlabel('Z (Å)')
    ax1.set_title('3D Final Positions Comparison')
    # ax1.legend()
    set_fixed_legend(ax1, include_reference=True)


    
    # XY projection with overlay and circle
    ax2 = fig.add_subplot(142)
    
    ax2.scatter(no_hotspot_final[:, 0], no_hotspot_final[:, 1],
               c='orange', alpha=0.6, s=20, label='No Hotspot', zorder=ZORDER_DATA)
    ax2.scatter(hotspot_final[:, 0], hotspot_final[:, 1],
               c='green', alpha=0.6, s=20, label='Hotspot', zorder=ZORDER_DATA)
    
    add_overlay_image(ax2, projection='XY')
    draw_reference_circle(ax2, (REFERENCE_X, REFERENCE_Y), CIRCLE_RADIUS, projection='XY')
    
    ax2.scatter([REFERENCE_X], [REFERENCE_Y], 
               marker='*', s=300, c='magenta', 
               edgecolors='black', linewidths=1.5,
               label='Reference', zorder=10)
    ax2.set_xlabel('X (Å)')
    ax2.set_ylabel('Y (Å)')
    ax2.set_title('XY Projection')
    # ax2.legend()
    set_fixed_legend(ax2, include_reference=True)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    
    # XZ projection with overlay and circle
    ax3 = fig.add_subplot(143)
    ax3.invert_yaxis()
    
    ax3.scatter(no_hotspot_final[:, 0], no_hotspot_final[:, 2],
               c='orange', alpha=0.6, s=20, label='No Hotspot', zorder=ZORDER_DATA)
    ax3.scatter(hotspot_final[:, 0], hotspot_final[:, 2],
               c='green', alpha=0.6, s=20, label='Hotspot', zorder=ZORDER_DATA)
    
    add_overlay_image(ax3, projection='XZ')
    draw_reference_circle(ax3, (REFERENCE_X, REFERENCE_Z), CIRCLE_RADIUS, projection='XZ')
    
    ax3.scatter([REFERENCE_X], [REFERENCE_Z], 
               marker='*', s=300, c='magenta', 
               edgecolors='black', linewidths=1.5,
               label='Reference', zorder=10)
    ax3.set_xlabel('X (Å)')
    ax3.set_ylabel('Z (Å)')
    ax3.set_title('XZ Projection')
    # ax3.legend()
    set_fixed_legend(ax3, include_reference=True)
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')
    
    
    # YZ projection with overlay and circle
    ax4 = fig.add_subplot(144)
    
    ax4.scatter(no_hotspot_final[:, 1], no_hotspot_final[:, 2],
               c='orange', alpha=0.6, s=20, label='No Hotspot', zorder=ZORDER_DATA)
    ax4.scatter(hotspot_final[:, 1], hotspot_final[:, 2],
               c='green', alpha=0.6, s=20, label='Hotspot', zorder=ZORDER_DATA)
    
    add_overlay_image(ax4, projection='YZ')
    draw_reference_circle(ax4, (REFERENCE_Y, REFERENCE_Z), CIRCLE_RADIUS, projection='YZ')
    
    ax4.scatter([REFERENCE_Y], [REFERENCE_Z], 
               marker='*', s=300, c='magenta', 
               edgecolors='black', linewidths=1.5,
               label='Reference', zorder=10)
    ax4.set_xlabel('Y (Å)')
    ax4.set_ylabel('Z (Å)')
    ax4.set_title('YZ Projection')
    # ax4.legend()
    set_fixed_legend(ax4, include_reference=True)
    ax4.grid(True, alpha=0.3)
    ax4.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'final_positions_comparison_enhanced.svg'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Enhanced static comparison plot saved")
    
    
    fig = plt.figure(figsize=(12, 6))  # Width = 2x height for two square subplots

    # Calculate data bounds to use consistent limits for both plots
    all_x = np.concatenate([no_hotspot_final[:, 0], hotspot_final[:, 0]])
    all_y = np.concatenate([no_hotspot_final[:, 1], hotspot_final[:, 1]])
    margin = 5.0
    x_min, x_max = all_x.min() - margin, all_x.max() + margin
    y_min, y_max = all_y.min() - margin, all_y.max() + margin

    # Make the range square by using the larger range for both axes
    x_range = x_max - x_min
    y_range = y_max - y_min
    max_range = max(x_range, y_range)

    # Center the ranges
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    x_min = x_center - max_range / 2
    x_max = x_center + max_range / 2
    y_min = y_center - max_range / 2
    y_max = y_center + max_range / 2

    # XY projection - No Hotspot
    ax1 = fig.add_subplot(121)
    ax1.scatter(no_hotspot_final[:, 0], no_hotspot_final[:, 1],
            c='darkorange', alpha=0.6, s=20, label='No Hotspot', zorder=ZORDER_DATA)
    add_overlay_image(ax1, projection='XY')
    draw_reference_circle(ax1, (REFERENCE_X, REFERENCE_Y), CIRCLE_RADIUS, projection='XY')
    ax1.scatter([REFERENCE_X], [REFERENCE_Y],
            marker='*', s=300, c='magenta',
            edgecolors='black', linewidths=1.5,
            label='Reference', zorder=10)
    ax1.set_xlim(x_min, x_max)  # Set consistent limits
    ax1.set_ylim(y_min, y_max)
    ax1.set_xlabel('X (Å)')
    ax1.set_ylabel('Y (Å)')
    ax1.set_title('XY Projection')
    # ax1.legend()
    set_fixed_legend(ax1, include_reference=True)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal', adjustable='box')  # This makes it square

    # XY projection - Hotspot
    ax2 = fig.add_subplot(122)
    ax2.scatter(hotspot_final[:, 0], hotspot_final[:, 1],
            c='green', alpha=0.6, s=20, label='Hotspot', zorder=ZORDER_DATA)
    add_overlay_image(ax2, projection='XY')
    draw_reference_circle(ax2, (REFERENCE_X, REFERENCE_Y), CIRCLE_RADIUS, projection='XY')
    ax2.scatter([REFERENCE_X], [REFERENCE_Y],
            marker='*', s=300, c='magenta',
            edgecolors='black', linewidths=1.5,
            label='Reference', zorder=10)
    ax2.set_xlim(x_min, x_max)  # Same limits as ax1
    ax2.set_ylim(y_min, y_max)
    ax2.set_xlabel('X (Å)')
    ax2.set_ylabel('Y (Å)')
    ax2.set_title('XY Projection')
    # ax2.legend()
    set_fixed_legend(ax2, include_reference=True)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal', adjustable='box')  # This makes it square

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'final_positions_comparison_hotspot_vs_nohotspot.svg'),
            dpi=300, bbox_inches='tight')
    plt.close()

def generate_analysis_summary(no_hotspot_data, hotspot_data, output_dir):
    """Generate comprehensive analysis summary"""
    
    report_path = os.path.join(output_dir, 'trajectory_analysis_summary_enhanced.txt')
    
    with open(report_path, 'w') as f:
        f.write("Enhanced RFdiffusion Trajectory Analysis Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write("NOTE: Frames have been reordered from RFdiffusion's reverse storage\n")
        f.write("Frame 1 = Initial noise, Final frame = Generated structure\n\n")
        
        f.write(f"Analysis Date: {os.popen('date').read().strip()}\n\n")
        
        # Enhancement details
        f.write("ENHANCEMENT FEATURES:\n")
        f.write("Overlay Images:\n")
        for proj in ['XY', 'XZ', 'YZ']:
            config = OVERLAY_CONFIG[proj]
            f.write(f"  {proj} Projection: {'Enabled' if config['enabled'] else 'Disabled'}\n")
            if config['enabled']:
                f.write(f"    Path: {config['path']}\n")
                f.write(f"    Alpha: {config['alpha']}\n")
                f.write(f"    Extent: {config['extent']}\n")
        
        f.write(f"\nReference Circle: {'Enabled' if SHOW_CIRCLE else 'Disabled'}\n")
        if SHOW_CIRCLE:
            f.write(f"  Radius: {CIRCLE_RADIUS} Å\n")
            f.write(f"  Color: {CIRCLE_COLOR}\n")
            f.write(f"  Style: {CIRCLE_LINESTYLE}\n")
            f.write(f"  Center: ({REFERENCE_X}, {REFERENCE_Y}, {REFERENCE_Z})\n")
        f.write("\n")
        
        # Dataset information
        f.write("DATASET INFORMATION:\n")
        f.write(f"No Hotspot folder: {no_hotspot_folder}\n")
        f.write(f"Hotspot folder: {hotspot_folder}\n")
        f.write(f"No Hotspot trajectories: {len(no_hotspot_data['trajectories'])}\n")
        f.write(f"Hotspot trajectories: {len(hotspot_data['trajectories'])}\n")
        f.write(f"Frames per trajectory: {no_hotspot_data['n_frames']}\n\n")
        
        if no_hotspot_data['all_com_trajectories'].size and hotspot_data['all_com_trajectories'].size:
            # Initial and final frame analysis
            no_hotspot_initial = no_hotspot_data['all_com_trajectories'][:, 0, :]
            hotspot_initial = hotspot_data['all_com_trajectories'][:, 0, :]
            no_hotspot_final = no_hotspot_data['all_com_trajectories'][:, -1, :]
            hotspot_final = hotspot_data['all_com_trajectories'][:, -1, :]
            
            f.write("DIFFUSION PROCESS ANALYSIS:\n")
            f.write("Initial State (noise):\n")
            f.write(f"  No Hotspot variance: {np.sum(np.var(no_hotspot_initial, axis=0)):.2f} Å²\n")
            f.write(f"  Hotspot variance: {np.sum(np.var(hotspot_initial, axis=0)):.2f} Å²\n\n")
            
            f.write("Final State (generated structure):\n")
            no_hotspot_centroid = np.mean(no_hotspot_final, axis=0)
            hotspot_centroid = np.mean(hotspot_final, axis=0)
            f.write(f"  No Hotspot centroid: ({no_hotspot_centroid[0]:.2f}, {no_hotspot_centroid[1]:.2f}, {no_hotspot_centroid[2]:.2f}) Å\n")
            f.write(f"  Hotspot centroid: ({hotspot_centroid[0]:.2f}, {hotspot_centroid[1]:.2f}, {hotspot_centroid[2]:.2f}) Å\n")
            
            # RMSD calculation
            distances = np.sqrt(np.sum((no_hotspot_final - hotspot_final)**2, axis=1))
            rmsd = np.sqrt(np.mean(distances**2))
            f.write(f"  Final structure RMSD: {rmsd:.2f} Å\n")
            
            # Convergence analysis
            no_hotspot_final_var = np.sum(np.var(no_hotspot_final, axis=0))
            hotspot_final_var = np.sum(np.var(hotspot_final, axis=0))
            f.write(f"  No Hotspot final variance: {no_hotspot_final_var:.2f} Å²\n")
            f.write(f"  Hotspot final variance: {hotspot_final_var:.2f} Å²\n")
            f.write(f"  Variance ratio (Hotspot/No Hotspot): {hotspot_final_var/no_hotspot_final_var:.3f}\n\n")
            
            # Circle analysis if enabled
            if SHOW_CIRCLE:
                f.write("REFERENCE CIRCLE ANALYSIS:\n")
                
                # XY projection (2D distance)
                no_hotspot_dists_xy = np.sqrt((no_hotspot_final[:, 0] - REFERENCE_X)**2 + 
                                              (no_hotspot_final[:, 1] - REFERENCE_Y)**2)
                hotspot_dists_xy = np.sqrt((hotspot_final[:, 0] - REFERENCE_X)**2 + 
                                           (hotspot_final[:, 1] - REFERENCE_Y)**2)
                
                no_hotspot_inside_xy = np.sum(no_hotspot_dists_xy <= CIRCLE_RADIUS)
                hotspot_inside_xy = np.sum(hotspot_dists_xy <= CIRCLE_RADIUS)
                
                f.write(f"\n  XY Projection:\n")
                f.write(f"    No Hotspot trajectories inside circle: {no_hotspot_inside_xy}/{len(no_hotspot_final)} ({100*no_hotspot_inside_xy/len(no_hotspot_final):.1f}%)\n")
                f.write(f"    Hotspot trajectories inside circle: {hotspot_inside_xy}/{len(hotspot_final)} ({100*hotspot_inside_xy/len(hotspot_final):.1f}%)\n")
                f.write(f"    Average distance from reference (No Hotspot): {np.mean(no_hotspot_dists_xy):.2f} ± {np.std(no_hotspot_dists_xy):.2f} Å\n")
                f.write(f"    Average distance from reference (Hotspot): {np.mean(hotspot_dists_xy):.2f} ± {np.std(hotspot_dists_xy):.2f} Å\n")
                
                # XZ projection
                no_hotspot_dists_xz = np.sqrt((no_hotspot_final[:, 0] - REFERENCE_X)**2 + 
                                              (no_hotspot_final[:, 2] - REFERENCE_Z)**2)
                hotspot_dists_xz = np.sqrt((hotspot_final[:, 0] - REFERENCE_X)**2 + 
                                           (hotspot_final[:, 2] - REFERENCE_Z)**2)
                
                no_hotspot_inside_xz = np.sum(no_hotspot_dists_xz <= CIRCLE_RADIUS)
                hotspot_inside_xz = np.sum(hotspot_dists_xz <= CIRCLE_RADIUS)
                
                f.write(f"\n  XZ Projection:\n")
                f.write(f"    No Hotspot trajectories inside circle: {no_hotspot_inside_xz}/{len(no_hotspot_final)} ({100*no_hotspot_inside_xz/len(no_hotspot_final):.1f}%)\n")
                f.write(f"    Hotspot trajectories inside circle: {hotspot_inside_xz}/{len(hotspot_final)} ({100*hotspot_inside_xz/len(hotspot_final):.1f}%)\n")
                f.write(f"    Average distance from reference (No Hotspot): {np.mean(no_hotspot_dists_xz):.2f} ± {np.std(no_hotspot_dists_xz):.2f} Å\n")
                f.write(f"    Average distance from reference (Hotspot): {np.mean(hotspot_dists_xz):.2f} ± {np.std(hotspot_dists_xz):.2f} Å\n")
                
                # YZ projection
                no_hotspot_dists_yz = np.sqrt((no_hotspot_final[:, 1] - REFERENCE_Y)**2 + 
                                              (no_hotspot_final[:, 2] - REFERENCE_Z)**2)
                hotspot_dists_yz = np.sqrt((hotspot_final[:, 1] - REFERENCE_Y)**2 + 
                                           (hotspot_final[:, 2] - REFERENCE_Z)**2)
                
                no_hotspot_inside_yz = np.sum(no_hotspot_dists_yz <= CIRCLE_RADIUS)
                hotspot_inside_yz = np.sum(hotspot_dists_yz <= CIRCLE_RADIUS)
                
                f.write(f"\n  YZ Projection:\n")
                f.write(f"    No Hotspot trajectories inside circle: {no_hotspot_inside_yz}/{len(no_hotspot_final)} ({100*no_hotspot_inside_yz/len(no_hotspot_final):.1f}%)\n")
                f.write(f"    Hotspot trajectories inside circle: {hotspot_inside_yz}/{len(hotspot_final)} ({100*hotspot_inside_yz/len(hotspot_final):.1f}%)\n")
                f.write(f"    Average distance from reference (No Hotspot): {np.mean(no_hotspot_dists_yz):.2f} ± {np.std(no_hotspot_dists_yz):.2f} Å\n")
                f.write(f"    Average distance from reference (Hotspot): {np.mean(hotspot_dists_yz):.2f} ± {np.std(hotspot_dists_yz):.2f} Å\n")
                
                # 3D distance
                no_hotspot_dists_3d = np.sqrt((no_hotspot_final[:, 0] - REFERENCE_X)**2 + 
                                              (no_hotspot_final[:, 1] - REFERENCE_Y)**2 +
                                              (no_hotspot_final[:, 2] - REFERENCE_Z)**2)
                hotspot_dists_3d = np.sqrt((hotspot_final[:, 0] - REFERENCE_X)**2 + 
                                           (hotspot_final[:, 1] - REFERENCE_Y)**2 +
                                           (hotspot_final[:, 2] - REFERENCE_Z)**2)
                
                no_hotspot_inside_3d = np.sum(no_hotspot_dists_3d <= CIRCLE_RADIUS)
                hotspot_inside_3d = np.sum(hotspot_dists_3d <= CIRCLE_RADIUS)
                
                f.write(f"\n  3D Distance:\n")
                f.write(f"    No Hotspot trajectories within radius: {no_hotspot_inside_3d}/{len(no_hotspot_final)} ({100*no_hotspot_inside_3d/len(no_hotspot_final):.1f}%)\n")
                f.write(f"    Hotspot trajectories within radius: {hotspot_inside_3d}/{len(hotspot_final)} ({100*hotspot_inside_3d/len(hotspot_final):.1f}%)\n")
                f.write(f"    Average 3D distance from reference (No Hotspot): {np.mean(no_hotspot_dists_3d):.2f} ± {np.std(no_hotspot_dists_3d):.2f} Å\n")
                f.write(f"    Average 3D distance from reference (Hotspot): {np.mean(hotspot_dists_3d):.2f} ± {np.std(hotspot_dists_3d):.2f} Å\n")
    
    print(f"Enhanced analysis summary saved to {report_path}")

def main():
    """Main analysis function"""
    
    set_plot_style()
    
    print("Starting Enhanced RFdiffusion Trajectory Progression Analysis...")
    print("=" * 70)
    
    print("\nOverlay Image Configuration:")
    for proj in ['XY', 'XZ', 'YZ']:
        config = OVERLAY_CONFIG[proj]
        print(f"  {proj} Projection: {'Enabled' if config['enabled'] else 'Disabled'}")
        if config['enabled']:
            if os.path.exists(config['path']):
                print(f"    ✓ Path: {config['path']}")
                print(f"    Alpha: {config['alpha']}, Extent: {config['extent']}")
            else:
                print(f"    ⚠ Warning: Image not found at {config['path']}")
    
    print(f"\nReference Circle: {'Enabled' if SHOW_CIRCLE else 'Disabled'}")
    if SHOW_CIRCLE:
        print(f"  Radius: {CIRCLE_RADIUS} Å")
        print(f"  Center: ({REFERENCE_X}, {REFERENCE_Y}, {REFERENCE_Z})")
        print(f"  Color: {CIRCLE_COLOR}, Style: {CIRCLE_LINESTYLE}")
    
    # Create output directory
    create_output_directory(output_folder)
    
    # Process both datasets
    print("\n1. Processing No Hotspot trajectories...")
    no_hotspot_data = analyze_trajectory_dataset(no_hotspot_folder, "No Hotspot")
    
    print("\n2. Processing Hotspot trajectories...")
    hotspot_data = analyze_trajectory_dataset(hotspot_folder, "Hotspot")
    
    if not no_hotspot_data['trajectories'] or not hotspot_data['trajectories']:
        print("Error: One or both datasets are empty!")
        return
    
    # Create visualizations
    print("\n3. Creating enhanced static comparison plots...")
    create_static_comparison(no_hotspot_data, hotspot_data, output_folder)
    
    print("\n4. Creating enhanced trajectory progression animation...")
    create_trajectory_progression_animation(no_hotspot_data, hotspot_data, output_folder)
    
    print("\n5. Generating enhanced analysis summary...")
    generate_analysis_summary(no_hotspot_data, hotspot_data, output_folder)
    
    print(f"\nEnhanced analysis complete! Results saved to: {output_folder}")
    print("\nGenerated files:")
    print("  - final_positions_comparison_enhanced.svg (static comparison with overlays/circles)")
    print("  - trajectory_progression_enhanced.mp4 (frame-by-frame animation with enhancements)")
    print("  - trajectory_analysis_summary_enhanced.txt (comprehensive analysis summary)")
    
    print("\nApplied Enhancements:")
    for proj in ['XY', 'XZ', 'YZ']:
        if OVERLAY_CONFIG[proj]['enabled'] and os.path.exists(OVERLAY_CONFIG[proj]['path']):
            print(f"  ✓ {proj} overlay: {OVERLAY_CONFIG[proj]['path']}")
    if SHOW_CIRCLE:
        print(f"  ✓ Reference circle: radius={CIRCLE_RADIUS}Å at ({REFERENCE_X}, {REFERENCE_Y}, {REFERENCE_Z})")
    
    print("\nTo customize the enhancements, modify OVERLAY_CONFIG at the top of the script:")
    print("  - For each projection (XY, XZ, YZ), set 'enabled', 'path', 'alpha', and 'extent'")
    print("  - CIRCLE_RADIUS, CIRCLE_COLOR, CIRCLE_LINESTYLE, CIRCLE_ALPHA, SHOW_CIRCLE")
    print("  - REFERENCE_X, REFERENCE_Y, REFERENCE_Z")

if __name__ == "__main__":
    main()
# %%
