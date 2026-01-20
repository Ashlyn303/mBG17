#%%
"""
PDB/CIF Coordinate Analysis Script
This script analyzes protein structures (PDB or CIF format) to extract and visualize
CA atom coordinates and pLDDT scores. Uses BioPython for all structure parsing.

Key features:
- Supports both PDB and CIF/mmCIF file formats
- Extracts CA coordinates and B-factors (pLDDT scores)
- Creates split visualization based on pLDDT thresholds
- Supports checkpoint/resume for large datasets
- Optional circle overlay and image overlay
"""

import os
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, MMCIFParser
from matplotlib import pyplot as plt
import matplotlib as mpl
import time

# Set up plotting parameters
size = 25
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
mpl.rcParams['figure.figsize'] = 12, 5  # Increased width to accommodate two subplots
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

# CUSTOMIZABLE CIRCLE PARAMETERS
CIRCLE_RADIUS = 8.0  # Distance from reference point - MODIFY THIS VALUE
CIRCLE_COLOR = 'red'  # Color of the circle
CIRCLE_LINEWIDTH = 2  # Line width of the circle
CIRCLE_LINESTYLE = '--'  # Line style: '-', '--', '-.', ':'
CIRCLE_ALPHA = 0.7  # Transparency (0 = transparent, 1 = opaque)
SHOW_CIRCLE = True  # Set to False to hide the circle
OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_XY_transparent.png'
IMAGE_ALPHA = 1.0
IMAGE_EXTENT = [-18, 22.3, -36.7, 6.3]
SHOW_OVERLAY = True

def cmap(value, cmap_name='jet'):
    """ Get the hex color code from a colormap at the specified value.
    Args:
    value (float): A value between 0 and 1 indicating the position in the colormap.
    cmap_name (str): Name of the colormap.

    Returns:
    str: Hexadecimal color code.
    """
    cmap = plt.get_cmap(cmap_name)
    rgba_color = cmap(value)
    # Convert RGBA to hex
    hex_color = mpl.colors.rgb2hex(rgba_color)
    return hex_color

def draw_reference_circle(ax, center_x, center_y, radius, color=CIRCLE_COLOR, 
                         linewidth=CIRCLE_LINEWIDTH, linestyle=CIRCLE_LINESTYLE, 
                         alpha=CIRCLE_ALPHA):
    """
    Draw a circle around the reference point.
    
    Args:
        ax: matplotlib axis object
        center_x, center_y: center coordinates of the circle
        radius: radius of the circle
        color: color of the circle line
        linewidth: width of the circle line
        linestyle: style of the circle line
        alpha: transparency of the circle
        
    Returns:
        circle: matplotlib Circle patch object
    """
    if not SHOW_CIRCLE:
        return None
        
    circle = plt.Circle((center_x, center_y), radius, 
                       fill=False, color=color, linewidth=linewidth, 
                       linestyle=linestyle, alpha=alpha,
                       label=f'Reference Circle (r={radius}Å)')  # Add label here
    ax.add_patch(circle)
    return circle

def parse_structure_file(filepath, chain_id='A'):
    """
    Parse either PDB or CIF file and extract CA coordinates and B-factors using BioPython.
    
    Args:
        filepath: Path to the structure file
        chain_id: Chain ID to extract (default 'B' for peptide)
    
    Returns:
        coords: numpy array of CA coordinates
        bfactors: numpy array of B-factors (normalized to 0-100 scale)
    """
    filename = os.path.basename(filepath)
    file_ext = os.path.splitext(filename)[1].lower()
    
    if file_ext == '.pdb':
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("protein", filepath)
    elif file_ext in ['.cif', '.mmcif']:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure("protein", filepath)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}")
    
    # Find the right chain
    chains = list(structure[0].get_chains())
    
    # Try to find chain B (peptide chain) or use appropriate chain
    target_chain = None
    if len(chains) > 1:
        chain_ids = [chain.id for chain in chains]
        if chain_id in chain_ids:
            target_chain = structure[0][chain_id]
        else:
            # Use second chain if B doesn't exist
            target_chain = chains[1]
    else:
        # Use the only available chain
        target_chain = chains[0]
    
    # Extract CA coordinates and B-factors
    ca_coords = []
    bfactors = []
    
    for residue in target_chain:
        if residue.id[0] == ' ':  # Standard residue (not hetero)
            if 'CA' in residue:
                ca_atom = residue['CA']
                ca_coords.append(ca_atom.get_coord())
                bfactors.append(ca_atom.get_bfactor())
    
    if not ca_coords:
        raise ValueError(f"No CA atoms found in chain {target_chain.id}")
    
    coords = np.array(ca_coords)
    bfact = np.array(bfactors)
    
    # Normalize B-factors to 0-100 scale if needed
    # CIF files often store B-factors/pLDDT on 0-1 scale
    # PDB files typically use 0-100 scale
    # Check if values appear to be on 0-1 scale (max value <= 1.0)
    if bfact.max() <= 1.0:
        print(f"  Detected B-factors on 0-1 scale (max={bfact.max():.3f}), converting to 0-100")
        bfact = bfact * 100.0
    elif bfact.max() > 100.0:
        print(f"  Warning: B-factors exceed 100 (max={bfact.max():.1f}), values will be used as-is")
    
    return coords, bfact

def process_structure_file(structure_file, dir, is_reference=False):
    """
    Process a structure file (PDB or CIF) and extract analysis data using BioPython.
    
    Args:
        structure_file: Name of the structure file
        dir: Directory containing the structure file
        is_reference: Whether this is the reference structure
        
    Returns:
        dict: Dictionary containing analysis results
    """
    file_name = structure_file.split('.')[0]
    file_path = os.path.join(dir, structure_file)
    
    try:
        # Parse structure file (handles both PDB and CIF)
        coords, bfact = parse_structure_file(file_path)
        
        x = coords[:,0]
        y = coords[:,1]
        z = coords[:,2]
        
        ave_x, std_x = np.mean(x), np.std(x)
        ave_y, std_y = np.mean(y), np.std(y)
        
        ave_xN, ave_xC = np.mean(x[:4]), np.mean(x[-4:])
        ave_yN, ave_yC = np.mean(y[:4]), np.mean(y[-4:])
        vector = [ave_xC-ave_xN, ave_yC-ave_yN]
        distance = np.sqrt(vector[0]**2 + vector[1]**2)
        unit_vector = [i/distance for i in vector]
        
        ave_bfactor = np.mean(bfact)
        point_color = cmap(float(ave_bfactor)/100)
        
        # Create a row for this structure file
        return {
            'pdb_name': file_name,
            'ave_x': ave_x,
            'ave_y': ave_y,
            'ave_z': np.mean(z),
            'std_x': std_x,
            'std_y': std_y,
            'std_z': np.std(z),
            'ave_xN': ave_xN,
            'ave_xC': ave_xC,
            'ave_yN': ave_yN,
            'ave_yC': ave_yC,
            'vector_x': vector[0],
            'vector_y': vector[1],
            'distance': distance,
            'ave_bfactor': ave_bfactor,
            'is_reference': is_reference,
            'color': point_color if not is_reference else cmap(float(ave_bfactor)/100)
        }
    except Exception as e:
        print(f"Error processing {structure_file}: {e}")
        raise

# Directory containing structure files
# dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_bindcraft_berg/mBG17_100_CDRs/Accepted_aligned/'
# dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run1_plain/final_100_designs_aligned'
# dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run2_hotspots/final_100_designs_aligned'
# dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run3_CDRs/final_100_designs_aligned'
# dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_frost/mBG17/rf3_aligned"
# dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run2/rf3_aligned"
# dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run3/rf3_aligned"
# dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run1/high_iptm_pdb_aligned"
# dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run2/high_iptm_pdb_aligned"
# dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run3/high_iptm_pdb_aligned"
dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run4/high_iptm_pdb_aligned"

# Define CSV output path
output_dir = os.path.dirname(dir)
csv_path = os.path.join(output_dir, 'pdb_ave_position_data.csv')
processed_list_path = os.path.join(output_dir, 'processed_files.txt')
checkpoint_path = os.path.join(output_dir, 'processing_checkpoint.txt')
error_log_path = os.path.join(output_dir, 'error_log.txt')

# Check for existing processed files
already_processed = set()
if os.path.exists(processed_list_path):
    with open(processed_list_path, 'r') as f:
        already_processed = set(line.strip() for line in f.readlines())
    print(f"Found {len(already_processed)} already processed files.")

# Check if CSV exists and load data if it does
existing_data = []
if os.path.exists(csv_path):
    try:
        df_existing = pd.read_csv(csv_path)
        # Add all filenames from CSV to already_processed set
        for name in df_existing['pdb_name']:
            if name != 'mBG17_peptide_aligned':  # Skip reference
                # Check for both PDB and CIF extensions
                already_processed.add(f"{name}.pdb")
                already_processed.add(f"{name}.cif")
                already_processed.add(f"{name}.mmcif")
        
        # Store data for plotting
        existing_data = df_existing.to_dict('records')
        print(f"Loaded existing data from {csv_path} with {len(existing_data)} records")
    except Exception as e:
        print(f"Error loading existing CSV: {e}")
        # Create backup of potentially corrupted file
        if os.path.exists(csv_path):
            backup_path = f"{csv_path}.bak.{int(time.time())}"
            os.rename(csv_path, backup_path)
            print(f"Created backup of existing CSV at {backup_path}")
        existing_data = []
        already_processed = set()

# Create a figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))
fig.subplots_adjust(wspace=0.3)  # Add some space between subplots

# Process the reference mBG17 file first if not already in data
# Try different extensions for reference file
reference_base = 'mBG17_peptide_aligned'
reference_file = None
for ext in ['.pdb', '.cif', '.mmcif']:
    potential_ref = reference_base + ext
    if os.path.exists(os.path.join(dir, potential_ref)):
        reference_file = potential_ref
        break

if reference_file is None:
    print(f"Warning: Could not find reference file {reference_base} with .pdb, .cif, or .mmcif extension")
    # You might want to handle this case differently
else:
    reference_path = os.path.join(dir, reference_file)
    reference_data = None

    # Look for reference in existing data
    for item in existing_data:
        if item['pdb_name'] == reference_base:
            reference_data = item
            print("Reference data found in existing CSV.")
            break

    # If reference not found, process it
    if reference_data is None:
        try:
            print(f"Processing reference file: {reference_file}")
            reference_data = process_structure_file(reference_file, dir, is_reference=True)
            
            # If CSV exists, make sure reference is in first row
            if os.path.exists(csv_path):
                df = pd.DataFrame([reference_data])
                temp_df = pd.read_csv(csv_path)
                # Check if reference is already in the CSV
                if reference_base not in temp_df['pdb_name'].values:
                    # Create new DataFrame with reference first, then all other rows
                    df = pd.concat([df, temp_df], ignore_index=True)
                    df.to_csv(csv_path, index=False)
                    print("Added reference data to existing CSV.")
            else:
                # Just create new CSV with reference
                df = pd.DataFrame([reference_data])
                df.to_csv(csv_path, index=False)
                print(f"Created new CSV with reference data at: {csv_path}")
            
            # Add reference to existing_data if it wasn't there
            if not any(d['pdb_name'] == reference_base for d in existing_data):
                existing_data.append(reference_data)
            
        except Exception as e:
            print(f"Error processing reference file: {e}")
            raise  # Re-raise the exception as reference file is critical

    # Extract data for plotting
    ave_x_ref = reference_data['ave_x']
    ave_y_ref = reference_data['ave_y']
    ref_color = cmap(float(reference_data['ave_bfactor'])/100)

    # Draw circles around the reference point in both subplots
    if SHOW_CIRCLE:
        circle1 = draw_reference_circle(ax1, ave_x_ref, ave_y_ref, CIRCLE_RADIUS)
        circle2 = draw_reference_circle(ax2, ave_x_ref, ave_y_ref, CIRCLE_RADIUS)
        
        print(f"Reference circle drawn with radius: {CIRCLE_RADIUS}")
        print(f"Circle color: {CIRCLE_COLOR}, style: {CIRCLE_LINESTYLE}")

# Plot existing data points
for item in existing_data:
    if item['pdb_name'] != reference_base:  # Skip reference file
        point_color = cmap(float(item['ave_bfactor'])/100)
        if item['ave_bfactor'] >= 75:
            ax1.plot(item['ave_x'], item['ave_y'], 'o', color=point_color, markersize=10)
        else:
            ax2.plot(item['ave_x'], item['ave_y'], 'o', color=point_color, markersize=10)

# Get list of structure files (PDB and CIF) that haven't been processed yet
structure_files = []
for ext in ['.pdb', '.cif', '.mmcif']:
    files = [f for f in os.listdir(dir) if f.endswith(ext) and f != reference_file and f not in already_processed]
    structure_files.extend(files)

# Remove duplicates (same base name with different extensions)
unique_bases = set()
unique_files = []
for f in structure_files:
    base = os.path.splitext(f)[0]
    if base not in unique_bases:
        unique_bases.add(base)
        unique_files.append(f)

structure_files = unique_files
total_files = len(structure_files)
total_processed = len(already_processed)

print(f"Found {total_files} files remaining to process.")
print(f"Total processed so far: {total_processed}")

# Count file types
pdb_count = sum(1 for f in structure_files if f.endswith('.pdb'))
cif_count = sum(1 for f in structure_files if f.endswith('.cif') or f.endswith('.mmcif'))
print(f"File types to process: {pdb_count} PDB, {cif_count} CIF/mmCIF")

# Update checkpoint file with initial status
with open(checkpoint_path, 'w') as f:
    f.write(f"Total files: {total_files + total_processed}\n")
    f.write(f"Previously processed: {total_processed}\n")
    f.write(f"Remaining to process: {total_files}\n")
    f.write(f"PDB files: {pdb_count}\n")
    f.write(f"CIF/mmCIF files: {cif_count}\n")
    f.write(f"Last update: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

# Process remaining structure files
for i, structure_file in enumerate(structure_files):
    try:
        # Check if this file has already been processed (double-check)
        if structure_file in already_processed:
            print(f"Skipping already processed file: {structure_file}")
            continue
            
        print(f"Processing {i+1}/{total_files}: {structure_file}")
        
        # Process the file
        result = process_structure_file(structure_file, dir)
        
        # Create a row for this structure file
        new_row = pd.DataFrame([result])
        
        # Append to the CSV file
        if os.path.exists(csv_path):
            new_row.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            new_row.to_csv(csv_path, index=False)
        
        # Plot in the appropriate subplot based on pLDDT value
        point_color = cmap(float(result['ave_bfactor'])/100)
        if result['ave_bfactor'] >= 75:
            ax1.plot(result['ave_x'], result['ave_y'], 'o', color=point_color, markersize=10)
        else:
            ax2.plot(result['ave_x'], result['ave_y'], 'o', color=point_color, markersize=10)
        
        # Mark as processed
        with open(processed_list_path, 'a') as f:
            f.write(f"{structure_file}\n")
        already_processed.add(structure_file)
        
        # Update checkpoint file every 10 files or at the end
        if (i + 1) % 10 == 0 or i == len(structure_files) - 1:
            with open(checkpoint_path, 'w') as f:
                f.write(f"Total files: {total_files + total_processed}\n")
                f.write(f"Processed in this run: {i + 1}\n")
                f.write(f"Total processed: {len(already_processed)}\n")
                f.write(f"Remaining: {total_files - (i + 1)}\n")
                f.write(f"Last processed file: {structure_file}\n")
                f.write(f"Last update: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            # Save an intermediate version of the plot
            plt.savefig(os.path.join(output_dir, f'plddt_comparison_plot_intermediate.png'), 
                        dpi=300, bbox_inches='tight')
            print(f"Processed {i+1}/{total_files} files. Checkpoint saved.")
            
    except KeyboardInterrupt:
        print("\nProcess interrupted by user. You can resume later.")
        # Save the current state before exiting
        with open(checkpoint_path, 'w') as f:
            f.write(f"Total files: {total_files + total_processed}\n")
            f.write(f"Processed in this run: {i}\n")
            f.write(f"Total processed: {len(already_processed)}\n") 
            f.write(f"Remaining: {total_files - i}\n")
            f.write(f"Last processed file: {structure_file}\n")
            f.write(f"INTERRUPTED: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Save the current plot
        plot_path = os.path.join(output_dir, 'plddt_comparison_plot_interrupted.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Intermediate plot saved to: {plot_path}")
        
        # Exit gracefully
        break
        
    except Exception as e:
        # Log the error but continue processing
        error_msg = f"Error processing {structure_file}: {str(e)}"
        print(error_msg)
        with open(error_log_path, 'a') as f:
            f.write(f"{error_msg}\n")
        continue

# Add colorbar to show pLDDT scale
norm = mpl.colors.Normalize(vmin=0, vmax=100)
sm = plt.cm.ScalarMappable(cmap=plt.get_cmap('jet'), norm=norm)
sm.set_array([])
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label('pLDDT Score', size=size)

# Set titles and labels for both subplots
ax1.set_title('pLDDT ≥ 75', fontsize=size)
ax2.set_title('pLDDT < 75', fontsize=size)

# Add overlay image if available
if SHOW_OVERLAY and os.path.exists(OVERLAY_IMAGE_PATH):
    from PIL import Image
    overlay_img = Image.open(OVERLAY_IMAGE_PATH)

    for ax in [ax1, ax2]:
        # Plot reference in both subplots (if reference data exists)
        if 'ave_x_ref' in locals() and 'ave_y_ref' in locals():
            ax.scatter(
                ave_x_ref,
                ave_y_ref,
                marker='*',
                s=600,  # Larger size for visibility
                color='magenta',
                edgecolors='black',
                linewidths=1.5,
                label='mBG17 Reference',
                zorder=10  # Ensure reference points are on top
            )

        ax.set_xlabel('X Coordinates', fontsize=size)
        ax.set_ylabel('Y Coordinates', fontsize=size)
        ax.set_xlim([-10, 40])
        ax.set_ylim([-40, 10])
        ax.grid(True, linestyle='--', alpha=0.7)
        
        ax.imshow(overlay_img, 
                    extent=IMAGE_EXTENT,
                    alpha=IMAGE_ALPHA, 
                    aspect='auto',
                    zorder=15)  # Put image on top (highest z-order)

    # Add legends to both plots
    ax1.legend(loc='lower right')
    ax2.legend(loc='lower right')
else:
    # Set axes without overlay
    for ax in [ax1, ax2]:
        if 'ave_x_ref' in locals() and 'ave_y_ref' in locals():
            ax.scatter(
                ave_x_ref,
                ave_y_ref,
                marker='*',
                s=600,
                color='magenta',
                edgecolors='black',
                linewidths=1.5,
                label='mBG17 Reference',
                zorder=10
            )
        
        ax.set_xlabel('X Coordinates', fontsize=size)
        ax.set_ylabel('Y Coordinates', fontsize=size)
        ax.set_xlim([-10, 40])
        ax.set_ylim([-40, 10])
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(loc='lower right')

# Add a main title for the entire figure
fig.suptitle('Average CA Coordinates (x,y) of 10 a.a. (Ångström units)', fontsize=size+5, y=0.98)

# Save the final figure
plt.tight_layout(rect=[0, 0, 0.9, 0.95])  # Adjust layout to make room for the colorbar and title
plot_path = os.path.join(output_dir, 'plddt_comparison_plot.png')
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.show()

# Final stats
total_processed_files = len(already_processed)
if reference_file in already_processed:
    total_processed_files -= 1  # Don't count reference file
    
print(f"\nProcessing summary:")
print(f"Total structure files processed: {total_processed_files} (excluding reference)")
print(f"Final data saved to: {csv_path}")
print(f"Final plot saved to: {plot_path}")
if SHOW_CIRCLE:
    print(f"Reference circle radius: {CIRCLE_RADIUS}")
    print(f"Circle styling: color={CIRCLE_COLOR}, style={CIRCLE_LINESTYLE}, alpha={CIRCLE_ALPHA}")
if SHOW_OVERLAY and OVERLAY_IMAGE_PATH:
    print(f"Overlay image: {OVERLAY_IMAGE_PATH}")
    print(f"Image styling: alpha={IMAGE_ALPHA}, extent={IMAGE_EXTENT}")
print(f"You can resume processing at any time by running this script again.")

# Optional: Count points within the circle
if SHOW_CIRCLE and 'ave_x_ref' in locals() and 'ave_y_ref' in locals():
    points_inside_circle = 0
    points_outside_circle = 0
    
    for item in existing_data:
        if item['pdb_name'] != reference_base:  # Skip reference file
            # Calculate distance from reference point
            distance_from_ref = np.sqrt((item['ave_x'] - ave_x_ref)**2 + 
                                      (item['ave_y'] - ave_y_ref)**2)
            if distance_from_ref <= CIRCLE_RADIUS:
                points_inside_circle += 1
            else:
                points_outside_circle += 1
    
    total_points = points_inside_circle + points_outside_circle
    if total_points > 0:
        percentage_inside = (points_inside_circle / total_points) * 100
        print(f"\nCircle analysis:")
        print(f"Points inside circle (≤{CIRCLE_RADIUS} units): {points_inside_circle} ({percentage_inside:.1f}%)")
        print(f"Points outside circle (>{CIRCLE_RADIUS} units): {points_outside_circle} ({100-percentage_inside:.1f}%)")
        print(f"Total points analyzed: {total_points}")

#%%
#%%

# #%%
# import os
# import numpy as np
# import pandas as pd
# from snowpeek.pdbtools import PDB
# from matplotlib import pyplot as plt
# import matplotlib as mpl
# import time

# # Set up plotting parameters
# size = 25
# plt.rc('axes', titlesize=size)     # fontsize of the axes title
# plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
# plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
# plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
# plt.rc('legend', fontsize=size)    # legend fontsize
# plt.rc('figure', titlesize=5)      # fontsize of the figure title
# mpl.rcParams['figure.figsize'] = 12, 5  # Increased width to accommodate two subplots
# mpl.rcParams['axes.linewidth'] = 2
# mpl.rcParams['lines.linewidth'] = 3
# mpl.rcParams['lines.markersize'] = 10

# # CUSTOMIZABLE CIRCLE PARAMETERS
# CIRCLE_RADIUS = 8.0  # Distance from reference point - MODIFY THIS VALUE
# CIRCLE_COLOR = 'red'  # Color of the circle
# CIRCLE_LINEWIDTH = 2  # Line width of the circle
# CIRCLE_LINESTYLE = '--'  # Line style: '-', '--', '-.', ':'
# CIRCLE_ALPHA = 0.7  # Transparency (0 = transparent, 1 = opaque)
# SHOW_CIRCLE = True  # Set to False to hide the circle
# OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_XY_transparent.png'
# IMAGE_ALPHA = 1.0
# IMAGE_EXTENT = [-18, 22.3, -36.7, 6.3]
# SHOW_OVERLAY = True

# def cmap(value, cmap_name='jet'):
#     """ Get the hex color code from a colormap at the specified value.
#     Args:
#     value (float): A value between 0 and 1 indicating the position in the colormap.
#     cmap_name (str): Name of the colormap.

#     Returns:
#     str: Hexadecimal color code.
#     """
#     cmap = plt.get_cmap(cmap_name)
#     rgba_color = cmap(value)
#     # Convert RGBA to hex
#     hex_color = mpl.colors.rgb2hex(rgba_color)
#     return hex_color

# # Modified draw_reference_circle function to return the circle object
# def draw_reference_circle(ax, center_x, center_y, radius, color=CIRCLE_COLOR, 
#                          linewidth=CIRCLE_LINEWIDTH, linestyle=CIRCLE_LINESTYLE, 
#                          alpha=CIRCLE_ALPHA):
#     """
#     Draw a circle around the reference point.
    
#     Args:
#         ax: matplotlib axis object
#         center_x, center_y: center coordinates of the circle
#         radius: radius of the circle
#         color: color of the circle line
#         linewidth: width of the circle line
#         linestyle: style of the circle line
#         alpha: transparency of the circle
        
#     Returns:
#         circle: matplotlib Circle patch object
#     """
#     if not SHOW_CIRCLE:
#         return None
        
#     circle = plt.Circle((center_x, center_y), radius, 
#                        fill=False, color=color, linewidth=linewidth, 
#                        linestyle=linestyle, alpha=alpha,
#                        label=f'Reference Circle (r={radius}Å)')  # Add label here
#     ax.add_patch(circle)
#     return circle


# # Directory containing PDB files
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Dissertations/Prelim/Chapter_3/AF2_001_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/rotated_pdbs/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/LIB1_from_2000_LIB0_MMalign_difference/1728_common_sequences_pdb_files_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0/AF2_001_LIB1_from_2000_LIB0_seqAlign_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/AF2_001_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/AF2_001_aligned'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/AF2_001_aligned'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/AF2_001_14_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/AF2_001_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/AF2_001_FineNet_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/AF2_001_FineNet2_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/AF2_001_FineNet2_3558_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/AF2_001_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/AF2_001_Finenet_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/AF2_001_Finenet2_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/AF2_001_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/AF2_001_finenet_950_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/AF2_001_finenet2_760_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/mBG17_BB4_rfd_all_250_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB5/mBG17_BB5_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB5/mBG17_BB5_rfd_all_250_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB6/mBG17_BB6_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB6/mBG17_BB6_rfd_all_250_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB7/mBG17_BB7_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB7/mBG17_BB7_rfd_all_250_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-1/mBG17_BB8-1_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-1/mBG17_BB8-1_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-2/mBG17_BB8-2_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-2/mBG17_BB8-2_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-3/mBG17_BB8-3_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-3/mBG17_BB8-3_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-4/mBG17_BB8-4_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-4/mBG17_BB8-4_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-5/mBG17_BB8-5_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/mBG17_BB8-5/mBG17_BB8-5_rfd_all_250_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-1/mBG17_BB9-1_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-1/mBG17_BB9-1_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-2/mBG17_BB9-2_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-2/mBG17_BB9-2_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-3/mBG17_BB9-3_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-3/mBG17_BB9-3_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-4/mBG17_BB9-4_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-4/mBG17_BB9-4_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-5/mBG17_BB9-5_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/mBG17_BB9-5/mBG17_BB9-5_rfd_all_250_aligned/'

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-1/mBG17_BB10-1_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-1/mBG17_BB10-1_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-2/mBG17_BB10-2_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-2/mBG17_BB10-2_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-3/mBG17_BB10-3_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-3/mBG17_BB10-3_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-4/mBG17_BB10-4_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-4/mBG17_BB10-4_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-5/mBG17_BB10-5_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-5/mBG17_BB10-5_rfd_all_250_aligned/'

# # dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/AF2_001_4370_aligned"
# # dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/AF2_001_760_aligned"
# # dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/AF2_001_761-4057_4181-7215_7601-10588_aligned"
# # dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/AF2_001_761-11020_aligned"

# # dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BBWT/AF2_001_16436_aligned"

# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-1/mBG17_BB11-1_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-1/mBG17_BB11-1_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-2/mBG17_BB11-2_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-2/mBG17_BB11-2_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-3/mBG17_BB11-3_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-3/mBG17_BB11-3_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-4/mBG17_BB11-4_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-4/mBG17_BB11-4_rfd_all_250_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-5/mBG17_BB11-5_pdbs_2000_aligned/'
# # dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB11/mBG17_BB11-5/mBG17_BB11-5_rfd_all_250_aligned/'


# dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_bindcraft_berg/mBG17_100_CDRs/Accepted_aligned/'

# # Define CSV output path
# output_dir = os.path.dirname(dir)
# csv_path = os.path.join(output_dir, 'pdb_ave_position_data.csv')
# processed_list_path = os.path.join(output_dir, 'processed_files.txt')
# checkpoint_path = os.path.join(output_dir, 'processing_checkpoint.txt')
# error_log_path = os.path.join(output_dir, 'error_log.txt')

# # Create a function to process a PDB file and save results
# def process_pdb_file(pdb_file, dir, is_reference=False):
#     pdb_name = pdb_file.split('.')[0]
#     pdb_path = os.path.join(dir, pdb_file)
    
#     P = PDB(pdb_path)
#     peptide = P[1]
#     CA = peptide['name CA']
#     coords = CA.GetCoords()
#     x = coords[:,0]
#     y = coords[:,1]
#     z = coords[:,2]
    
#     ave_x, std_x = np.mean(x), np.std(x)
#     ave_y, std_y = np.mean(y), np.std(y)
    
#     ave_xN, ave_xC = np.mean(x[:4]), np.mean(x[-4:])
#     ave_yN, ave_yC = np.mean(y[:4]), np.mean(y[-4:])
#     vector = [ave_xC-ave_xN, ave_yC-ave_yN]
#     distance = np.sqrt(vector[0]**2 + vector[1]**2)
#     unit_vector = [i/distance for i in vector]
    
#     bfact = CA.bfactor()
#     ave_bfactor = np.mean(bfact)
#     point_color = cmap(float(ave_bfactor)/100)
    
#     # Create a row for this PDB file
#     return {
#         'pdb_name': pdb_name,
#         'ave_x': ave_x,
#         'ave_y': ave_y,
#         'ave_z': np.mean(z),
#         'std_x': std_x,
#         'std_y': std_y,
#         'std_z': np.std(z),
#         'ave_xN': ave_xN,
#         'ave_xC': ave_xC,
#         'ave_yN': ave_yN,
#         'ave_yC': ave_yC,
#         'vector_x': vector[0],
#         'vector_y': vector[1],
#         'distance': distance,
#         'ave_bfactor': ave_bfactor,
#         'is_reference': is_reference,
#         'color': point_color if not is_reference else cmap(float(ave_bfactor)/100)
#     }

# # Check for existing processed files
# already_processed = set()
# if os.path.exists(processed_list_path):
#     with open(processed_list_path, 'r') as f:
#         already_processed = set(line.strip() for line in f.readlines())
#     print(f"Found {len(already_processed)} already processed files.")

# # Check if CSV exists and load data if it does
# existing_data = []
# if os.path.exists(csv_path):
#     try:
#         df_existing = pd.read_csv(csv_path)
#         # Add all filenames from CSV to already_processed set
#         for name in df_existing['pdb_name']:
#             if name != 'mBG17_peptide_aligned':  # Skip reference
#                 already_processed.add(f"{name}.pdb")
        
#         # Store data for plotting
#         existing_data = df_existing.to_dict('records')
#         print(f"Loaded existing data from {csv_path} with {len(existing_data)} records")
#     except Exception as e:
#         print(f"Error loading existing CSV: {e}")
#         # Create backup of potentially corrupted file
#         if os.path.exists(csv_path):
#             backup_path = f"{csv_path}.bak.{int(time.time())}"
#             os.rename(csv_path, backup_path)
#             print(f"Created backup of existing CSV at {backup_path}")
#         existing_data = []
#         already_processed = set()

# # Create a figure with two subplots
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))
# fig.subplots_adjust(wspace=0.3)  # Add some space between subplots

# # Process the reference mBG17 file first if not already in data
# reference_file = 'mBG17_peptide_aligned.pdb'
# reference_path = os.path.join(dir, reference_file)
# reference_data = None

# # Look for reference in existing data
# for item in existing_data:
#     if item['pdb_name'] == 'mBG17_peptide_aligned':
#         reference_data = item
#         print("Reference data found in existing CSV.")
#         break

# # If reference not found, process it
# if reference_data is None:
#     try:
#         print("Processing reference file...")
#         reference_data = process_pdb_file(reference_file, dir, is_reference=True)
        
#         # If CSV exists, make sure reference is in first row
#         if os.path.exists(csv_path):
#             df = pd.DataFrame([reference_data])
#             temp_df = pd.read_csv(csv_path)
#             # Check if reference is already in the CSV
#             if 'mBG17_peptide_aligned' not in temp_df['pdb_name'].values:
#                 # Create new DataFrame with reference first, then all other rows
#                 df = pd.concat([df, temp_df], ignore_index=True)
#                 df.to_csv(csv_path, index=False)
#                 print("Added reference data to existing CSV.")
#         else:
#             # Just create new CSV with reference
#             df = pd.DataFrame([reference_data])
#             df.to_csv(csv_path, index=False)
#             print(f"Created new CSV with reference data at: {csv_path}")
        
#         # Add reference to existing_data if it wasn't there
#         if not any(d['pdb_name'] == 'mBG17_peptide_aligned' for d in existing_data):
#             existing_data.append(reference_data)
        
#     except Exception as e:
#         print(f"Error processing reference file: {e}")
#         raise  # Re-raise the exception as reference file is critical

# # Extract data for plotting
# ave_x_ref = reference_data['ave_x']
# ave_y_ref = reference_data['ave_y']
# ref_color = cmap(float(reference_data['ave_bfactor'])/100)

# # Draw circles around the reference point in both subplots
# if SHOW_CIRCLE:
#     circle1 = draw_reference_circle(ax1, ave_x_ref, ave_y_ref, CIRCLE_RADIUS)
#     circle2 = draw_reference_circle(ax2, ave_x_ref, ave_y_ref, CIRCLE_RADIUS)
    
#     print(f"Reference circle drawn with radius: {CIRCLE_RADIUS}")
#     print(f"Circle color: {CIRCLE_COLOR}, style: {CIRCLE_LINESTYLE}")

# # Plot existing data points
# for item in existing_data:
#     if item['pdb_name'] != 'mBG17_peptide_aligned':  # Skip reference file
#         point_color = cmap(float(item['ave_bfactor'])/100)
#         if item['ave_bfactor'] >= 75:
#             ax1.plot(item['ave_x'], item['ave_y'], 'o', color=point_color, markersize=10)
#         else:
#             ax2.plot(item['ave_x'], item['ave_y'], 'o', color=point_color, markersize=10)

# # Get list of PDB files that haven't been processed yet
# pdb_files = [f for f in os.listdir(dir) if f.endswith('.pdb') and f != reference_file and f not in already_processed]
# total_files = len(pdb_files)
# total_processed = len(already_processed)

# print(f"Found {total_files} files remaining to process.")
# print(f"Total processed so far: {total_processed}")

# # Update checkpoint file with initial status
# with open(checkpoint_path, 'w') as f:
#     f.write(f"Total files: {total_files + total_processed}\n")
#     f.write(f"Previously processed: {total_processed}\n")
#     f.write(f"Remaining to process: {total_files}\n")
#     f.write(f"Last update: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

# # Process remaining PDB files
# for i, pdb_file in enumerate(pdb_files):
#     try:
#         # Check if this file has already been processed (double-check)
#         if pdb_file in already_processed:
#             print(f"Skipping already processed file: {pdb_file}")
#             continue
            
#         print(f"Processing {i+1}/{total_files}: {pdb_file}")
        
#         # Process the file
#         result = process_pdb_file(pdb_file, dir)
        
#         # Create a row for this PDB file
#         new_row = pd.DataFrame([result])
        
#         # Append to the CSV file
#         if os.path.exists(csv_path):
#             new_row.to_csv(csv_path, mode='a', header=False, index=False)
#         else:
#             new_row.to_csv(csv_path, index=False)
        
#         # Plot in the appropriate subplot based on pLDDT value
#         point_color = cmap(float(result['ave_bfactor'])/100)
#         if result['ave_bfactor'] >= 75:
#             ax1.plot(result['ave_x'], result['ave_y'], 'o', color=point_color, markersize=10)
#         else:
#             ax2.plot(result['ave_x'], result['ave_y'], 'o', color=point_color, markersize=10)
        
#         # Mark as processed
#         with open(processed_list_path, 'a') as f:
#             f.write(f"{pdb_file}\n")
#         already_processed.add(pdb_file)
        
#         # Update checkpoint file every 10 files or at the end
#         if (i + 1) % 10 == 0 or i == len(pdb_files) - 1:
#             with open(checkpoint_path, 'w') as f:
#                 f.write(f"Total files: {total_files + total_processed}\n")
#                 f.write(f"Processed in this run: {i + 1}\n")
#                 f.write(f"Total processed: {len(already_processed)}\n")
#                 f.write(f"Remaining: {total_files - (i + 1)}\n")
#                 f.write(f"Last processed file: {pdb_file}\n")
#                 f.write(f"Last update: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            
#             # Save an intermediate version of the plot
#             plt.savefig(os.path.join(output_dir, f'plddt_comparison_plot_intermediate.png'), 
#                         dpi=300, bbox_inches='tight')
#             print(f"Processed {i+1}/{total_files} files. Checkpoint saved.")
            
#     except KeyboardInterrupt:
#         print("\nProcess interrupted by user. You can resume later.")
#         # Save the current state before exiting
#         with open(checkpoint_path, 'w') as f:
#             f.write(f"Total files: {total_files + total_processed}\n")
#             f.write(f"Processed in this run: {i}\n")
#             f.write(f"Total processed: {len(already_processed)}\n") 
#             f.write(f"Remaining: {total_files - i}\n")
#             f.write(f"Last processed file: {pdb_file}\n")
#             f.write(f"INTERRUPTED: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        
#         # Save the current plot
#         plot_path = os.path.join(output_dir, 'plddt_comparison_plot_interrupted.png')
#         plt.savefig(plot_path, dpi=300, bbox_inches='tight')
#         print(f"Intermediate plot saved to: {plot_path}")
        
#         # Exit gracefully
#         break
        
#     except Exception as e:
#         # Log the error but continue processing
#         error_msg = f"Error processing {pdb_file}: {str(e)}"
#         print(error_msg)
#         with open(error_log_path, 'a') as f:
#             f.write(f"{error_msg}\n")
#         continue

# # Add colorbar to show pLDDT scale
# norm = mpl.colors.Normalize(vmin=0, vmax=100)
# sm = plt.cm.ScalarMappable(cmap=plt.get_cmap('jet'), norm=norm)
# sm.set_array([])
# cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
# cbar = fig.colorbar(sm, cax=cbar_ax)
# cbar.set_label('pLDDT Score', size=size)

# # Set titles and labels for both subplots
# ax1.set_title('pLDDT ≥ 75', fontsize=size)
# ax2.set_title('pLDDT < 75', fontsize=size)

# # from PIL import Image
# # overlay_img = Image.open(OVERLAY_IMAGE_PATH)

# # for ax in [ax1, ax2]:
    
# #     # Plot reference in both subplots
# #     # ax.plot(ave_x_ref, ave_y_ref, '*', color=ref_color, markersize=30, label='mBG17 reference')
# #     # ax2.plot(ave_x_ref, ave_y_ref, '*', color=ref_color, markersize=30, label='mBG17 reference')
# #     ax.scatter(
# #             ave_x_ref,
# #             ave_y_ref,
# #             marker='*',
# #             s=600,  # Larger size for visibility
# #             color='magenta',
# #             edgecolors='black',
# #             linewidths=1.5,
# #             label='mBG17 Reference',
# #             zorder=10  # Ensure reference points are on top
# #         )

# #     ax.set_xlabel('X Coordinates', fontsize=size)
# #     ax.set_ylabel('Y Coordinates', fontsize=size)
# #     ax.set_xlim([-10, 40])
# #     ax.set_ylim([-40, 10])
# #     ax.grid(True, linestyle='--', alpha=0.7)
    
# #     ax.imshow(overlay_img, 
# #                 extent=IMAGE_EXTENT,
# #                 alpha=IMAGE_ALPHA, 
# #                 aspect='auto',
# #                 zorder=15)  # Put image on top (highest z-order)
# # In your main plotting code, replace the current legend section with:

# from PIL import Image
# overlay_img = Image.open(OVERLAY_IMAGE_PATH)

# # Store circle objects for legend
# circle1 = None
# circle2 = None

# for ax in [ax1, ax2]:
    
#     # Draw circles and store references
#     # if ax == ax1:
#     #     circle1 = draw_reference_circle(ax, ave_x_ref, ave_y_ref, CIRCLE_RADIUS)
#     # else:
#     #     circle2 = draw_reference_circle(ax, ave_x_ref, ave_y_ref, CIRCLE_RADIUS)
    
#     # Plot reference in both subplots
#     ax.scatter(
#             ave_x_ref,
#             ave_y_ref,
#             marker='*',
#             s=600,  # Larger size for visibility
#             color='magenta',
#             edgecolors='black',
#             linewidths=1.5,
#             label='mBG17 Reference',
#             zorder=10  # Ensure reference points are on top
#         )

#     ax.set_xlabel('X Coordinates', fontsize=size)
#     ax.set_ylabel('Y Coordinates', fontsize=size)
#     ax.set_xlim([-10, 40])
#     ax.set_ylim([-40, 10])
#     ax.grid(True, linestyle='--', alpha=0.7)
    
#     ax.imshow(overlay_img, 
#                 extent=IMAGE_EXTENT,
#                 alpha=IMAGE_ALPHA, 
#                 aspect='auto',
#                 zorder=15)  # Put image on top (highest z-order)

# # Add legends to both plots with circle included
# # if SHOW_CIRCLE and circle1 is not None:
# #     ax1.legend(loc='lower right')
# #     ax2.legend(loc='lower right')
# # else:
# #     ax1.legend(loc='lower right')
# #     ax2.legend(loc='lower right')


# # Add a main title for the entire figure
# fig.suptitle('Average CA Coordinates (x,y) of 10 a.a. (Ångström units)', fontsize=size+5, y=0.98)

# # Add legends to both plots (include circle info if shown)
# legend_label = 'mBG17 reference'
# if SHOW_CIRCLE:
#     legend_label += f' (r={CIRCLE_RADIUS})'

# ax1.legend(loc='lower right')
# ax2.legend(loc='lower right')

# # Save the final figure
# plt.tight_layout(rect=[0, 0, 0.9, 0.95])  # Adjust layout to make room for the colorbar and title
# plot_path = os.path.join(output_dir, 'plddt_comparison_plot.png')
# plt.savefig(plot_path, dpi=300, bbox_inches='tight')
# plt.show()

# # Final stats
# total_processed_files = len(already_processed)
# if reference_file in already_processed:
#     total_processed_files -= 1  # Don't count reference file
    
# print(f"\nProcessing summary:")
# print(f"Total PDB files processed: {total_processed_files} (excluding reference)")
# print(f"Final data saved to: {csv_path}")
# print(f"Final plot saved to: {plot_path}")
# if SHOW_CIRCLE:
#     print(f"Reference circle radius: {CIRCLE_RADIUS}")
#     print(f"Circle styling: color={CIRCLE_COLOR}, style={CIRCLE_LINESTYLE}, alpha={CIRCLE_ALPHA}")
# if SHOW_OVERLAY and OVERLAY_IMAGE_PATH:
#     print(f"Overlay image: {OVERLAY_IMAGE_PATH}")
#     print(f"Image styling: alpha={IMAGE_ALPHA}, extent={IMAGE_EXTENT}")
# print(f"You can resume processing at any time by running this script again.")

# # Optional: Count points within the circle
# if SHOW_CIRCLE:
#     points_inside_circle = 0
#     points_outside_circle = 0
    
#     for item in existing_data:
#         if item['pdb_name'] != 'mBG17_peptide_aligned':  # Skip reference file
#             # Calculate distance from reference point
#             distance_from_ref = np.sqrt((item['ave_x'] - ave_x_ref)**2 + 
#                                       (item['ave_y'] - ave_y_ref)**2)
#             if distance_from_ref <= CIRCLE_RADIUS:
#                 points_inside_circle += 1
#             else:
#                 points_outside_circle += 1
    
#     total_points = points_inside_circle + points_outside_circle
#     if total_points > 0:
#         percentage_inside = (points_inside_circle / total_points) * 100
#         print(f"\nCircle analysis:")
#         print(f"Points inside circle (≤{CIRCLE_RADIUS} units): {points_inside_circle} ({percentage_inside:.1f}%)")
#         print(f"Points outside circle (>{CIRCLE_RADIUS} units): {points_outside_circle} ({100-percentage_inside:.1f}%)")
#         print(f"Total points analyzed: {total_points}")

# #%%