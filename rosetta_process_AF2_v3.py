#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.colors import LinearSegmentedColormap
from Bio import PDB
from Bio.PDB.Polypeptide import protein_letters_3to1
import glob
import re

'---Image settings-----'
size = 25
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
plt.rc('xtick.major', width=3)     # x axis tick width
plt.rc('ytick.major', width=3)     # y axis tick width
plt.rc('xtick.major', size=8)      # x axis tick length
plt.rc('ytick.major', size=8)      # y axis tick length
plt.rc('xtick.minor', width=1.5)   # minor tick width  
plt.rc('ytick.minor', width=1.5)   # minor tick width
plt.rc('xtick.minor', size=4)      # minor tick length
plt.rc('ytick.minor', size=4)      # minor tick length
# mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

def identify_outliers(df, columns, n_std=3):
    """
    Identify outliers using standard deviation method
    """
    outliers_dict = {}
    all_outlier_indices = set()
    
    for col in columns:
        mean = df[col].mean()
        std = df[col].std()
        outlier_indices = df[
            (df[col] < mean - n_std * std) | 
            (df[col] > mean + n_std * std)
        ].index
        outliers_dict[col] = df.loc[outlier_indices]
        all_outlier_indices.update(outlier_indices)
    
    return outliers_dict, list(all_outlier_indices)

# def create_metric_plots(df, df_no_outliers, columns_to_plot, output_folder, outliers_dict):
#     """Create plots for each metric, both with and without outliers"""
#     for has_outliers, data in [('with', df), ('without', df_no_outliers)]:
#         fig, axes = plt.subplots(2, 3, figsize=(32, 16))
#         fig.suptitle(f'Relationships between AF2 pLDDT and Various Metrics ({has_outliers} outliers)',
#                     fontsize=14)
#         axes = axes.flatten()
#         colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
#         cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)

#         # Make sure we plot all 6 metrics
#         for i, col in enumerate(columns_to_plot):
#             label = '100/dSASA' if col == 'inverse_dSASA' else col
            
#             # Adjust gridsize specifically for hbonds_int
#             if col == 'hbonds_int':
#                 # Increase gridsize significantly to get finer resolution
#                 gridsize = 20  # Increased from 30 to 50 to get more hexagons
                
#                 # Set explicit y-axis limits to match the integer nature of the data
#                 y_min = -5  # Set to 1 since we see minimum values around 2
#                 y_max = 18  # Set to 13 to include maximum values around 12
#                 y_limits = (y_min, y_max)
                
#                 # Add extent parameter to control the binning area
#                 extent = (30, 90, y_min, y_max)  # Matches the x-axis range (30-90) and y-axis range
                
#                 hb = axes[i].hexbin(data['plddt'], data[col],
#                             gridsize=gridsize,
#                             cmap=cmap,
#                             mincnt=1,
#                             bins='log',
#                             extent=extent)
#             else:
#                 gridsize = 20
#                 y_limits = None
                
#                 hb = axes[i].hexbin(data['plddt'], data[col],
#                                 gridsize=gridsize,
#                                 cmap=cmap,
#                                 mincnt=1,
#                                 bins='log')
            
#             # axes[i].set_title(f'AF2 pLDDT vs {label}')
#             axes[i].set_xlabel('AF2 pLDDT')
#             axes[i].set_ylabel(label)
#             axes[i].grid(True, linestyle='--', alpha=0.3)
            
#             # Set y-axis limits for hbonds_int
#             if col == 'hbonds_int':
#                 axes[i].set_ylim(y_limits)

#             z = np.polyfit(data['plddt'], data[col], 1)
#             p = np.poly1d(z)
#             axes[i].plot(data['plddt'], p(data['plddt']), "w--", alpha=0.8, linewidth=2)
            
#             corr = data['plddt'].corr(data[col])
#             # axes[i].text(0.05, 0.95, f'r = {corr:.3f}',
#             #             transform=axes[i].transAxes,
#             #             bbox=dict(facecolor='white', alpha=0.8))
            
#             axes[i].text(0.05, 0.92, f'r = {corr:.3f}',
#                         transform=axes[i].transAxes,
#                         bbox=dict(facecolor='white', alpha=0.8, 
#                                 boxstyle='round,pad=0.5'),  # Added rounded corners and padding
#                         fontsize=20,  # Increased font size
#                         fontweight='bold')  # Made text bold
            
#             cb = plt.colorbar(hb, ax=axes[i])
#             cb.set_label('$log_{10}$N [Count]')

#         plt.tight_layout()
#         plt.savefig(os.path.join(output_folder, f'pLDDT_correlations_density_{has_outliers}_outliers.png'),
#                    dpi=300, bbox_inches='tight')
#         plt.savefig(os.path.join(output_folder, f'pLDDT_correlations_density_{has_outliers}_outliers.svg'),
#                    format='svg', bbox_inches='tight')
#         plt.close()

def create_metric_plots(df, df_no_outliers, columns_to_plot, output_folder, outliers_dict):
    """Create plots for each metric, both with and without outliers"""
    for has_outliers, data in [('with', df), ('without', df_no_outliers)]:
        fig, axes = plt.subplots(2, 4, figsize=(32, 16))  # Changed to 2x4 grid
        fig.suptitle(f'Relationships between AF2 pLDDT and Various Metrics ({has_outliers} outliers)',
                    fontsize=14)
        axes = axes.flatten()
        colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
        cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)

        # Plot all metrics including the new hbond_E_separated
        for i, col in enumerate(columns_to_plot):
            label = '100/dSASA' if col == 'inverse_dSASA' else col
            
            if col == 'hbonds_int':
                gridsize = 20
                y_min = -5
                y_max = 18
                y_limits = (y_min, y_max)
                extent = (30, 90, y_min, y_max)
                
                hb = axes[i].hexbin(data['plddt'], data[col],
                            gridsize=gridsize,
                            cmap=cmap,
                            mincnt=1,
                            bins='log',
                            extent=extent)
            else:
                gridsize = 20
                y_limits = None
                
                hb = axes[i].hexbin(data['plddt'], data[col],
                                gridsize=gridsize,
                                cmap=cmap,
                                mincnt=1,
                                bins='log')
            
            axes[i].set_xlabel('AF2 pLDDT')
            axes[i].set_ylabel(label)
            axes[i].grid(True, linestyle='--', alpha=0.3)
            
            if col == 'hbonds_int':
                axes[i].set_ylim(y_limits)

            z = np.polyfit(data['plddt'], data[col], 1)
            p = np.poly1d(z)
            axes[i].plot(data['plddt'], p(data['plddt']), "w--", alpha=0.8, linewidth=2)
            
            corr = data['plddt'].corr(data[col])
            axes[i].text(0.05, 0.95, f'r = {corr:.3f}',
                        transform=axes[i].transAxes,
                        bbox=dict(facecolor='white', alpha=0.8))
            
            cb = plt.colorbar(hb, ax=axes[i])
            cb.set_label('$log_{10}$ (N points)')

        # Add hbond_E_separated plot
        hb = axes[-1].hexbin(data['plddt'], data['hbond_E_separated'],
                            gridsize=20,
                            cmap=cmap,
                            mincnt=1,
                            bins='log')
        
        axes[-1].set_xlabel('AF2 pLDDT')
        axes[-1].set_ylabel('hbond_E_separated')
        axes[-1].grid(True, linestyle='--', alpha=0.3)
        
        z = np.polyfit(data['plddt'], data['hbond_E_separated'], 1)
        p = np.poly1d(z)
        axes[-1].plot(data['plddt'], p(data['plddt']), "w--", alpha=0.8, linewidth=2)
        
        corr = data['plddt'].corr(data['hbond_E_separated'])
        axes[-1].text(0.05, 0.95, f'r = {corr:.3f}',
                    transform=axes[-1].transAxes,
                    bbox=dict(facecolor='white', alpha=0.8))
        
        cb = plt.colorbar(hb, ax=axes[-1])
        cb.set_label('$log_{10}$N [Count]')

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f'pLDDT_correlations_density_{has_outliers}_outliers.png'),
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(output_folder, f'pLDDT_correlations_density_{has_outliers}_outliers.svg'),
                   format='svg', bbox_inches='tight')
        plt.close()


def extract_sequence_number(filename):
    """Extract just the Sequence_XXX part from the filename."""
    match = re.search(r'(Sequence_\d+)', filename)
    if match:
        return match.group(1)
    return None

def extract_sequence_and_plddt(pdb_file):
    """Extract sequence and pLDDT scores from chain B of a PDB file."""
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_file)
    
    try:
        # Specifically get chain B
        if 'B' not in structure[0]:
            print(f"Warning: Chain B not found in {pdb_file}")
            return None, None
            
        chain = structure[0]['B']
        
        sequence = ""
        sequence = ''.join([protein_letters_3to1.get(residue.resname, 'X')
                          for residue in chain
                          if residue.id[0] == ' '])  # Only standard amino acids

        plddt_scores = []
        for residue in chain:
            if PDB.is_aa(residue):
                try:
                    # Calculate average B-factor (pLDDT) for the residue
                    b_factors = [atom.get_bfactor() for atom in residue]
                    plddt_scores.append(np.mean(b_factors))
                except KeyError:
                    continue
                    
        if not sequence or not plddt_scores:
            print(f"Warning: No valid sequence or pLDDT values found in chain B of {pdb_file}")
            return None, None
            
        return sequence, np.mean(plddt_scores)  # Return average pLDDT for the entire sequence
        
    except Exception as e:
        print(f"Error processing {pdb_file}: {str(e)}")
        return None, None

# Define all paths
pdb_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_001'
output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_001_rosetta'
csv_file = os.path.join(output_folder, 'output_sequence_1-8640.csv')

# Read the CSV data
df = pd.read_csv(csv_file)
df['sequence_id'] = df['Name'].apply(extract_sequence_number)

# Calculate binding energy
df['binding_energy'] = df['dG_separated'] + df['dG_cross']
print("\nBinding Energy Statistics:")
print("========================")
print(f"Mean binding energy: {df['binding_energy'].mean():.2f} REU")
print(f"Median binding energy: {df['binding_energy'].median():.2f} REU")
print(f"Std deviation: {df['binding_energy'].std():.2f} REU")
print(f"Min binding energy: {df['binding_energy'].min():.2f} REU")
print(f"Max binding energy: {df['binding_energy'].max():.2f} REU\n")

# Process PDB files
pdb_files = glob.glob(os.path.join(pdb_folder, '*relaxed*.pdb'))
print(f"Found {len(pdb_files)} PDB files")

# Process PDB files and extract pLDDT scores
pdb_data = []
for pdb_file in pdb_files:
    sequence_id = extract_sequence_number(os.path.basename(pdb_file))
    if sequence_id:
        sequence, plddt = extract_sequence_and_plddt(pdb_file)
        if sequence and plddt is not None:
            pdb_data.append({
                'sequence_id': sequence_id,
                'sequence': sequence,
                'plddt': plddt
            })
print(f"Successfully processed {len(pdb_data)} PDB files")

# Create DataFrame from PDB data
pdb_df = pd.DataFrame(pdb_data)

# Merge PDB and CSV data using sequence_id
merged_df = pd.merge(df, pdb_df, on='sequence_id', how='inner')
print(f"Matched {len(merged_df)} sequences between CSV and PDB files")

# Calculate inverse_dSASA before defining columns_to_plot
merged_df['dSASA'] = merged_df['dG_separated'] / (merged_df['dG_separated/dSASAx100'] * 100)
merged_df['inverse_dSASA'] =  1/merged_df['dSASA']
merged_df['hbond_E_separated'] = merged_df['hbond_E_fraction'] * merged_df['dG_separated']

# Define columns for outlier detection and plotting
columns_to_plot = [
    'sc_value',
    'dG_separated',  
    'dG_separated/dSASAx100',
    'hbonds_int',
    'hbond_E_fraction',
    'inverse_dSASA',
    'hbond_E_separated'
]

# Identify outliers
outliers_dict, outlier_indices = identify_outliers(merged_df, columns_to_plot, n_std=3)
print("\nOutliers Detected and Removed:")
print("==============================")
print(f"Total outliers removed: {len(outlier_indices)}")

# Create DataFrame without outliers
merged_df_no_outliers = merged_df.drop(outlier_indices)

# Create plots both with and without outliers
create_metric_plots(merged_df, merged_df_no_outliers, columns_to_plot, output_folder, outliers_dict)

# Save comparison DataFrame to CSV
comparison_df = merged_df[['sequence_id', 'sequence', 'binding_energy', 'dG_separated', 'dG_cross', 'plddt']].copy()
comparison_df.columns = ['Sequence_ID', 'Sequence', 'Binding_Energy_REU', 'dG_separated', 'dG_cross', 'pLDDT_AF2']
comparison_df.to_csv(os.path.join(output_folder, 'binding_energy_analysis.csv'), index=False)

# Update summary file with additional information
with open(os.path.join(output_folder, 'binding_energy_analysis_summary.txt'), 'w') as f:
    f.write("Binding Energy Analysis Summary\n")
    f.write("==============================\n\n")

    f.write("Overall Statistics:\n")
    f.write("-----------------\n")
    f.write(f"Total sequences analyzed: {len(merged_df)}\n")
    f.write(f"Mean binding energy: {merged_df['binding_energy'].mean():.2f} REU\n")
    f.write(f"Median binding energy: {merged_df['binding_energy'].median():.2f} REU\n")
    f.write(f"Standard deviation: {merged_df['binding_energy'].std():.2f} REU\n")
    f.write(f"Minimum binding energy: {merged_df['binding_energy'].min():.2f} REU\n")
    f.write(f"Maximum binding energy: {merged_df['binding_energy'].max():.2f} REU\n\n")

    f.write("Energy Components:\n")
    f.write("-----------------\n")
    f.write("dG_separated statistics:\n")
    f.write(f"  Mean: {merged_df['dG_separated'].mean():.2f} REU\n")
    f.write(f"  Standard deviation: {merged_df['dG_separated'].std():.2f} REU\n\n")

    f.write("Correlation Analysis:\n")
    f.write("-------------------\n")
    f.write(f"Correlation between binding energy and pLDDT: {merged_df['binding_energy'].corr(merged_df['plddt']):.3f}\n")
    f.write(f"Correlation between dG_separated and pLDDT: {merged_df['dG_separated'].corr(merged_df['plddt']):.3f}\n")

print("Analysis completed successfully!")

# %%
