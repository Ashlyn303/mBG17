import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.colors import LinearSegmentedColormap
from Bio import PDB
from Bio.PDB.Polypeptide import protein_letters_3to1
import glob
import re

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

def create_metric_plots(df, df_no_outliers, columns_to_plot, output_folder, outliers_info):
    """Create plots for each metric, both with and without outliers"""
    for has_outliers, data in [('with', df), ('without', df_no_outliers)]:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Relationships between ROSETTA pLDDT and Various Metrics ({has_outliers} outliers)', 
                    fontsize=14)
        axes = axes.flatten()

        colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
        cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)

        for i, col in enumerate(columns_to_plot):
            hb = axes[i].hexbin(data['pLDDT'], data[col], 
                           gridsize=20,
                           cmap=cmap,
                           mincnt=1,
                           bins='log')
            
            axes[i].set_title(f'ROSETTA pLDDT vs {col}')
            axes[i].set_xlabel('pLDDT')
            axes[i].set_ylabel(col)
            axes[i].grid(True, linestyle='--', alpha=0.3)
            
            z = np.polyfit(data['pLDDT'], data[col], 1)
            p = np.poly1d(z)
            axes[i].plot(data['pLDDT'], p(data['pLDDT']), "w--", alpha=0.8, linewidth=2)
            
            corr = data['pLDDT'].corr(data[col])
            axes[i].text(0.05, 0.95, f'r = {corr:.3f}', 
                        transform=axes[i].transAxes, 
                        bbox=dict(facecolor='white', alpha=0.8))
            
            cb = plt.colorbar(hb, ax=axes[i])
            cb.set_label('log10(N points)')

        axes[-1].remove()
        plt.tight_layout()

        plt.savefig(os.path.join(output_folder, f'pLDDT_correlations_density_{has_outliers}_outliers.png'), 
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(output_folder, f'pLDDT_correlations_density_{has_outliers}_outliers.svg'), 
                   format='svg', bbox_inches='tight')
        plt.close()

    # Save outliers information
    with open(os.path.join(output_folder, 'outliers_report.txt'), 'w') as f:
        f.write("Outliers Report\n")
        f.write("===============\n\n")
        f.write(f"Number of sequences before filtering: {len(df)}\n")
        f.write(f"Number of sequences after filtering: {len(df_no_outliers)}\n")
        f.write(f"Number of outliers removed: {len(df) - len(df_no_outliers)}\n\n")
        
        f.write("Outliers by metric:\n")
        f.write("------------------\n")
        for col, outliers in outliers_info.items():
            f.write(f"\n{col}:\n")
            f.write("Sequence_ID".ljust(15) + 
                   "Value".ljust(15) + 
                   "Std deviations from mean\n")
            f.write("-" * 45 + "\n")
            
            mean = df[col].mean()
            std = df[col].std()
            for idx in outliers.index:
                value = df.loc[idx, col]
                stdevs = abs(value - mean) / std
                seq_id = df.loc[idx, 'sequence_id']
                f.write(f"{str(seq_id).ljust(15)}{str(round(value, 3)).ljust(15)}{round(stdevs, 2)}\n")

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
csv_file = os.path.join(output_folder, 'output_sequence_1-6185.csv')

# Read the CSV data
df = pd.read_csv(csv_file)
df['sequence_id'] = df['Name'].apply(extract_sequence_number)

# Process PDB files
pdb_files = glob.glob(os.path.join(pdb_folder, '*relaxed*.pdb'))
print(f"Found {len(pdb_files)} PDB files")

# Process PDB files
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
merged_df = pd.merge(df, pdb_df, 
                    on='sequence_id', 
                    how='inner')
print(f"Matched {len(merged_df)} sequences between CSV and PDB files")

# Create ROSETTA vs AF2 comparison plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

# Plot 1: pLDDT comparison
ax1.scatter(merged_df['plddt'], merged_df['pLDDT'], alpha=0.6)  # Swapped x and y axes
ax1.plot([40, 100], [40, 100], 'r--', label='Perfect correlation')
ax1.set_xlabel('pLDDT from AF2')  # Updated label
ax1.set_ylabel('pLDDT from ROSETTA')  # Updated label
ax1.set_title('Comparison of pLDDT values: AF2 vs ROSETTA')
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend()

# Add correlation coefficient for pLDDT
plddt_corr = merged_df['pLDDT'].corr(merged_df['plddt'])
ax1.text(0.05, 0.95, f'r = {plddt_corr:.3f}', 
         transform=ax1.transAxes,
         bbox=dict(facecolor='white', alpha=0.8))

# Plot 2: dG_separated vs AF2 pLDDT with modified axes
colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)

# Filter data for negative dG_separated values
mask = merged_df['dG_separated'] < 0
filtered_df = merged_df[mask]

hb = ax2.hexbin(filtered_df['plddt'], filtered_df['dG_separated'],  # Swapped x and y axes
                gridsize=20,
                cmap=cmap,
                mincnt=1,
                bins='log')
ax2.set_xlabel('pLDDT from AF2')  # Updated label
ax2.set_ylabel('dG_separated from ROSETTA')
ax2.set_title('AF2 pLDDT vs ROSETTA dG_separated')
ax2.grid(True, linestyle='--', alpha=0.7)

# Add correlation coefficient for dG_separated (using filtered data)
dg_corr = filtered_df['dG_separated'].corr(filtered_df['plddt'])
ax2.text(0.05, 0.95, f'r = {dg_corr:.3f}', 
         transform=ax2.transAxes,
         bbox=dict(facecolor='white', alpha=0.8))

# Add regression line (using filtered data)
z = np.polyfit(filtered_df['plddt'], filtered_df['dG_separated'], 1)
p = np.poly1d(z)
ax2.plot(filtered_df['plddt'], p(filtered_df['plddt']), "w--", 
         alpha=0.8, linewidth=2, label='Linear fit')
ax2.legend()

# Add colorbar
cb = plt.colorbar(hb, ax=ax2)
cb.set_label('log10(N points)')

plt.tight_layout()

# Save comparison plots
comparison_png = os.path.join(output_folder, 'ROSETTA_AF2_comparisons.png')
comparison_svg = os.path.join(output_folder, 'ROSETTA_AF2_comparisons.svg')
plt.savefig(comparison_png, dpi=300, bbox_inches='tight')
plt.savefig(comparison_svg, format='svg', bbox_inches='tight')
plt.close()

# Define columns for outlier detection and plotting
columns_to_plot = [
    'sc_value',
    'dG_separated',
    'dG_separated/dSASAx100',
    'hbonds_int',
    'hbond_E_fraction'
]

# Identify outliers
outliers_dict, outlier_indices = identify_outliers(merged_df, columns_to_plot, n_std=3)
print("\nOutliers Detected and Removed:")
print("==============================")
print(f"Total outliers removed: {len(outlier_indices)}")

for col in columns_to_plot:
    outliers = outliers_dict[col]
    if not outliers.empty:
        print(f"\nOutliers in {col}:")
        print("-" * (len(col) + 12))
        
        # Calculate mean and std for reference
        mean = merged_df[col].mean()
        std = merged_df[col].std()
        
        # Print each outlier with its details
        for idx in outliers.index:
            value = merged_df.loc[idx, col]
            seq_id = merged_df.loc[idx, 'sequence_id']
            stdevs = abs(value - mean) / std
            print(f"Sequence ID: {seq_id}")
            print(f"Value: {value:.3f}")
            print(f"Deviations from mean: {stdevs:.2f} std")
            print(f"Sequence: {merged_df.loc[idx, 'sequence']}")
            print("-" * 40)

print("\nProceeding with analysis using filtered dataset...")
# Create DataFrame without outliers
merged_df_no_outliers = merged_df.drop(outlier_indices)

# Create plots both with and without outliers
create_metric_plots(merged_df, merged_df_no_outliers, columns_to_plot, output_folder, outliers_dict)

# Save data comparison to CSV
comparison_df = merged_df[['sequence_id', 'sequence', 'pLDDT', 'plddt']].copy()
comparison_df.columns = ['Sequence_ID', 'Sequence', 'pLDDT_ROSETTA', 'pLDDT_AF2']
comparison_df['Difference'] = comparison_df['pLDDT_ROSETTA'] - comparison_df['pLDDT_AF2']
comparison_df.to_csv(os.path.join(output_folder, 'pLDDT_comparison_ROSETTA_vs_AF2.csv'), index=False)
# Print summary statistics
print("\nComparison Summary:")
print(f"Number of sequences matched: {len(merged_df)}")
print(f"Correlation between ROSETTA and AF2 pLDDT: {plddt_corr:.3f}")
print(f"Correlation between ROSETTA dG_separated and AF2 pLDDT: {dg_corr:.3f}")
print("\nLargest differences between ROSETTA and AF2 pLDDT:")
print(comparison_df.nlargest(5, 'Difference')[['Sequence_ID', 'pLDDT_ROSETTA', 'pLDDT_AF2', 'Difference']])

# Save summary statistics to a text file
with open(os.path.join(output_folder, 'analysis_summary_ROSETTA_vs_AF2.txt'), 'w') as f:
    f.write("Analysis Summary: ROSETTA vs AF2\n")
    f.write("==============================\n\n")
    f.write(f"Number of AF2 files found: {len(pdb_files)}\n")
    f.write(f"Number of AF2 files successfully processed: {len(pdb_data)}\n")
    f.write(f"Number of sequences matched between ROSETTA and AF2: {len(merged_df)}\n")
    f.write(f"Number of sequences with negative dG_separated: {len(filtered_df)}\n")
    f.write(f"Correlation between ROSETTA and AF2 pLDDT: {plddt_corr:.3f}\n")
    f.write(f"Correlation between ROSETTA dG_separated and AF2 pLDDT: {dg_corr:.3f}\n\n")
    f.write("Largest differences between ROSETTA and AF2 pLDDT:\n")
    f.write("------------------------------------------------\n")
    f.write(comparison_df.nlargest(5, 'Difference')[['Sequence_ID', 'pLDDT_ROSETTA', 'pLDDT_AF2', 'Difference']].to_string())

# Add debug information
print("\nFirst few rows of pLDDT comparison:")
print(merged_df[['sequence_id', 'pLDDT', 'plddt']].head().rename(
    columns={'pLDDT': 'pLDDT_ROSETTA', 'plddt': 'pLDDT_AF2'}))
