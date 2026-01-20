#%%
#!/usr/bin/env python3
"""
Script to analyze interactions between scFv (chain A) and peptides (chain B) in PDB files.
Finds the 3 closest scFv residues to each peptide side chain and summarizes results.
"""

import os
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

try:
    from Bio import PDB
    from Bio.PDB import PDBParser, NeighborSearch
except ImportError:
    print("BioPython is required. Install with: pip install biopython")
    exit(1)

# Amino acid three-letter to one-letter conversion dictionary
AA_DICT = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'MSE': 'M',  # Selenomethionine
    'SEC': 'U',  # Selenocysteine
    'PYL': 'O'   # Pyrrolysine
}

def get_residue_single_letter(residue):
    """Convert residue to single letter code with error handling."""
    resname = residue.resname.strip()
    return AA_DICT.get(resname, 'X')  # Return 'X' for unknown residues

def get_side_chain_atoms(residue):
    """Get side chain atoms from a residue (excluding backbone atoms)."""
    backbone_atoms = {'N', 'CA', 'C', 'O', 'H', 'HA', 'H1', 'H2', 'H3', 'OXT'}
    side_chain_atoms = []
    
    for atom in residue:
        if atom.name not in backbone_atoms:
            side_chain_atoms.append(atom)
    
    return side_chain_atoms
    """Get side chain atoms from a residue (excluding backbone atoms)."""
    backbone_atoms = {'N', 'CA', 'C', 'O', 'H', 'HA', 'H1', 'H2', 'H3', 'OXT'}
    side_chain_atoms = []
    
    for atom in residue:
        if atom.name not in backbone_atoms:
            side_chain_atoms.append(atom)
    
    return side_chain_atoms

def calculate_residue_distance(res1_atoms, res2_atoms):
    """Calculate minimum distance between any atoms of two residues."""
    min_distance = float('inf')
    
    for atom1 in res1_atoms:
        for atom2 in res2_atoms:
            distance = atom1 - atom2  # BioPython atom distance calculation
            if distance < min_distance:
                min_distance = distance
    
    return min_distance

def analyze_pdb_file(pdb_file_path):
    """Analyze a single PDB file and return interaction data."""
    parser = PDBParser(QUIET=True)
    
    try:
        structure = parser.get_structure('protein', pdb_file_path)
        model = structure[0]  # Use first model
        
        # Get chains
        chain_a = None
        chain_b = None
        
        for chain in model:
            if chain.id == 'A':
                chain_a = chain
            elif chain.id == 'B':
                chain_b = chain
        
        if not chain_a or not chain_b:
            print(f"Warning: Missing chain A or B in {pdb_file_path}")
            return None
        
        # Get all residues from chain A (scFv) and chain B (peptide)
        scfv_residues = [res for res in chain_a if res.id[0] == ' ']  # Only standard residues
        peptide_residues = [res for res in chain_b if res.id[0] == ' ']
        
        if len(peptide_residues) != 10:
            print(f"Warning: Chain B in {pdb_file_path} has {len(peptide_residues)} residues, expected 10")
        
        interactions = []
        
        # For each peptide residue, find 3 closest scFv residues
        for pep_res in peptide_residues:
            pep_side_chain = get_side_chain_atoms(pep_res)
            
            if not pep_side_chain:  # Skip if no side chain (e.g., glycine)
                continue
            
            distances = []
            
            # Calculate distances to all scFv residues
            for scfv_res in scfv_residues:
                scfv_atoms = list(scfv_res.get_atoms())
                distance = calculate_residue_distance(pep_side_chain, scfv_atoms)
                
                distances.append({
                    'scfv_res_num': scfv_res.id[1],
                    'scfv_res_type': get_residue_single_letter(scfv_res),
                    'distance': distance
                })
            
            # Sort by distance and get top 3
            distances.sort(key=lambda x: x['distance'])
            top_3 = distances[:3]
            
            # Record interactions
            pep_res_type = get_residue_single_letter(pep_res)
            pep_pos = pep_res.id[1]
            
            for i, interaction in enumerate(top_3):
                interactions.append({
                    'pdb_file': os.path.basename(pdb_file_path),
                    'peptide_position': pep_pos,
                    'peptide_residue': pep_res_type,
                    'rank': i + 1,
                    'scfv_residue_num': interaction['scfv_res_num'],
                    'scfv_residue_type': interaction['scfv_res_type'],
                    'distance': interaction['distance']
                })
        
        return interactions
    
    except Exception as e:
        print(f"Error processing {pdb_file_path}: {e}")
        return None

def create_visualizations(all_interactions, output_folder):
    """Create comprehensive visualizations of the interaction data."""
    df = pd.DataFrame(all_interactions)
    
    if df.empty:
        print("No data to visualize!")
        return
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure directory
    os.makedirs(output_folder+'/interaction_plots', exist_ok=True)
    
    print("\nGenerating visualizations...")
    
    # 1. Interaction frequency heatmap by peptide position and scFv residue
    print("  - Creating interaction heatmap...")
    plt.figure(figsize=(16, 10))
    
    # Create pivot table for heatmap
    heatmap_data = df.groupby(['peptide_position', 'scfv_residue_num']).size().unstack(fill_value=0)
    
    # Only show top 50 most frequent scFv residues for readability
    top_scfv_residues = df['scfv_residue_num'].value_counts().head(50).index
    heatmap_subset = heatmap_data.loc[:, heatmap_data.columns.intersection(top_scfv_residues)]
    
    sns.heatmap(heatmap_subset, cmap='YlOrRd', cbar_kws={'label': 'Interaction Frequency'})
    plt.title('ScFv-Peptide Interaction Frequency\n(Top 50 Most Frequent ScFv Residues)', fontsize=14)
    plt.xlabel('ScFv Residue Number')
    plt.ylabel('Peptide Position')
    plt.tight_layout()
    plt.savefig(output_folder + '/interaction_plots/interaction_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Distance distribution by interaction rank
    print("  - Creating distance distribution plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Box plot of distances by rank
    sns.boxplot(data=df, x='rank', y='distance', ax=ax1)
    ax1.set_title('Distance Distribution by Interaction Rank')
    ax1.set_xlabel('Interaction Rank (1=closest)')
    ax1.set_ylabel('Distance (Å)')
    
    # Histogram of all distances
    ax2.hist(df['distance'], bins=50, alpha=0.7, edgecolor='black')
    ax2.set_title('Overall Distance Distribution')
    ax2.set_xlabel('Distance (Å)')
    ax2.set_ylabel('Frequency')
    ax2.axvline(df['distance'].mean(), color='red', linestyle='--', 
               label=f'Mean: {df["distance"].mean():.2f}Å')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(output_folder + '/interaction_plots/distance_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Most frequent scFv residues bar plot
    print("  - Creating scFv residue frequency plot...")
    plt.figure(figsize=(14, 8))
    
    # Get top 20 most frequent scFv residues
    scfv_freq = df.groupby(['scfv_residue_num', 'scfv_residue_type']).size().sort_values(ascending=False).head(20)
    
    # Create labels combining residue number and type
    labels = [f"{res_type}{res_num}" for (res_num, res_type), _ in scfv_freq.items()]
    
    bars = plt.bar(range(len(scfv_freq)), scfv_freq.values)
    plt.xticks(range(len(scfv_freq)), labels, rotation=45, ha='right')
    plt.title('Top 20 Most Frequently Interacting ScFv Residues', fontsize=14)
    plt.xlabel('ScFv Residue (Type + Number)')
    plt.ylabel('Interaction Frequency')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_folder + '/interaction_plots/scfv_frequency.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Interaction patterns by peptide position
    print("  - Creating peptide position analysis...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 4a. Average distance by peptide position
    pos_dist = df.groupby('peptide_position')['distance'].agg(['mean', 'std']).reset_index()
    axes[0,0].bar(pos_dist['peptide_position'], pos_dist['mean'], 
                  yerr=pos_dist['std'], capsize=5, alpha=0.7)
    axes[0,0].set_title('Average Distance by Peptide Position')
    axes[0,0].set_xlabel('Peptide Position')
    axes[0,0].set_ylabel('Average Distance (Å)')
    
    # 4b. Number of unique scFv partners by peptide position
    unique_partners = df.groupby('peptide_position')['scfv_residue_num'].nunique()
    axes[0,1].bar(unique_partners.index, unique_partners.values, alpha=0.7)
    axes[0,1].set_title('Number of Unique ScFv Partners by Peptide Position')
    axes[0,1].set_xlabel('Peptide Position')
    axes[0,1].set_ylabel('Number of Unique ScFv Residues')
    
    # 4c. Interaction count by peptide position
    pos_count = df['peptide_position'].value_counts().sort_index()
    axes[1,0].bar(pos_count.index, pos_count.values, alpha=0.7)
    axes[1,0].set_title('Total Interactions by Peptide Position')
    axes[1,0].set_xlabel('Peptide Position')
    axes[1,0].set_ylabel('Total Interaction Count')
    
    # 4d. Peptide residue type distribution
    pep_types = df['peptide_residue'].value_counts()
    axes[1,1].pie(pep_types.values, labels=pep_types.index, autopct='%1.1f%%')
    axes[1,1].set_title('Peptide Residue Type Distribution')
    
    plt.tight_layout()
    plt.savefig(output_folder + '/interaction_plots/peptide_position_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. ScFv residue type preferences
    print("  - Creating residue type preference analysis...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # ScFv residue type frequency
    scfv_types = df['scfv_residue_type'].value_counts()
    ax1.bar(scfv_types.index, scfv_types.values, alpha=0.7)
    ax1.set_title('ScFv Residue Type Frequency in Interactions')
    ax1.set_xlabel('ScFv Residue Type')
    ax1.set_ylabel('Frequency')
    ax1.tick_params(axis='x', rotation=45)
    
    # Peptide-ScFv residue type interaction matrix
    interaction_matrix = pd.crosstab(df['peptide_residue'], df['scfv_residue_type'])
    sns.heatmap(interaction_matrix, annot=True, fmt='d', cmap='Blues', ax=ax2)
    ax2.set_title('Peptide-ScFv Residue Type Interaction Matrix')
    ax2.set_xlabel('ScFv Residue Type')
    ax2.set_ylabel('Peptide Residue Type')
    
    plt.tight_layout()
    plt.savefig(output_folder + '/interaction_plots/residue_type_preferences.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Distance vs rank correlation
    print("  - Creating distance-rank correlation plot...")
    plt.figure(figsize=(10, 6))
    
    # Scatter plot with trend line
    sns.scatterplot(data=df, x='rank', y='distance', alpha=0.5)
    sns.regplot(data=df, x='rank', y='distance', scatter=False, color='red')
    
    plt.title('Distance vs Interaction Rank')
    plt.xlabel('Interaction Rank (1=closest)')
    plt.ylabel('Distance (Å)')
    
    # Add correlation coefficient
    correlation = df['rank'].corr(df['distance'])
    plt.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
             transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_folder + '/interaction_plots/distance_rank_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nAll visualizations saved to 'interaction_plots/' directory!")
    return df
def summarize_interactions(all_interactions, output_folder):
    """Summarize interaction patterns across all PDB files."""
    df = pd.DataFrame(all_interactions)
    
    if df.empty:
        print("No interactions found!")
        return
    
    print(f"\n=== SUMMARY OF INTERACTIONS ACROSS {len(df['pdb_file'].unique())} PDB FILES ===\n")
    
    # 1. Most frequently interacting scFv residues
    print("1. Most frequently involved scFv residues (top 20):")
    scfv_freq = df.groupby(['scfv_residue_num', 'scfv_residue_type']).size().sort_values(ascending=False)
    print(scfv_freq.head(20))
    
    # 2. Interaction patterns by peptide position
    print("\n2. Interaction patterns by peptide position:")
    for pos in sorted(df['peptide_position'].unique()):
        pos_data = df[df['peptide_position'] == pos]
        print(f"\nPeptide position {pos}:")
        
        # Most common scFv partners
        scfv_partners = pos_data.groupby(['scfv_residue_num', 'scfv_residue_type']).size().sort_values(ascending=False)
        print(f"  Top scFv partners: {scfv_partners.head(5).to_dict()}")
        
        # Average distances
        avg_dist = pos_data.groupby('rank')['distance'].mean()
        print(f"  Average distances - 1st closest: {avg_dist.get(1, 0):.2f}Å, 2nd: {avg_dist.get(2, 0):.2f}Å, 3rd: {avg_dist.get(3, 0):.2f}Å")
    
    # 3. Distance statistics
    print(f"\n3. Distance statistics:")
    print(f"Overall average distance: {df['distance'].mean():.2f}Å")
    print(f"Distance std: {df['distance'].std():.2f}Å")
    print(f"Min distance: {df['distance'].min():.2f}Å")
    print(f"Max distance: {df['distance'].max():.2f}Å")
    
    # 4. Most common interaction pairs
    print(f"\n4. Most common peptide-scFv residue type pairs:")
    pair_freq = df.groupby(['peptide_residue', 'scfv_residue_type']).size().sort_values(ascending=False)
    print(pair_freq.head(15))
    
    # 5. Save detailed results
    output_file = 'scfv_peptide_interactions_summary.csv'
    df.to_csv(output_file, index=False)
    print(f"\n5. Detailed results saved to: {output_file}")
    
    # Create a summary table by peptide position and scFv residue
    pivot_table = df.groupby(['peptide_position', 'scfv_residue_num']).size().unstack(fill_value=0)
    pivot_file = 'interaction_heatmap_data.csv'
    pivot_table.to_csv(pivot_file)
    print(f"   Interaction heatmap data saved to: {pivot_file}")
    
    # Generate visualizations
    create_visualizations(all_interactions, output_folder)
    
    return df

def main():
    # Get folder path from user
    # folder_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_plddt_90_all_aligned'
    folder_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_all_plddt_75_aligned'
    output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/'
    if not os.path.exists(folder_path):
        print(f"Error: Folder {folder_path} does not exist!")
        return
    
    # Find all PDB files
    pdb_files = glob.glob(os.path.join(folder_path, "*.pdb"))
    
    if not pdb_files:
        print(f"No PDB files found in {folder_path}")
        return
    
    print(f"Found {len(pdb_files)} PDB files")
    
    # Process all files
    all_interactions = []
    processed_count = 0
    
    for i, pdb_file in enumerate(pdb_files, 1):
        if i % 100 == 0:
            print(f"Processing file {i}/{len(pdb_files)}")
        
        interactions = analyze_pdb_file(pdb_file)
        if interactions:
            all_interactions.extend(interactions)
            processed_count += 1
    
    print(f"\nSuccessfully processed {processed_count}/{len(pdb_files)} files")
    
    if all_interactions:
        summarize_interactions(all_interactions, output_folder)
    else:
        print("No valid interactions found!")

if __name__ == "__main__":
    main()
#%%