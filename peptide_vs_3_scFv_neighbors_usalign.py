#%%
"""
Script to analyze interactions between scFv (chain A) and peptides (chain B) in PDB files.
Uses USalign structural alignment positions instead of sequential positions.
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
import matplotlib as mpl
import re

try:
    from Bio import PDB
    from Bio.PDB import PDBParser, NeighborSearch
    from scipy.spatial.distance import pdist, squareform
    from scipy.cluster.hierarchy import linkage, fcluster
except ImportError:
    print("Required packages: pip install biopython scipy")
    exit(1)

# Global output folder variable
OUTPUT_FOLDER = None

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
    

def setup_output_folder(output_path):
    """Set up the output folder and create necessary directories."""
    global OUTPUT_FOLDER
    OUTPUT_FOLDER = Path(output_path)
    
    # Create main output directory
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    plots_dir = OUTPUT_FOLDER / 'interaction_plots'
    plots_dir.mkdir(exist_ok=True)
    
    print(f"✅ Output folder set up at: {OUTPUT_FOLDER.absolute()}")
    print(f"   📁 Plots will be saved to: {plots_dir}")
    return OUTPUT_FOLDER, plots_dir

def get_output_path(filename):
    """Get the full path for an output file."""
    return OUTPUT_FOLDER / filename

def get_plots_path(filename):
    """Get the full path for a plot file."""
    return OUTPUT_FOLDER / 'interaction_plots' / filename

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

def extract_residue_number(scfv_label):
    """Extract residue number from combined label like 'W33' -> 33"""
    return int(''.join(filter(str.isdigit, scfv_label)))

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

def create_visualizations(all_interactions):
    """Create comprehensive visualizations of the interaction data."""
    df = pd.DataFrame(all_interactions)
    
    if df.empty:
        print("No data to visualize!")
        return
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    print("\nGenerating visualizations...")
    
    # 1. Interaction frequency heatmap by peptide position and scFv residue
    print("  - Creating interaction heatmap...")
    plt.figure(figsize=(20, 10))  # Made wider to accommodate longer labels
    
    # Create combined scFv labels with AA type + number
    df['scfv_label'] = df['scfv_residue_type'] + df['scfv_residue_num'].astype(str)
    
    # Create pivot table for heatmap
    heatmap_data = df.groupby(['peptide_position', 'scfv_label']).size().unstack(fill_value=0)
    
    # Only show top 50 most frequent scFv residues for readability
    # top_scfv_residues = df['scfv_label'].value_counts().head(50).index
    # heatmap_subset = heatmap_data.loc[:, heatmap_data.columns.intersection(top_scfv_residues)]
    # Sort by residue number instead of frequency
    top_scfv_residues = df['scfv_label'].value_counts().head(50).index
    # Extract numbers and sort
    residue_numbers = [int(''.join(filter(str.isdigit, label))) for label in top_scfv_residues]
    sorted_indices = sorted(range(len(residue_numbers)), key=lambda i: residue_numbers[i])
    top_scfv_residues_sorted = [top_scfv_residues[i] for i in sorted_indices]
    heatmap_subset = heatmap_data.loc[:, top_scfv_residues_sorted]
    
    sns.heatmap(heatmap_subset, cmap='YlOrRd', cbar_kws={'label': 'Interaction Frequency'})
    plt.title('ScFv-Peptide Interaction Frequency\n(Top 50 Most Frequent ScFv Residues)', fontsize=14)
    plt.xlabel('ScFv Residue (Type + Number)')
    plt.ylabel('Peptide Position')
    plt.xticks(rotation=45, ha='right')  # Rotate x-axis labels for better readability
    plt.tight_layout()
    plt.savefig(get_plots_path('interaction_heatmap.png'), dpi=300, bbox_inches='tight')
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
    plt.savefig(get_plots_path('distance_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Most frequent scFv residues bar plot
    print("  - Creating scFv residue frequency plot...")
    plt.figure(figsize=(16, 8))  # Made wider for longer labels
    
    # Get top 20 most frequent scFv residues using combined labels
    # scfv_freq = df['scfv_label'].value_counts().head(20)
    scfv_freq_all = df['scfv_label'].value_counts()
    top_20_by_freq = scfv_freq_all.head(20).index.tolist()
    top_20_sorted = sorted(top_20_by_freq, key=extract_residue_number)
    scfv_freq = pd.Series([scfv_freq_all[label] for label in top_20_sorted], index=top_20_sorted)
        
    bars = plt.bar(range(len(scfv_freq)), scfv_freq.values)
    plt.xticks(range(len(scfv_freq)), scfv_freq.index, rotation=45, ha='right')
    plt.title('Top 20 Most Frequently Interacting ScFv Residues', fontsize=14)
    plt.xlabel('ScFv Residue (Type + Number)')
    plt.ylabel('Interaction Frequency')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(get_plots_path('scfv_frequency.png'), dpi=300, bbox_inches='tight')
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
    unique_partners = df.groupby('peptide_position')['scfv_label'].nunique()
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
    plt.savefig(get_plots_path('peptide_position_analysis.png'), dpi=300, bbox_inches='tight')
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
    plt.savefig(get_plots_path('residue_type_preferences.png'), dpi=300, bbox_inches='tight')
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
    plt.savefig(get_plots_path('distance_rank_correlation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nAll visualizations saved to '{get_plots_path('')}' directory!")
    return df


def create_scfv_peptide_interaction_summary(all_interactions):
    """Create comprehensive visualization of scFv-peptide interactions with amino acid properties."""
    df = pd.DataFrame(all_interactions)
    
    if df.empty:
        print("No data for visualization!")
        return
    
    print("\n=== CREATING ScFv-PEPTIDE INTERACTION SUMMARY WITH AA PROPERTIES ===\n")
    
    # Create combined scFv labels with AA type + number
    df['scfv_label'] = df['scfv_residue_type'] + df['scfv_residue_num'].astype(str)
    
    # Define amino acid properties for color coding
    aa_properties = {
        # Hydrophobic
        'A': {'group': 'Hydrophobic', 'color': '#8FBC8F', 'symbol': '●'},
        'V': {'group': 'Hydrophobic', 'color': '#8FBC8F', 'symbol': '●'},
        'L': {'group': 'Hydrophobic', 'color': '#8FBC8F', 'symbol': '●'},
        'I': {'group': 'Hydrophobic', 'color': '#8FBC8F', 'symbol': '●'},
        'M': {'group': 'Hydrophobic', 'color': '#8FBC8F', 'symbol': '●'},
        'F': {'group': 'Aromatic', 'color': '#9370DB', 'symbol': '◆'},
        'W': {'group': 'Aromatic', 'color': '#9370DB', 'symbol': '◆'},
        'Y': {'group': 'Aromatic', 'color': '#9370DB', 'symbol': '◆'},
        # Polar uncharged
        'S': {'group': 'Polar', 'color': '#20B2AA', 'symbol': '▲'},
        'T': {'group': 'Polar', 'color': '#20B2AA', 'symbol': '▲'},
        'N': {'group': 'Polar', 'color': '#20B2AA', 'symbol': '▲'},
        'Q': {'group': 'Polar', 'color': '#20B2AA', 'symbol': '▲'},
        'C': {'group': 'Polar', 'color': '#20B2AA', 'symbol': '▲'},
        # Positive charged
        'K': {'group': 'Positive', 'color': '#FF4500', 'symbol': '♦'},
        'R': {'group': 'Positive', 'color': '#FF4500', 'symbol': '♦'},
        'H': {'group': 'Positive', 'color': '#FF4500', 'symbol': '♦'},
        # Negative charged
        'D': {'group': 'Negative', 'color': '#DC143C', 'symbol': '■'},
        'E': {'group': 'Negative', 'color': '#DC143C', 'symbol': '■'},
        # Special
        'G': {'group': 'Special', 'color': '#708090', 'symbol': '○'},
        'P': {'group': 'Special', 'color': '#708090', 'symbol': '○'},
    }
    
    # Filter for closest interactions only (rank 1)
    closest_interactions = df[df['rank'] == 1].copy()
    print(f"Analyzing {len(closest_interactions)} closest interactions")
    
    # Get top scFv residues by frequency using combined labels
    scfv_counts = closest_interactions['scfv_label'].value_counts()
    # top_scfv_residues = scfv_counts.head(20).index.tolist()
    top_scfv_by_frequency = scfv_counts.head(20).index.tolist()
    top_scfv_residues = sorted(top_scfv_by_frequency, key=extract_residue_number)
    
    print(f"Top 20 most frequent scFv residues: {top_scfv_residues}")
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(28, 18))  # Made even wider for longer labels

    # 1. Enhanced heatmap with amino acid property annotations
    plt.subplot(2, 4, (1, 2))

    # Create pivot table for heatmap using combined labels
    interaction_matrix = pd.crosstab(
        closest_interactions['scfv_label'],
        closest_interactions['peptide_residue']
    )

    # Filter to top scFv residues
    interaction_matrix_top = interaction_matrix.loc[top_scfv_residues]

    # Create percentage matrix
    percentage_matrix = interaction_matrix_top.div(interaction_matrix_top.sum(axis=1), axis=0) * 100

    # TRANSPOSE the matrix to flip x and y axes
    percentage_matrix_flipped = percentage_matrix.T

    # Define property groups for clustering
    property_groups = {
        'Hydrophobic': ['A', 'V', 'L', 'I', 'M'],
        'Aromatic': ['F', 'W', 'Y'],
        'Polar': ['S', 'T', 'N', 'Q', 'C'],
        'Positive': ['K', 'R', 'H'],
        'Negative': ['D', 'E'],
        'Special': ['G', 'P']
    }

    # Create ordered list of amino acids grouped by properties
    ordered_residues = []
    property_boundaries = []  # Track where each property group ends
    current_pos = 0

    for prop_name, residues in property_groups.items():
        # Only include residues that are actually in our data
        available_residues = [r for r in residues if r in percentage_matrix_flipped.index]
        if available_residues:
            ordered_residues.extend(available_residues)
            current_pos += len(available_residues)
            property_boundaries.append((prop_name, current_pos - 1))

    # Add any remaining residues not in our property groups
    remaining_residues = [r for r in percentage_matrix_flipped.index if r not in ordered_residues]
    if remaining_residues:
        ordered_residues.extend(remaining_residues)
        property_boundaries.append(('Other', len(ordered_residues) - 1))

    # Reorder the matrix according to property groups
    percentage_matrix_ordered = percentage_matrix_flipped.reindex(ordered_residues)

    # Create custom heatmap with property-based colors
    ax1 = plt.gca()
    im = ax1.imshow(percentage_matrix_ordered.values, cmap='YlOrRd', aspect='auto', interpolation='nearest')

    # Set ticks and labels
    ax1.set_xticks(range(len(percentage_matrix_ordered.columns)))  # scFv residues
    ax1.set_yticks(range(len(percentage_matrix_ordered.index)))    # peptide residues

    # Create amino acid labels with property symbols
    aa_labels = []
    for aa in percentage_matrix_ordered.index:
        if aa in aa_properties:
            symbol = aa_properties[aa]['symbol']
            aa_labels.append(f"{symbol}{aa}")
        else:
            aa_labels.append(aa)

    # Set labels
    ax1.set_xticklabels(percentage_matrix_ordered.columns, rotation=45, fontsize=8, ha='right')
    ax1.set_yticklabels(aa_labels, fontsize=10)

    # Add horizontal lines to separate property groups
    for prop_name, boundary in property_boundaries:
        if boundary < len(ordered_residues) - 1:  # Don't draw line after last group
            ax1.axhline(y=boundary + 0.5, color='white', linewidth=2, alpha=0.8)

    # Add percentage annotations
    for i in range(len(percentage_matrix_ordered.index)):
        for j in range(len(percentage_matrix_ordered.columns)):
            value = percentage_matrix_ordered.iloc[i, j]
            if value > 5:  # Only show significant values
                ax1.text(j, i, f'{value:.1f}', ha='center', va='center',
                        fontsize=6, fontweight='bold',
                        color='white' if value > 30 else 'black')

    # Update title and axis labels
    plt.title('ScFv-Peptide Interaction Preferences\n(% of interactions, grouped by AA properties)',
            fontsize=14, fontweight='bold')
    plt.xlabel('ScFv Residue (Type + Number)', fontsize=12)
    plt.ylabel('Peptide Residue Type (Grouped by Properties)', fontsize=12)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
    cbar.set_label('Percentage of Interactions', fontsize=10)

    # Adjust layout to make room for property labels
    plt.subplots_adjust(right=0.95)

    # 2. Enhanced amino acid property legend
    plt.subplot(2, 4, 3)
    plt.axis('off')

    # Create enhanced property legend
    legend_text = "Amino Acid Properties:\n\n"
    legend_text += "HYDROPHOBIC:\n"
    legend_text += "● A, V, L, I, M\n\n"
    legend_text += "AROMATIC:\n"
    legend_text += "◆ F, W, Y\n\n"
    legend_text += "POLAR:\n"
    legend_text += "▲ S, T, N, Q, C\n\n"
    legend_text += "POSITIVE:\n"
    legend_text += "♦ K, R, H\n\n"
    legend_text += "NEGATIVE:\n"
    legend_text += "■ D, E\n\n"
    legend_text += "SPECIAL:\n"
    legend_text += "○ G, P\n\n"

    # Add interaction type analysis
    legend_text += "Common Interactions:\n"
    legend_text += "• Hydrophobic contacts\n"
    legend_text += "• π-π stacking (aromatic)\n"
    legend_text += "• Hydrogen bonds (polar)\n"
    legend_text += "• Salt bridges (charged)\n"
    legend_text += "• van der Waals forces\n"

    plt.text(0.05, 0.95, legend_text, transform=plt.gca().transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))

    plt.tight_layout()
    
    # 3. Property-based interaction analysis
    plt.subplot(2, 4, 4)
    
    # Analyze interactions by amino acid properties
    property_interactions = {}
    for _, row in closest_interactions.iterrows():
        pep_aa = row['peptide_residue']
        scfv_aa = row['scfv_residue_type']
        
        pep_prop = aa_properties.get(pep_aa, {'group': 'Unknown'})['group']
        scfv_prop = aa_properties.get(scfv_aa, {'group': 'Unknown'})['group']
        
        interaction_type = f"{pep_prop}-{scfv_prop}"
        property_interactions[interaction_type] = property_interactions.get(interaction_type, 0) + 1
    
    # Sort and plot top interactions
    sorted_interactions = sorted(property_interactions.items(), key=lambda x: x[1], reverse=True)[:15]
    
    interaction_types = [x[0] for x in sorted_interactions]
    interaction_counts = [x[1] for x in sorted_interactions]
    
    # Color bars by interaction type
    colors = []
    for interaction_type in interaction_types:
        if 'Aromatic' in interaction_type:
            colors.append('#9370DB')
        elif 'Positive' in interaction_type and 'Negative' in interaction_type:
            colors.append('#FF1493')  # Salt bridge
        elif 'Hydrophobic' in interaction_type:
            colors.append('#8FBC8F')
        elif 'Polar' in interaction_type:
            colors.append('#20B2AA')
        else:
            colors.append('#708090')
    
    bars = plt.barh(range(len(interaction_types)), interaction_counts, color=colors, alpha=0.7)
    plt.yticks(range(len(interaction_types)), interaction_types, fontsize=9)
    plt.xlabel('Number of Interactions')
    plt.title('Interaction Types by\nAA Properties', fontsize=12, fontweight='bold')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, interaction_counts)):
        plt.text(val + max(interaction_counts)*0.01, bar.get_y() + bar.get_height()/2, 
                str(int(val)), va='center', fontsize=8)
    
    # 4. Summary table with key insights
    plt.subplot(2, 4, 8)
    plt.axis('off')
    
    # Create enhanced summary table
    summary_text = "Key Interaction Insights:\n\n"
    
    # Most common peptide residue overall
    overall_peptide_freq = closest_interactions['peptide_residue'].value_counts()
    common_pep_prop = aa_properties.get(overall_peptide_freq.index[0], {'group': 'Unknown'})['group']
    summary_text += f"Most common peptide: {overall_peptide_freq.index[0]} ({common_pep_prop})\n"
    summary_text += f"Interactions: {overall_peptide_freq.iloc[0]}\n\n"
    
    # Property distribution
    pep_prop_dist = {}
    for aa in closest_interactions['peptide_residue'].unique():
        prop = aa_properties.get(aa, {'group': 'Unknown'})['group']
        pep_prop_dist[prop] = pep_prop_dist.get(prop, 0) + len(closest_interactions[closest_interactions['peptide_residue'] == aa])
    
    summary_text += f"Peptide Property Distribution:\n"
    for prop, count in sorted(pep_prop_dist.items(), key=lambda x: x[1], reverse=True):
        pct = count / len(closest_interactions) * 100
        summary_text += f"• {prop}: {pct:.1f}%\n"
    
    summary_text += f"\nDataset Overview:\n"
    summary_text += f"• {closest_interactions['pdb_file'].nunique()} peptides\n"
    summary_text += f"• {len(closest_interactions)} interactions\n"
    summary_text += f"• {closest_interactions['scfv_label'].nunique()} scFv residues\n"
    
    plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(get_plots_path('scfv_peptide_interaction_summary_enhanced.png'), dpi=300, bbox_inches='tight')
    plt.savefig(get_plots_path('scfv_peptide_interaction_summary_enhanced.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ Enhanced interaction summary visualization saved:")
    print(f"   📊 {get_plots_path('scfv_peptide_interaction_summary_enhanced.png')}")
    print(f"   📊 {get_plots_path('scfv_peptide_interaction_summary_enhanced.pdf')}")
    
    # Create detailed summary table with properties using combined labels
    detailed_summary = []
    
    for scfv_label in top_scfv_residues:
        scfv_data = closest_interactions[closest_interactions['scfv_label'] == scfv_label]
        peptide_counts = scfv_data['peptide_residue'].value_counts()
        total = len(scfv_data)
        
        # Extract scFv properties from the combined label
        scfv_type = scfv_data['scfv_residue_type'].iloc[0]
        scfv_num = scfv_data['scfv_residue_num'].iloc[0]
        scfv_property = aa_properties.get(scfv_type, {'group': 'Unknown'})['group']
        
        # Analyze peptide property preferences
        prop_preferences = {}
        for aa, count in peptide_counts.items():
            prop = aa_properties.get(aa, {'group': 'Unknown'})['group']
            prop_preferences[prop] = prop_preferences.get(prop, 0) + count
        
        top_prop = max(prop_preferences.items(), key=lambda x: x[1]) if prop_preferences else ('Unknown', 0)
        
        detailed_summary.append({
            'ScFv_Residue_Label': scfv_label,
            'ScFv_Residue_Num': scfv_num,
            'ScFv_Type': scfv_type,
            'ScFv_Property': scfv_property,
            'Total_Interactions': total,
            'Most_Common_Peptide': peptide_counts.index[0],
            'Most_Common_Percentage': f"{peptide_counts.iloc[0]/total*100:.1f}%",
            'Preferred_Peptide_Property': top_prop[0],
            'Peptide_Diversity': len(peptide_counts),
            'Interaction_Type': f"{scfv_property}-{aa_properties.get(peptide_counts.index[0], {'group': 'Unknown'})['group']}"
        })
    
    summary_df = pd.DataFrame(detailed_summary)
    summary_output_path = get_output_path('scfv_peptide_detailed_summary_with_properties.csv')
    summary_df.to_csv(summary_output_path, index=False)
    print(f"   📋 {summary_output_path}")
    
    # Print key findings with property insights
    print(f"\n🔍 KEY FINDINGS WITH AA PROPERTIES:")
    most_interactive_scfv = scfv_counts.index[0]
    most_interactive_data = closest_interactions[closest_interactions['scfv_label'] == most_interactive_scfv]
    most_interactive_type = most_interactive_data['scfv_residue_type'].iloc[0]
    most_interactive_prop = aa_properties.get(most_interactive_type, {'group': 'Unknown'})['group']
    print(f"   Most interactive scFv: {most_interactive_scfv} ({most_interactive_prop})")
    
    common_pep_prop = aa_properties.get(overall_peptide_freq.index[0], {'group': 'Unknown'})['group']
    print(f"   Most common peptide: {overall_peptide_freq.index[0]} ({common_pep_prop}) - {overall_peptide_freq.iloc[0]} interactions")
    
    return summary_df


def analyze_scfv_peptide_preferences(all_interactions):
    """Analyze which peptide residue types prefer to interact with each scFv residue."""
    df = pd.DataFrame(all_interactions)
    
    if df.empty:
        print("No data for scFv-peptide preference analysis!")
        return
    
    # Create combined scFv labels with AA type + number
    df['scfv_label'] = df['scfv_residue_type'] + df['scfv_residue_num'].astype(str)
    
    print("\n=== ScFv RESIDUE - PEPTIDE RESIDUE INTERACTION PREFERENCES ===\n")
    
    # Create summary for each scFv residue
    scfv_preferences = {}
    
    # Get all unique scFv residues using combined labels
    unique_scfv = df['scfv_label'].value_counts()
    
    print("ScFv Residue Interaction Preferences:")
    print("=" * 80)
    
    scfv_summary_data = []
    
    for scfv_label, total_interactions in unique_scfv.items():
        # Get all interactions for this scFv residue
        scfv_data = df[df['scfv_label'] == scfv_label]
        
        # Count peptide residue types
        peptide_counts = scfv_data['peptide_residue'].value_counts()
        peptide_percentages = (peptide_counts / len(scfv_data) * 100).round(2)
        
        # Calculate average distance for each peptide residue type
        avg_distances = scfv_data.groupby('peptide_residue')['distance'].mean().round(2)
        
        # Store results
        scfv_preferences[scfv_label] = {
            'total_interactions': total_interactions,
            'peptide_counts': peptide_counts.to_dict(),
            'peptide_percentages': peptide_percentages.to_dict(),
            'avg_distances': avg_distances.to_dict(),
            'unique_peptide_types': len(peptide_counts),
            'most_common_peptide': peptide_counts.index[0] if len(peptide_counts) > 0 else 'None'
        }
        
        # Print summary for top scFv residues
        if total_interactions >= 50:  # Only show scFv residues with many interactions
            print(f"\nScFv {scfv_label} ({total_interactions} total interactions):")
            print("  Peptide residue preferences:")
            
            for pep_res, percentage in peptide_percentages.head(5).items():
                count = peptide_counts[pep_res]
                avg_dist = avg_distances.get(pep_res, 0)
                print(f"    {pep_res}: {count:4d} interactions ({percentage:5.1f}%) - avg dist: {avg_dist:.2f}Å")
        
        # Add to summary data for CSV
        scfv_type = scfv_data['scfv_residue_type'].iloc[0]
        scfv_num = scfv_data['scfv_residue_num'].iloc[0]
        
        for pep_res in peptide_counts.index:
            scfv_summary_data.append({
                'scfv_residue_num': scfv_num,
                'scfv_residue_type': scfv_type,
                'scfv_label': scfv_label,
                'peptide_residue': pep_res,
                'interaction_count': peptide_counts[pep_res],
                'percentage': peptide_percentages[pep_res],
                'avg_distance': avg_distances[pep_res],
                'total_scfv_interactions': total_interactions
            })
    
    # Create detailed DataFrame
    scfv_summary_df = pd.DataFrame(scfv_summary_data)
    scfv_summary_df = scfv_summary_df.sort_values(['total_scfv_interactions', 'interaction_count'], 
                                                  ascending=[False, False])
    
    # Save detailed results
    output_path = get_output_path('scfv_peptide_interaction_preferences.csv')
    scfv_summary_df.to_csv(output_path, index=False)
    print(f"\nDetailed scFv-peptide preferences saved to: {output_path}")
    
    return scfv_preferences, scfv_summary_df


def summarize_interactions(all_interactions):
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
    output_file = get_output_path('scfv_peptide_interactions_summary.csv')
    df.to_csv(output_file, index=False)
    print(f"\n5. Detailed results saved to: {output_file}")
    
    # Create a summary table by peptide position and scFv residue
    pivot_table = df.groupby(['peptide_position', 'scfv_residue_num']).size().unstack(fill_value=0)
    pivot_file = get_output_path('interaction_heatmap_data.csv')
    pivot_table.to_csv(pivot_file)
    print(f"   Interaction heatmap data saved to: {pivot_file}")
    
    # Generate visualizations
    create_visualizations(all_interactions)
    
    # Analyze scFv-peptide interaction preferences
    analyze_scfv_peptide_preferences(all_interactions)
    
    # Create comprehensive interaction summary visualization with AA properties
    create_scfv_peptide_interaction_summary(all_interactions)
    
    return df




# ---------- USALIGN PARSING HELPERS ----------

def parse_usalign_triple(triple_str):
    """
    Parse USalign triple string: ('REFSEQ', 'matchline', 'QUERYSEQ')
    Returns (ref, match, query) or (None, None, None) if not parsable.
    """
    if not isinstance(triple_str, str):
        return (None, None, None)
    # tolerate quotes/spaces; don’t be greedy
    m = re.search(r"\(\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'\s*\)", triple_str)
    if not m:
        return (None, None, None)
    ref, match, query = m.group(1), m.group(2), m.group(3)
    return (ref, match, query)

def build_alignment_map_from_df(df):
    """
    Build { model_key → aligned_query_seq } map from a USalign-like dataframe.
    Prefers explicit 'Final_Query_Peptide' / 'Final_Reference_Peptide' columns.
    Otherwise tries 'Flip_Structural_Alignment', then 'Structural Alignment'.
    """
    alignment_map = {}

    # Column presence
    has_final = ('Final_Query_Peptide' in df.columns) and ('Final_Reference_Peptide' in df.columns)
    has_flip_triple = 'Flip_Structural_Alignment' in df.columns
    has_triple = 'Structural Alignment' in df.columns  # note: some exports use this exact name

    for _, row in df.iterrows():
        model = row.get('Model', None)
        if not isinstance(model, str) or not model:
            continue

        aligned_query = None

        if has_final:
            # Use provided aligned query string directly
            q = row.get('Final_Query_Peptide', None)
            # optional: sanity check ref string exists
            r = row.get('Final_Reference_Peptide', None)
            if isinstance(q, str) and len(q) > 0 and isinstance(r, str) and len(r) > 0:
                aligned_query = q

        # Fall back to the triple (prefer flipped if available)
        if aligned_query is None and has_flip_triple:
            ref, match, q = parse_usalign_triple(row.get('Flip_Structural_Alignment', None))
            if q:
                aligned_query = q

        if aligned_query is None and has_triple:
            ref, match, q = parse_usalign_triple(row.get('Structural Alignment', None))
            if q:
                aligned_query = q

        # As an extra fallback, some USalign tables store pos1..pos10 or Flip_pos1..pos10.
        # If you want, you can construct an alignment string from Flip_pos* to a fixed length.
        # For now, rely on strings above; they’re more robust for gaps.

        if aligned_query is None:
            continue  # nothing usable in this row

        # Store several lookup keys for robustness (exact filename, base, progressive prefixes)
        def store_keys(name, seq):
            alignment_map[name] = seq
            base = name.replace('.pdb', '').replace('.cif', '')
            alignment_map[base] = seq
            if '_' in base:
                parts = base.split('_')
                for i in range(1, len(parts) + 1):
                    prefix = '_'.join(parts[:i])
                    alignment_map.setdefault(prefix, seq)

        store_keys(model, aligned_query)

    return alignment_map

def load_usalign_data(csv_files):
    """
    Load USalign alignment data from 1+ CSVs. Supports both of your schemas:
    - Final_Reference_Peptide / Final_Query_Peptide
    - Flip_Structural_Alignment (or Structural Alignment)
    Returns: dict {model_key -> aligned_query_sequence_with_gaps}
    """
    print(f"\n{'='*80}")
    print(" LOADING USALIGN ALIGNMENT DATA ".center(80, "="))
    print(f"{'='*80}")

    import pandas as pd

    alignment_map = {}
    total_rows = 0

    for path in csv_files:
        try:
            df = pd.read_csv(path)
            total_rows += len(df)
            print(f"• {os.path.basename(path)}: {len(df)} rows")
            local_map = build_alignment_map_from_df(df)
            # merge, preferring first-seen keys (so earlier files take precedence)
            for k, v in local_map.items():
                alignment_map.setdefault(k, v)
        except Exception as e:
            print(f"  ! Error reading {path}: {e}")

    print(f"\nBuilt alignment entries: {len(alignment_map)} from {len(csv_files)} file(s), {total_rows} rows")
    # Tiny sample
    for i, (k, v) in enumerate(alignment_map.items()):
        if i >= 3: break
        non_gap = sum(1 for c in v if c != '-')
        print(f"  {k[:60]}…  len={len(v)}, non-gaps={non_gap}, sample='{v[:20]}…'")

    return alignment_map

# ---------- POSITION MAPPER (unchanged logic) ----------

def get_aligned_position(pdb_filename, residue_seq_pos, alignment_map):
    """
    Map peptide sequential position (1-indexed) -> aligned position (1-indexed)
    using the aligned QUERY sequence (with gaps) stored in alignment_map.

    We scan the aligned query string, counting only non-gap characters until we
    reach residue_seq_pos; we return the alignment index where that occurs.
    """
    if not isinstance(pdb_filename, str):
        return None

    base = pdb_filename.replace('.pdb', '').replace('.cif', '')

    # Try a series of keys to find the sequence
    search_keys = [pdb_filename, base]
    if '_' in base:
        parts = base.split('_')
        for i in range(len(parts), 0, -1):
            search_keys.append('_'.join(parts[:i]))

    aligned_seq = None
    for key in search_keys:
        if key in alignment_map:
            aligned_seq = alignment_map[key]
            break
    if aligned_seq is None:
        # last-resort: prefix fuzzy
        for key, seq in alignment_map.items():
            if base.startswith(key) or key.startswith(base):
                aligned_seq = seq
                break

    if aligned_seq is None:
        return None

    non_gap = 0
    for aln_idx, ch in enumerate(aligned_seq, start=1):
        if ch != '-':
            non_gap += 1
            if non_gap == residue_seq_pos:
                return aln_idx

    return None


def analyze_pdb_file(pdb_file_path, alignment_map):
    """Analyze a single PDB file and return interaction data with both sequential and aligned positions"""
    parser = PDBParser(QUIET=True)
    pdb_filename = os.path.basename(pdb_file_path)
    
    try:
        structure = parser.get_structure('protein', pdb_file_path)
        model = structure[0]
        
        chain_a = None
        chain_b = None
        
        for chain in model:
            if chain.id == 'A':
                chain_a = chain
            elif chain.id == 'B':
                chain_b = chain
        
        if not chain_a or not chain_b:
            return None
        
        scfv_residues = [res for res in chain_a if res.id[0] == ' ']
        peptide_residues = [res for res in chain_b if res.id[0] == ' ']
        
        interactions = []
        
        for pep_idx, pep_res in enumerate(peptide_residues, start=1):
            pep_side_chain = get_side_chain_atoms(pep_res)
            
            if not pep_side_chain:
                continue
            
            # Get aligned position
            aligned_pos = get_aligned_position(pdb_filename, pep_idx, alignment_map)
            if aligned_pos is None:
                aligned_pos = pep_idx  # Fallback
            
            distances = []
            
            for scfv_res in scfv_residues:
                scfv_atoms = list(scfv_res.get_atoms())
                distance = calculate_residue_distance(pep_side_chain, scfv_atoms)
                
                distances.append({
                    'scfv_res_num': scfv_res.id[1],
                    'scfv_res_type': get_residue_single_letter(scfv_res),
                    'distance': distance
                })
            
            distances.sort(key=lambda x: x['distance'])
            top_3 = distances[:3]
            
            pep_res_type = get_residue_single_letter(pep_res)
            pep_seq_pos = pep_res.id[1]
            
            for i, interaction in enumerate(top_3):
                interactions.append({
                    'pdb_file': pdb_filename,
                    'peptide_position': pep_idx,  # Keep original for compatibility
                    'peptide_seq_position': pep_seq_pos,
                    'peptide_aligned_position': aligned_pos,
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

def create_aligned_position_heatmap(all_interactions):
    """Create heatmap using USalign aligned positions with diagnostics"""
    df = pd.DataFrame(all_interactions)
    
    if df.empty:
        print("No data to visualize!")
        return
    
    print("\n  - Creating aligned position interaction heatmap...")
    
    # Diagnostic: Check if aligned positions differ from sequential positions
    df['scfv_label'] = df['scfv_residue_type'] + df['scfv_residue_num'].astype(str)
    
    position_comparison = df[['peptide_position', 'peptide_aligned_position']].drop_duplicates()
    differences = position_comparison[position_comparison['peptide_position'] != position_comparison['peptide_aligned_position']]
    
    print(f"\n  ALIGNMENT DIAGNOSTIC:")
    print(f"    Total unique position pairs: {len(position_comparison)}")
    print(f"    Positions where aligned ≠ sequential: {len(differences)}")
    
    if len(differences) > 0:
        print(f"    Examples of differences:")
        for idx, row in differences.head(5).iterrows():
            print(f"      Sequential pos {row['peptide_position']} -> Aligned pos {row['peptide_aligned_position']}")
    else:
        print(f"    WARNING: No differences found - alignment may not be working!")
        print(f"    Checking sample data:")
        sample_rows = df[['pdb_file', 'peptide_position', 'peptide_aligned_position']].head(10)
        print(sample_rows.to_string(index=False))
    
    # Create heatmap with aligned positions
    plt.figure(figsize=(20, 10))
    
    heatmap_data = df.groupby(['peptide_aligned_position', 'scfv_label']).size().unstack(fill_value=0)
    
    # Sort scFv residues
    top_scfv_residues = df['scfv_label'].value_counts().head(50).index
    residue_numbers = [int(''.join(filter(str.isdigit, label))) for label in top_scfv_residues]
    sorted_indices = sorted(range(len(residue_numbers)), key=lambda i: residue_numbers[i])
    top_scfv_residues_sorted = [top_scfv_residues[i] for i in sorted_indices]
    heatmap_subset = heatmap_data.loc[:, top_scfv_residues_sorted]
    
    sns.heatmap(heatmap_subset, cmap='YlOrRd', cbar_kws={'label': 'Interaction Frequency'})
    plt.title('ScFv-Peptide Interaction Frequency (USalign Aligned Positions)\n(Top 50 Most Frequent ScFv Residues)', 
              fontsize=14)
    plt.xlabel('ScFv Residue (Type + Number)')
    plt.ylabel('Peptide Aligned Position (USalign)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(get_plots_path('interaction_heatmap_aligned_positions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    Aligned position range: {heatmap_data.index.min()} to {heatmap_data.index.max()}")
    print(f"    Sequential position range: {df['peptide_position'].min()} to {df['peptide_position'].max()}")
        
    

def main():
    set_plot_style()

    # ——— YOUR PATHS HERE ———
    input_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_plddt75_unique'
    output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/usalign_interaction_analysis_results'
    
    usalign_csv_files = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    ]

    print("=" * 80)
    print("ScFv-PEPTIDE INTERACTION ANALYSIS (WITH USALIGN POSITIONS)")
    print("=" * 80)

    # 🔁 NEW: load USalign alignments
    alignment_map = load_usalign_data(usalign_csv_files)

    output_dir, plots_dir = setup_output_folder(output_folder)

    pdb_files = glob.glob(os.path.join(input_folder, "*.pdb"))
    print(f"Found {len(pdb_files)} PDB files")

    # Process files
    all_interactions = []
    for i, pdb_file in enumerate(pdb_files, 1):
        if i % 100 == 0 or i == len(pdb_files):
            print(f"   Processing file {i}/{len(pdb_files)}")

        interactions = analyze_pdb_file(pdb_file, alignment_map)  # unchanged call signature
        if interactions:
            all_interactions.extend(interactions)

    if all_interactions:
        print("\nGenerating visualizations...")
        create_visualizations(all_interactions)                     # sequential
        create_aligned_position_heatmap(all_interactions)          # aligned (USalign)
        summarize_interactions(all_interactions)
        analyze_scfv_peptide_preferences(all_interactions)
        create_scfv_peptide_interaction_summary(all_interactions)

        print(f"\nANALYSIS COMPLETE!")
        print(f"Results saved to: {output_dir.absolute()}")
    else:
        print("No valid interactions found!")


    print("=" * 80)
    print("ScFv-PEPTIDE INTERACTION ANALYSIS (WITH USALIGN POSITIONS)")
    print("=" * 80)
    
    # Load USalign alignments
    alignment_map = load_usalign_data(usalign_csv_files)
    
    if not alignment_map:
        print("\n❌ ERROR: No alignment data loaded!")
        return
    
    output_dir, plots_dir = setup_output_folder(output_folder)
    
    pdb_files = glob.glob(os.path.join(input_folder, "*.pdb"))
    print(f"\n🔍 Found {len(pdb_files)} PDB files")
    
    if not pdb_files:
        print("\n❌ ERROR: No PDB files found!")
        return
    
    # Process files
    print("\n⚙️  Processing PDB files...")
    all_interactions = []
    for i, pdb_file in enumerate(pdb_files, 1):
        if i % 100 == 0 or i == len(pdb_files):
            print(f"   Processing file {i}/{len(pdb_files)}")
        
        interactions = analyze_pdb_file(pdb_file, alignment_map)
        if interactions:
            all_interactions.extend(interactions)
    
    if all_interactions:
        print(f"\n✅ Successfully analyzed {len(all_interactions)} interactions")
        
        # Create BOTH sequential and aligned position heatmaps
        print("\n📊 Generating comprehensive analysis...")
        create_aligned_position_heatmap(all_interactions)  # Aligned positions heatmap
        summarize_interactions(all_interactions)  # All other analyses
        
        print("\n" + "=" * 80)
        print("✨ ANALYSIS COMPLETE!")
        print("=" * 80)
        print(f"📁 Results saved to: {output_dir.absolute()}")
        print(f"📊 Plots saved to: {plots_dir.absolute()}")
    else:
        print("\n❌ No valid interactions found!")

if __name__ == "__main__":
    main()
#%%