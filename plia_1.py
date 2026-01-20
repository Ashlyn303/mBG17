#%%
#%%
#!/usr/bin/env python3
"""
Residue-Level and Sequence Interaction Analysis for PLI Data
Analyzes specific residue contacts, identifies hotspots, and visualizes interaction patterns
"""

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from collections import defaultdict, Counter
from glob import glob
import warnings
warnings.filterwarnings('ignore')

def set_plot_style(small_size=18, medium_size=22, large_size=26, 
                   figsize=(12, 8), linewidth=3, tick_width=2, tick_length=8,
                   labelpad=10):
    """Set comprehensive matplotlib styling"""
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
    
    mpl.rcParams['figure.figsize'] = figsize
    mpl.rcParams['figure.dpi'] = 100
    mpl.rcParams['savefig.dpi'] = 300
    mpl.rcParams['axes.grid'] = True
    mpl.rcParams['grid.alpha'] = 0.3
    mpl.rcParams['xtick.major.width'] = tick_width
    mpl.rcParams['ytick.major.width'] = tick_width
    mpl.rcParams['xtick.direction'] = 'in'
    mpl.rcParams['ytick.direction'] = 'in'
    mpl.rcParams['xtick.top'] = False
    mpl.rcParams['ytick.right'] = False
    mpl.rcParams['axes.labelpad'] = labelpad

def load_pli_data(pli_directory):
    """Load all PLI Analyzer binding interface CSV files"""
    print(f"Loading PLI data from: {pli_directory}")
    
    csv_files = glob(os.path.join(pli_directory, "*_binding_interface.csv"))
    
    if not csv_files:
        print(f"No binding_interface.csv files found in {pli_directory}")
        return None
    
    print(f"Found {len(csv_files)} PLI files")
    
    all_data = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            basename = os.path.basename(csv_file)
            model_name = basename.replace('_binding_interface.csv', '')
            df['model'] = model_name
            all_data.append(df)
            print(f"  Loaded: {basename} ({len(df)} contacts)")
        except Exception as e:
            print(f"  Error loading {csv_file}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal PLI contacts loaded: {len(combined_df)}")
        print(f"Unique models: {combined_df['model'].nunique()}")
        return combined_df
    else:
        return None

def parse_residue_info(residue_str):
    """
    Parse residue string like '33ASP' into number and amino acid
    Returns: (residue_number, amino_acid)
    """
    try:
        # Extract digits for residue number
        res_num = int(''.join(filter(str.isdigit, residue_str)))
        # Extract letters for amino acid
        res_aa = ''.join(filter(str.isalpha, residue_str))
        return res_num, res_aa
    except:
        return None, None

def analyze_residue_frequency(pli_df):
    """Analyze which residues are most frequently involved in contacts"""
    print("\nAnalyzing residue contact frequencies...")
    
    # Parse residues
    pli_df['scfv_res_num'], pli_df['scfv_aa'] = zip(*pli_df['residue_1'].apply(parse_residue_info))
    pli_df['peptide_res_num'], pli_df['peptide_aa'] = zip(*pli_df['residue_2'].apply(parse_residue_info))
    
    # Count frequency of each scFv residue across all models
    scfv_residue_counts = Counter(pli_df['residue_1'].values)
    peptide_residue_counts = Counter(pli_df['residue_2'].values)
    
    # Create dataframes
    scfv_freq_df = pd.DataFrame([
        {'residue': res, 'count': count, 'res_num': parse_residue_info(res)[0], 
         'aa': parse_residue_info(res)[1]}
        for res, count in scfv_residue_counts.most_common()
    ])
    
    peptide_freq_df = pd.DataFrame([
        {'residue': res, 'count': count, 'res_num': parse_residue_info(res)[0], 
         'aa': parse_residue_info(res)[1]}
        for res, count in peptide_residue_counts.most_common()
    ])
    
    return scfv_freq_df, peptide_freq_df, pli_df

def create_contact_matrix(pli_df):
    """Create a contact frequency matrix between scFv and peptide residues"""
    print("\nCreating contact frequency matrix...")
    
    # Get unique residues
    scfv_residues = sorted(pli_df['residue_1'].unique())
    peptide_residues = sorted(pli_df['residue_2'].unique(), 
                             key=lambda x: parse_residue_info(x)[0] or 0)
    
    # Create contact matrix
    contact_matrix = pd.DataFrame(0, index=scfv_residues, columns=peptide_residues)
    
    for _, row in pli_df.iterrows():
        contact_matrix.loc[row['residue_1'], row['residue_2']] += 1
    
    return contact_matrix

def analyze_contact_pairs(pli_df):
    """Analyze most common residue-residue contact pairs"""
    print("\nAnalyzing residue-residue contact pairs...")
    
    pli_df['contact_pair'] = pli_df['residue_1'] + ' - ' + pli_df['residue_2']
    pair_counts = Counter(pli_df['contact_pair'].values)
    
    pair_df = pd.DataFrame([
        {'pair': pair, 'count': count, 
         'scfv_res': pair.split(' - ')[0], 
         'peptide_res': pair.split(' - ')[1]}
        for pair, count in pair_counts.most_common(50)
    ])
    
    return pair_df

def analyze_amino_acid_preferences(pli_df):
    """Analyze which amino acid types preferentially contact each other"""
    print("\nAnalyzing amino acid pairing preferences...")
    
    # Create AA pair counter
    aa_pair_counts = Counter(
        zip(pli_df['scfv_aa'].values, pli_df['peptide_aa'].values)
    )
    
    # Create matrix for AA preferences
    all_aa = sorted(set(pli_df['scfv_aa'].dropna()) | set(pli_df['peptide_aa'].dropna()))
    aa_matrix = pd.DataFrame(0, index=all_aa, columns=all_aa)
    
    for (aa1, aa2), count in aa_pair_counts.items():
        if aa1 and aa2:
            aa_matrix.loc[aa1, aa2] = count
    
    return aa_matrix

def analyze_hotspot_residues(pli_df, scfv_freq_df, peptide_freq_df, top_n=10):
    """
    Identify hotspot residues (frequently contacted across many models)
    """
    print(f"\nIdentifying top {top_n} hotspot residues...")
    
    # Calculate frequency per model
    n_models = pli_df['model'].nunique()
    
    # For scFv residues
    scfv_hotspots = scfv_freq_df.head(top_n).copy()
    scfv_hotspots['frequency_per_model'] = scfv_hotspots['count'] / n_models
    scfv_hotspots['models_present'] = scfv_hotspots['residue'].apply(
        lambda x: pli_df[pli_df['residue_1'] == x]['model'].nunique()
    )
    
    # For peptide residues
    peptide_hotspots = peptide_freq_df.head(top_n).copy()
    peptide_hotspots['frequency_per_model'] = peptide_hotspots['count'] / n_models
    peptide_hotspots['models_present'] = peptide_hotspots['residue'].apply(
        lambda x: pli_df[pli_df['residue_2'] == x]['model'].nunique()
    )
    
    return scfv_hotspots, peptide_hotspots

def plot_residue_frequency(scfv_freq_df, peptide_freq_df, output_dir, top_n=20):
    """Plot residue contact frequencies"""
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    fig.suptitle(f'Top {top_n} Most Frequently Contacted Residues', fontsize=28, fontweight='bold')
    
    # scFv residues
    top_scfv = scfv_freq_df.head(top_n)
    axes[0].barh(range(len(top_scfv)), top_scfv['count'].values, color='steelblue', alpha=0.8)
    axes[0].set_yticks(range(len(top_scfv)))
    axes[0].set_yticklabels(top_scfv['residue'].values)
    axes[0].set_xlabel('Number of Contacts')
    axes[0].set_title('scFv Residues')
    axes[0].invert_yaxis()
    
    # Add count labels
    for i, (idx, row) in enumerate(top_scfv.iterrows()):
        axes[0].text(row['count'], i, f" {row['count']}", 
                    va='center', fontsize=14)
    
    # Peptide residues
    top_peptide = peptide_freq_df.head(top_n)
    axes[1].barh(range(len(top_peptide)), top_peptide['count'].values, color='coral', alpha=0.8)
    axes[1].set_yticks(range(len(top_peptide)))
    axes[1].set_yticklabels(top_peptide['residue'].values)
    axes[1].set_xlabel('Number of Contacts')
    axes[1].set_title('Peptide Residues (10aa)')
    axes[1].invert_yaxis()
    
    # Add count labels
    for i, (idx, row) in enumerate(top_peptide.iterrows()):
        axes[1].text(row['count'], i, f" {row['count']}", 
                    va='center', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'residue_contact_frequency.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_contact_heatmap(contact_matrix, output_dir):
    """Plot heatmap of scFv-peptide residue contacts"""
    
    # Limit to top residues for readability
    top_scfv = contact_matrix.sum(axis=1).nlargest(30).index
    top_peptide = contact_matrix.sum(axis=0).nlargest(10).index
    
    plot_matrix = contact_matrix.loc[top_scfv, top_peptide]
    
    fig, ax = plt.subplots(figsize=(14, 20))
    
    # Create heatmap
    sns.heatmap(plot_matrix, cmap='YlOrRd', annot=False, fmt='d', 
                cbar_kws={'label': 'Contact Frequency'}, ax=ax,
                linewidths=0.5, linecolor='gray')
    
    ax.set_xlabel('Peptide Residues', fontsize=20)
    ax.set_ylabel('scFv Residues', fontsize=20)
    ax.set_title('scFv-Peptide Residue Contact Heatmap (Top Residues)', 
                fontsize=24, fontweight='bold', pad=20)
    
    # Rotate labels
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'residue_contact_heatmap.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_peptide_position_analysis(pli_df, output_dir):
    """Analyze contact patterns by peptide position (1-10)"""
    
    # Count contacts per peptide position
    position_counts = pli_df.groupby('peptide_res_num').size().sort_index()
    
    # Calculate average contact distance and area per position
    position_stats = pli_df.groupby('peptide_res_num').agg({
        'distance': 'mean',
        'area': 'mean',
        'model': 'nunique'  # Number of models with contacts at this position
    }).reset_index()
    
    position_stats.columns = ['position', 'mean_distance', 'mean_area', 'n_models']
    position_stats['n_contacts'] = position_stats['position'].map(position_counts)
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Peptide Position-wise Contact Analysis', fontsize=28, fontweight='bold')
    
    # Plot 1: Contact frequency by position
    axes[0, 0].bar(position_stats['position'], position_stats['n_contacts'], 
                   color='steelblue', alpha=0.8, edgecolor='black')
    axes[0, 0].set_xlabel('Peptide Position')
    axes[0, 0].set_ylabel('Total Number of Contacts')
    axes[0, 0].set_title('Contact Frequency by Peptide Position')
    axes[0, 0].set_xticks(range(1, 11))
    
    # Plot 2: Average contact distance by position
    axes[0, 1].bar(position_stats['position'], position_stats['mean_distance'], 
                   color='coral', alpha=0.8, edgecolor='black')
    axes[0, 1].set_xlabel('Peptide Position')
    axes[0, 1].set_ylabel('Mean Contact Distance (Å)')
    axes[0, 1].set_title('Average Contact Distance by Position')
    axes[0, 1].set_xticks(range(1, 11))
    axes[0, 1].axhline(y=position_stats['mean_distance'].mean(), 
                      color='red', linestyle='--', linewidth=2, label='Overall Mean')
    axes[0, 1].legend()
    
    # Plot 3: Average contact area by position
    axes[1, 0].bar(position_stats['position'], position_stats['mean_area'], 
                   color='mediumseagreen', alpha=0.8, edgecolor='black')
    axes[1, 0].set_xlabel('Peptide Position')
    axes[1, 0].set_ylabel('Mean Contact Area')
    axes[1, 0].set_title('Average Contact Area by Position')
    axes[1, 0].set_xticks(range(1, 11))
    
    # Plot 4: Number of models with contacts at each position
    axes[1, 1].bar(position_stats['position'], position_stats['n_models'], 
                   color='mediumpurple', alpha=0.8, edgecolor='black')
    axes[1, 1].set_xlabel('Peptide Position')
    axes[1, 1].set_ylabel('Number of Models')
    axes[1, 1].set_title('Models with Contacts at Each Position')
    axes[1, 1].set_xticks(range(1, 11))
    axes[1, 1].axhline(y=pli_df['model'].nunique(), 
                      color='red', linestyle='--', linewidth=2, label='Total Models')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'peptide_position_analysis.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return position_stats

def plot_amino_acid_contact_preferences(aa_matrix, output_dir):
    """Plot amino acid pairing preferences"""
    
    fig, ax = plt.subplots(figsize=(16, 14))
    
    # Create heatmap
    sns.heatmap(aa_matrix, cmap='viridis', annot=True, fmt='g', 
                cbar_kws={'label': 'Contact Frequency'}, ax=ax,
                square=True, linewidths=0.5, linecolor='gray')
    
    ax.set_xlabel('Peptide Amino Acids', fontsize=20)
    ax.set_ylabel('scFv Amino Acids', fontsize=20)
    ax.set_title('Amino Acid Contact Preferences (scFv vs Peptide)', 
                fontsize=24, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'amino_acid_contact_preferences.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_contact_distance_distribution(pli_df, output_dir):
    """Plot contact distance distributions by residue type"""
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Contact Distance Analysis', fontsize=28, fontweight='bold')
    
    # Overall distance distribution
    axes[0, 0].hist(pli_df['distance'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].axvline(pli_df['distance'].mean(), color='red', linestyle='--', 
                      linewidth=3, label=f'Mean: {pli_df["distance"].mean():.2f}Å')
    axes[0, 0].set_xlabel('Contact Distance (Å)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Overall Contact Distance Distribution')
    axes[0, 0].legend()
    
    # Distance by amino acid type (charged vs hydrophobic)
    charged_aa = ['ARG', 'LYS', 'ASP', 'GLU', 'HIS']
    hydrophobic_aa = ['ALA', 'VAL', 'LEU', 'ILE', 'PHE', 'TRP', 'MET']
    
    charged_distances = pli_df[pli_df['peptide_aa'].isin(charged_aa)]['distance']
    hydrophobic_distances = pli_df[pli_df['peptide_aa'].isin(hydrophobic_aa)]['distance']
    polar_distances = pli_df[~pli_df['peptide_aa'].isin(charged_aa + hydrophobic_aa)]['distance']
    
    axes[0, 1].hist([charged_distances, hydrophobic_distances, polar_distances], 
                   bins=30, label=['Charged', 'Hydrophobic', 'Polar'],
                   alpha=0.6, edgecolor='black')
    axes[0, 1].set_xlabel('Contact Distance (Å)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distance Distribution by AA Type (Peptide)')
    axes[0, 1].legend()
    
    # Distance vs contact area scatter
    axes[1, 0].scatter(pli_df['distance'], pli_df['area'], 
                      alpha=0.3, s=20, edgecolors='none')
    axes[1, 0].set_xlabel('Contact Distance (Å)')
    axes[1, 0].set_ylabel('Contact Area')
    axes[1, 0].set_title('Contact Distance vs Contact Area')
    
    # Add correlation
    corr = pli_df[['distance', 'area']].corr().iloc[0, 1]
    axes[1, 0].text(0.05, 0.95, f'r = {corr:.3f}', 
                   transform=axes[1, 0].transAxes, 
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                   fontsize=16)
    
    # Box plot of distances by peptide position
    position_data = [pli_df[pli_df['peptide_res_num'] == pos]['distance'].values 
                    for pos in range(1, 11)]
    bp = axes[1, 1].boxplot(position_data, labels=range(1, 11), patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    axes[1, 1].set_xlabel('Peptide Position')
    axes[1, 1].set_ylabel('Contact Distance (Å)')
    axes[1, 1].set_title('Contact Distance by Peptide Position')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'contact_distance_analysis.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_hotspot_analysis(scfv_hotspots, peptide_hotspots, output_dir):
    """Plot detailed hotspot residue analysis"""
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Hotspot Residue Analysis', fontsize=28, fontweight='bold')
    
    # scFv hotspot frequency
    axes[0, 0].barh(range(len(scfv_hotspots)), scfv_hotspots['count'].values, 
                    color='steelblue', alpha=0.8)
    axes[0, 0].set_yticks(range(len(scfv_hotspots)))
    axes[0, 0].set_yticklabels(scfv_hotspots['residue'].values)
    axes[0, 0].set_xlabel('Total Contact Count')
    axes[0, 0].set_title('Top scFv Hotspot Residues')
    axes[0, 0].invert_yaxis()
    
    # Peptide hotspot frequency
    axes[0, 1].barh(range(len(peptide_hotspots)), peptide_hotspots['count'].values, 
                    color='coral', alpha=0.8)
    axes[0, 1].set_yticks(range(len(peptide_hotspots)))
    axes[0, 1].set_yticklabels(peptide_hotspots['residue'].values)
    axes[0, 1].set_xlabel('Total Contact Count')
    axes[0, 1].set_title('Top Peptide Hotspot Residues')
    axes[0, 1].invert_yaxis()
    
    # scFv hotspot prevalence across models
    axes[1, 0].barh(range(len(scfv_hotspots)), scfv_hotspots['models_present'].values, 
                    color='mediumseagreen', alpha=0.8)
    axes[1, 0].set_yticks(range(len(scfv_hotspots)))
    axes[1, 0].set_yticklabels(scfv_hotspots['residue'].values)
    axes[1, 0].set_xlabel('Number of Models Present')
    axes[1, 0].set_title('scFv Hotspot Prevalence Across Models')
    axes[1, 0].invert_yaxis()
    
    # Peptide hotspot prevalence across models
    axes[1, 1].barh(range(len(peptide_hotspots)), peptide_hotspots['models_present'].values, 
                    color='mediumpurple', alpha=0.8)
    axes[1, 1].set_yticks(range(len(peptide_hotspots)))
    axes[1, 1].set_yticklabels(peptide_hotspots['residue'].values)
    axes[1, 1].set_xlabel('Number of Models Present')
    axes[1, 1].set_title('Peptide Hotspot Prevalence Across Models')
    axes[1, 1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hotspot_analysis.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_top_contact_pairs(pair_df, output_dir, top_n=30):
    """Plot top residue-residue contact pairs"""
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    top_pairs = pair_df.head(top_n)
    
    ax.barh(range(len(top_pairs)), top_pairs['count'].values, 
            color='teal', alpha=0.8, edgecolor='black')
    ax.set_yticks(range(len(top_pairs)))
    ax.set_yticklabels(top_pairs['pair'].values, fontsize=14)
    ax.set_xlabel('Contact Frequency', fontsize=20)
    ax.set_title(f'Top {top_n} Most Frequent Residue-Residue Contact Pairs', 
                fontsize=24, fontweight='bold')
    ax.invert_yaxis()
    
    # Add count labels
    for i, (idx, row) in enumerate(top_pairs.iterrows()):
        ax.text(row['count'], i, f" {row['count']}", 
                va='center', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_contact_pairs.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def analyze_sequence_motifs(pli_df, output_dir):
    """Analyze sequence motifs in the PADS (protein-adjacent sequence) regions"""
    
    print("\nAnalyzing sequence motifs in contact regions...")
    
    # Analyze peptide PADS sequences
    peptide_pads = pli_df['pads_2'].dropna()
    
    # Count all 3-letter motifs in PADS
    motif_counts = Counter()
    for pads in peptide_pads:
        if len(pads) >= 3:
            for i in range(len(pads) - 2):
                motif = pads[i:i+3]
                motif_counts[motif] += 1
    
    # Create dataframe of top motifs
    motif_df = pd.DataFrame([
        {'motif': motif, 'count': count}
        for motif, count in motif_counts.most_common(30)
    ])
    
    # Plot top motifs
    fig, ax = plt.subplots(figsize=(14, 10))
    
    ax.barh(range(len(motif_df)), motif_df['count'].values, 
            color='orchid', alpha=0.8, edgecolor='black')
    ax.set_yticks(range(len(motif_df)))
    ax.set_yticklabels(motif_df['motif'].values, fontsize=14, family='monospace')
    ax.set_xlabel('Frequency', fontsize=20)
    ax.set_title('Top 30 Three-Residue Sequence Motifs in Contact Regions', 
                fontsize=24, fontweight='bold')
    ax.invert_yaxis()
    
    # Add count labels
    for i, (idx, row) in enumerate(motif_df.iterrows()):
        ax.text(row['count'], i, f" {row['count']}", 
                va='center', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sequence_motifs.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return motif_df

def generate_residue_analysis_report(scfv_freq_df, peptide_freq_df, 
                                     scfv_hotspots, peptide_hotspots,
                                     pair_df, position_stats, output_dir):
    """Generate comprehensive text report of residue-level analysis"""
    
    report_file = os.path.join(output_dir, 'residue_analysis_report.txt')
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("RESIDUE-LEVEL AND SEQUENCE INTERACTION ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")
        
        # Top scFv residues
        f.write("TOP 10 scFv RESIDUES (by contact frequency)\n")
        f.write("-"*80 + "\n")
        for idx, row in scfv_freq_df.head(10).iterrows():
            f.write(f"{row['residue']:15s} - {row['count']:4d} contacts\n")
        f.write("\n")
        
        # Top peptide residues
        f.write("TOP 10 PEPTIDE RESIDUES (by contact frequency)\n")
        f.write("-"*80 + "\n")
        for idx, row in peptide_freq_df.head(10).iterrows():
            f.write(f"{row['residue']:15s} - {row['count']:4d} contacts\n")
        f.write("\n")
        
        # Hotspot analysis
        f.write("scFv HOTSPOT RESIDUES (high frequency + high prevalence)\n")
        f.write("-"*80 + "\n")
        for idx, row in scfv_hotspots.iterrows():
            f.write(f"{row['residue']:15s} - {row['count']:4d} contacts "
                   f"({row['models_present']:3d} models, "
                   f"{row['frequency_per_model']:.2f} contacts/model)\n")
        f.write("\n")
        
        f.write("PEPTIDE HOTSPOT RESIDUES (high frequency + high prevalence)\n")
        f.write("-"*80 + "\n")
        for idx, row in peptide_hotspots.iterrows():
            f.write(f"{row['residue']:15s} - {row['count']:4d} contacts "
                   f"({row['models_present']:3d} models, "
                   f"{row['frequency_per_model']:.2f} contacts/model)\n")
        f.write("\n")
        
        # Top contact pairs
        f.write("TOP 20 RESIDUE-RESIDUE CONTACT PAIRS\n")
        f.write("-"*80 + "\n")
        for idx, row in pair_df.head(20).iterrows():
            f.write(f"{row['pair']:40s} - {row['count']:4d} occurrences\n")
        f.write("\n")
        
        # Position analysis
        f.write("PEPTIDE POSITION ANALYSIS\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Pos':<5} {'Contacts':<10} {'Models':<10} {'Avg Dist (Å)':<15} {'Avg Area':<10}\n")
        f.write("-"*80 + "\n")
        for idx, row in position_stats.iterrows():
            f.write(f"{int(row['position']):<5d} "
                   f"{int(row['n_contacts']):<10d} "
                   f"{int(row['n_models']):<10d} "
                   f"{row['mean_distance']:<15.2f} "
                   f"{row['mean_area']:<10.2f}\n")
        f.write("\n")
        
        # Summary statistics
        f.write("SUMMARY STATISTICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Total unique scFv residues involved: {len(scfv_freq_df)}\n")
        f.write(f"Total unique peptide residues involved: {len(peptide_freq_df)}\n")
        f.write(f"Most contacted peptide position: {position_stats.loc[position_stats['n_contacts'].idxmax(), 'position']:.0f}\n")
        f.write(f"Least contacted peptide position: {position_stats.loc[position_stats['n_contacts'].idxmin(), 'position']:.0f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    print(f"\nResidue analysis report saved to: {report_file}")

def main():
    """Main execution function"""
    
    # Set plotting style
    set_plot_style()
    
    # Configuration
    PLI_DIRECTORY = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/out.AF2_001_11020"
    OUTPUT_DIR = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/residue_analysis"
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("RESIDUE-LEVEL AND SEQUENCE INTERACTION ANALYSIS")
    print("="*80)
    
    # Load PLI data
    pli_df = load_pli_data(PLI_DIRECTORY)
    if pli_df is None:
        print("Failed to load PLI data. Exiting.")
        return
    
    # Analyze residue frequencies
    scfv_freq_df, peptide_freq_df, pli_df = analyze_residue_frequency(pli_df)
    
    # Create contact matrix
    contact_matrix = create_contact_matrix(pli_df)
    
    # Analyze contact pairs
    pair_df = analyze_contact_pairs(pli_df)
    
    # Analyze amino acid preferences
    aa_matrix = analyze_amino_acid_preferences(pli_df)
    
    # Identify hotspots
    scfv_hotspots, peptide_hotspots = analyze_hotspot_residues(
        pli_df, scfv_freq_df, peptide_freq_df, top_n=10
    )
    
    # Save analysis data
    scfv_freq_df.to_csv(os.path.join(OUTPUT_DIR, 'scfv_residue_frequencies.csv'), index=False)
    peptide_freq_df.to_csv(os.path.join(OUTPUT_DIR, 'peptide_residue_frequencies.csv'), index=False)
    pair_df.to_csv(os.path.join(OUTPUT_DIR, 'top_contact_pairs.csv'), index=False)
    contact_matrix.to_csv(os.path.join(OUTPUT_DIR, 'contact_matrix.csv'))
    
    print("\nGenerating visualizations...")
    
    # Generate all plots
    print("  1. Residue frequency plots...")
    plot_residue_frequency(scfv_freq_df, peptide_freq_df, OUTPUT_DIR, top_n=20)
    
    print("  2. Contact heatmap...")
    plot_contact_heatmap(contact_matrix, OUTPUT_DIR)
    
    print("  3. Peptide position analysis...")
    position_stats = plot_peptide_position_analysis(pli_df, OUTPUT_DIR)
    
    print("  4. Amino acid preferences...")
    plot_amino_acid_contact_preferences(aa_matrix, OUTPUT_DIR)
    
    print("  5. Contact distance analysis...")
    plot_contact_distance_distribution(pli_df, OUTPUT_DIR)
    
    print("  6. Hotspot analysis...")
    plot_hotspot_analysis(scfv_hotspots, peptide_hotspots, OUTPUT_DIR)
    
    print("  7. Top contact pairs...")
    plot_top_contact_pairs(pair_df, OUTPUT_DIR, top_n=30)
    
    print("  8. Sequence motifs...")
    motif_df = analyze_sequence_motifs(pli_df, OUTPUT_DIR)
    motif_df.to_csv(os.path.join(OUTPUT_DIR, 'sequence_motifs.csv'), index=False)
    
    # Generate comprehensive report
    print("\nGenerating comprehensive report...")
    generate_residue_analysis_report(
        scfv_freq_df, peptide_freq_df, 
        scfv_hotspots, peptide_hotspots,
        pair_df, position_stats, OUTPUT_DIR
    )
    
    print("\n" + "="*80)
    print("RESIDUE ANALYSIS COMPLETE!")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("="*80)
    
    print("\nGenerated files:")
    print("  - residue_contact_frequency.svg")
    print("  - residue_contact_heatmap.svg")
    print("  - peptide_position_analysis.svg")
    print("  - amino_acid_contact_preferences.svg")
    print("  - contact_distance_analysis.svg")
    print("  - hotspot_analysis.svg")
    print("  - top_contact_pairs.svg")
    print("  - sequence_motifs.svg")
    print("  - residue_analysis_report.txt")
    print("  - Various CSV files with detailed data")

if __name__ == "__main__":
    main()
#%%



















#%%
#!/usr/bin/env python3
"""
Integrated PLI Analyzer Visualization Script
Combines PLI (Protein-Ligand Interaction) data with AF2 pLDDT and Rosetta metrics
for comprehensive analysis of scFv-peptide interactions
"""

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from collections import defaultdict
from glob import glob
import warnings
warnings.filterwarnings('ignore')

def set_plot_style(small_size=18, medium_size=22, large_size=26, 
                   figsize=(12, 8), linewidth=3, tick_width=2, tick_length=8,
                   labelpad=10):
    """Set comprehensive matplotlib styling"""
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
    
    mpl.rcParams['figure.figsize'] = figsize
    mpl.rcParams['figure.dpi'] = 100
    mpl.rcParams['savefig.dpi'] = 300
    mpl.rcParams['axes.grid'] = True
    mpl.rcParams['grid.alpha'] = 0.3
    mpl.rcParams['xtick.major.width'] = tick_width
    mpl.rcParams['ytick.major.width'] = tick_width
    mpl.rcParams['xtick.minor.width'] = tick_width * 0.6
    mpl.rcParams['ytick.minor.width'] = tick_width * 0.6
    mpl.rcParams['xtick.major.size'] = tick_length
    mpl.rcParams['ytick.major.size'] = tick_length
    mpl.rcParams['xtick.minor.size'] = tick_length * 0.6
    mpl.rcParams['ytick.minor.size'] = tick_length * 0.6
    mpl.rcParams['xtick.direction'] = 'in'
    mpl.rcParams['ytick.direction'] = 'in'
    mpl.rcParams['xtick.top'] = False
    mpl.rcParams['ytick.right'] = False
    mpl.rcParams['axes.labelpad'] = labelpad

def load_pli_data(pli_directory):
    """
    Load all PLI Analyzer binding interface CSV files from a directory
    
    Parameters:
    -----------
    pli_directory : str
        Path to directory containing PLI Analyzer CSV files
        
    Returns:
    --------
    pd.DataFrame
        Combined dataframe with all PLI interaction data
    """
    print(f"Loading PLI data from: {pli_directory}")
    
    # Find all binding_interface.csv files
    csv_files = glob(os.path.join(pli_directory, "*_binding_interface.csv"))
    
    if not csv_files:
        print(f"No binding_interface.csv files found in {pli_directory}")
        return None
    
    print(f"Found {len(csv_files)} PLI files")
    
    all_data = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            # Extract model name from filename
            basename = os.path.basename(csv_file)
            model_name = basename.replace('_binding_interface.csv', '')
            df['model'] = model_name
            all_data.append(df)
            print(f"  Loaded: {basename} ({len(df)} contacts)")
        except Exception as e:
            print(f"  Error loading {csv_file}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal PLI contacts loaded: {len(combined_df)}")
        print(f"Unique models: {combined_df['model'].nunique()}")
        return combined_df
    else:
        return None

def aggregate_pli_by_model(pli_df):
    """
    Aggregate PLI data by model to get summary statistics per structure
    
    Parameters:
    -----------
    pli_df : pd.DataFrame
        PLI data with individual contacts
        
    Returns:
    --------
    pd.DataFrame
        Aggregated statistics per model
    """
    print("\nAggregating PLI data by model...")
    
    agg_data = []
    
    for model in pli_df['model'].unique():
        model_data = pli_df[pli_df['model'] == model]
        
        # Basic contact statistics
        n_contacts = len(model_data)
        mean_distance = model_data['distance'].mean()
        min_distance = model_data['distance'].min()
        mean_area = model_data['area'].mean()
        total_area = model_data['area'].sum()
        
        # Residue coverage
        chain_a_residues = model_data['residue_1'].nunique()
        chain_b_residues = model_data['residue_2'].nunique()
        
        # Extract residue numbers for contiguous contact analysis
        try:
            # Parse residue numbers from format like "33ASP"
            chain_b_res_nums = sorted([int(''.join(filter(str.isdigit, res))) 
                                      for res in model_data['residue_2'].unique()])
            
            # Find longest contiguous stretch
            if chain_b_res_nums:
                max_contiguous = 1
                current_contiguous = 1
                for i in range(1, len(chain_b_res_nums)):
                    if chain_b_res_nums[i] - chain_b_res_nums[i-1] == 1:
                        current_contiguous += 1
                        max_contiguous = max(max_contiguous, current_contiguous)
                    else:
                        current_contiguous = 1
            else:
                max_contiguous = 0
        except:
            max_contiguous = 0
        
        # Amino acid composition at interface
        chain_a_aa = ''.join([res[-3:] for res in model_data['residue_1']])
        chain_b_aa = ''.join([res[-3:] for res in model_data['residue_2']])
        
        # Count charged residues at interface
        charged_aa = ['ARG', 'LYS', 'ASP', 'GLU', 'HIS']
        n_charged_a = sum([chain_a_aa.count(aa) for aa in charged_aa])
        n_charged_b = sum([chain_b_aa.count(aa) for aa in charged_aa])
        
        # Hydrophobic residues
        hydrophobic_aa = ['ALA', 'VAL', 'LEU', 'ILE', 'PHE', 'TRP', 'MET']
        n_hydrophobic_a = sum([chain_a_aa.count(aa) for aa in hydrophobic_aa])
        n_hydrophobic_b = sum([chain_b_aa.count(aa) for aa in hydrophobic_aa])
        
        agg_data.append({
            'model': model,
            'n_contacts': n_contacts,
            'mean_distance': mean_distance,
            'min_distance': min_distance,
            'mean_contact_area': mean_area,
            'total_contact_area': total_area,
            'n_scfv_residues': chain_a_residues,
            'n_peptide_residues': chain_b_residues,
            'peptide_coverage': chain_b_residues / 10.0 * 100,  # Assuming 10aa peptide
            'max_contiguous_contacts': max_contiguous,
            'n_charged_scfv': n_charged_a,
            'n_charged_peptide': n_charged_b,
            'n_hydrophobic_scfv': n_hydrophobic_a,
            'n_hydrophobic_peptide': n_hydrophobic_b,
            'contacts_per_peptide_res': n_contacts / max(chain_b_residues, 1)
        })
    
    agg_df = pd.DataFrame(agg_data)
    print(f"Aggregated {len(agg_df)} models")
    
    return agg_df

def load_rosetta_plddt_data(data_paths):
    """
    Load Rosetta and pLDDT data from existing combined_data.csv files
    
    Parameters:
    -----------
    data_paths : dict
        Dictionary with dataset names as keys and list of file paths as values
        
    Returns:
    --------
    pd.DataFrame
        Combined Rosetta/pLDDT data with dataset labels
    """
    print("\nLoading Rosetta and pLDDT data...")
    
    all_data = []
    for dataset_name, file_paths in data_paths.items():
        for file_path in file_paths:
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    df['dataset'] = dataset_name
                    
                    # Extract model name from 'Name' column or filename
                    if 'Name' in df.columns:
                        df['model'] = df['Name'].str.replace('_relaxed_rank_001_alphafold2_multimer_v3_model_4_seed_000', '')
                    
                    all_data.append(df)
                    print(f"  Loaded {dataset_name}: {os.path.basename(file_path)} ({len(df)} models)")
                except Exception as e:
                    print(f"  Error loading {file_path}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"Total Rosetta/pLDDT data loaded: {len(combined_df)} models")
        return combined_df
    else:
        return None

def merge_pli_with_rosetta(pli_agg_df, rosetta_df):
    """
    Merge aggregated PLI data with Rosetta/pLDDT data by model name
    
    Parameters:
    -----------
    pli_agg_df : pd.DataFrame
        Aggregated PLI statistics
    rosetta_df : pd.DataFrame
        Rosetta and pLDDT data
        
    Returns:
    --------
    pd.DataFrame
        Merged dataframe
    """
    print("\nMerging PLI data with Rosetta/pLDDT data...")
    
    # Clean model names for matching
    pli_agg_df['model_clean'] = pli_agg_df['model'].str.replace('_binding_interface', '')
    
    # Try different matching strategies
    merged_df = pd.merge(rosetta_df, pli_agg_df, 
                        left_on='model', right_on='model_clean', 
                        how='inner', suffixes=('', '_pli'))
    
    if len(merged_df) == 0:
        # Try alternative matching
        print("  First merge attempt yielded 0 matches, trying alternative...")
        merged_df = pd.merge(rosetta_df, pli_agg_df, 
                            left_on='Name', right_on='model', 
                            how='inner', suffixes=('', '_pli'))
    
    print(f"Successfully merged {len(merged_df)} models")
    
    if len(merged_df) == 0:
        print("\nWarning: No matches found. Checking model names...")
        print(f"Sample Rosetta model names: {rosetta_df['model'].head(3).tolist() if 'model' in rosetta_df.columns else 'N/A'}")
        print(f"Sample PLI model names: {pli_agg_df['model'].head(3).tolist()}")
    
    return merged_df

def plot_pli_overview(pli_agg_df, output_dir):
    """Plot overview of PLI statistics"""
    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
    fig.suptitle('PLI Analyzer Overview Statistics', fontsize=28, fontweight='bold')
    
    # 1. Distribution of number of contacts
    axes[0, 0].hist(pli_agg_df['n_contacts'], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].axvline(pli_agg_df['n_contacts'].mean(), color='red', linestyle='--', 
                      linewidth=3, label=f'Mean: {pli_agg_df["n_contacts"].mean():.1f}')
    axes[0, 0].set_xlabel('Number of Interface Contacts')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Contact Numbers')
    axes[0, 0].legend()
    
    # 2. Distribution of mean contact distance
    axes[0, 1].hist(pli_agg_df['mean_distance'], bins=30, edgecolor='black', alpha=0.7, color='coral')
    axes[0, 1].axvline(pli_agg_df['mean_distance'].mean(), color='red', linestyle='--', 
                      linewidth=3, label=f'Mean: {pli_agg_df["mean_distance"].mean():.2f}Å')
    axes[0, 1].set_xlabel('Mean Contact Distance (Å)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Contact Distances')
    axes[0, 1].legend()
    
    # 3. Total contact area
    axes[0, 2].hist(pli_agg_df['total_contact_area'], bins=30, edgecolor='black', alpha=0.7, color='mediumseagreen')
    axes[0, 2].axvline(pli_agg_df['total_contact_area'].mean(), color='red', linestyle='--', 
                      linewidth=3, label=f'Mean: {pli_agg_df["total_contact_area"].mean():.1f}')
    axes[0, 2].set_xlabel('Total Contact Area')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Distribution of Total Contact Area')
    axes[0, 2].legend()
    
    # 4. Peptide coverage
    axes[1, 0].hist(pli_agg_df['peptide_coverage'], bins=20, edgecolor='black', alpha=0.7, color='mediumpurple')
    axes[1, 0].axvline(pli_agg_df['peptide_coverage'].mean(), color='red', linestyle='--', 
                      linewidth=3, label=f'Mean: {pli_agg_df["peptide_coverage"].mean():.1f}%')
    axes[1, 0].set_xlabel('Peptide Coverage (%)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Peptide Coverage')
    axes[1, 0].legend()
    
    # 5. Contacts per peptide residue
    axes[1, 1].hist(pli_agg_df['contacts_per_peptide_res'], bins=30, edgecolor='black', alpha=0.7, color='gold')
    axes[1, 1].axvline(pli_agg_df['contacts_per_peptide_res'].mean(), color='red', linestyle='--', 
                      linewidth=3, label=f'Mean: {pli_agg_df["contacts_per_peptide_res"].mean():.2f}')
    axes[1, 1].set_xlabel('Contacts per Peptide Residue')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Contact Density per Residue')
    axes[1, 1].legend()
    
    # 6. Max contiguous contacts
    axes[1, 2].hist(pli_agg_df['max_contiguous_contacts'], bins=range(0, 12), 
                   edgecolor='black', alpha=0.7, color='lightcoral')
    axes[1, 2].axvline(pli_agg_df['max_contiguous_contacts'].mean(), color='red', linestyle='--', 
                      linewidth=3, label=f'Mean: {pli_agg_df["max_contiguous_contacts"].mean():.1f}')
    axes[1, 2].set_xlabel('Max Contiguous Contacts')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title('Longest Contiguous Contact Stretch')
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pli_overview_statistics.svg'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_pli_vs_plddt(merged_df, output_dir):
    """Plot PLI metrics vs pLDDT"""
    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
    fig.suptitle('PLI Metrics vs AF2 pLDDT', fontsize=28, fontweight='bold')
    
    # Define metrics to plot
    pli_metrics = [
        ('n_contacts', 'Number of Contacts'),
        ('mean_distance', 'Mean Contact Distance (Å)'),
        ('total_contact_area', 'Total Contact Area'),
        ('peptide_coverage', 'Peptide Coverage (%)'),
        ('contacts_per_peptide_res', 'Contacts per Peptide Residue'),
        ('max_contiguous_contacts', 'Max Contiguous Contacts')
    ]
    
    for idx, (metric, title) in enumerate(pli_metrics):
        ax = axes[idx // 3, idx % 3]
        
        # Create scatter plot
        plot_data = merged_df[[metric, 'pLDDT']].dropna()
        
        if len(plot_data) > 0:
            # Hexbin plot for better visualization of dense data
            hexbin = ax.hexbin(plot_data['pLDDT'], plot_data[metric], 
                              gridsize=25, cmap='viridis', bins='log', mincnt=1)
            
            # Calculate and plot regression line
            if len(plot_data) > 1:
                correlation = plot_data['pLDDT'].corr(plot_data[metric])
                
                # Linear regression
                x_data = plot_data['pLDDT'].values
                y_data = plot_data[metric].values
                slope, intercept = np.polyfit(x_data, y_data, 1)
                
                # Plot line
                x_line = np.array([plot_data['pLDDT'].min(), plot_data['pLDDT'].max()])
                y_line = slope * x_line + intercept
                ax.plot(x_line, y_line, 'r--', linewidth=3, alpha=0.8, label='Linear fit')
                
                # Add correlation text
                ax.text(0.05, 0.95, f'r = {correlation:.3f}', 
                       transform=ax.transAxes, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                       fontsize=16)
            
            ax.set_xlabel('AF2 pLDDT')
            ax.set_ylabel(title)
            ax.set_title(title)
            
            if idx == 0:  # Add colorbar to first plot
                plt.colorbar(hexbin, ax=ax, label='log₁₀(count)')
        else:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pli_vs_plddt_correlations.svg'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_pli_vs_rosetta(merged_df, output_dir):
    """Plot PLI metrics vs Rosetta energy terms"""
    
    # Rosetta metrics to correlate
    rosetta_metrics = ['dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int']
    available_rosetta = [m for m in rosetta_metrics if m in merged_df.columns]
    
    if not available_rosetta:
        print("No Rosetta metrics found in merged data")
        return
    
    # PLI metrics
    pli_metrics = ['n_contacts', 'total_contact_area', 'peptide_coverage', 'contacts_per_peptide_res']
    
    # Create a grid of plots
    n_rosetta = len(available_rosetta)
    n_pli = len(pli_metrics)
    
    fig, axes = plt.subplots(n_pli, n_rosetta, figsize=(6*n_rosetta, 6*n_pli))
    fig.suptitle('PLI Metrics vs Rosetta Energy Terms', fontsize=28, fontweight='bold')
    
    if n_rosetta == 1:
        axes = axes.reshape(-1, 1)
    if n_pli == 1:
        axes = axes.reshape(1, -1)
    
    for i, pli_metric in enumerate(pli_metrics):
        for j, rosetta_metric in enumerate(available_rosetta):
            ax = axes[i, j]
            
            plot_data = merged_df[[pli_metric, rosetta_metric]].dropna()
            
            if len(plot_data) > 10:
                # Scatter plot
                ax.scatter(plot_data[rosetta_metric], plot_data[pli_metric], 
                          alpha=0.5, s=50, edgecolors='black', linewidths=0.5)
                
                # Calculate correlation
                correlation = plot_data[rosetta_metric].corr(plot_data[pli_metric])
                
                # Linear fit
                x_data = plot_data[rosetta_metric].values
                y_data = plot_data[pli_metric].values
                slope, intercept = np.polyfit(x_data, y_data, 1)
                x_line = np.array([x_data.min(), x_data.max()])
                y_line = slope * x_line + intercept
                ax.plot(x_line, y_line, 'r--', linewidth=2, alpha=0.8)
                
                # Add correlation text
                ax.text(0.05, 0.95, f'r = {correlation:.3f}', 
                       transform=ax.transAxes, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                       fontsize=14)
                
                ax.set_xlabel(rosetta_metric)
                ax.set_ylabel(pli_metric.replace('_', ' ').title())
            else:
                ax.text(0.5, 0.5, 'Insufficient data', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_xlabel(rosetta_metric)
                ax.set_ylabel(pli_metric.replace('_', ' ').title())
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pli_vs_rosetta_correlations.svg'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_interface_composition(pli_agg_df, output_dir):
    """Plot amino acid composition at the interface"""
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle('Interface Amino Acid Composition', fontsize=28, fontweight='bold')
    
    # Charged residues
    axes[0].scatter(pli_agg_df['n_charged_scfv'], pli_agg_df['n_charged_peptide'],
                   alpha=0.6, s=100, edgecolors='black', linewidths=1)
    axes[0].set_xlabel('Charged Residues in scFv Interface')
    axes[0].set_ylabel('Charged Residues in Peptide Interface')
    axes[0].set_title('Charged Residue Distribution')
    
    # Add diagonal reference line
    max_val = max(pli_agg_df['n_charged_scfv'].max(), pli_agg_df['n_charged_peptide'].max())
    axes[0].plot([0, max_val], [0, max_val], 'r--', alpha=0.5, linewidth=2)
    
    # Hydrophobic residues
    axes[1].scatter(pli_agg_df['n_hydrophobic_scfv'], pli_agg_df['n_hydrophobic_peptide'],
                   alpha=0.6, s=100, edgecolors='black', linewidths=1, color='orange')
    axes[1].set_xlabel('Hydrophobic Residues in scFv Interface')
    axes[1].set_ylabel('Hydrophobic Residues in Peptide Interface')
    axes[1].set_title('Hydrophobic Residue Distribution')
    
    # Add diagonal reference line
    max_val = max(pli_agg_df['n_hydrophobic_scfv'].max(), pli_agg_df['n_hydrophobic_peptide'].max())
    axes[1].plot([0, max_val], [0, max_val], 'r--', alpha=0.5, linewidth=2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'interface_aa_composition.svg'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_high_quality_pli_analysis(merged_df, output_dir, plddt_threshold=75):
    """Analyze PLI metrics for high vs low pLDDT structures"""
    
    high_plddt = merged_df[merged_df['pLDDT'] >= plddt_threshold]
    low_plddt = merged_df[merged_df['pLDDT'] < plddt_threshold]
    
    print(f"\nHigh pLDDT (>={plddt_threshold}): {len(high_plddt)} structures")
    print(f"Low pLDDT (<{plddt_threshold}): {len(low_plddt)} structures")
    
    if len(high_plddt) == 0 or len(low_plddt) == 0:
        print("Insufficient data for comparison")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
    fig.suptitle(f'PLI Metrics: High pLDDT (≥{plddt_threshold}) vs Low pLDDT (<{plddt_threshold})', 
                fontsize=28, fontweight='bold')
    
    metrics = [
        ('n_contacts', 'Number of Contacts'),
        ('mean_distance', 'Mean Distance (Å)'),
        ('total_contact_area', 'Total Contact Area'),
        ('peptide_coverage', 'Peptide Coverage (%)'),
        ('contacts_per_peptide_res', 'Contacts/Residue'),
        ('max_contiguous_contacts', 'Max Contiguous Contacts')
    ]
    
    for idx, (metric, title) in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        
        data_to_plot = [
            high_plddt[metric].dropna(),
            low_plddt[metric].dropna()
        ]
        
        bp = ax.boxplot(data_to_plot, labels=[f'High\n(n={len(high_plddt)})', 
                                               f'Low\n(n={len(low_plddt)})'],
                       patch_artist=True, widths=0.6)
        
        # Color boxes
        colors = ['lightgreen', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel(title)
        ax.set_title(title)
        
        # Add mean values as text
        for i, data in enumerate(data_to_plot):
            if len(data) > 0:
                mean_val = data.mean()
                ax.text(i+1, ax.get_ylim()[1]*0.95, f'μ={mean_val:.2f}', 
                       ha='center', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pli_high_vs_low_plddt.svg'), dpi=300, bbox_inches='tight')
    plt.show()

def generate_summary_report(pli_agg_df, merged_df, output_dir):
    """Generate a text summary report"""
    
    report_file = os.path.join(output_dir, 'pli_analysis_summary.txt')
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("PLI ANALYZER SUMMARY REPORT\n")
        f.write("="*80 + "\n\n")
        
        # Overall PLI statistics
        f.write("OVERALL PLI STATISTICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Total models analyzed: {len(pli_agg_df)}\n")
        f.write(f"Mean contacts per model: {pli_agg_df['n_contacts'].mean():.2f} ± {pli_agg_df['n_contacts'].std():.2f}\n")
        f.write(f"Mean contact distance: {pli_agg_df['mean_distance'].mean():.2f} ± {pli_agg_df['mean_distance'].std():.2f} Å\n")
        f.write(f"Mean total contact area: {pli_agg_df['total_contact_area'].mean():.2f} ± {pli_agg_df['total_contact_area'].std():.2f}\n")
        f.write(f"Mean peptide coverage: {pli_agg_df['peptide_coverage'].mean():.2f} ± {pli_agg_df['peptide_coverage'].std():.2f}%\n")
        f.write(f"Mean contacts per peptide residue: {pli_agg_df['contacts_per_peptide_res'].mean():.2f} ± {pli_agg_df['contacts_per_peptide_res'].std():.2f}\n")
        f.write(f"Mean max contiguous contacts: {pli_agg_df['max_contiguous_contacts'].mean():.2f} ± {pli_agg_df['max_contiguous_contacts'].std():.2f}\n")
        f.write("\n")
        
        # Interface composition
        f.write("INTERFACE AMINO ACID COMPOSITION\n")
        f.write("-"*80 + "\n")
        f.write(f"Mean charged residues (scFv): {pli_agg_df['n_charged_scfv'].mean():.2f} ± {pli_agg_df['n_charged_scfv'].std():.2f}\n")
        f.write(f"Mean charged residues (peptide): {pli_agg_df['n_charged_peptide'].mean():.2f} ± {pli_agg_df['n_charged_peptide'].std():.2f}\n")
        f.write(f"Mean hydrophobic residues (scFv): {pli_agg_df['n_hydrophobic_scfv'].mean():.2f} ± {pli_agg_df['n_hydrophobic_scfv'].std():.2f}\n")
        f.write(f"Mean hydrophobic residues (peptide): {pli_agg_df['n_hydrophobic_peptide'].mean():.2f} ± {pli_agg_df['n_hydrophobic_peptide'].std():.2f}\n")
        f.write("\n")
        
        if merged_df is not None and len(merged_df) > 0:
            f.write("CORRELATIONS WITH PLDDT\n")
            f.write("-"*80 + "\n")
            pli_metrics = ['n_contacts', 'mean_distance', 'total_contact_area', 
                          'peptide_coverage', 'contacts_per_peptide_res', 'max_contiguous_contacts']
            
            for metric in pli_metrics:
                if metric in merged_df.columns and 'pLDDT' in merged_df.columns:
                    corr = merged_df[[metric, 'pLDDT']].dropna().corr().iloc[0, 1]
                    f.write(f"{metric} vs pLDDT: r = {corr:.3f}\n")
            f.write("\n")
            
            # High vs low pLDDT comparison
            f.write("HIGH vs LOW pLDDT COMPARISON (threshold=75)\n")
            f.write("-"*80 + "\n")
            high = merged_df[merged_df['pLDDT'] >= 75]
            low = merged_df[merged_df['pLDDT'] < 75]
            
            f.write(f"High pLDDT structures: {len(high)}\n")
            f.write(f"Low pLDDT structures: {len(low)}\n\n")
            
            for metric in pli_metrics:
                if metric in merged_df.columns:
                    high_mean = high[metric].mean()
                    low_mean = low[metric].mean()
                    f.write(f"{metric}:\n")
                    f.write(f"  High pLDDT: {high_mean:.2f}\n")
                    f.write(f"  Low pLDDT: {low_mean:.2f}\n")
                    f.write(f"  Difference: {high_mean - low_mean:.2f}\n\n")
        
        f.write("="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    print(f"\nSummary report saved to: {report_file}")

def main():
    """Main execution function"""
    
    # Set plotting style
    set_plot_style()
    
    # Configuration
    PLI_DIRECTORY = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/out.AF2_001_11020"
    OUTPUT_DIR = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/integrated_analysis"
    
    # Data paths for Rosetta/pLDDT data
    data_paths = {
        'BB10f2': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
        ]
    }
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("INTEGRATED PLI ANALYZER VISUALIZATION")
    print("="*80)
    
    # Load PLI data
    pli_df = load_pli_data(PLI_DIRECTORY)
    if pli_df is None:
        print("Failed to load PLI data. Exiting.")
        return
    
    # Aggregate PLI data by model
    pli_agg_df = aggregate_pli_by_model(pli_df)
    
    # Save aggregated data
    agg_output_file = os.path.join(OUTPUT_DIR, 'pli_aggregated_by_model.csv')
    pli_agg_df.to_csv(agg_output_file, index=False)
    print(f"\nSaved aggregated PLI data to: {agg_output_file}")
    
    # Plot PLI overview
    print("\nGenerating PLI overview plots...")
    plot_pli_overview(pli_agg_df, OUTPUT_DIR)
    
    # Plot interface composition
    print("Generating interface composition plots...")
    plot_interface_composition(pli_agg_df, OUTPUT_DIR)
    
    # Load Rosetta/pLDDT data and merge
    rosetta_df = load_rosetta_plddt_data(data_paths)
    
    if rosetta_df is not None:
        merged_df = merge_pli_with_rosetta(pli_agg_df, rosetta_df)
        
        if len(merged_df) > 0:
            # Save merged data
            merged_output_file = os.path.join(OUTPUT_DIR, 'pli_merged_with_rosetta_plddt.csv')
            merged_df.to_csv(merged_output_file, index=False)
            print(f"Saved merged data to: {merged_output_file}")
            
            # Generate correlation plots
            print("\nGenerating PLI vs pLDDT correlation plots...")
            plot_pli_vs_plddt(merged_df, OUTPUT_DIR)
            
            print("Generating PLI vs Rosetta correlation plots...")
            plot_pli_vs_rosetta(merged_df, OUTPUT_DIR)
            
            print("Generating high vs low pLDDT comparison...")
            plot_high_quality_pli_analysis(merged_df, OUTPUT_DIR)
            
            # Generate summary report
            generate_summary_report(pli_agg_df, merged_df, OUTPUT_DIR)
        else:
            print("\nWarning: Could not merge PLI data with Rosetta/pLDDT data.")
            print("Generating summary report with PLI data only...")
            generate_summary_report(pli_agg_df, None, OUTPUT_DIR)
    else:
        print("\nWarning: Could not load Rosetta/pLDDT data.")
        print("Generating summary report with PLI data only...")
        generate_summary_report(pli_agg_df, None, OUTPUT_DIR)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("="*80)

if __name__ == "__main__":
    main()
#%%