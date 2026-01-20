#%%
#%%
#!/usr/bin/env python3
"""
Enhanced PLI Position-Specific Analysis with USalign Alignment
Uses the same alignment methodology as the linear regression script for consistency
Maps PLI contacts to reference peptide positions using structural alignment
"""

import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
import re
from collections import defaultdict, Counter
from glob import glob
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

# Reference sequence (same as linear regression)
REFERENCE_SEQUENCE = "DDFSKQLQQS-----"

# Paths
USALIGN_FILE = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/usalign_alignment_pLDDT_0_combined_data.csv"
PLI_DIRECTORY = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/out.AF2_001_11020"
OUTPUT_DIR = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/usalign_enhanced_analysis"
# Which axis to analyze/plot on: 'reference' (default) or 'query'
POSITION_AXIS = 'query'   # set to 'reference' to get the original 10-position view

# =============================================================================
# PLOTTING SETUP
# =============================================================================

def setup_plotting():
    """Configure matplotlib for publication-quality plots"""
    size = 22
    plt.rc('axes', titlesize=size)
    plt.rc('axes', labelsize=size)
    plt.rc('xtick', labelsize=size)
    plt.rc('ytick', labelsize=size)
    plt.rc('legend', fontsize=size-2)
    plt.rc('figure', titlesize=size)
    plt.rc('xtick.major', width=3)
    plt.rc('ytick.major', width=3)
    plt.rc('xtick.major', size=8)
    plt.rc('ytick.major', size=8)
    mpl.rcParams['axes.linewidth'] = 2
    mpl.rcParams['lines.linewidth'] = 3
    mpl.rcParams['lines.markersize'] = 10
    mpl.rcParams['figure.dpi'] = 100
    mpl.rcParams['savefig.dpi'] = 300
    mpl.rcParams['axes.grid'] = True
    mpl.rcParams['grid.alpha'] = 0.3

# =============================================================================
# UTILITY FUNCTIONS (from linear regression script)
# =============================================================================

def parse_plddt_value(plddt_str):
    """Parse pLDDT which might be a float or a string list of floats"""
    if pd.isna(plddt_str):
        return None
    plddt_str = str(plddt_str).strip()
    try:
        return float(plddt_str)
    except ValueError:
        pass
    if plddt_str.startswith('[') and plddt_str.endswith(']'):
        try:
            values_str = plddt_str[1:-1]
            values = [float(x.strip()) for x in values_str.split(',') if x.strip()]
            return np.mean(values) if values else None
        except (ValueError, IndexError):
            pass
    numbers = re.findall(r'-?\d+\.?\d*', plddt_str)
    if numbers:
        try:
            values = [float(x) for x in numbers]
            return np.mean(values)
        except ValueError:
            pass
    return None

VALID_AA_PATTERN = re.compile(r"[ACDEFGHIKLMNPQRSTVWY\-]+")

def _is_valid_seq(s):
    """Check if sequence contains valid amino acids"""
    if pd.isna(s):
        return False
    s = str(s).strip()
    if not s:
        return False
    return bool(VALID_AA_PATTERN.fullmatch(s))

def pick_final_query_seq(row):
    """
    Extract the final aligned query sequence using the same logic as linear regression
    Prioritizes: Final_Query_Peptide > orientation-based > Query_Peptide_Alignment > sequence
    """
    # Try Final_Query_Peptide first
    cand = row.get("Final_Query_Peptide")
    if _is_valid_seq(cand):
        return cand
    
    # Try orientation-based selection
    orient = row.get("Final_Orientation", "")
    if orient == "Original":
        cand = row.get("Query_Peptide_Alignment")
    elif orient == "Flipped":
        cand = row.get("Query_Peptide_Flipped")
    if _is_valid_seq(cand):
        return cand
    
    # Fallback to Query_Peptide_Alignment
    cand = row.get("Query_Peptide_Alignment")
    if _is_valid_seq(cand):
        return cand
    
    # Last resort: sequence column
    cand = row.get("sequence")
    if _is_valid_seq(cand):
        return cand
    
    return None

def parse_alignment_to_position_map(ref_seq, query_seq):
    """
    Parse alignment strings to map query positions to reference positions
    Same logic as linear regression script
    
    Parameters:
    -----------
    ref_seq : str
        Reference peptide alignment (e.g., "DDFSKQLQQS-")
    query_seq : str
        Query peptide alignment (e.g., "-TGKEMQKALS")
        
    Returns:
    --------
    dict : Maps query_position (1-based) to reference_position (1-based) or None if gap
    str : Cleaned query sequence (no gaps)
    """
    ref_seq = ref_seq.strip()
    query_seq = query_seq.strip()
    
    ref_pos = 0
    query_pos = 0
    position_map = {}
    query_sequence_clean = ""
    
    for i in range(len(query_seq)):
        ref_char = ref_seq[i] if i < len(ref_seq) else '-'
        query_char = query_seq[i]
        
        # Increment reference position if not a gap
        if ref_char != '-':
            ref_pos += 1
        
        # Process query character
        if query_char != '-':
            query_pos += 1
            query_sequence_clean += query_char
            
            # Map this query position to reference position (if aligned)
            if ref_char != '-':
                position_map[query_pos] = ref_pos
            else:
                position_map[query_pos] = None  # Query residue not aligned
    
    return position_map, query_sequence_clean

# =============================================================================
# DATA LOADING
# =============================================================================

def load_usalign_data(usalign_file):
    """Load USalign alignment data with same parsing as linear regression"""
    print(f"Loading USalign data from: {usalign_file}")
    
    df = pd.read_csv(usalign_file)
    print(f"Loaded {len(df)} structures with alignment data")
    
    # Extract model name for matching with PLI data
    df['model_clean'] = df['Model'].str.replace('.pdb', '').str.replace('_pLDDT.*', '', regex=True)
    
    # Parse pLDDT
    df['pLDDT_parsed'] = df['pLDDT'].apply(parse_plddt_value)
    
    # Get final aligned sequences
    df['final_query_seq'] = df.apply(pick_final_query_seq, axis=1)
    
    print(f"Successfully parsed {df['pLDDT_parsed'].notna().sum()} pLDDT values")
    print(f"Successfully extracted {df['final_query_seq'].notna().sum()} aligned sequences")
    
    return df

def load_pli_data(pli_directory):
    """Load all PLI Analyzer binding interface CSV files"""
    print(f"\nLoading PLI data from: {pli_directory}")
    
    csv_files = glob(os.path.join(pli_directory, "*_binding_interface.csv"))
    
    if not csv_files:
        print(f"No binding_interface.csv files found")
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
        except Exception as e:
            print(f"  Error loading {csv_file}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"Total PLI contacts loaded: {len(combined_df)}")
        return combined_df
    else:
        return None

# =============================================================================
# RESIDUE PARSING
# =============================================================================

def parse_residue_number(residue_str):
    """Extract residue number from string like '3LYS' -> 3"""
    try:
        return int(''.join(filter(str.isdigit, residue_str)))
    except:
        return None

def parse_residue_aa(residue_str):
    """Extract amino acid from string like '3LYS' -> 'LYS'"""
    try:
        return ''.join(filter(str.isalpha, residue_str))
    except:
        return None

def aa_three_to_one(aa3):
    """Convert three-letter amino acid code to one-letter"""
    conversion = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }
    return conversion.get(aa3, aa3)

# =============================================================================
# DATA INTEGRATION
# =============================================================================

def integrate_usalign_with_pli(usalign_df, pli_df, reference_seq=REFERENCE_SEQUENCE):
    """
    Integrate USalign alignment data with PLI contact data
    Maps each contact to reference peptide positions using alignment
    """
    print("\n" + "="*80)
    print(" INTEGRATING USALIGN WITH PLI DATA ".center(80, "="))
    print("="*80)
    
    print(f"\nReference sequence: {reference_seq}")
    print(f"Reference length: {len(reference_seq)}")
    
    integrated_data = []
    models_matched = 0
    models_with_contacts = 0
    
    # Print some alignment examples
    print("\nAlignment Examples:")
    print("-" * 80)
    
    for idx, row in usalign_df.iterrows():
        model_name = row['model_clean']
        
        # Get PLI contacts for this model
        model_pli = pli_df[pli_df['model'].str.contains(model_name, regex=False, na=False)]
        
        if len(model_pli) == 0:
            continue
        
        models_matched += 1
        
        # Parse alignment using Final orientation
        ref_seq = row.get('Final_Reference_Peptide', row.get('Reference_Peptide', ''))
        query_seq = row.get('Final_Query_Peptide', row.get('final_query_seq', ''))
        
        if not ref_seq or not query_seq:
            continue
        
        # Get position mapping
        position_map, query_clean = parse_alignment_to_position_map(ref_seq, query_seq)
        
        # Print first 5 examples
        if models_matched <= 5:
            print(f"\nModel: {model_name}")
            print(f"  Ref alignment:   {ref_seq}")
            print(f"  Query alignment: {query_seq}")
            print(f"  Query clean:     {query_clean}")
            print(f"  Position map: {position_map}")
            print(f"  Contacts: {len(model_pli)}")
        
        has_contacts = False
        
        # Process each contact
        for _, contact in model_pli.iterrows():
            peptide_res_num = parse_residue_number(contact['residue_2'])
            peptide_aa_3letter = parse_residue_aa(contact['residue_2'])
            peptide_aa = aa_three_to_one(peptide_aa_3letter) if peptide_aa_3letter else None
            
            if peptide_res_num is None:
                continue
            
            # Map to reference position
            ref_position = position_map.get(peptide_res_num, None)
            
            # Get reference amino acid at this position
            ref_aa = reference_seq[ref_position - 1] if (ref_position and ref_position <= len(reference_seq)) else None
            
            integrated_data.append({
                'model': model_name,
                'pLDDT': row.get('pLDDT_parsed'),
                'TM_score': row.get('TM-score'),
                'RMSD': row.get('RMSD'),
                'query_position': peptide_res_num,
                'reference_position': ref_position,
                'query_aa': peptide_aa,
                'reference_aa': ref_aa,
                'query_sequence': query_clean,
                'scfv_residue': contact['residue_1'],
                'peptide_residue': contact['residue_2'],
                'contact_distance': contact['distance'],
                'contact_area': contact['area'],
                'secondary_structure': row.get('secondary_structure', '')
            })
            has_contacts = True
        
        if has_contacts:
            models_with_contacts += 1
    
    integrated_df = pd.DataFrame(integrated_data)
    
    print("\n" + "="*80)
    print(" INTEGRATION SUMMARY ".center(80, "="))
    print("="*80)
    print(f"Total USalign models: {len(usalign_df)}")
    print(f"Models matched with PLI: {models_matched}")
    print(f"Models with mapped contacts: {models_with_contacts}")
    print(f"Total contacts integrated: {len(integrated_df)}")
    print(f"Contacts mapped to reference: {integrated_df['reference_position'].notna().sum()}")
    print(f"Contacts per model (avg): {len(integrated_df)/models_with_contacts:.1f}")
    
    # Reference position coverage
    print("\nReference Position Coverage:")
    for pos in range(1, len(reference_seq) + 1):
        pos_contacts = integrated_df[integrated_df['reference_position'] == pos]
        n_models = pos_contacts['model'].nunique() if len(pos_contacts) > 0 else 0
        print(f"  Position {pos} ({reference_seq[pos-1]}): {len(pos_contacts)} contacts from {n_models} models")
    
    return integrated_df

# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================
def _positions_list(integrated_df, reference_seq, axis='reference'):
    if axis == 'reference':
        return list(range(1, len(reference_seq) + 1))
    # query axis: collect observed query positions from contacts
    poss = sorted(int(p) for p in integrated_df['query_position'].dropna().unique())
    return poss

def analyze_position_specific_contacts(integrated_df, reference_seq=REFERENCE_SEQUENCE, axis='reference'):
    """
    Analyze contacts at each position on the chosen axis.
      - axis='reference': positions 1..len(reference_seq)
      - axis='query'    : positions are observed query positions (can exceed 10)
    """
    print("\n" + "="*80)
    title = f" POSITION-SPECIFIC CONTACT ANALYSIS (axis={axis}) "
    print(title.center(80, "="))
    print("="*80)

    positions = _positions_list(integrated_df, reference_seq, axis=axis)
    position_stats = {}

    for pos in positions:
        if axis == 'reference':
            pos_data = integrated_df[integrated_df['reference_position'] == pos]
            ref_label = reference_seq[pos-1]
        else:  # query
            pos_data = integrated_df[integrated_df['query_position'] == pos]
            # ref label is not fixed on query axis (many mappings or None)
            ref_label = None

        if len(pos_data) == 0:
            position_stats[pos] = {
                'reference_aa': ref_label,
                'n_contacts': 0,
                'n_models': 0,
                'aa_counts': Counter(),
                'mean_pLDDT': 0,
                'std_pLDDT': 0,
                'mean_TM_score': 0,
                'mean_distance': 0,
                'std_distance': 0,
                'mean_area': 0,
                'scfv_residues': {}
            }
            continue

        aa_counts = Counter(pos_data['query_aa'].dropna().values)
        scfv_residues = pos_data['scfv_residue'].value_counts().head(10).to_dict()

        position_stats[pos] = {
            'reference_aa': ref_label,
            'n_contacts': len(pos_data),
            'n_models': pos_data['model'].nunique(),
            'aa_counts': aa_counts,
            'mean_pLDDT': pos_data['pLDDT'].mean(),
            'std_pLDDT': pos_data['pLDDT'].std(),
            'mean_TM_score': pos_data['TM_score'].mean(),
            'mean_distance': pos_data['contact_distance'].mean(),
            'std_distance': pos_data['contact_distance'].std(),
            'mean_area': pos_data['contact_area'].mean(),
            'scfv_residues': scfv_residues
        }

    return position_stats

def create_position_amino_acid_matrix(position_stats, reference_seq=REFERENCE_SEQUENCE, axis='reference'):
    """
    Amino-acid frequency matrix for the chosen axis.
    Rows: AAs observed in query
    Cols: positions (reference 1..N or all observed query positions)
    """
    all_aa = set()
    for stats in position_stats.values():
        all_aa.update(stats['aa_counts'].keys())
    all_aa = sorted(list(all_aa))

    positions = sorted(position_stats.keys())
    matrix = pd.DataFrame(0, index=all_aa, columns=positions)

    for pos in positions:
        for aa, count in position_stats[pos]['aa_counts'].items():
            matrix.loc[aa, pos] = count

    return matrix


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================
def plot_position_contact_statistics(position_stats, output_dir, reference_seq=REFERENCE_SEQUENCE, axis='reference'):
    positions = sorted(position_stats.keys())

    n_contacts   = [position_stats[pos]['n_contacts'] for pos in positions]
    n_models     = [position_stats[pos]['n_models'] for pos in positions]
    mean_pLDDT   = [position_stats[pos]['mean_pLDDT'] for pos in positions]
    mean_TM      = [position_stats[pos]['mean_TM_score'] for pos in positions]
    mean_dist    = [position_stats[pos]['mean_distance'] for pos in positions]
    mean_area    = [position_stats[pos]['mean_area'] for pos in positions]

    fig, axes = plt.subplots(3, 2, figsize=(20, 22))
    fig.suptitle(f'Position-Specific Contact Statistics (axis={axis})', fontsize=28, fontweight='bold')

    def _xtick_labels():
        if axis == 'reference':
            return [f"{pos}\n{reference_seq[pos-1]}" for pos in positions]
        else:
            return [str(pos) for pos in positions]

    # 1
    axes[0, 0].bar(positions, n_contacts, color='steelblue', alpha=0.8, edgecolor='black', linewidth=2)
    axes[0, 0].set_xlabel(f'{axis.capitalize()} Position')
    axes[0, 0].set_ylabel('Total Contact Count')
    axes[0, 0].set_title('Contact Frequency by Position')
    axes[0, 0].set_xticks(positions)
    axes[0, 0].set_xticklabels(_xtick_labels())
    axes[0, 0].grid(True, alpha=0.3)

    # 2
    axes[0, 1].bar(positions, n_models, color='coral', alpha=0.8, edgecolor='black', linewidth=2)
    axes[0, 1].set_xlabel(f'{axis.capitalize()} Position')
    axes[0, 1].set_ylabel('Number of Models')
    axes[0, 1].set_title('Model Coverage by Position')
    axes[0, 1].set_xticks(positions)
    axes[0, 1].set_xticklabels(_xtick_labels())
    axes[0, 1].grid(True, alpha=0.3)

    # 3
    axes[1, 0].bar(positions, mean_pLDDT, color='mediumseagreen', alpha=0.8, edgecolor='black', linewidth=2)
    if any(x > 0 for x in mean_pLDDT):
        axes[1, 0].axhline(y=np.mean([x for x in mean_pLDDT if x > 0]), color='red', linestyle='--', linewidth=3, label='Mean')
        axes[1, 0].legend()
    axes[1, 0].set_xlabel(f'{axis.capitalize()} Position')
    axes[1, 0].set_ylabel('Mean pLDDT')
    axes[1, 0].set_title('Average pLDDT for Models with Contacts')
    axes[1, 0].set_xticks(positions)
    axes[1, 0].set_xticklabels(_xtick_labels())
    axes[1, 0].grid(True, alpha=0.3)

    # 4
    axes[1, 1].bar(positions, mean_TM, color='mediumpurple', alpha=0.8, edgecolor='black', linewidth=2)
    if any(x > 0 for x in mean_TM):
        axes[1, 1].axhline(y=np.mean([x for x in mean_TM if x > 0]), color='red', linestyle='--', linewidth=3, label='Mean')
        axes[1, 1].legend()
    axes[1, 1].set_xlabel(f'{axis.capitalize()} Position')
    axes[1, 1].set_ylabel('Mean TM-score')
    axes[1, 1].set_title('Average TM-score for Models with Contacts')
    axes[1, 1].set_xticks(positions)
    axes[1, 1].set_xticklabels(_xtick_labels())
    axes[1, 1].grid(True, alpha=0.3)

    # 5
    axes[2, 0].bar(positions, mean_dist, color='gold', alpha=0.8, edgecolor='black', linewidth=2)
    if any(x > 0 for x in mean_dist):
        axes[2, 0].axhline(y=np.mean([x for x in mean_dist if x > 0]), color='red', linestyle='--', linewidth=3, label='Mean')
        axes[2, 0].legend()
    axes[2, 0].set_xlabel(f'{axis.capitalize()} Position')
    axes[2, 0].set_ylabel('Mean Contact Distance (Å)')
    axes[2, 0].set_title('Average Contact Distance by Position')
    axes[2, 0].set_xticks(positions)
    axes[2, 0].set_xticklabels(_xtick_labels())
    axes[2, 0].grid(True, alpha=0.3)

    # 6
    axes[2, 1].bar(positions, mean_area, color='lightcoral', alpha=0.8, edgecolor='black', linewidth=2)
    if any(x > 0 for x in mean_area):
        axes[2, 1].axhline(y=np.mean([x for x in mean_area if x > 0]), color='red', linestyle='--', linewidth=3, label='Mean')
        axes[2, 1].legend()
    axes[2, 1].set_xlabel(f'{axis.capitalize()} Position')
    axes[2, 1].set_ylabel('Mean Contact Area')
    axes[2, 1].set_title('Average Contact Area by Position')
    axes[2, 1].set_xticks(positions)
    axes[2, 1].set_xticklabels(_xtick_labels())
    axes[2, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'position_contact_statistics_{axis}.svg'), dpi=300, bbox_inches='tight')
    plt.show()


def plot_position_amino_acid_heatmap(aa_matrix, output_dir, reference_seq=REFERENCE_SEQUENCE, axis='reference'):
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(aa_matrix, cmap='YlOrRd', annot=True, fmt='g',
                cbar_kws={'label': 'Contact Frequency'}, ax=ax,
                square=False, linewidths=0.5, linecolor='gray')

    ax.set_xlabel(f'{axis.capitalize()} Peptide Position', fontsize=20)
    ax.set_ylabel('Amino Acid in Query Peptides', fontsize=20)
    ax.set_title(f'Position-Specific Amino Acid Distribution in Contacts\n(axis={axis})',
                 fontsize=24, fontweight='bold', pad=20)

    if axis == 'reference':
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(np.arange(len(reference_seq)) + 0.5)
        ax2.set_xticklabels(list(reference_seq), fontsize=18, weight='bold', family='monospace')
        ax2.set_xlabel('Reference Sequence', fontsize=20, weight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'position_amino_acid_heatmap_{axis}.svg'), dpi=300, bbox_inches='tight')
    plt.show()


def plot_substitution_preferences(position_stats, aa_matrix, output_dir, reference_seq=REFERENCE_SEQUENCE, axis='reference'):
    if axis != 'reference':
        print("Skipping substitution preference plot on query axis (needs a fixed reference AA per slot).")
        return

    fig, axes = plt.subplots(2, 5, figsize=(30, 12))
    fig.suptitle('Position-Specific Amino Acid Contact Patterns (vs Reference)', fontsize=28, fontweight='bold')

    for pos_idx in range(len(reference_seq)):
        pos = pos_idx + 1
        ax = axes[pos_idx // 5, pos_idx % 5]
        ref_aa = reference_seq[pos_idx]
        stats = position_stats[pos]
        aa_counts = stats['aa_counts']

        if not aa_counts:
            ax.text(0.5, 0.5, 'No contacts', transform=ax.transAxes, ha='center', va='center', fontsize=16)
            ax.set_title(f'Position {pos} (Ref: {ref_aa})', fontsize=18, weight='bold')
            continue

        sorted_aa = sorted(aa_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        if sorted_aa:
            aas, counts = zip(*sorted_aa)
            colors = ['green' if aa == ref_aa else 'steelblue' for aa in aas]
            ax.bar(range(len(aas)), counts, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
            ax.set_xticks(range(len(aas)))
            ax.set_xticklabels(aas, fontsize=14)
            ax.set_ylabel('Contact Count')
            ax.set_title(f'Position {pos} (Ref: {ref_aa})', fontsize=18, weight='bold')
            ax.grid(True, alpha=0.3, axis='y')

            if pos_idx == 0:
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor='green', alpha=0.8, edgecolor='black', label='Reference AA'),
                    Patch(facecolor='steelblue', alpha=0.8, edgecolor='black', label='Substitution')
                ]
                ax.legend(handles=legend_elements, loc='upper right', fontsize=14)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'position_substitution_preferences_reference.svg'), dpi=300, bbox_inches='tight')
    plt.show()


def plot_scfv_contact_patterns(position_stats, output_dir, reference_seq=REFERENCE_SEQUENCE, axis='reference'):
    positions = sorted(position_stats.keys())
    n = len(positions)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 6*nrows))
    axes = np.array(axes).reshape(nrows, ncols)
    fig.suptitle(f'scFv Residues Contacting Each {axis.capitalize()} Position', fontsize=28, fontweight='bold')

    for idx, pos in enumerate(positions):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]

        ref_aa = position_stats[pos]['reference_aa']
        scfv_residues = position_stats[pos]['scfv_residues']

        title = f'Pos {pos}'
        if axis == 'reference' and ref_aa:
            title += f' ({ref_aa})'

        if not scfv_residues:
            ax.text(0.5, 0.5, 'No contacts', transform=ax.transAxes, ha='center', va='center', fontsize=16)
            ax.set_title(title, fontsize=16, weight='bold')
            ax.axis('off')
            continue

        top_scfv = list(scfv_residues.items())[:10]
        residues, counts = zip(*top_scfv)
        short_labels = [r.replace('ASP','D').replace('GLU','E').replace('ARG','R')
                          .replace('LYS','K').replace('TYR','Y').replace('PHE','F')
                          .replace('TRP','W').replace('LEU','L').replace('ILE','I')
                          .replace('VAL','V').replace('MET','M').replace('ALA','A')
                          .replace('GLY','G').replace('PRO','P').replace('SER','S')
                          .replace('THR','T').replace('CYS','C').replace('ASN','N')
                          .replace('GLN','Q').replace('HIS','H') for r in residues]

        ax.barh(range(len(counts)), counts, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_yticks(range(len(counts)))
        ax.set_yticklabels(short_labels, fontsize=10)
        ax.set_xlabel('Contact Count', fontsize=12)
        ax.set_title(title, fontsize=16, weight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')

    # Hide unused subplots
    for j in range(idx+1, nrows*ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'scfv_contact_patterns_by_position_{axis}.svg'), dpi=300, bbox_inches='tight')
    plt.show()


# =============================================================================
# REPORT GENERATION
# =============================================================================

def generate_comprehensive_report(position_stats, integrated_df, output_dir, reference_seq=REFERENCE_SEQUENCE):
    """
    Generate detailed text report
    Style matches linear regression report
    """
    report_file = os.path.join(output_dir, 'position_contact_analysis_report.txt')
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("POSITION-SPECIFIC CONTACT ANALYSIS REPORT\n")
        f.write("Based on USalign Structural Alignment + PLI Contact Data\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Reference Sequence: {reference_seq}\n")
        f.write(f"Total integrated contacts: {len(integrated_df)}\n")
        f.write(f"Unique models: {integrated_df['model'].nunique()}\n\n")
        
        # Overall statistics
        f.write("OVERALL CONTACT STATISTICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Mean contacts per position: {np.mean([s['n_contacts'] for s in position_stats.values()]):.1f}\n")
        f.write(f"Mean models per position: {np.mean([s['n_models'] for s in position_stats.values()]):.1f}\n")
        f.write(f"Mean pLDDT: {integrated_df['pLDDT'].mean():.2f} ± {integrated_df['pLDDT'].std():.2f}\n")
        f.write(f"Mean TM-score: {integrated_df['TM_score'].mean():.3f} ± {integrated_df['TM_score'].std():.3f}\n")
        f.write(f"Mean contact distance: {integrated_df['contact_distance'].mean():.2f} ± {integrated_df['contact_distance'].std():.2f} Å\n\n")
        
        # Position-by-position analysis
        for pos in range(1, len(reference_seq) + 1):
            stats = position_stats[pos]
            ref_aa = reference_seq[pos-1]
            
            f.write("="*80 + "\n")
            f.write(f"POSITION {pos} (Reference: {ref_aa})\n")
            f.write("="*80 + "\n")
            
            f.write(f"Total contacts: {stats['n_contacts']}\n")
            f.write(f"Models with contacts: {stats['n_models']}\n")
            
            if stats['n_contacts'] > 0:
                f.write(f"Mean pLDDT: {stats['mean_pLDDT']:.2f} ± {stats['std_pLDDT']:.2f}\n")
                f.write(f"Mean TM-score: {stats['mean_TM_score']:.3f}\n")
                f.write(f"Mean contact distance: {stats['mean_distance']:.2f} ± {stats['std_distance']:.2f} Å\n")
                f.write(f"Mean contact area: {stats['mean_area']:.2f}\n\n")
                
                # Top amino acids observed
                f.write("Top 10 amino acids observed:\n")
                f.write("-"*80 + "\n")
                sorted_aa = sorted(stats['aa_counts'].items(), key=lambda x: x[1], reverse=True)[:10]
                for aa, count in sorted_aa:
                    pct = (count / stats['n_contacts'] * 100) if stats['n_contacts'] > 0 else 0
                    marker = " (REF)" if aa == ref_aa else ""
                    f.write(f"  {aa}{marker:7s}: {count:4d} contacts ({pct:5.1f}%)\n")
                f.write("\n")
                
                # Top scFv residues
                f.write("Top 10 scFv residues making contact:\n")
                f.write("-"*80 + "\n")
                for scfv_res, count in list(stats['scfv_residues'].items())[:10]:
                    pct = (count / stats['n_contacts'] * 100) if stats['n_contacts'] > 0 else 0
                    f.write(f"  {scfv_res:20s}: {count:4d} contacts ({pct:5.1f}%)\n")
            else:
                f.write("No contacts observed at this position.\n")
            
            f.write("\n")
        
        # Summary
        f.write("="*80 + "\n")
        f.write("SUMMARY\n")
        f.write("="*80 + "\n")
        
        # Most contacted positions
        sorted_by_contacts = sorted(position_stats.items(), 
                                   key=lambda x: x[1]['n_contacts'], reverse=True)
        
        f.write("\nMost contacted positions:\n")
        for pos, stats in sorted_by_contacts[:5]:
            f.write(f"  Position {pos} ({reference_seq[pos-1]}): {stats['n_contacts']} contacts from {stats['n_models']} models\n")
        
        f.write("\nLeast contacted positions:\n")
        for pos, stats in sorted_by_contacts[-5:]:
            f.write(f"  Position {pos} ({reference_seq[pos-1]}): {stats['n_contacts']} contacts from {stats['n_models']} models\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    print(f"\nComprehensive report saved to: {report_file}")

# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    """Main analysis pipeline"""
    
    # Setup
    setup_plotting()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print(" PLI POSITION-SPECIFIC ANALYSIS WITH USALIGN ".center(80, "="))
    print("="*80)
    print(f"\nReference sequence: {REFERENCE_SEQUENCE}")
    print(f"Using same alignment methodology as linear regression script")
    
    # Step 1: Load data
    print("\n" + "="*80)
    print(" STEP 1: LOADING DATA ".center(80, "="))
    print("="*80)
    
    usalign_df = load_usalign_data(USALIGN_FILE)
    pli_df = load_pli_data(PLI_DIRECTORY)
    
    if pli_df is None:
        print("ERROR: Failed to load PLI data. Exiting.")
        return
    
    # Step 2: Integrate data
    print("\n" + "="*80)
    print(" STEP 2: INTEGRATING DATA ".center(80, "="))
    print("="*80)
    
    integrated_df = integrate_usalign_with_pli(usalign_df, pli_df, REFERENCE_SEQUENCE)
    
    # Save integrated data
    integrated_file = os.path.join(OUTPUT_DIR, 'integrated_usalign_pli_data.csv')
    integrated_df.to_csv(integrated_file, index=False)
    print(f"\nSaved integrated data to: {integrated_file}")
    
    # Step 3: Analyze position-specific contacts
    print("\n" + "="*80)
    print(" STEP 3: ANALYZING POSITION-SPECIFIC CONTACTS ".center(80, "="))
    print("="*80)

    position_stats = analyze_position_specific_contacts(integrated_df, REFERENCE_SEQUENCE, axis=POSITION_AXIS)
    aa_matrix = create_position_amino_acid_matrix(position_stats, REFERENCE_SEQUENCE, axis=POSITION_AXIS)

    # Save matrices
    aa_matrix.to_csv(os.path.join(OUTPUT_DIR, f'position_amino_acid_matrix_{POSITION_AXIS}.csv'))

    # Step 4: Generate visualizations
    print("\n" + "="*80)
    print(" STEP 4: GENERATING VISUALIZATIONS ".center(80, "="))
    print("="*80)
        
    print("  1. Position contact statistics...")
    plot_position_contact_statistics(position_stats, OUTPUT_DIR, REFERENCE_SEQUENCE, axis=POSITION_AXIS)

    print("  2. Amino acid heatmap...")
    plot_position_amino_acid_heatmap(aa_matrix, OUTPUT_DIR, REFERENCE_SEQUENCE, axis=POSITION_AXIS)

    print("  3. Substitution preferences...")
    plot_substitution_preferences(position_stats, aa_matrix, OUTPUT_DIR, REFERENCE_SEQUENCE, axis=POSITION_AXIS)

    print("  4. scFv contact patterns...")
    plot_scfv_contact_patterns(position_stats, OUTPUT_DIR, REFERENCE_SEQUENCE, axis=POSITION_AXIS)

    
    # Step 5: Generate report
    print("\n" + "="*80)
    print(" STEP 5: GENERATING REPORT ".center(80, "="))
    print("="*80)
    
    generate_comprehensive_report(position_stats, integrated_df, OUTPUT_DIR, REFERENCE_SEQUENCE)
    
    # Final summary
    print("\n" + "="*80)
    print(" ANALYSIS COMPLETE ".center(80, "="))
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  - position_contact_statistics.svg")
    print("  - position_amino_acid_heatmap.svg")
    print("  - position_substitution_preferences.svg")
    print("  - scfv_contact_patterns_by_position.svg")
    print("  - position_contact_analysis_report.txt")
    print("  - integrated_usalign_pli_data.csv")
    print("  - position_amino_acid_matrix.csv")
    
    return {
        'integrated_df': integrated_df,
        'position_stats': position_stats,
        'aa_matrix': aa_matrix
    }

if __name__ == "__main__":
    results = main()
#%%





#%%
#!/usr/bin/env python3
"""
Position-Specific Residue Analysis Using USalign Alignment Data
Combines structural alignment information with PLI contact data to analyze
residue preferences and interactions at each position of the reference peptide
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

def load_usalign_data(usalign_file):
    """Load USalign alignment data"""
    print(f"Loading USalign data from: {usalign_file}")
    
    df = pd.read_csv(usalign_file)
    print(f"Loaded {len(df)} structures with alignment data")
    
    # Extract model name for matching with PLI data
    df['model_clean'] = df['Model'].str.replace('.pdb', '').str.replace('_pLDDT.*', '', regex=True)
    
    return df

def parse_alignment(ref_seq, query_seq):
    """
    Parse alignment strings to map query positions to reference positions
    
    Parameters:
    -----------
    ref_seq : str
        Reference peptide alignment (e.g., "DDFSKQLQQS-")
    query_seq : str
        Query peptide alignment (e.g., "-TGKEMQKALS")
        
    Returns:
    --------
    dict : Maps query_position (1-10) to reference_position (1-10) or None if gap
    str : Cleaned query sequence (no gaps)
    """
    # Remove leading/trailing dashes for position mapping
    ref_seq = ref_seq.strip()
    query_seq = query_seq.strip()
    
    # Build position mapping
    ref_pos = 0
    query_pos = 0
    position_map = {}
    query_sequence_clean = ""
    
    for i in range(len(query_seq)):
        ref_char = ref_seq[i] if i < len(ref_seq) else '-'
        query_char = query_seq[i]
        
        # Increment reference position if not a gap
        if ref_char != '-':
            ref_pos += 1
        
        # Process query character
        if query_char != '-':
            query_pos += 1
            query_sequence_clean += query_char
            
            # Map this query position to reference position (if aligned)
            if ref_char != '-':
                position_map[query_pos] = ref_pos
            else:
                position_map[query_pos] = None  # Query residue not aligned to reference
    
    return position_map, query_sequence_clean

def load_pli_data(pli_directory):
    """Load all PLI Analyzer binding interface CSV files"""
    print(f"\nLoading PLI data from: {pli_directory}")
    
    csv_files = glob(os.path.join(pli_directory, "*_binding_interface.csv"))
    
    if not csv_files:
        print(f"No binding_interface.csv files found")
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
        except Exception as e:
            print(f"  Error loading {csv_file}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"Total PLI contacts loaded: {len(combined_df)}")
        return combined_df
    else:
        return None

def parse_residue_number(residue_str):
    """Extract residue number from string like '3LYS' -> 3"""
    try:
        return int(''.join(filter(str.isdigit, residue_str)))
    except:
        return None

def parse_residue_aa(residue_str):
    """Extract amino acid from string like '3LYS' -> 'LYS'"""
    try:
        return ''.join(filter(str.isalpha, residue_str))
    except:
        return None

def integrate_usalign_with_pli(usalign_df, pli_df):
    """
    Integrate USalign alignment data with PLI contact data
    Maps each contact to reference peptide positions
    """
    print("\nIntegrating USalign alignments with PLI contacts...")
    
    integrated_data = []
    models_matched = 0
    
    for idx, row in usalign_df.iterrows():
        model_name = row['model_clean']
        
        # Get PLI contacts for this model
        model_pli = pli_df[pli_df['model'].str.contains(model_name, regex=False, na=False)]
        
        if len(model_pli) == 0:
            continue
        
        models_matched += 1
        
        # Parse alignment - use Final orientation
        ref_seq = row['Final_Reference_Peptide']
        query_seq = row['Final_Query_Peptide']
        
        # Get position mapping
        position_map, query_clean = parse_alignment(ref_seq, query_seq)
        
        # Process each contact
        for _, contact in model_pli.iterrows():
            peptide_res_num = parse_residue_number(contact['residue_2'])
            peptide_aa = parse_residue_aa(contact['residue_2'])
            
            if peptide_res_num is None:
                continue
            
            # Map to reference position
            ref_position = position_map.get(peptide_res_num, None)
            
            integrated_data.append({
                'model': model_name,
                'pLDDT': row['pLDDT'],
                'TM_score': row['TM-score'],
                'RMSD': row['RMSD'],
                'query_position': peptide_res_num,
                'reference_position': ref_position,
                'query_aa': peptide_aa,
                'query_sequence': query_clean,
                'scfv_residue': contact['residue_1'],
                'peptide_residue': contact['residue_2'],
                'contact_distance': contact['distance'],
                'contact_area': contact['area'],
                'secondary_structure': row['secondary_structure']
            })
    
    integrated_df = pd.DataFrame(integrated_data)
    print(f"Integrated {models_matched} models with {len(integrated_df)} contacts")
    print(f"Contacts mapped to reference positions: {integrated_df['reference_position'].notna().sum()}")
    
    return integrated_df

def analyze_position_specific_amino_acids(integrated_df):
    """
    Analyze amino acid preferences at each reference position
    """
    print("\nAnalyzing position-specific amino acid preferences...")
    
    # Reference sequence (from the alignment - typically DDFSKQLQQS)
    reference_seq = "DDFSKQLQQS"
    
    # For each reference position, count amino acids
    position_aa_counts = {}
    
    for pos in range(1, 11):  # Positions 1-10
        pos_data = integrated_df[integrated_df['reference_position'] == pos]
        aa_counts = Counter(pos_data['query_aa'].values)
        
        position_aa_counts[pos] = {
            'reference_aa': reference_seq[pos-1] if pos <= len(reference_seq) else 'X',
            'aa_counts': aa_counts,
            'n_contacts': len(pos_data),
            'n_models': pos_data['model'].nunique(),
            'mean_pLDDT': pos_data['pLDDT'].mean() if len(pos_data) > 0 else 0,
            'mean_TM_score': pos_data['TM_score'].mean() if len(pos_data) > 0 else 0,
            'mean_distance': pos_data['contact_distance'].mean() if len(pos_data) > 0 else 0,
            'mean_area': pos_data['contact_area'].mean() if len(pos_data) > 0 else 0
        }
    
    return position_aa_counts

def create_position_amino_acid_matrix(position_aa_counts):
    """
    Create a matrix showing amino acid frequency at each position
    """
    # Get all amino acids present
    all_aa = set()
    for pos_data in position_aa_counts.values():
        all_aa.update(pos_data['aa_counts'].keys())
    
    # Remove None if present
    all_aa.discard(None)
    all_aa = sorted(list(all_aa))
    
    # Create matrix
    positions = sorted(position_aa_counts.keys())
    matrix = pd.DataFrame(0, index=all_aa, columns=positions)
    
    for pos, pos_data in position_aa_counts.items():
        for aa, count in pos_data['aa_counts'].items():
            if aa is not None and aa in all_aa:
                matrix.loc[aa, pos] = count
    
    return matrix

def plot_position_amino_acid_heatmap(aa_matrix, position_aa_counts, output_dir):
    """
    Plot heatmap showing amino acid preferences at each reference position
    """
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Create heatmap
    sns.heatmap(aa_matrix, cmap='YlOrRd', annot=True, fmt='g', 
                cbar_kws={'label': 'Contact Frequency'}, ax=ax,
                square=False, linewidths=0.5, linecolor='gray')
    
    ax.set_xlabel('Reference Peptide Position', fontsize=20)
    ax.set_ylabel('Amino Acid in Query Peptides', fontsize=20)
    ax.set_title('Position-Specific Amino Acid Preferences in Contacts', 
                fontsize=24, fontweight='bold', pad=20)
    
    # Add reference sequence on top
    reference_seq = "DDFSKQLQQS"
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(np.arange(len(reference_seq)) + 0.5)
    ax2.set_xticklabels(list(reference_seq), fontsize=16, weight='bold')
    ax2.set_xlabel('Reference Sequence', fontsize=18, weight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'position_specific_aa_heatmap.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_position_statistics(position_aa_counts, output_dir):
    """
    Plot statistics for each reference position
    """
    positions = sorted(position_aa_counts.keys())
    reference_seq = "DDFSKQLQQS"
    
    # Prepare data
    n_contacts = [position_aa_counts[pos]['n_contacts'] for pos in positions]
    n_models = [position_aa_counts[pos]['n_models'] for pos in positions]
    mean_pLDDT = [position_aa_counts[pos]['mean_pLDDT'] for pos in positions]
    mean_TM = [position_aa_counts[pos]['mean_TM_score'] for pos in positions]
    mean_distance = [position_aa_counts[pos]['mean_distance'] for pos in positions]
    mean_area = [position_aa_counts[pos]['mean_area'] for pos in positions]
    
    fig, axes = plt.subplots(3, 2, figsize=(20, 18))
    fig.suptitle('Position-Specific Contact Statistics (Aligned to Reference)', 
                fontsize=28, fontweight='bold')
    
    # 1. Number of contacts per position
    axes[0, 0].bar(positions, n_contacts, color='steelblue', alpha=0.8, edgecolor='black')
    axes[0, 0].set_xlabel('Reference Position')
    axes[0, 0].set_ylabel('Total Contacts')
    axes[0, 0].set_title('Contact Frequency by Reference Position')
    axes[0, 0].set_xticks(positions)
    axes[0, 0].set_xticklabels([f"{pos}\n{reference_seq[pos-1]}" for pos in positions])
    
    # 2. Number of models with contacts
    axes[0, 1].bar(positions, n_models, color='coral', alpha=0.8, edgecolor='black')
    axes[0, 1].set_xlabel('Reference Position')
    axes[0, 1].set_ylabel('Number of Models')
    axes[0, 1].set_title('Prevalence of Contacts Across Models')
    axes[0, 1].set_xticks(positions)
    axes[0, 1].set_xticklabels([f"{pos}\n{reference_seq[pos-1]}" for pos in positions])
    
    # 3. Mean pLDDT by position
    axes[1, 0].bar(positions, mean_pLDDT, color='mediumseagreen', alpha=0.8, edgecolor='black')
    axes[1, 0].set_xlabel('Reference Position')
    axes[1, 0].set_ylabel('Mean pLDDT')
    axes[1, 0].set_title('Average pLDDT for Models with Contacts at Position')
    axes[1, 0].set_xticks(positions)
    axes[1, 0].set_xticklabels([f"{pos}\n{reference_seq[pos-1]}" for pos in positions])
    axes[1, 0].axhline(y=np.mean(mean_pLDDT), color='red', linestyle='--', linewidth=2)
    
    # 4. Mean TM-score by position
    axes[1, 1].bar(positions, mean_TM, color='mediumpurple', alpha=0.8, edgecolor='black')
    axes[1, 1].set_xlabel('Reference Position')
    axes[1, 1].set_ylabel('Mean TM-score')
    axes[1, 1].set_title('Average TM-score for Models with Contacts at Position')
    axes[1, 1].set_xticks(positions)
    axes[1, 1].set_xticklabels([f"{pos}\n{reference_seq[pos-1]}" for pos in positions])
    axes[1, 1].axhline(y=np.mean(mean_TM), color='red', linestyle='--', linewidth=2)
    
    # 5. Mean contact distance
    axes[2, 0].bar(positions, mean_distance, color='gold', alpha=0.8, edgecolor='black')
    axes[2, 0].set_xlabel('Reference Position')
    axes[2, 0].set_ylabel('Mean Contact Distance (Å)')
    axes[2, 0].set_title('Average Contact Distance by Position')
    axes[2, 0].set_xticks(positions)
    axes[2, 0].set_xticklabels([f"{pos}\n{reference_seq[pos-1]}" for pos in positions])
    axes[2, 0].axhline(y=np.mean(mean_distance), color='red', linestyle='--', linewidth=2)
    
    # 6. Mean contact area
    axes[2, 1].bar(positions, mean_area, color='lightcoral', alpha=0.8, edgecolor='black')
    axes[2, 1].set_xlabel('Reference Position')
    axes[2, 1].set_ylabel('Mean Contact Area')
    axes[2, 1].set_title('Average Contact Area by Position')
    axes[2, 1].set_xticks(positions)
    axes[2, 1].set_xticklabels([f"{pos}\n{reference_seq[pos-1]}" for pos in positions])
    axes[2, 1].axhline(y=np.mean(mean_area), color='red', linestyle='--', linewidth=2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'position_specific_statistics.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_substitution_analysis(position_aa_counts, aa_matrix, output_dir):
    """
    Analyze which substitutions from reference are most successful
    """
    reference_seq = "DDFSKQLQQS"
    
    fig, axes = plt.subplots(2, 5, figsize=(30, 12))
    fig.suptitle('Position-Specific Substitution Analysis (vs Reference)', 
                fontsize=28, fontweight='bold')
    
    for pos_idx, pos in enumerate(range(1, 11)):
        ax = axes[pos_idx // 5, pos_idx % 5]
        
        ref_aa = reference_seq[pos-1]
        pos_data = position_aa_counts[pos]
        aa_counts = pos_data['aa_counts']
        
        # Sort by frequency
        sorted_aa = sorted(aa_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        
        if sorted_aa:
            aas, counts = zip(*sorted_aa)
            colors = ['green' if aa == ref_aa else 'steelblue' for aa in aas]
            
            ax.bar(range(len(aas)), counts, color=colors, alpha=0.8, edgecolor='black')
            ax.set_xticks(range(len(aas)))
            ax.set_xticklabels(aas, fontsize=12)
            ax.set_ylabel('Contact Count')
            ax.set_title(f'Position {pos} (Ref: {ref_aa})', fontsize=18, weight='bold')
            
            # Add legend for first plot
            if pos_idx == 0:
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor='green', alpha=0.8, label='Reference AA'),
                    Patch(facecolor='steelblue', alpha=0.8, label='Substitution')
                ]
                ax.legend(handles=legend_elements, loc='upper right')
        else:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=16)
            ax.set_title(f'Position {pos} (Ref: {ref_aa})', fontsize=18, weight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'position_substitution_analysis.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def analyze_position_enrichment(position_aa_counts, aa_matrix):
    """
    Calculate enrichment scores for each amino acid at each position
    Enrichment = (observed frequency) / (expected frequency from all positions)
    """
    # Calculate overall amino acid frequencies
    total_counts = aa_matrix.sum(axis=1)
    total_sum = total_counts.sum()
    expected_freq = total_counts / total_sum
    
    # Calculate enrichment for each position
    enrichment_matrix = pd.DataFrame(0.0, index=aa_matrix.index, columns=aa_matrix.columns)
    
    for pos in aa_matrix.columns:
        pos_total = aa_matrix[pos].sum()
        if pos_total > 0:
            observed_freq = aa_matrix[pos] / pos_total
            enrichment = observed_freq / expected_freq
            enrichment_matrix[pos] = enrichment.fillna(0)
    
    return enrichment_matrix

def plot_enrichment_heatmap(enrichment_matrix, output_dir):
    """
    Plot enrichment heatmap showing which amino acids are enriched at each position
    """
    reference_seq = "DDFSKQLQQS"
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Use log scale for better visualization, cap at 10x enrichment
    plot_matrix = np.log2(enrichment_matrix + 0.01)  # Add pseudocount to avoid log(0)
    plot_matrix = plot_matrix.clip(-3, 3)  # Cap at 8x depletion to 8x enrichment
    
    # Create heatmap
    sns.heatmap(plot_matrix, cmap='RdBu_r', center=0, annot=False, 
                cbar_kws={'label': 'log₂(Enrichment)'}, ax=ax,
                square=False, linewidths=0.5, linecolor='gray',
                vmin=-3, vmax=3)
    
    ax.set_xlabel('Reference Peptide Position', fontsize=20)
    ax.set_ylabel('Amino Acid', fontsize=20)
    ax.set_title('Position-Specific Amino Acid Enrichment\n(Blue=Depleted, Red=Enriched)', 
                fontsize=24, fontweight='bold', pad=20)
    
    # Add reference sequence on top
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(np.arange(len(reference_seq)) + 0.5)
    ax2.set_xticklabels(list(reference_seq), fontsize=16, weight='bold', family='monospace')
    ax2.set_xlabel('Reference Sequence', fontsize=18, weight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'position_enrichment_heatmap.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def analyze_secondary_structure_by_position(integrated_df, output_dir):
    """
    Analyze secondary structure preferences at each position
    """
    print("\nAnalyzing secondary structure by position...")
    
    # Parse secondary structure at each position
    position_ss_counts = {}
    
    for pos in range(1, 11):
        pos_data = integrated_df[integrated_df['reference_position'] == pos]
        
        # Extract secondary structure at this position
        ss_counts = Counter()
        for _, row in pos_data.iterrows():
            ss_str = row['secondary_structure']
            query_pos = row['query_position']
            
            if pd.notna(ss_str) and query_pos <= len(ss_str):
                ss_char = ss_str[query_pos - 1]
                ss_counts[ss_char] += 1
        
        position_ss_counts[pos] = ss_counts
    
    # Create plot
    reference_seq = "DDFSKQLQQS"
    positions = sorted(position_ss_counts.keys())
    
    # Count secondary structure types
    ss_types = ['-', 'H', 'E']  # Coil, Helix, Sheet
    ss_labels = ['Coil', 'Helix', 'Sheet']
    
    data = {ss_type: [] for ss_type in ss_types}
    
    for pos in positions:
        total = sum(position_ss_counts[pos].values())
        for ss_type in ss_types:
            count = position_ss_counts[pos].get(ss_type, 0)
            percentage = (count / total * 100) if total > 0 else 0
            data[ss_type].append(percentage)
    
    # Create stacked bar plot
    fig, ax = plt.subplots(figsize=(16, 10))
    
    x = np.arange(len(positions))
    width = 0.8
    bottom = np.zeros(len(positions))
    
    colors = ['lightgray', 'coral', 'steelblue']
    
    for ss_type, label, color in zip(ss_types, ss_labels, colors):
        ax.bar(x, data[ss_type], width, label=label, bottom=bottom, 
               color=color, alpha=0.8, edgecolor='black')
        bottom += data[ss_type]
    
    ax.set_xlabel('Reference Position', fontsize=20)
    ax.set_ylabel('Percentage (%)', fontsize=20)
    ax.set_title('Secondary Structure Distribution by Reference Position', 
                fontsize=24, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{pos}\n{reference_seq[pos-1]}" for pos in positions], fontsize=16)
    ax.legend(fontsize=18, loc='upper right')
    ax.set_ylim([0, 100])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'secondary_structure_by_position.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()

def generate_position_analysis_report(position_aa_counts, enrichment_matrix, output_dir):
    """
    Generate comprehensive text report of position-specific analysis
    """
    reference_seq = "DDFSKQLQQS"
    report_file = os.path.join(output_dir, 'position_specific_analysis_report.txt')
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("POSITION-SPECIFIC RESIDUE ANALYSIS REPORT\n")
        f.write("Based on USalign Structural Alignment\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Reference Sequence: {reference_seq}\n\n")
        
        for pos in range(1, 11):
            pos_data = position_aa_counts[pos]
            ref_aa = reference_seq[pos-1]
            
            f.write("="*80 + "\n")
            f.write(f"POSITION {pos} (Reference: {ref_aa})\n")
            f.write("="*80 + "\n")
            
            f.write(f"Total contacts: {pos_data['n_contacts']}\n")
            f.write(f"Models with contacts: {pos_data['n_models']}\n")
            f.write(f"Mean pLDDT: {pos_data['mean_pLDDT']:.2f}\n")
            f.write(f"Mean TM-score: {pos_data['mean_TM_score']:.3f}\n")
            f.write(f"Mean contact distance: {pos_data['mean_distance']:.2f} Å\n")
            f.write(f"Mean contact area: {pos_data['mean_area']:.2f}\n\n")
            
            # Top substitutions
            f.write("Top 10 amino acids observed:\n")
            f.write("-"*80 + "\n")
            sorted_aa = sorted(pos_data['aa_counts'].items(), 
                             key=lambda x: x[1], reverse=True)[:10]
            
            for aa, count in sorted_aa:
                if aa is None:
                    continue
                pct = (count / pos_data['n_contacts'] * 100) if pos_data['n_contacts'] > 0 else 0
                enrichment = enrichment_matrix.loc[aa, pos] if aa in enrichment_matrix.index else 0
                
                marker = " (REF)" if aa == ref_aa else ""
                f.write(f"  {aa:3s}{marker:7s}: {count:4d} contacts ({pct:5.1f}%), "
                       f"enrichment: {enrichment:.2f}x\n")
            
            f.write("\n")
        
        # Summary
        f.write("="*80 + "\n")
        f.write("SUMMARY\n")
        f.write("="*80 + "\n")
        
        # Most conserved positions
        conservation_scores = {}
        for pos in range(1, 11):
            ref_aa = reference_seq[pos-1]
            pos_data = position_aa_counts[pos]
            ref_count = pos_data['aa_counts'].get(ref_aa, 0)
            total = pos_data['n_contacts']
            conservation = (ref_count / total * 100) if total > 0 else 0
            conservation_scores[pos] = conservation
        
        sorted_conservation = sorted(conservation_scores.items(), 
                                    key=lambda x: x[1], reverse=True)
        
        f.write("\nMost conserved positions (reference AA most common):\n")
        for pos, score in sorted_conservation[:5]:
            f.write(f"  Position {pos} ({reference_seq[pos-1]}): {score:.1f}% conservation\n")
        
        f.write("\nMost variable positions (diverse substitutions):\n")
        for pos, score in sorted_conservation[-5:]:
            f.write(f"  Position {pos} ({reference_seq[pos-1]}): {score:.1f}% conservation\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    print(f"\nPosition-specific analysis report saved to: {report_file}")

def main():
    """Main execution function"""
    
    # Set plotting style
    set_plot_style()
    
    # Configuration
    USALIGN_FILE = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/usalign_alignment_pLDDT_0_combined_data.csv"
    PLI_DIRECTORY = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/out.AF2_001_11020"
    OUTPUT_DIR = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/usalign_position_analysis"
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("POSITION-SPECIFIC RESIDUE ANALYSIS USING USALIGN ALIGNMENT")
    print("="*80)
    
    # Load data
    usalign_df = load_usalign_data(USALIGN_FILE)
    pli_df = load_pli_data(PLI_DIRECTORY)
    
    if pli_df is None:
        print("Failed to load PLI data. Exiting.")
        return
    
    # Integrate data
    integrated_df = integrate_usalign_with_pli(usalign_df, pli_df)
    
    # Save integrated data
    integrated_df.to_csv(os.path.join(OUTPUT_DIR, 'integrated_usalign_pli_data.csv'), 
                        index=False)
    print(f"\nSaved integrated data to: integrated_usalign_pli_data.csv")
    
    # Analyze position-specific amino acids
    position_aa_counts = analyze_position_specific_amino_acids(integrated_df)
    
    # Create amino acid matrix
    aa_matrix = create_position_amino_acid_matrix(position_aa_counts)
    aa_matrix.to_csv(os.path.join(OUTPUT_DIR, 'position_amino_acid_matrix.csv'))
    
    # Calculate enrichment
    enrichment_matrix = analyze_position_enrichment(position_aa_counts, aa_matrix)
    enrichment_matrix.to_csv(os.path.join(OUTPUT_DIR, 'position_enrichment_matrix.csv'))
    
    print("\nGenerating visualizations...")
    
    # Generate all plots
    print("  1. Position-specific amino acid heatmap...")
    plot_position_amino_acid_heatmap(aa_matrix, position_aa_counts, OUTPUT_DIR)
    
    print("  2. Position-specific statistics...")
    plot_position_statistics(position_aa_counts, OUTPUT_DIR)
    
    print("  3. Substitution analysis...")
    plot_substitution_analysis(position_aa_counts, aa_matrix, OUTPUT_DIR)
    
    print("  4. Enrichment heatmap...")
    plot_enrichment_heatmap(enrichment_matrix, OUTPUT_DIR)
    
    print("  5. Secondary structure by position...")
    analyze_secondary_structure_by_position(integrated_df, OUTPUT_DIR)
    
    # Generate report
    print("\nGenerating comprehensive report...")
    generate_position_analysis_report(position_aa_counts, enrichment_matrix, OUTPUT_DIR)
    
    print("\n" + "="*80)
    print("POSITION-SPECIFIC ANALYSIS COMPLETE!")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("="*80)
    
    print("\nGenerated files:")
    print("  - position_specific_aa_heatmap.svg")
    print("  - position_specific_statistics.svg")
    print("  - position_substitution_analysis.svg")
    print("  - position_enrichment_heatmap.svg")
    print("  - secondary_structure_by_position.svg")
    print("  - position_specific_analysis_report.txt")
    print("  - integrated_usalign_pli_data.csv")
    print("  - position_amino_acid_matrix.csv")
    print("  - position_enrichment_matrix.csv")

if __name__ == "__main__":
    main()
#%%