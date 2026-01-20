#%%
from Bio.PDB import PDBParser
import os
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist

# Configuration
pdb_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_plddt_90_all_aligned'
BLOCK_SIZE = 1.5  # Angstroms
INTERACTION_CUTOFF = 4.0  # Angstroms for side chain interactions

print("=== PROTEIN-PEPTIDE INTERACTION ANALYSIS ===")
print(f"Block size: {BLOCK_SIZE} Å")
print(f"Interaction cutoff: {INTERACTION_CUTOFF} Å")

# Load structures
parser = PDBParser(QUIET=True)
pdb_files = [f for f in os.listdir(pdb_folder) if f.endswith('.pdb')]
structures = {}

print(f"Loading {len(pdb_files)} PDB files...")
for pdb_file in pdb_files:
    try:
        structure = parser.get_structure(
            pdb_file.split('.')[0], 
            os.path.join(pdb_folder, pdb_file)
        )
        structures[pdb_file] = structure
    except Exception as e:
        print(f"Warning: Could not load {pdb_file}: {e}")

print(f"Successfully loaded {len(structures)} structures")

#%% IMPROVED MESHING FUNCTION
def create_unified_mesh(structures, block_size=1.5):
    """
    Create a unified mesh that encompasses all scFv structures
    to ensure consistent block indexing across all PDBs
    """
    all_coords = []
    
    # Collect coordinates from all Chain A (scFv) structures
    for pdb_file, structure in structures.items():
        try:
            chain_a = structure[0]['A']
            for residue in chain_a:
                for atom in residue:
                    all_coords.append(atom.get_coord())
        except KeyError:
            print(f"Warning: Chain A not found in {pdb_file}")
            continue
    
    if not all_coords:
        raise ValueError("No coordinates found in any structure")
    
    all_coords = np.array(all_coords)
    
    # Calculate global boundaries with small padding
    padding = block_size * 0.1
    min_corner = all_coords.min(axis=0) - padding
    max_corner = all_coords.max(axis=0) + padding
    
    grid_dims = np.ceil((max_corner - min_corner) / block_size).astype(int)
    
    print(f"Unified mesh created:")
    print(f"  Min corner: {min_corner}")
    print(f"  Max corner: {max_corner}")
    print(f"  Grid dimensions: {grid_dims}")
    print(f"  Total blocks: {np.prod(grid_dims)}")
    
    return min_corner, grid_dims, block_size

def get_block_index(coord, min_corner, block_size):
    """Convert coordinate to block index"""
    index = ((coord - min_corner) / block_size).astype(int)
    return tuple(index)

#%% ENHANCED INTERACTION ANALYSIS
def analyze_peptide_interactions(structures, min_corner, block_size, interaction_cutoff=4.0):
    """
    Analyze peptide side chain interactions with scFv blocks
    """
    interactions = {}
    detailed_interactions = []
    
    for pdb_file, structure in structures.items():
        try:
            model = structure[0]
            chain_a = model['A']  # scFv
            chain_b = model['B']  # Peptide
            
            interactions[pdb_file] = []
            
            # For each peptide residue
            for peptide_residue in chain_b:
                peptide_res_id = peptide_residue.get_id()
                peptide_aa = peptide_residue.get_resname()
                
                # Get side chain atoms (exclude backbone)
                side_chain_atoms = [
                    atom for atom in peptide_residue 
                    if atom.get_id() not in ['N', 'CA', 'C', 'O']
                ]
                
                if not side_chain_atoms:
                    continue
                
                # Calculate side chain centroid
                sc_coords = np.array([atom.get_coord() for atom in side_chain_atoms])
                centroid = sc_coords.mean(axis=0)
                block_index = get_block_index(centroid, min_corner, block_size)
                
                # Find interacting scFv residues within cutoff distance
                interacting_scfv = []
                for scfv_residue in chain_a:
                    scfv_atoms = [atom for atom in scfv_residue]
                    if not scfv_atoms:
                        continue
                    
                    scfv_coords = np.array([atom.get_coord() for atom in scfv_atoms])
                    
                    # Calculate minimum distance between peptide side chain and scFv residue
                    distances = cdist(sc_coords, scfv_coords)
                    min_distance = distances.min()
                    
                    if min_distance <= interaction_cutoff:
                        scfv_res_id = scfv_residue.get_id()
                        scfv_aa = scfv_residue.get_resname()
                        interacting_scfv.append({
                            'scfv_residue_id': scfv_res_id,
                            'scfv_aa': scfv_aa,
                            'scfv_number': scfv_res_id[1],
                            'scfv_full': f"{scfv_aa}{scfv_res_id[1]}",
                            'min_distance': min_distance
                        })
                
                # Store interaction data
                interaction_data = {
                    'peptide_residue_id': peptide_res_id,
                    'peptide_aa': peptide_aa,
                    'peptide_position': peptide_res_id[1],
                    'peptide_full': f"{peptide_aa}{peptide_res_id[1]}",
                    'block_index': block_index,
                    'centroid': centroid,
                    'interacting_scfv': interacting_scfv
                }
                
                interactions[pdb_file].append(interaction_data)
                
                # Add to detailed interactions for analysis
                for scfv_info in interacting_scfv:
                    detailed_interactions.append({
                        'pdb_file': pdb_file,
                        'peptide_aa': peptide_aa,
                        'peptide_position': peptide_res_id[1],
                        'peptide_full': f"{peptide_aa}{peptide_res_id[1]}",
                        'block_x': block_index[0],
                        'block_y': block_index[1],
                        'block_z': block_index[2],
                        'block_index': str(block_index),
                        'scfv_aa': scfv_info['scfv_aa'],
                        'scfv_position': scfv_info['scfv_number'],
                        'scfv_full': scfv_info['scfv_full'],
                        'distance': scfv_info['min_distance']
                    })
        
        except KeyError as e:
            print(f"Warning: Missing chain in {pdb_file}: {e}")
            continue
        except Exception as e:
            print(f"Error processing {pdb_file}: {e}")
            continue
    
    return interactions, detailed_interactions

#%% EXECUTE ANALYSIS
# Create unified mesh
min_corner, grid_dims, block_size = create_unified_mesh(structures, BLOCK_SIZE)

# Analyze interactions
print("\nAnalyzing peptide-scFv interactions...")
interactions, detailed_interactions = analyze_peptide_interactions(
    structures, min_corner, block_size, INTERACTION_CUTOFF
)

# Convert to DataFrame for analysis
df_interactions = pd.DataFrame(detailed_interactions)

if len(df_interactions) > 0:
    print(f"Found {len(df_interactions)} peptide-scFv interactions")
    print(f"Across {len(interactions)} structures")
    
    # Save detailed results
    df_interactions.to_csv('detailed_peptide_scfv_interactions.csv', index=False)
    print("Detailed interactions saved to 'detailed_peptide_scfv_interactions.csv'")
else:
    print("No interactions found - check distance cutoff and structure integrity")

#%% ANALYSIS OF HIGH-INTERACTION BLOCKS
if len(df_interactions) > 0:
    print("\n=== ANALYZING HIGH-INTERACTION BLOCKS ===")
    
    # Count interactions per block
    block_counts = df_interactions['block_index'].value_counts()
    print(f"Found {len(block_counts)} unique blocks with interactions")
    
    # Get top interaction blocks
    top_blocks = block_counts.head(10)
    
    print(f"\nTop 10 blocks by interaction frequency:")
    for i, (block_str, count) in enumerate(top_blocks.items()):
        percentage = (count / len(df_interactions)) * 100
        print(f"{i+1:2d}. Block {block_str}: {count:4d} interactions ({percentage:5.1f}%)")
    
    # Analyze each top block in detail
    block_analysis = {}
    
    for block_str in top_blocks.index[:5]:  # Top 5 blocks
        block_data = df_interactions[df_interactions['block_index'] == block_str]
        
        print(f"\n{'='*60}")
        print(f"DETAILED ANALYSIS - BLOCK {block_str}")
        print(f"{'='*60}")
        print(f"Total interactions: {len(block_data)}")
        
        # Peptide residues in this block
        print(f"\nPeptide residues interacting with this block:")
        peptide_summary = block_data.groupby(['peptide_aa', 'peptide_position']).size().sort_values(ascending=False)
        for (aa, pos), count in peptide_summary.head(10).items():
            percentage = (count / len(block_data)) * 100
            print(f"  {aa}{pos}: {count:3d} interactions ({percentage:5.1f}%)")
        
        # scFv residues in this block
        print(f"\nscFv residues interacting with peptides in this block:")
        scfv_summary = block_data.groupby(['scfv_aa', 'scfv_position']).agg({
            'distance': ['count', 'mean', 'min']
        }).round(2)
        scfv_summary.columns = ['Count', 'Mean_Dist', 'Min_Dist']
        scfv_summary = scfv_summary.sort_values('Count', ascending=False)
        
        print(f"{'scFv Residue':<12} {'Count':<8} {'Mean Dist':<10} {'Min Dist':<10}")
        print("-" * 50)
        for (aa, pos), row in scfv_summary.head(15).iterrows():
            print(f"{aa}{pos:<11} {row['Count']:<8} {row['Mean_Dist']:<10.1f} {row['Min_Dist']:<10.1f}")
        
        block_analysis[block_str] = {
            'total_interactions': len(block_data),
            'peptide_residues': peptide_summary.to_dict(),
            'scfv_residues': scfv_summary.to_dict('index'),
            'data': block_data
        }
    
    #%% VISUALIZATION
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Top blocks bar chart
    axes[0, 0].bar(range(len(top_blocks)), top_blocks.values)
    axes[0, 0].set_title('Top Interaction Blocks')
    axes[0, 0].set_xlabel('Block Rank')
    axes[0, 0].set_ylabel('Number of Interactions')
    
    # 2. Distance distribution
    axes[0, 1].hist(df_interactions['distance'], bins=30, alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(INTERACTION_CUTOFF, color='red', linestyle='--', 
                       label=f'Cutoff: {INTERACTION_CUTOFF}Å')
    axes[0, 1].set_title('Interaction Distance Distribution')
    axes[0, 1].set_xlabel('Distance (Å)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    
    # 3. Peptide position frequency
    peptide_pos_counts = df_interactions['peptide_position'].value_counts().sort_index()
    axes[0, 2].bar(peptide_pos_counts.index, peptide_pos_counts.values)
    axes[0, 2].set_title('Peptide Position Interaction Frequency')
    axes[0, 2].set_xlabel('Peptide Position')
    axes[0, 2].set_ylabel('Interactions')
    
    # 4. Top peptide amino acids
    peptide_aa_counts = df_interactions['peptide_aa'].value_counts().head(15)
    axes[1, 0].bar(peptide_aa_counts.index, peptide_aa_counts.values)
    axes[1, 0].set_title('Most Frequent Peptide AAs')
    axes[1, 0].set_xlabel('Amino Acid')
    axes[1, 0].set_ylabel('Interactions')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 5. Top scFv amino acids
    scfv_aa_counts = df_interactions['scfv_aa'].value_counts().head(15)
    axes[1, 1].bar(scfv_aa_counts.index, scfv_aa_counts.values)
    axes[1, 1].set_title('Most Frequent scFv AAs')
    axes[1, 1].set_xlabel('Amino Acid')
    axes[1, 1].set_ylabel('Interactions')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # 6. Interaction heatmap (top peptide positions vs top scFv positions)
    if len(df_interactions) > 100:  # Only if we have enough data
        # Get top peptide and scFv positions
        top_peptide_pos = df_interactions['peptide_position'].value_counts().head(10).index
        top_scfv_pos = df_interactions['scfv_position'].value_counts().head(15).index
        
        # Create interaction matrix
        heatmap_data = df_interactions[
            (df_interactions['peptide_position'].isin(top_peptide_pos)) &
            (df_interactions['scfv_position'].isin(top_scfv_pos))
        ]
        
        interaction_matrix = heatmap_data.pivot_table(
            index='peptide_position',
            columns='scfv_position', 
            values='distance',
            aggfunc='count',
            fill_value=0
        )
        
        sns.heatmap(interaction_matrix, annot=True, fmt='d', cmap='YlOrRd', 
                   ax=axes[1, 2], cbar_kws={'label': 'Interactions'})
        axes[1, 2].set_title('Peptide vs scFv Position Heatmap')
        axes[1, 2].set_xlabel('scFv Position')
        axes[1, 2].set_ylabel('Peptide Position')
    
    plt.tight_layout()
    plt.show()
    
    #%% SUMMARY REPORT
    print(f"\n{'='*80}")
    print("SUMMARY REPORT")
    print(f"{'='*80}")
    print(f"Total structures analyzed: {len(structures)}")
    print(f"Total peptide-scFv interactions: {len(df_interactions)}")
    print(f"Average interactions per structure: {len(df_interactions)/len(structures):.1f}")
    print(f"Interaction distance cutoff: {INTERACTION_CUTOFF} Å")
    print(f"Block size: {block_size} Å")
    
    print(f"\nMost frequent interactions:")
    print(f"  Peptide AA: {df_interactions['peptide_aa'].mode().iloc[0]}")
    print(f"  scFv AA: {df_interactions['scfv_aa'].mode().iloc[0]}")
    print(f"  Average distance: {df_interactions['distance'].mean():.2f} Å")
    
    print(f"\nTop interaction blocks contain:")
    top_5_blocks = block_counts.head(5)
    for block_str, count in top_5_blocks.items():
        block_data = df_interactions[df_interactions['block_index'] == block_str]
        top_peptide = block_data['peptide_full'].mode().iloc[0] if len(block_data) > 0 else "N/A"
        top_scfv = block_data['scfv_full'].mode().iloc[0] if len(block_data) > 0 else "N/A"
        print(f"  Block {block_str}: {count} interactions, "
              f"top peptide {top_peptide}, top scFv {top_scfv}")

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE")
print("Check 'detailed_peptide_scfv_interactions.csv' for full results")
print(f"{'='*80}")

# %%