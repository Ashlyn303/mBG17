#%%
from Bio.PDB import PDBParser
import os

pdb_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_plddt_90_all_aligned'
parser = PDBParser(QUIET=True)
pdb_files = [f for f in os.listdir(pdb_folder) if f.endswith('.pdb')]

# Dictionary to hold structures
structures = {}

for pdb_file in pdb_files:
    structure = parser.get_structure(pdb_file.split('.')[0], os.path.join(pdb_folder, pdb_file))
    structures[pdb_file] = structure

print('1')
import numpy as np

def mesh_chain(chain, block_size=1.5):
    # Get all CA atoms (or side-chain atoms) in chain A
    coords = []
    for residue in chain:
        for atom in residue:
            coords.append(atom.get_coord())
    coords = np.array(coords)
    
    min_corner = coords.min(axis=0)
    max_corner = coords.max(axis=0)
    
    grid_dims = np.ceil((max_corner - min_corner) / block_size).astype(int)
    return min_corner, grid_dims, block_size

# Example: mesh scFv
chain_a = next(structures[pdb_files[0]][0].get_chains())
print(chain_a)
min_corner, grid_dims, block_size = mesh_chain(chain_a)
print('2')

def get_block(coord, min_corner, block_size):
    index = ((coord - min_corner) / block_size).astype(int)
    return tuple(index)

interactions = {}

for pdb_file, structure in structures.items():
    model = structure[0]
    chain_a = model['A']
    chain_b = model['B']
    interactions[pdb_file] = []
    
    # For each residue on chain B:
    for residue in chain_b:
        side_chain_atoms = [atom for atom in residue if atom.get_id() not in ['N', 'CA', 'C', 'O']]
        if not side_chain_atoms:
            continue
        # Use centroid of side-chain atoms
        sc_coords = np.array([a.get_coord() for a in side_chain_atoms])
        centroid = sc_coords.mean(axis=0)
        block_index = get_block(centroid, min_corner, block_size)
        # Store interaction
        interactions[pdb_file].append((residue.get_id(), block_index))


import matplotlib.pyplot as plt
from collections import Counter
import pandas as pd

# 1. Basic summary of the interactions dictionary
print("=== INTERACTIONS DICTIONARY SUMMARY ===")
print(f"Number of PDB files processed: {len(interactions)}")
for pdb_file, interaction_list in interactions.items():
    print(f"\n{pdb_file}: {len(interaction_list)} interactions")
    if interaction_list:  # Only show details if there are interactions
        print(f"  Sample interactions (first 3):")
        for i, (res_id, block_idx) in enumerate(interaction_list[:3]):
            print(f"    Residue {res_id} -> Block {block_idx}")

# 2. Visualize block occupancy across all structures
print("\n=== BLOCK OCCUPANCY ANALYSIS ===")
all_blocks = []
for pdb_file, interaction_list in interactions.items():
    blocks = [block_idx for _, block_idx in interaction_list]
    all_blocks.extend(blocks)

block_counts = Counter(all_blocks)
print(f"Total unique blocks occupied: {len(block_counts)}")
print(f"Most occupied blocks:")
for block, count in block_counts.most_common(5):
    print(f"  Block {block}: {count} interactions")

# 3. Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 3a. Number of interactions per PDB file
pdb_names = list(interactions.keys())
interaction_counts = [len(interactions[pdb]) for pdb in pdb_names]

axes[0, 0].bar(range(len(pdb_names)), interaction_counts)
axes[0, 0].set_title('Number of Interactions per PDB File')
axes[0, 0].set_xlabel('PDB File Index')
axes[0, 0].set_ylabel('Number of Interactions')
axes[0, 0].tick_params(axis='x', rotation=45)

# 3b. Distribution of block occupancy
block_count_values = list(block_counts.values())
axes[0, 1].hist(block_count_values, bins=20, alpha=0.7, edgecolor='black')
axes[0, 1].set_title('Distribution of Block Occupancy')
axes[0, 1].set_xlabel('Number of Interactions per Block')
axes[0, 1].set_ylabel('Frequency')

# 3c. 3D scatter plot of block positions (sample from first PDB)
if interactions[pdb_files[0]]:
    sample_blocks = [block_idx for _, block_idx in interactions[pdb_files[0]][:50]]  # First 50 for clarity
    if sample_blocks:
        x, y, z = zip(*sample_blocks)
        axes[1, 0].remove()
        ax_3d = fig.add_subplot(2, 2, 3, projection='3d')
        ax_3d.scatter(x, y, z, alpha=0.6, s=50)
        ax_3d.set_title(f'3D Block Positions ({pdb_files[0]})')
        ax_3d.set_xlabel('X Block')
        ax_3d.set_ylabel('Y Block')
        ax_3d.set_zlabel('Z Block')

# 3d. Heatmap of XY projection (Z-averaged)
if all_blocks:
    # Create a 2D projection by averaging over Z
    xy_blocks = {}
    for block in all_blocks:
        xy_key = (block[0], block[1])
        if xy_key not in xy_blocks:
            xy_blocks[xy_key] = 0
        xy_blocks[xy_key] += 1
    
    if xy_blocks:
        # Convert to matrix for heatmap
        x_coords = [xy[0] for xy in xy_blocks.keys()]
        y_coords = [xy[1] for xy in xy_blocks.keys()]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        heatmap_data = np.zeros((y_max - y_min + 1, x_max - x_min + 1))
        
        for (x, y), count in xy_blocks.items():
            heatmap_data[y - y_min, x - x_min] = count
        
        im = axes[1, 1].imshow(heatmap_data, cmap='hot', interpolation='nearest')
        axes[1, 1].set_title('XY Projection Heatmap (Z-averaged)')
        axes[1, 1].set_xlabel('X Block')
        axes[1, 1].set_ylabel('Y Block')
        plt.colorbar(im, ax=axes[1, 1])

plt.tight_layout()
plt.show()

# 4. Create a detailed DataFrame for easy inspection
print("\n=== DETAILED INTERACTIONS DATAFRAME ===")
interaction_data = []
for pdb_file, interaction_list in interactions.items():
    for res_id, block_idx in interaction_list:
        interaction_data.append({
            'PDB_File': pdb_file,
            'Residue_ID': str(res_id),
            'Block_X': block_idx[0],
            'Block_Y': block_idx[1],
            'Block_Z': block_idx[2],
            'Block_Index': str(block_idx)
        })

if interaction_data:
    df_interactions = pd.DataFrame(interaction_data)
    print(f"DataFrame shape: {df_interactions.shape}")
    print("\nFirst 10 rows:")
    print(df_interactions.head(10))
    
    print("\nSummary statistics:")
    print(df_interactions.describe())
    
    # Save to CSV for further analysis
    df_interactions.to_csv('protein_interactions_summary.csv', index=False)
    print("\nDataFrame saved to 'protein_interactions_summary.csv'")

# 5. Interactive exploration function
def explore_pdb(pdb_filename):
    """Function to explore a specific PDB file's interactions"""
    if pdb_filename in interactions:
        print(f"\n=== EXPLORING {pdb_filename} ===")
        interaction_list = interactions[pdb_filename]
        print(f"Total interactions: {len(interaction_list)}")
        
        if interaction_list:
            blocks = [block_idx for _, block_idx in interaction_list]
            residues = [res_id for res_id, _ in interaction_list]
            
            print(f"Block range: X({min(b[0] for b in blocks)}-{max(b[0] for b in blocks)}), "
                  f"Y({min(b[1] for b in blocks)}-{max(b[1] for b in blocks)}), "
                  f"Z({min(b[2] for b in blocks)}-{max(b[2] for b in blocks)})")
            
            print("All interactions:")
            for i, (res_id, block_idx) in enumerate(interaction_list):
                print(f"  {i+1:2d}. Residue {res_id} -> Block {block_idx}")
    else:
        print(f"PDB file '{pdb_filename}' not found in interactions dictionary")

# Example usage:
if pdb_files:
    explore_pdb(pdb_files[0])

print("\n=== VISUALIZATION COMPLETE ===")
print("Use explore_pdb('filename.pdb') to examine specific files")


import pandas as pd
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns

# 1. IDENTIFY HIGH-INTERACTION BLOCKS AND THEIR AMINO ACIDS
print("=== IDENTIFYING HIGH-INTERACTION BLOCKS ===")

# Find the top interaction blocks
block_interaction_count = Counter()
block_to_residues = defaultdict(list)  # Track which residues interact with each block
block_to_aa_info = defaultdict(list)   # Track detailed AA info for each block

for pdb_file, structure in structures.items():
    model = structure[0]
    chain_a = model['A']  # Receptor chain
    chain_b = model['B']  # Peptide chain
    
    # Get interactions for this PDB
    for residue_id, block_idx in interactions[pdb_file]:
        # Get the peptide residue (Chain B)
        try:
            peptide_residue = chain_b[residue_id]
            peptide_aa = peptide_residue.get_resname()
            peptide_num = residue_id[1]
            
            # Count block interactions
            block_interaction_count[block_idx] += 1
            
            # Store peptide residue info for this block
            block_to_aa_info[block_idx].append({
                'pdb_file': pdb_file,
                'peptide_aa': peptide_aa,
                'peptide_position': peptide_num,
                'peptide_full': f"{peptide_aa}{peptide_num}"
            })
            
        except KeyError:
            print(f"Warning: Could not find residue {residue_id} in {pdb_file}")
            continue

# Get top 10 most frequent blocks
top_blocks = block_interaction_count.most_common(10)
print(f"\nTop 10 most frequent interaction blocks:")
for i, (block, count) in enumerate(top_blocks):
    percentage = (count / len(structures)) * 100
    print(f"{i+1:2d}. Block {block}: {count:4d} interactions ({percentage:5.1f}% of structures)")

print(f"\nTotal structures analyzed: {len(structures)}")

# 2. ANALYZE RECEPTOR AMINO ACIDS IN HIGH-INTERACTION BLOCKS
print("\n=== RECEPTOR AMINO ACIDS IN HIGH-INTERACTION BLOCKS ===")

def get_receptor_residues_in_block(block_idx, min_corner, block_size, structures):
    """Find all receptor (Chain A) residues whose atoms fall within a specific block"""
    receptor_residues = defaultdict(list)
    
    for pdb_file, structure in structures.items():
        chain_a = structure[0]['A']
        block_residues = []
        
        for residue in chain_a:
            # Check if any atom in this residue falls within the block
            for atom in residue:
                coord = atom.get_coord()
                atom_block = get_block(coord, min_corner, block_size)
                
                if atom_block == block_idx:
                    aa_name = residue.get_resname()
                    aa_num = residue.get_id()[1]
                    receptor_residues[f"{aa_name}{aa_num}"].append(pdb_file)
                    break  # Found one atom in block, don't need to check others
    
    return receptor_residues

# Analyze receptor residues for top 5 blocks
for i, (block_idx, count) in enumerate(top_blocks[:5]):
    print(f"\n--- BLOCK {block_idx} (Rank #{i+1}, {count} interactions) ---")
    
    # Get receptor residues in this block
    receptor_residues = get_receptor_residues_in_block(block_idx, min_corner, block_size, structures)
    
    print("Receptor residues in this block:")
    receptor_summary = Counter()
    for res_id, pdb_list in receptor_residues.items():
        receptor_summary[res_id] = len(pdb_list)
    
    for res_id, freq in receptor_summary.most_common(10):
        percentage = (freq / count) * 100
        print(f"  {res_id}: {freq:3d} structures ({percentage:5.1f}%)")
    
    # Get peptide residues that interact with this block
    print("Peptide residues interacting with this block:")
    peptide_aa_counter = Counter()
    peptide_pos_counter = Counter()
    
    for aa_info in block_to_aa_info[block_idx]:
        peptide_aa_counter[aa_info['peptide_aa']] += 1
        peptide_pos_counter[aa_info['peptide_position']] += 1
    
    print("  By amino acid type:")
    for aa, freq in peptide_aa_counter.most_common():
        percentage = (freq / count) * 100
        print(f"    {aa}: {freq:3d} interactions ({percentage:5.1f}%)")
    
    print("  By peptide position:")
    for pos, freq in peptide_pos_counter.most_common():
        percentage = (freq / count) * 100
        print(f"    Position {pos}: {freq:3d} interactions ({percentage:5.1f}%)")

# 3. CREATE INTERACTION MATRICES
print("\n=== CREATING INTERACTION MATRICES ===")

# Create peptide position vs block interaction matrix
peptide_positions = set()
all_blocks_set = set()

for block_idx, aa_info_list in block_to_aa_info.items():
    all_blocks_set.add(block_idx)
    for aa_info in aa_info_list:
        peptide_positions.add(aa_info['peptide_position'])

# Create interaction matrix
peptide_positions = sorted(list(peptide_positions))
top_blocks_only = [block for block, _ in top_blocks[:15]]  # Top 15 blocks

interaction_matrix = pd.DataFrame(0, 
                                index=peptide_positions, 
                                columns=[str(block) for block in top_blocks_only])

for block_idx in top_blocks_only:
    if block_idx in block_to_aa_info:
        for aa_info in block_to_aa_info[block_idx]:
            pos = aa_info['peptide_position']
            interaction_matrix.loc[pos, str(block_idx)] += 1

print("Peptide Position vs Block Interaction Matrix:")
print(interaction_matrix)

# 4. VISUALIZATION
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 4a. Top blocks bar chart
blocks_str = [str(block) for block, _ in top_blocks[:10]]
counts = [count for _, count in top_blocks[:10]]
axes[0, 0].bar(blocks_str, counts)
axes[0, 0].set_title('Top 10 Most Frequent Interaction Blocks')
axes[0, 0].set_xlabel('Block Index')
axes[0, 0].set_ylabel('Number of Interactions')
axes[0, 0].tick_params(axis='x', rotation=45)

# 4b. Peptide amino acid distribution for top block
top_block = top_blocks[0][0]
peptide_aas = [aa_info['peptide_aa'] for aa_info in block_to_aa_info[top_block]]
aa_counts = Counter(peptide_aas)
axes[0, 1].bar(aa_counts.keys(), aa_counts.values())
axes[0, 1].set_title(f'Peptide AAs Interacting with Block {top_block}')
axes[0, 1].set_xlabel('Amino Acid')
axes[0, 1].set_ylabel('Frequency')

# 4c. Position distribution for top block
peptide_positions_top = [aa_info['peptide_position'] for aa_info in block_to_aa_info[top_block]]
pos_counts = Counter(peptide_positions_top)
axes[1, 0].bar([str(p) for p in pos_counts.keys()], pos_counts.values())
axes[1, 0].set_title(f'Peptide Positions Interacting with Block {top_block}')
axes[1, 0].set_xlabel('Peptide Position')
axes[1, 0].set_ylabel('Frequency')

# 4d. Heatmap of interaction matrix
sns.heatmap(interaction_matrix.astype(float), annot=True, fmt='.0f', 
            cmap='YlOrRd', ax=axes[1, 1], cbar_kws={'label': 'Interactions'})
axes[1, 1].set_title('Peptide Position vs Block Heatmap')
axes[1, 1].set_xlabel('Block Index')
axes[1, 1].set_ylabel('Peptide Position')

plt.tight_layout()
plt.show()

# 5. SUMMARY STATISTICS
print("\n=== SUMMARY STATISTICS ===")
print(f"Total unique blocks with interactions: {len(block_interaction_count)}")
print(f"Most frequent block: {top_blocks[0][0]} with {top_blocks[0][1]} interactions")
print(f"Average interactions per block: {sum(block_interaction_count.values()) / len(block_interaction_count):.1f}")

# Peptide diversity analysis
all_peptide_aas = []
all_peptide_positions = []
for aa_info_list in block_to_aa_info.values():
    for aa_info in aa_info_list:
        all_peptide_aas.append(aa_info['peptide_aa'])
        all_peptide_positions.append(aa_info['peptide_position'])

print(f"Peptide AA diversity: {len(set(all_peptide_aas))} unique amino acids")
print(f"Peptide position range: {min(all_peptide_positions)} to {max(all_peptide_positions)}")

# Save detailed results
detailed_results = []
for block_idx, aa_info_list in block_to_aa_info.items():
    interaction_count = block_interaction_count[block_idx]
    for aa_info in aa_info_list:
        detailed_results.append({
            'block_index': str(block_idx),
            'block_x': block_idx[0],
            'block_y': block_idx[1], 
            'block_z': block_idx[2],
            'interaction_frequency': interaction_count,
            'pdb_file': aa_info['pdb_file'],
            'peptide_aa': aa_info['peptide_aa'],
            'peptide_position': aa_info['peptide_position'],
            'peptide_full': aa_info['peptide_full']
        })

df_detailed = pd.DataFrame(detailed_results)
df_detailed.to_csv('detailed_block_aa_analysis.csv', index=False)
print(f"\nDetailed analysis saved to 'detailed_block_aa_analysis.csv'")

print("\n=== ANALYSIS COMPLETE ===")


import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cdist

print("=== RECEPTOR RESIDUE IDENTIFICATION & DISTANCE ANALYSIS ===")

#%% DIRECT scFv AMINO ACID IDENTIFICATION IN BLOCKS

import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import matplotlib.pyplot as plt

print("=== IDENTIFYING scFv AMINO ACIDS IN HIGH-INTERACTION BLOCKS ===")

def get_scfv_residues_in_block(block_idx, min_corner, block_size, structures):
    """
    Direct approach: Find which scFv amino acids are physically located in each block
    """
    scfv_residues_in_block = defaultdict(list)
    
    # Just use one representative structure to map the block contents
    # (since scFv should be similar across structures)
    representative_structure = list(structures.values())[0]
    chain_a = representative_structure[0]['A']  # scFv chain
    
    print(f"\nAnalyzing block {block_idx}:")
    print(f"Block boundaries: {min_corner + np.array(block_idx) * block_size} to {min_corner + np.array(block_idx) * block_size + block_size}")
    
    block_residues = []
    
    for residue in chain_a:
        residue_atoms_in_block = []
        
        # Check each atom in this residue
        for atom in residue:
            coord = atom.get_coord()
            atom_block = get_block(coord, min_corner, block_size)
            
            if atom_block == block_idx:
                residue_atoms_in_block.append({
                    'atom_name': atom.get_id(),
                    'coord': coord
                })
        
        # If any atoms from this residue are in the block, record it
        if residue_atoms_in_block:
            aa_name = residue.get_resname()
            aa_number = residue.get_id()[1]
            aa_full = f"{aa_name}{aa_number}"
            
            block_residues.append({
                'residue_id': aa_full,
                'aa_type': aa_name,
                'aa_number': aa_number,
                'atoms_in_block': len(residue_atoms_in_block),
                'atom_details': residue_atoms_in_block
            })
    
    return block_residues

def analyze_all_top_blocks():
    """
    Analyze scFv content for all top interaction blocks
    """
    # Top blocks from your results
    top_blocks = [
        ((19, 28, 14), "Position 7 (LEU)", 2145),
        ((18, 29, 18), "Position 10 (ARG)", 1992), 
        ((15, 29, 10), "Position 2 (THR)", 1868),
        ((19, 32, 13), "Position 8 (GLU)", 1699),
        ((15, 31, 11), "Position 5 (GLU)", 1690),
        ((13, 30, 13), "Position 1", 1364),
        ((17, 26, 12), "Position 3", 1346),
        ((18, 29, 10), "Position 4", 1141),
        ((15, 29, 15), "Position 6", 942),
        ((16, 32, 16), "Position 9", 829)
    ]
    
    block_analysis_results = {}
    
    for block_idx, description, interaction_count in top_blocks:
        print(f"\n{'='*60}")
        print(f"BLOCK {block_idx} - {description}")
        print(f"Peptide interactions: {interaction_count} ({interaction_count/4238*100:.1f}% of structures)")
        print(f"{'='*60}")
        
        scfv_residues = get_scfv_residues_in_block(block_idx, min_corner, block_size, structures)
        
        if scfv_residues:
            print(f"scFv residues in this block:")
            print(f"{'Residue':<12} {'AA Type':<8} {'Atoms in Block':<15} {'Key Atoms'}")
            print("-" * 60)
            
            for res_info in scfv_residues:
                # Get most common atom types in block
                atom_names = [atom['atom_name'] for atom in res_info['atom_details']]
                common_atoms = Counter(atom_names).most_common(3)
                atom_str = ", ".join([f"{atom}({count})" for atom, count in common_atoms])
                
                print(f"{res_info['residue_id']:<12} {res_info['aa_type']:<8} {res_info['atoms_in_block']:<15} {atom_str}")
            
            # Summary by amino acid type
            aa_types = [res['aa_type'] for res in scfv_residues]
            aa_counts = Counter(aa_types)
            
            print(f"\nAmino acid composition in block {block_idx}:")
            for aa_type, count in aa_counts.most_common():
                print(f"  {aa_type}: {count} residues")
            
            block_analysis_results[block_idx] = {
                'description': description,
                'interaction_count': interaction_count,
                'scfv_residues': scfv_residues,
                'aa_composition': aa_counts
            }
        else:
            print("No scFv residues found in this block!")
            block_analysis_results[block_idx] = {
                'description': description,
                'interaction_count': interaction_count,
                'scfv_residues': [],
                'aa_composition': Counter()
            }
    
    return block_analysis_results

# Run the analysis
print("Starting scFv residue identification...")
block_results = analyze_all_top_blocks()

# Create summary tables
print(f"\n{'='*80}")
print("SUMMARY: scFv AMINO ACIDS IN HIGH-INTERACTION BLOCKS")
print(f"{'='*80}")

# Create a summary DataFrame
summary_data = []
for block_idx, data in block_results.items():
    for res_info in data['scfv_residues']:
        summary_data.append({
            'Block': str(block_idx),
            'Block_X': block_idx[0],
            'Block_Y': block_idx[1], 
            'Block_Z': block_idx[2],
            'Peptide_Interactions': data['interaction_count'],
            'Interaction_Frequency': f"{data['interaction_count']/4238*100:.1f}%",
            'Description': data['description'],
            'scFv_Residue': res_info['residue_id'],
            'scFv_AA_Type': res_info['aa_type'],
            'scFv_AA_Number': res_info['aa_number'],
            'Atoms_in_Block': res_info['atoms_in_block']
        })

if summary_data:
    df_summary = pd.DataFrame(summary_data)
    
    # Save detailed results
    df_summary.to_csv('scfv_residues_in_blocks.csv', index=False)
    print(f"Detailed results saved to 'scfv_residues_in_blocks.csv'")
    
    # Show key findings
    print(f"\nKEY FINDINGS:")
    print(f"Total unique scFv residues in top blocks: {len(df_summary['scFv_Residue'].unique())}")
    
    # Most frequent scFv amino acid types across all blocks
    print(f"\nMost common scFv amino acid types in binding interface:")
    aa_freq = df_summary['scFv_AA_Type'].value_counts()
    for aa_type, count in aa_freq.head(10).items():
        print(f"  {aa_type}: appears in {count} block positions")
    
    # Show blocks with most scFv residues
    print(f"\nBlocks with most scFv residues:")
    block_residue_counts = df_summary.groupby('Block').size().sort_values(ascending=False)
    for block, count in block_residue_counts.head(5).items():
        interactions = df_summary[df_summary['Block'] == block]['Peptide_Interactions'].iloc[0]
        print(f"  Block {block}: {count} scFv residues, {interactions} peptide interactions")

else:
    print("No scFv residues found in any blocks - there may be an issue with the analysis")

# Create visualization
if summary_data:
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. scFv amino acid frequency
    aa_counts = df_summary['scFv_AA_Type'].value_counts().head(15)
    axes[0, 0].bar(aa_counts.index, aa_counts.values)
    axes[0, 0].set_title('scFv Amino Acids in Binding Interface')
    axes[0, 0].set_xlabel('Amino Acid Type')
    axes[0, 0].set_ylabel('Frequency in Blocks')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Block vs scFv residue count
    block_counts = df_summary.groupby('Block').size()
    axes[0, 1].bar(range(len(block_counts)), block_counts.values)
    axes[0, 1].set_title('Number of scFv Residues per Block')
    axes[0, 1].set_xlabel('Block Index')
    axes[0, 1].set_ylabel('scFv Residues')
    axes[0, 1].set_xticks(range(len(block_counts)))
    axes[0, 1].set_xticklabels([str(b) for b in block_counts.index], rotation=45)
    
    # 3. Interaction frequency vs scFv residues
    block_data = df_summary.groupby('Block').agg({
        'Peptide_Interactions': 'first',
        'scFv_Residue': 'count'
    }).reset_index()
    
    axes[1, 0].scatter(block_data['scFv_Residue'], block_data['Peptide_Interactions'])
    axes[1, 0].set_xlabel('Number of scFv Residues in Block')
    axes[1, 0].set_ylabel('Peptide Interactions')
    axes[1, 0].set_title('scFv Residues vs Peptide Interactions')
    
    # 4. Heatmap of scFv amino acids by block
    if len(df_summary) > 10:
        pivot_table = df_summary.pivot_table(
            index='scFv_AA_Type', 
            columns='Block', 
            values='Atoms_in_Block', 
            fill_value=0,
            aggfunc='sum'
        )
        
        # Show top amino acids and blocks only
        top_aas = pivot_table.sum(axis=1).nlargest(10).index
        top_blocks = pivot_table.sum(axis=0).nlargest(8).index
        
        import seaborn as sns
        sns.heatmap(pivot_table.loc[top_aas, top_blocks], 
                   annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
        axes[1, 1].set_title('scFv AA Types by Block')
        axes[1, 1].set_xlabel('Block')
        axes[1, 1].set_ylabel('scFv Amino Acid')
    
    plt.tight_layout()
    plt.show()

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE")
print("Now you know exactly which scFv amino acids (e.g., TYR145, PHE67) are in each block!")
print(f"{'='*80}")

# %%
