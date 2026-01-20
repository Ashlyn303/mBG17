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
BLOCK_SIZE = 2.5  # Block size for scFv meshing
INTERACTION_CUTOFF = 4.0  # Distance cutoff for peptide-scFv interactions

print("=== scFv BLOCK vs PEPTIDE INTERACTION ANALYSIS ===")
print(f"scFv block size: {BLOCK_SIZE} Å")
print(f"Interaction cutoff: {INTERACTION_CUTOFF} Å")
print("Strategy: Mesh scFv into blocks, find which peptide side chains interact with each block")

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

#%% STEP 1: CREATE scFv MESH
def create_scfv_mesh(structures, block_size):
    """Create a mesh specifically for scFv (Chain A) coordinates"""
    all_scfv_coords = []
    
    # Collect coordinates from all scFv structures
    for pdb_file, structure in structures.items():
        try:
            chain_a = structure[0]['A']
            for residue in chain_a:
                for atom in residue:
                    all_scfv_coords.append(atom.get_coord())
        except KeyError:
            print(f"Warning: Chain A not found in {pdb_file}")
            continue
    
    if not all_scfv_coords:
        raise ValueError("No scFv coordinates found")
    
    all_scfv_coords = np.array(all_scfv_coords)
    
    # Calculate mesh boundaries based on scFv only
    padding = block_size * 0.5
    min_corner = all_scfv_coords.min(axis=0) - padding
    max_corner = all_scfv_coords.max(axis=0) + padding
    
    grid_dims = np.ceil((max_corner - min_corner) / block_size).astype(int)
    
    print(f"scFv mesh created:")
    print(f"  Min corner: {min_corner}")
    print(f"  Max corner: {max_corner}")
    print(f"  Grid dimensions: {grid_dims}")
    print(f"  Total blocks: {np.prod(grid_dims)}")
    
    return min_corner, grid_dims, block_size

def get_block_index(coord, min_corner, block_size):
    """Convert coordinate to block index"""
    index = ((coord - min_corner) / block_size).astype(int)
    return tuple(index)

#%% STEP 2: MAP scFv RESIDUES TO BLOCKS
def map_scfv_to_blocks(structures, min_corner, block_size):
    """Map each scFv residue to its block"""
    
    # Use representative structure to create scFv-to-block mapping
    representative_structure = list(structures.values())[0]
    chain_a = representative_structure[0]['A']
    
    scfv_block_mapping = defaultdict(list)  # block -> list of scFv residues
    scfv_residue_mapping = {}  # residue -> block
    
    print(f"Mapping scFv residues to blocks...")
    
    for residue in chain_a:
        res_id = residue.get_id()
        res_name = residue.get_resname()
        res_number = res_id[1]
        
        # Get side chain atoms (exclude backbone)
        side_chain_atoms = [
            atom for atom in residue 
            if atom.get_id() not in ['N', 'CA', 'C', 'O']
        ]
        
        if side_chain_atoms:
            # Use side chain centroid
            sc_coords = np.array([atom.get_coord() for atom in side_chain_atoms])
            centroid = sc_coords.mean(axis=0)
        else:
            # Fallback to CA for residues like GLY
            try:
                centroid = residue['CA'].get_coord()
            except:
                continue
        
        # Assign to block
        block_index = get_block_index(centroid, min_corner, block_size)
        
        residue_info = {
            'residue_id': res_id,
            'aa_type': res_name,
            'aa_number': res_number,
            'full_name': f"{res_name}{res_number}",
            'centroid': centroid,
            'has_side_chain': len(side_chain_atoms) > 0
        }
        
        scfv_block_mapping[block_index].append(residue_info)
        scfv_residue_mapping[f"{res_name}{res_number}"] = block_index
    
    print(f"Mapped {len(scfv_residue_mapping)} scFv residues to {len(scfv_block_mapping)} blocks")
    
    return scfv_block_mapping, scfv_residue_mapping

#%% STEP 3: FIND PEPTIDE INTERACTIONS WITH scFv BLOCKS
def find_residue_level_interactions(structures, scfv_block_mapping, interaction_cutoff):
    """Find unique peptide-scFv residue interactions (one per residue pair per structure)"""
    
    all_interactions = []
    
    for pdb_file, structure in structures.items():
        if pdb_file % 500 == 0:  # Progress indicator
            print(f"Processing structure {pdb_file}...")
            
        try:
            model = structure[0]
            chain_a = model['A']  # scFv
            chain_b = model['B']  # Peptide
            
            # Store unique interactions for this structure
            structure_interactions = set()
            
            # For each peptide residue
            for peptide_residue in chain_b:
                peptide_res_id = peptide_residue.get_id()
                peptide_aa = peptide_residue.get_resname()
                peptide_number = peptide_res_id[1]
                
                # Get peptide side chain atoms
                peptide_side_chain = [
                    atom for atom in peptide_residue 
                    if atom.get_id() not in ['N', 'CA', 'C', 'O']
                ]
                
                if not peptide_side_chain:
                    continue
                
                peptide_sc_coords = np.array([atom.get_coord() for atom in peptide_side_chain])
                
                # Check against ALL scFv residues (not just blocks)
                for scfv_residue in chain_a:
                    scfv_res_id = scfv_residue.get_id()
                    scfv_aa = scfv_residue.get_resname()
                    scfv_number = scfv_res_id[1]
                    
                    # Create unique residue pair identifier
                    residue_pair = (peptide_aa, peptide_number, scfv_aa, scfv_number)
                    
                    # Skip if we already processed this pair
                    if residue_pair in structure_interactions:
                        continue
                    
                    # Get scFv side chain atoms
                    scfv_side_chain = [
                        atom for atom in scfv_residue 
                        if atom.get_id() not in ['N', 'CA', 'C', 'O']
                    ]
                    
                    if not scfv_side_chain:
                        continue
                    
                    scfv_sc_coords = np.array([atom.get_coord() for atom in scfv_side_chain])
                    
                    # Calculate minimum distance between residue side chains
                    distances = cdist(peptide_sc_coords, scfv_sc_coords)
                    min_distance = distances.min()
                    
                    # If within cutoff, record this unique interaction
                    if min_distance <= interaction_cutoff:
                        structure_interactions.add(residue_pair)
                        
                        # Find which block this scFv residue belongs to
                        scfv_block = None
                        for block_index, scfv_residues_in_block in scfv_block_mapping.items():
                            for scfv_res_info in scfv_residues_in_block:
                                if scfv_res_info['aa_number'] == scfv_number:
                                    scfv_block = block_index
                                    break
                            if scfv_block:
                                break
                        
                        if scfv_block:  # Only record if we found the block
                            all_interactions.append({
                                'pdb_file': pdb_file,
                                'peptide_aa': peptide_aa,
                                'peptide_position': peptide_number,
                                'peptide_full': f"{peptide_aa}{peptide_number}",
                                'scfv_aa': scfv_aa,
                                'scfv_position': scfv_number,
                                'scfv_full': f"{scfv_aa}{scfv_number}",
                                'scfv_block': scfv_block,
                                'scfv_block_str': str(scfv_block),
                                'distance': min_distance,
                                'interaction_pair': f"{peptide_aa}{peptide_number}-{scfv_aa}{scfv_number}"
                            })
        
        except Exception as e:
            print(f"Error processing {pdb_file}: {e}")
            continue
    
    return all_interactions

# Execute the corrected analysis
print("=== RESIDUE-LEVEL INTERACTION ANALYSIS ===")
all_interactions = find_residue_level_interactions(structures, scfv_block_mapping, INTERACTION_CUTOFF)

df_interactions = pd.DataFrame(all_interactions)

if len(df_interactions) > 0:
    print(f"Found {len(df_interactions)} unique peptide-scFv residue interactions")
    
    # Calculate statistics
    interactions_per_structure = df_interactions.groupby('pdb_file').size()
    print(f"Average interactions per structure: {interactions_per_structure.mean():.1f}")
    print(f"Min interactions per structure: {interactions_per_structure.min()}")
    print(f"Max interactions per structure: {interactions_per_structure.max()}")
    
    # Show distribution
    print(f"\nInteraction distribution:")
    print(interactions_per_structure.describe())
    
    # Save results
    df_interactions.to_csv('peptide_scfv_residue_level_interactions.csv', index=False)
    print("Results saved to 'peptide_scfv_residue_level_interactions.csv'")
    
    # Show sample interactions
    print(f"\nSample interactions:")
    print(df_interactions[['pdb_file', 'interaction_pair', 'distance']].head(10))
    
else:
    print("No interactions found!")

#%% EXECUTE ANALYSIS
# Step 1: Create scFv mesh
min_corner, grid_dims, block_size = create_scfv_mesh(structures, BLOCK_SIZE)

# Step 2: Map scFv residues to blocks
scfv_block_mapping, scfv_residue_mapping = map_scfv_to_blocks(structures, min_corner, block_size)

# Step 3: Find peptide interactions with scFv blocks (RESIDUE-LEVEL)
print("Finding peptide interactions with scFv blocks (residue-level)...")
all_interactions = find_peptide_block_interactions_residue_level(
    structures, scfv_block_mapping, min_corner, block_size, INTERACTION_CUTOFF
)

# Convert to DataFrame
df_interactions = pd.DataFrame(all_interactions)

if len(df_interactions) > 0:
    print(f"Found {len(df_interactions)} peptide-scFv residue-level interactions")
    
    # Calculate average interactions per structure
    interactions_per_structure = df_interactions.groupby('pdb_file').size()
    avg_interactions = interactions_per_structure.mean()
    print(f"Average interactions per structure: {avg_interactions:.1f}")
    
    # Save results
    df_interactions.to_csv('peptide_scfv_residue_interactions.csv', index=False)
    print("Results saved to 'peptide_scfv_residue_interactions.csv'")
else:
    print("No interactions found!")

#%% ANALYSIS OF RESULTS
print(f"\n{'='*80}")
print("ANALYSIS OF PEPTIDE INTERACTIONS WITH scFv BLOCKS")
print(f"{'='*80}")

# Block interaction frequency
block_interaction_counts = df_interactions['scfv_block_str'].value_counts()
print(f"Peptides interact with {len(block_interaction_counts)} different scFv blocks")

# Top interacting blocks
top_blocks = block_interaction_counts.head(10)
print(f"\nTop 10 scFv blocks by peptide interactions:")
for i, (block_str, count) in enumerate(top_blocks.items()):
    percentage = (count / len(df_interactions)) * 100
    print(f"{i+1:2d}. Block {block_str}: {count:4d} interactions ({percentage:5.1f}%)")

#%% DETAILED BLOCK ANALYSIS
def analyze_top_scfv_blocks(df_interactions, scfv_block_mapping, top_n=5):
    """Analyze the top scFv blocks in detail"""
    
    block_counts = df_interactions['scfv_block_str'].value_counts()
    top_blocks = block_counts.head(top_n)
    
    for block_str in top_blocks.index:
        block_tuple = eval(block_str)
        block_data = df_interactions[df_interactions['scfv_block_str'] == block_str]
        
        print(f"\n{'='*70}")
        print(f"scFv BLOCK {block_str} DETAILED ANALYSIS")
        print(f"{'='*70}")
        print(f"Total peptide interactions: {len(block_data)}")
        print(f"Percentage of all interactions: {len(block_data)/len(df_interactions)*100:.1f}%")
        
        # scFv residues in this block
        scfv_residues_in_block = scfv_block_mapping[block_tuple]
        print(f"\nscFv residues in this block ({len(scfv_residues_in_block)} residues):")
        for res_info in scfv_residues_in_block:
            print(f"  {res_info['full_name']} ({res_info['aa_type']})")
        
        # Peptide residues that interact with this block
        print(f"\nPeptide residues interacting with this block:")
        peptide_summary = block_data.groupby(['peptide_aa', 'peptide_position']).agg({
            'distance': ['count', 'mean', 'min'],
            'pdb_file': 'nunique'
        }).round(2)
        peptide_summary.columns = ['Count', 'Mean_Dist', 'Min_Dist', 'Structures']
        peptide_summary = peptide_summary.sort_values('Count', ascending=False)
        
        print(f"{'Peptide':<12} {'Count':<8} {'Structures':<10} {'Mean Dist':<10} {'Min Dist':<10}")
        print("-" * 60)
        for (aa, pos), row in peptide_summary.head(10).iterrows():
            print(f"{aa}{pos:<11} {row['Count']:<8} {row['Structures']:<10} {row['Mean_Dist']:<10.1f} {row['Min_Dist']:<10.1f}")
        
        # Most frequent peptide-scFv pairs in this block
        print(f"\nMost frequent peptide-scFv interactions in this block:")
        pair_counts = block_data.groupby(['peptide_full', 'scfv_full']).size().sort_values(ascending=False)
        for (pep, scfv), count in pair_counts.head(8).items():
            print(f"  {pep} ↔ {scfv}: {count} interactions")

# Run detailed analysis
analyze_top_scfv_blocks(df_interactions, scfv_block_mapping, top_n=5)

#%% CREATE SUMMARY TABLE
print(f"\n{'='*80}")
print("SUMMARY: scFv BLOCKS AND THEIR PEPTIDE INTERACTIONS")
print(f"{'='*80}")

# Create summary table
summary_data = []
block_counts = df_interactions['scfv_block_str'].value_counts()

for block_str, interaction_count in block_counts.head(15).items():
    block_tuple = eval(block_str)
    block_data = df_interactions[df_interactions['scfv_block_str'] == block_str]
    
    # Get scFv residues in this block
    scfv_residues_in_block = scfv_block_mapping[block_tuple]
    scfv_residue_names = [res['full_name'] for res in scfv_residues_in_block]
    
    # Get most common peptide interactions
    top_peptides = block_data['peptide_full'].value_counts().head(3)
    top_peptide_list = [f"{pep}({count})" for pep, count in top_peptides.items()]
    
    # Get number of unique structures
    unique_structures = block_data['pdb_file'].nunique()
    
    summary_data.append({
        'Block': block_str,
        'Interactions': interaction_count,
        'Percentage': f"{interaction_count/len(df_interactions)*100:.1f}%",
        'Unique_Structures': unique_structures,
        'scFv_Residues': '; '.join(scfv_residue_names),
        'Top_Peptides': '; '.join(top_peptide_list),
        'Avg_Distance': f"{block_data['distance'].mean():.2f}Å"
    })

df_summary = pd.DataFrame(summary_data)
print(df_summary.to_string(index=False))

# Save summary
df_summary.to_csv('scfv_block_summary.csv', index=False)
print(f"\nSummary saved to 'scfv_block_summary.csv'")

#%% VISUALIZATIONS
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Top scFv blocks by interactions
top_15_blocks = block_interaction_counts.head(15)
axes[0, 0].bar(range(len(top_15_blocks)), top_15_blocks.values)
axes[0, 0].set_title('Top 15 scFv Blocks by Peptide Interactions')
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

# 4. Peptide amino acid frequency
peptide_aa_counts = df_interactions['peptide_aa'].value_counts().head(15)
axes[1, 0].bar(peptide_aa_counts.index, peptide_aa_counts.values)
axes[1, 0].set_title('Peptide AA Frequency in Interactions')
axes[1, 0].set_xlabel('Amino Acid')
axes[1, 0].set_ylabel('Interactions')
axes[1, 0].tick_params(axis='x', rotation=45)

# 5. scFv amino acid frequency
scfv_aa_counts = df_interactions['scfv_aa'].value_counts().head(15)
axes[1, 1].bar(scfv_aa_counts.index, scfv_aa_counts.values)
axes[1, 1].set_title('scFv AA Frequency in Interactions')
axes[1, 1].set_xlabel('Amino Acid')
axes[1, 1].set_ylabel('Interactions')
axes[1, 1].tick_params(axis='x', rotation=45)

# 6. Block spatial distribution (X-Y projection)
if len(df_interactions) > 0:
    # Create 2D histogram of block positions
    x_coords = df_interactions['scfv_block_x']
    y_coords = df_interactions['scfv_block_y']
    
    # Weight by interaction count
    hist, xedges, yedges = np.histogram2d(x_coords, y_coords, bins=20, 
                                         weights=np.ones(len(x_coords)))
    
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    im = axes[1, 2].imshow(hist.T, origin='lower', extent=extent, cmap='hot', aspect='auto')
    axes[1, 2].set_title('scFv Block Spatial Distribution (X-Y)')
    axes[1, 2].set_xlabel('Block X')
    axes[1, 2].set_ylabel('Block Y')
    plt.colorbar(im, ax=axes[1, 2])

plt.tight_layout()
plt.show()

#%% FINAL SUMMARY
print(f"\n{'='*80}")
print("FINAL SUMMARY")
print(f"{'='*80}")
print(f"Total structures analyzed: {len(structures)}")
print(f"Total peptide-scFv interactions: {len(df_interactions)}")
print(f"scFv blocks with interactions: {len(block_interaction_counts)}")
print(f"Average interactions per block: {len(df_interactions)/len(block_interaction_counts):.1f}")
print(f"Most active scFv block: {top_blocks.index[0]} ({top_blocks.iloc[0]} interactions)")

print(f"\nKey findings:")
print(f"• Peptide residues interact with {len(block_interaction_counts)} different scFv blocks")
print(f"• Top 5 blocks account for {block_interaction_counts.head(5).sum()/len(df_interactions)*100:.1f}% of all interactions")
print(f"• Average interaction distance: {df_interactions['distance'].mean():.2f}Å")

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE!")
print("✓ scFv successfully meshed into blocks")
print("✓ Peptide interactions mapped to scFv blocks")
print("✓ Results saved to CSV files")
print(f"{'='*80}")

# %%