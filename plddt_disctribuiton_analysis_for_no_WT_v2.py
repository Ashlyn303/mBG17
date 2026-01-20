#%%
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from Bio import PDB
import seaborn as sns
import pandas as pd
from Bio.PDB.Polypeptide import protein_letters_3to1
from collections import defaultdict, Counter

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
mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

def get_chain_sequence(chain):
    """Extract amino acid sequence from a chain using one-letter code."""
    sequence = ''
    for residue in chain:
        if 'CA' in residue:
            try:
                one_letter = protein_letters_3to1[residue.resname]
                sequence += one_letter
            except KeyError:
                continue
    return sequence

# Rest of the code remains exactly the same, starting from extract_chain_b_data function
def extract_chain_b_data(pdb_file):
    """Extract Chain B sequence and pLDDT values from PDB file."""
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('structure', pdb_file)
    
    chain_b_data = {'sequence': '', 'plddt_values': []}
    
    for model in structure:
        if 'B' in model:
            chain_b = model['B']
            chain_b_data['sequence'] = get_chain_sequence(chain_b)
            chain_b_data['plddt_values'] = [atom.get_bfactor() for residue in chain_b for atom in residue]
    
    return chain_b_data

def analyze_position_frequencies(sequences):
    """Analyze residue frequencies at each position for first 10 positions."""
    position_frequencies = defaultdict(Counter)
    
    for seq in sequences:
        for pos, residue in enumerate(seq[:10], 1):  # Only first 10 positions
            position_frequencies[pos][residue] += 1
    
    return position_frequencies

def print_position_analysis(position_frequencies):
    """Print residue frequencies at each position."""
    print("\nResidue frequencies at each position (1-10):")
    print("=" * 50)
    
    for pos in sorted(position_frequencies.keys()):
        total = sum(position_frequencies[pos].values())
        print(f"\nPosition {pos}:")
        
        # Sort by frequency, then by residue
        sorted_residues = sorted(position_frequencies[pos].items(),
                               key=lambda x: (-x[1], x[0]))
        
        for residue, count in sorted_residues:
            percentage = (count / total) * 100
            print(f"{residue}: {count} ({percentage:.1f}%)")

def analyze_pdb_folder(input_folder, output_folder):
    """Analyze Chain B from multiple PDB files and save results."""
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    all_plddt_data = []
    file_names = []
    csv_data = []
    high_quality_sequences = []
    
    # Process each PDB file
    for filename in os.listdir(input_folder):
        if filename.endswith('.pdb'):
            pdb_path = os.path.join(input_folder, filename)
            chain_b_data = extract_chain_b_data(pdb_path)
            
            if chain_b_data['plddt_values']:  # If Chain B exists
                avg_plddt = np.mean(chain_b_data['plddt_values'])
                all_plddt_data.append(chain_b_data['plddt_values'])
                file_names.append(filename)
                
                # Add to CSV data
                csv_data.append({
                    'File_Name': filename,
                    'Chain_B_Sequence': chain_b_data['sequence'],
                    'Average_pLDDT': avg_plddt
                })
                
                # Store high-quality sequences (pLDDT > 80)
                if avg_plddt > 80:
                    high_quality_sequences.append(chain_b_data['sequence'])
    
    # Save to CSV
    df = pd.DataFrame(csv_data)
    csv_path = os.path.join(output_folder, 'chain_b_analysis.csv')
    df.to_csv(csv_path, index=False)
    
    # Analyze high-quality sequences
    if high_quality_sequences:
        position_frequencies = analyze_position_frequencies(high_quality_sequences)
        print(f"\nAnalyzing {len(high_quality_sequences)} sequences with pLDDT > 80")
        print_position_analysis(position_frequencies)
        
        # Save position analysis to file
        with open(os.path.join(output_folder, 'position_analysis.txt'), 'w') as f:
            f.write(f"Analysis of {len(high_quality_sequences)} sequences with pLDDT > 80\n")
            f.write("=" * 50 + "\n")
            
            for pos in sorted(position_frequencies.keys()):
                total = sum(position_frequencies[pos].values())
                f.write(f"\nPosition {pos}:\n")
                
                sorted_residues = sorted(position_frequencies[pos].items(),
                                       key=lambda x: (-x[1], x[0]))
                
                for residue, count in sorted_residues:
                    percentage = (count / total) * 100
                    f.write(f"{residue}: {count} ({percentage:.1f}%)\n")
    
    # Create distribution plots
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=all_plddt_data)
    plt.xticks(range(len(file_names)), file_names, rotation=45, ha='right')
    plt.xlabel('PDB Files')
    plt.ylabel('Chain B pLDDT Values')
    plt.title('Chain B pLDDT Distribution Across PDB Files')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'chain_b_plddt_distribution.png'))
    plt.close()
    
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='Average_pLDDT', bins=20)
    plt.xlabel('Average Chain B pLDDT')
    plt.ylabel('Count')
    plt.title('Distribution of Average Chain B pLDDT Scores')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'avg_chain_b_plddt_distribution.png'))
    plt.close()
    
    # Create summary statistics
    with open(os.path.join(output_folder, 'chain_b_statistics.txt'), 'w') as f:
        f.write('Chain B Statistics Summary\n')
        f.write('=====================\n\n')
        for name, data in zip(file_names, all_plddt_data):
            f.write(f'{name}:\n')
            f.write(f'  Mean pLDDT: {np.mean(data):.2f}\n')
            f.write(f'  Median pLDDT: {np.median(data):.2f}\n')
            f.write(f'  Std Dev: {np.std(data):.2f}\n')
            f.write(f'  Min: {np.min(data):.2f}\n')
            f.write(f'  Max: {np.max(data):.2f}\n\n')

if __name__ == '__main__':
    # # input_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/Library_Design_without_WT/out.mBG17_comb_library_001_LIB1_no_WT'
    # input_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/Library_Design_without_WT/out.mBG17_comb_library_LIB2_finenet_001_no_WT'
    # output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/Library_Design_without_WT'

    input_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN4_2000designs_10aa_06032024/pdbs'
    output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN4_2000designs_10aa_06032024'
    
    analyze_pdb_folder(input_folder, output_folder)
#%%