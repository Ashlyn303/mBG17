#%%
import os
from Bio import PDB
from Bio.PDB.Polypeptide import protein_letters_3to1
import pandas as pd
import numpy as np

def extract_sequence_and_plddt(pdb_file):
    """
    Extract sequence and pLDDT scores from chain B of a PDB file.
    
    Args:
        pdb_file (str): Path to the PDB file
        
    Returns:
        tuple: (sequence, list of pLDDT scores)
    """
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_file)
    chain = structure[0]['B']  # Get chain B
    
    # Extract sequence
    sequence = ''.join([
        protein_letters_3to1.get(residue.resname, 'X')
        for residue in chain
        if residue.id[0] == ' '  # Only standard amino acids
    ])
    
    # Extract pLDDT scores
    plddt_scores = []
    for residue in chain:
        if PDB.is_aa(residue):
            try:
                plddt = residue['CA'].bfactor  # pLDDT scores are stored in B-factor column
                plddt_scores.append(plddt)
            except KeyError:
                continue
    
    return sequence, plddt_scores

def process_multiple_directories(directory_paths, output_file):
    """
    Process all PDB files in multiple directories and save results to a single CSV.
    
    Args:
        directory_paths (list): List of paths to directories containing PDB files
        output_file (str): Path to output CSV file
    """
    results = []
    
    for directory_path in directory_paths:
        print(f"\nProcessing directory: {directory_path}")
        directory_name = os.path.basename(directory_path)
        
        # Process each PDB file in the directory
        for filename in os.listdir(directory_path):
            if filename.endswith('.pdb'):
                pdb_path = os.path.join(directory_path, filename)
                try:
                    sequence, plddt_scores = extract_sequence_and_plddt(pdb_path)
                    mean_plddt = np.mean(plddt_scores) if plddt_scores else None
                    
                    results.append({
                        'directory': directory_name,
                        'sequence_name': os.path.splitext(filename)[0],  # Remove .pdb extension
                        'chain_b_sequence': sequence,
                        'mean_plddt': mean_plddt,
                        'min_plddt': min(plddt_scores) if plddt_scores else None,
                        'max_plddt': max(plddt_scores) if plddt_scores else None
                    })
                    
                except Exception as e:
                    print(f"Error processing {filename}: {str(e)}")
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")
    
    # Print summary statistics for each directory
    print("\nSummary Statistics by Directory:")
    for directory in df['directory'].unique():
        dir_data = df[df['directory'] == directory]
        print(f"\nDirectory: {directory}")
        print(f"Number of sequences: {len(dir_data)}")
        print(f"Average pLDDT: {dir_data['mean_plddt'].mean():.2f}")
        print(f"Minimum pLDDT: {dir_data['mean_plddt'].min():.2f}")
        print(f"Maximum pLDDT: {dir_data['mean_plddt'].max():.2f}")
    
    return df

if __name__ == '__main__':
    # Set your input and output paths
    directory_paths = [
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/ProteinMPNN4_2000designs_10aa_06032024/pdbs',
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/Partial_diffusion_1_10aa_08132024/pdbs',
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/Partial_diffusion_5_10aa_08132024/pdbs',
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/Partial_diffusion_10_10aa_08102024/pdbs',
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/Partial_diffusion_15_10aa_08102024/pdbs',
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/Partial_diffusion_20_10aa_08022024/pdbs',
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001',
       '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_LIB2_finenet_001'
    ]
    
    #directory_paths = [
    #    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001']
    # directory_paths = [
    #     '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_LIB2_finenet_001']
    
    output_directory = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure"
    output_file = os.path.join(output_directory, 'LIB0_LIB1_LIB2_sequence_plddt_results.csv')
    
    # Create output directory if it doesn't exist
    os.makedirs(output_directory, exist_ok=True)
    
    # Process files and save results
    try:
        df = process_multiple_directories(directory_paths, output_file)
        print(f"\nTotal processed PDB files: {len(df)}")
        
        # Print overall statistics
        print("\nOverall Statistics:")
        print(f"Average pLDDT across all sequences: {df['mean_plddt'].mean():.2f}")
        print(f"Overall minimum pLDDT: {df['mean_plddt'].min():.2f}")
        print(f"Overall maximum pLDDT: {df['mean_plddt'].max():.2f}")
        
    except Exception as e:
        print(f"Error during execution: {str(e)}")
