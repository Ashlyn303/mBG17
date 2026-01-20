#%%
import pandas as pd
import numpy as np
from Bio import PDB
from Bio.PDB.Polypeptide import protein_letters_3to1
import glob
import os
import re
import json  # Added for JSON parsing

def identify_outliers(df, columns, n_std=3):
    """Identify outliers using standard deviation method"""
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

def extract_sequence_number(filename):
    """Extract just the Sequence_XXX part from the filename."""
    match = re.search(r'(Sequence_\d+)', filename)
    if match:
        return match.group(1)
    return None

def extract_ptm_iptm(json_file):
    """Extract PTM and iPTM scores from a JSON file."""
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
            ptm = data.get('ptm', None)
            iptm = data.get('iptm', None)
            return ptm, iptm
    except Exception as e:
        print(f"Error processing JSON file {json_file}: {str(e)}")
        return None, None

def extract_sequence_and_plddt(pdb_file):
    """Extract sequence and pLDDT scores from chain B of a PDB file."""
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_file)
    
    try:
        if 'B' not in structure[0]:
            print(f"Warning: Chain B not found in {pdb_file}")
            return None, None
            
        chain = structure[0]['B']
        
        sequence = ''.join([protein_letters_3to1.get(residue.resname, 'X')
                          for residue in chain
                          if residue.id[0] == ' '])

        plddt_scores = []
        for residue in chain:
            if PDB.is_aa(residue):
                try:
                    b_factors = [atom.get_bfactor() for atom in residue]
                    plddt_scores.append(np.mean(b_factors))
                except KeyError:
                    continue
                    
        if not sequence or not plddt_scores:
            print(f"Warning: No valid sequence or pLDDT values found in chain B of {pdb_file}")
            return None, None
            
        return sequence, np.mean(plddt_scores)
        
    except Exception as e:
        print(f"Error processing {pdb_file}: {str(e)}")
        return None, None

def main():
    # Define paths
    pdb_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001'
    json_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_json'
    output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_rosetta'
    csv_file = os.path.join(output_folder, 'output_sequence_1-8640.csv')

    # Read the CSV data
    df = pd.read_csv(csv_file)
    df['sequence_id'] = df['Name'].apply(extract_sequence_number)

    # Calculate binding energy
    df['binding_energy'] = df['dG_separated'] + df['dG_cross']
    
    # Process PDB files
    pdb_files = glob.glob(os.path.join(pdb_folder, '*relaxed*.pdb'))
    print(f"Found {len(pdb_files)} PDB files")

    # Process JSON files
    json_files = glob.glob(os.path.join(json_folder, '*.json'))
    print(f"Found {len(json_files)} JSON files")

    # Extract pLDDT scores and PTM/iPTM values
    pdb_data = []
    for pdb_file in pdb_files:
        sequence_id = extract_sequence_number(os.path.basename(pdb_file))
        if sequence_id:
            sequence, plddt = extract_sequence_and_plddt(pdb_file)
            
            # Find corresponding JSON file
            json_file = next((f for f in json_files if sequence_id in f), None)
            ptm, iptm = extract_ptm_iptm(json_file) if json_file else (None, None)
            
            if sequence and plddt is not None:
                pdb_data.append({
                    'sequence_id': sequence_id,
                    'sequence': sequence,
                    'plddt': plddt,
                    'ptm': ptm,
                    'iptm': iptm
                })

    # Create and merge DataFrames
    pdb_df = pd.DataFrame(pdb_data)
    merged_df = pd.merge(df, pdb_df, on='sequence_id', how='inner')

    # Calculate additional metrics
    merged_df['dSASA'] = merged_df['dG_separated'] / (merged_df['dG_separated/dSASAx100'] * 100)
    merged_df['inverse_dSASA'] = 1/merged_df['dSASA']
    merged_df['hbond_dG_separated'] = merged_df['hbond_E_fraction'] * merged_df['dG_separated']

    # Save processed data
    merged_df.to_csv(os.path.join(output_folder, 'processed_data.csv'), index=False)
    
    # Save comparison data with PTM and iPTM
    comparison_df = merged_df[['sequence_id', 'sequence', 'binding_energy', 'dG_separated', 
                             'dG_cross', 'plddt', 'ptm', 'iptm']].copy()
    comparison_df.columns = ['Sequence_ID', 'Sequence', 'Binding_Energy_REU', 'dG_separated', 
                           'dG_cross', 'pLDDT_AF2', 'PTM', 'iPTM']
    comparison_df.to_csv(os.path.join(output_folder, 'binding_energy_analysis.csv'), index=False)

    # Save summary statistics
    with open(os.path.join(output_folder, 'binding_energy_analysis_summary.txt'), 'w') as f:
        f.write("Binding Energy Analysis Summary\n")
        f.write("==============================\n\n")
        f.write(f"Total sequences analyzed: {len(merged_df)}\n")
        f.write(f"Mean binding energy: {merged_df['binding_energy'].mean():.2f} REU\n")
        f.write(f"Median binding energy: {merged_df['binding_energy'].median():.2f} REU\n")
        f.write(f"Standard deviation: {merged_df['binding_energy'].std():.2f} REU\n")
        f.write(f"Minimum binding energy: {merged_df['binding_energy'].min():.2f} REU\n")
        f.write(f"Maximum binding energy: {merged_df['binding_energy'].max():.2f} REU\n")
        f.write(f"\nPTM/iPTM Statistics:\n")
        f.write(f"Mean PTM: {merged_df['ptm'].mean():.3f}\n")
        f.write(f"Mean iPTM: {merged_df['iptm'].mean():.3f}\n")

if __name__ == "__main__":
    main()
# %%
