#%%
import os
import pandas as pd
import numpy as np
from openpyxl.styles import PatternFill, Font, Alignment

# Amino Acid Dictionary with Color and Property
AA_INFO = {
    # Hydrophobic (Pink/Red shades)
    'A': {'color': 'FFB6B6', 'property': 'hydrophobic'},
    'I': {'color': 'FFB6B6', 'property': 'hydrophobic'},
    'L': {'color': 'FFB6B6', 'property': 'hydrophobic'},
    'M': {'color': 'FFB6B6', 'property': 'hydrophobic'},
    'F': {'color': 'FFB6B6', 'property': 'hydrophobic'},
    'W': {'color': 'FFB6B6', 'property': 'hydrophobic'},
    'V': {'color': 'FFB6B6', 'property': 'hydrophobic'},
    'P': {'color': 'FFB6B6', 'property': 'hydrophobic'},

    # Polar (Green shades)
    'N': {'color': 'B6FFB6', 'property': 'polar'},
    'C': {'color': 'B6FFB6', 'property': 'polar'},
    'Q': {'color': 'B6FFB6', 'property': 'polar'},
    'G': {'color': 'B6FFB6', 'property': 'polar'},
    'S': {'color': 'B6FFB6', 'property': 'polar'},
    'T': {'color': 'B6FFB6', 'property': 'polar'},
    'Y': {'color': 'B6FFB6', 'property': 'polar'},

    # Acidic (Blue shades)
    'D': {'color': 'B6B6FF', 'property': 'acidic'},
    'E': {'color': 'B6B6FF', 'property': 'acidic'},

    # Basic (Yellow shades)
    'H': {'color': 'FFFFB6', 'property': 'basic'},
    'K': {'color': 'FFFFB6', 'property': 'basic'},
    'R': {'color': 'FFFFB6', 'property': 'basic'}
}

def compare_sequences(seq, reference='DDFSKQLQQS'):
    """
    Compare sequence to reference and analyze features.
    
    Parameters:
    seq (str): Sequence to compare
    reference (str): Reference sequence to match against
    
    Returns:
    tuple: (physical_feature_matches, exact_matches)
    """
    # Ensure sequences are the same length
    if len(seq) != len(reference):
        return 0, 0
    
    # Calculate physical feature matches
    feature_matches = sum(
        (seq[i] == reference[i]) or 
        (AA_INFO[seq[i]]['property'] == AA_INFO[reference[i]]['property'])
        for i in range(len(seq))
    )
    
    # Calculate exact matches
    exact_matches = sum(s == r for s, r in zip(seq, reference))
    
    return feature_matches, exact_matches

def extract_chain_info(pdb_file):
    """
    Extract chain B sequence from a PDB file.
    
    Parameters:
    pdb_file (str): Path to the PDB file
    
    Returns:
    tuple: (chain_b_sequence, average_plddt)
    """
    from Bio.PDB import PDBParser
    
    # Initialize PDB parser
    parser = PDBParser(QUIET=True)
    
    try:
        # Parse the structure
        structure = parser.get_structure('protein', pdb_file)
        
        # Initialize variables
        chain_b_sequence = ""
        plddt_values = []
        
        # Iterate through the first model
        for model in structure:
            for chain in model:
                # Check if this is chain B
                if chain.id == 'B':
                    for residue in chain:
                        # Skip hetero and water molecules
                        if residue.id[0] == ' ':
                            # Try to get the standard 1-letter amino acid code
                            try:
                                aa_code = {'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K',
                                           'ILE': 'I', 'PRO': 'P', 'THR': 'T', 'PHE': 'F', 'ASN': 'N', 
                                           'GLY': 'G', 'HIS': 'H', 'LEU': 'L', 'ARG': 'R', 'TRP': 'W', 
                                           'ALA': 'A', 'VAL':'V', 'GLU': 'E', 'TYR': 'Y', 'MET': 'M'}[residue.resname]
                                chain_b_sequence += aa_code
                            except:
                                # If conversion fails, skip the residue
                                continue
                            
                            # Try to get pLDDT value (B-factor in AlphaFold2 PDBs represents pLDDT)
                            if residue.child_dict and 'CA' in residue.child_dict:
                                plddt_values.append(residue.child_dict['CA'].bfactor)
        
        # Calculate average pLDDT
        avg_plddt = np.mean(plddt_values) if plddt_values else np.nan
        
        return chain_b_sequence, avg_plddt
    
    except Exception as e:
        print(f"Error processing {pdb_file}: {e}")
        return "", np.nan

def process_pdb_files(input_folder, output_folder):
    """
    Process PDB files and create a detailed Excel output.
    
    Parameters:
    input_folder (str): Path to folder containing PDB files
    output_folder (str): Path to folder for saving results
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Predefined sequence to match
    target_sequence = "DDFSKQLQQS"
    
    # Lists to store results
    summary_rows = []
    
    # Iterate through files in the input folder
    for filename in os.listdir(input_folder):
        # Check if file contains the specific substring and is a PDB file
        if "_relaxed_rank_001_alphafold2_" in filename and filename.endswith('.pdb'):
            # Extract sequence and pLDDT
            full_path = os.path.join(input_folder, filename)
            chain_sequence, avg_plddt = extract_chain_info(full_path)
            
            # Verify sequence length
            if len(chain_sequence) != 10:
                print(f"Skipping {filename}: Sequence length is not 10")
                continue
            
            # Calculate matches
            feature_matches, exact_matches = compare_sequences(chain_sequence)
            
            # Add summary information with specific column headers
            row_data = {
                'Filename': filename.split('_')[3]+'_'+filename.split('_')[4],
                'Average pLDDT': avg_plddt,
                'Feature Matches': feature_matches,
                'Exact Matches': exact_matches
            }
            
            # Explicitly add all 10 amino acids with target sequence headers
            for i, (header, aa) in enumerate(zip(list("DDFSKQLQQS"), chain_sequence), 1):
                row_data[f'{header}{i}'] = aa
            
            summary_rows.append(row_data)
    
    # Create DataFrame
    df_summary = pd.DataFrame(summary_rows)
    
    # Save to Excel
    output_path = os.path.join(output_folder, 'chain_b_sequence_analysis.xlsx')
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Write summary sheet
        df_summary.to_excel(writer, sheet_name='Summary', index=False)
        
        # Get the workbook and the worksheet
        workbook = writer.book
        worksheet = writer.sheets['Summary']
        
        # Color the header cells based on amino acids
        for i, header in enumerate(list("DDFSKQLQQS"), 1):
            # Find the column index for this header
            col_name = f'{header}{i}'
            col = list(df_summary.columns).index(col_name) + 1
            col_letter = chr(64 + col)  # Convert to Excel column letter
            
            # Color the header cell
            header_cell = worksheet[f'{col_letter}1']
            header_cell.value = header
            header_cell.fill = PatternFill(start_color=AA_INFO[header]['color'], 
                                           end_color=AA_INFO[header]['color'], 
                                           fill_type='solid')
            header_cell.font = Font(bold=True)
            header_cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # Color the cells based on amino acids
        for row in range(2, len(df_summary) + 2):  # Start from row 2 (header is row 1)
            for i, header in enumerate(list("DDFSKQLQQS"), 1):
                # Find the column index for this header
                col_name = f'{header}{i}'
                col = list(df_summary.columns).index(col_name) + 1
                col_letter = chr(64 + col)  # Convert to Excel column letter
                
                aa = df_summary.loc[row-2, col_name]
                if aa in AA_INFO:
                    fill = PatternFill(start_color=AA_INFO[aa]['color'], 
                                       end_color=AA_INFO[aa]['color'], 
                                       fill_type='solid')
                    worksheet[f'{col_letter}{row}'].fill = fill
    
    print(f"Analysis complete. Results saved to {output_path}")

# Specify input and output folders
input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_new/AF2_001 "
output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_new/sequence_results"

# Run the processing
process_pdb_files(input_folder, output_folder)
#%%