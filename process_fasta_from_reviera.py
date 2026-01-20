#%%
import os
import re
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill, Font, Alignment
#%%
def get_aa_properties():
    """
    Define amino acid physical properties and their color codes.
    Categories: Hydrophobic, Polar, Acidic, Basic
    """
    return {
        # Hydrophobic (Red shades)
        'A': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Alanine
        'I': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Isoleucine
        'L': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Leucine
        'M': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Methionine
        'F': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Phenylalanine
        'W': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Tryptophan
        'V': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Valine
        'P': {'color': 'FFB6B6', 'property': 'hydrophobic'},  # Proline
        
        # Polar (Green shades)
        'N': {'color': 'B6FFB6', 'property': 'polar'},  # Asparagine
        'C': {'color': 'B6FFB6', 'property': 'polar'},  # Cysteine
        'Q': {'color': 'B6FFB6', 'property': 'polar'},  # Glutamine
        'G': {'color': 'B6FFB6', 'property': 'polar'},  # Glycine
        'S': {'color': 'B6FFB6', 'property': 'polar'},  # Serine
        'T': {'color': 'B6FFB6', 'property': 'polar'},  # Threonine
        'Y': {'color': 'B6FFB6', 'property': 'polar'},  # Tyrosine
        
        # Acidic (Blue shades)
        'D': {'color': 'B6B6FF', 'property': 'acidic'},  # Aspartic acid
        'E': {'color': 'B6B6FF', 'property': 'acidic'},  # Glutamic acid
        
        # Basic (Yellow shades)
        'H': {'color': 'FFFFB6', 'property': 'basic'},  # Histidine
        'K': {'color': 'FFFFB6', 'property': 'basic'},  # Lysine
        'R': {'color': 'FFFFB6', 'property': 'basic'}   # Arginine
    }

def calculate_plddt_chainB(pdb_file):
    """
    Calculate average pLDDT score for chain B from a PDB file.
    """
    try:
        plddt_scores = []
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM') and line[21:22].strip() == 'B':  # Check for chain B
                    try:
                        plddt = float(line[60:66].strip())  # pLDDT score position in PDB
                        plddt_scores.append(plddt)
                    except (ValueError, IndexError):
                        continue
        
        if plddt_scores:
            return sum(plddt_scores) / len(plddt_scores)
        return None
    except Exception as e:
        print(f"Error processing PDB file {pdb_file}: {str(e)}")
        return None

def find_matching_pdb(entry_name, colabfold_dir):
    """
    Find the matching PDB file for a given entry name.
    Example:
    entry_name: modified_mBG17_10aa_1_1
    should match: modified_mBG17_10aa_1_1_relaxed_rank_001_alphafold2_multimer_v3_model_5_seed_000.pdb
    """
    try:
        # if not os.path.exists(colabfold_dir):
        #     print(f"Directory does not exist: {colabfold_dir}")
        #     return None
        
        # print(f"\nSearching for PDB files in: {colabfold_dir}")
        print(f"Entry name to match: {entry_name}")
        
        # List all files in directory
        all_files = os.listdir(pdb_root_directory)
        # print(f"Found {len(all_files)} files in directory")
        
        # Filter only PDB files
        pdb_files = [f for f in all_files if f.endswith('.pdb')]
        # print(f"Found {len(pdb_files)} PDB files")
        
        # Extract the sequence number from the entry_name
        entry_base = entry_name.rsplit('_', 1)[0]  # Gets everything before the last underscore
        entry_num = entry_name.rsplit('_', 1)[1]   # Gets the number after the last underscore
        
        # Create the pattern to match files like:
        # modified_mBG17_10aa_1_1_relaxed_rank_001_alphafold2_multimer_v3_model_5_seed_000.pdb
        pattern = f"{entry_base}_{entry_num}_relaxed_rank_001_alphafold2_multimer_v3_model_\d+_seed_000\.pdb$"
        print(f"Using pattern: {pattern}")
        
        # Try to find matching file
        for file in pdb_files:
            print(f"Checking file: {file}")
            if re.search(pattern, file, re.IGNORECASE):
                full_path = os.path.join(pdb_root_directory, file)
                print(f"Found matching file: {full_path}")
                return full_path
        
        print("No matching PDB file found")
        return None
        
    except Exception as e:
        print(f"Error finding PDB for {entry_name} in {pdb_root_directory}: {str(e)}")
        return None

def extract_sequence_info(fa_file_path):
    """
    Extract sequence information from a .fa file.
    Returns a list of tuples containing (entry_name, sequence, confidence).
    """
    sequences = []
    
    with open(fa_file_path, 'r') as file:
        lines = file.readlines()
        
        # Skip first entry, process entries 2-11
        for i in range(1, 11):
            if i*2 >= len(lines):  # Safety check
                break
                
            # Process header line
            header = lines[i*2].strip()
            if header.startswith('>'):
                header = header[1:]  # Remove the '>' symbol
            header_parts = header.split(',')
            
            # Extract base name (before first comma)
            base_name = header_parts[0]
            
            # Extract ID number
            id_match = re.search(r'id=(\d+)', header)
            id_num = id_match.group(1) if id_match else str(i)
            
            # Extract confidence
            conf_match = re.search(r'ligand_confidence=(\d+\.\d+)', header)
            confidence = conf_match.group(1) if conf_match else "N/A"
            
            # Process sequence line
            sequence_line = lines[i*2 + 1].strip()
            # Extract the 10 amino acids after ':'
            sequence = sequence_line.split(':')[1] if ':' in sequence_line else ""
            
            # Create entry name
            entry_name = f"{base_name}_{id_num}"
            
            sequences.append((entry_name, sequence, confidence))
    
    return sequences

def process_all_fa_files(root_directory, pdb_root_directory):
    """
    Process FA files and find matching PDB files.
    """
    results = {}
    
    fa_files_found = False
    for root, dirs, files in os.walk(root_directory):
        if os.path.basename(root) == 'seqs':
            fa_files = [f for f in files if f.endswith('.fa')]
            if fa_files:
                fa_files_found = True
                for file in fa_files:
                    fa_path = os.path.join(root, file)
                    try:
                        # print(f"Processing FA file: {fa_path}")
                        sequences = extract_sequence_info(fa_path)
                        print(sequences)
                        if not sequences:  # Skip if no sequences were extracted
                            print(f"No sequences found in {fa_path}")
                            continue
                            
                        # Find corresponding colabfold_output directory
                        relative_path = os.path.relpath(root, root_directory)
                        # colabfold_dir = os.path.join(pdb_root_directory, 
                        #                            os.path.dirname(relative_path),
                        #                            'colabfold_output')
                        
                        # if os.path.exists(colabfold_dir):
                        #     pass
                        #     # print(f"Found colabfold directory: {colabfold_dir}")
                        # else:
                        #     print(f"No colabfold directory found at: {colabfold_dir}")
                        
                        # Add PDB paths and pLDDT scores to results
                        for i, (entry_name, sequence, confidence) in enumerate(sequences):
                            plddt = None
                            if os.path.exists(pdb_root_directory):
                                pdb_file = find_matching_pdb(entry_name, pdb_root_directory)
                                if pdb_file:
                                    # print(f"Found matching PDB for {entry_name}: {os.path.basename(pdb_file)}")
                                    plddt = calculate_plddt_chainB(pdb_file)
                            sequences[i] = (entry_name, sequence, confidence, plddt)
                        
                        results[fa_path] = sequences
                    except Exception as e:
                        print(f"Error processing {fa_path}: {str(e)}")
                        continue
    
    if not fa_files_found:
        print(f"No .fa files found in any 'seqs' directory under {root_directory}")
        print("Please check your directory structure and file patterns.")
    
    return results

def save_results(results, base_output_name):
    """
    Save results to Excel with additional pLDDT column.
    """
    # Define reference sequence and get amino acid properties
    ref_sequence = 'DDFSKQLQQS'
    aa_columns = list(ref_sequence)
    aa_properties = get_aa_properties()
    
    # Convert results to DataFrame format
    data = []
    for fa_path, sequences in results.items():
        for entry_name, sequence, confidence, plddt in sequences:
            row_data = {
                'File': fa_path,
                'Entry_Name': entry_name,
                'Confidence': confidence,
                'pLDDT_ChainB': plddt if plddt is not None else 'N/A'
            }
            
            # Split sequence into individual amino acids
            sequence_list = list(sequence)
            for i, aa in enumerate(aa_columns):
                if i < len(sequence_list):
                    row_data[aa] = sequence_list[i]
                else:
                    row_data[aa] = ''
            
            data.append(row_data)
    
    # Check if we have any data
    if not data:
        print("No data was found to process. Please check your input directories and file patterns.")
        return
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Calculate matches
    def count_exact_matches(row, ref_sequence, aa_columns):
        return sum(row[col] == ref_aa for col, ref_aa in zip(aa_columns, ref_sequence))
    
    def count_property_matches(row, ref_sequence, aa_columns, aa_properties):
        count = 0
        for col, ref_aa in zip(aa_columns, ref_sequence):
            if row[col] and ref_aa in aa_properties and row[col] in aa_properties:
                if aa_properties[row[col]]['property'] == aa_properties[ref_aa]['property']:
                    count += 1
        return count
    
    # Add matching count columns
    df['Exact_Matches'] = df.apply(lambda row: count_exact_matches(row, ref_sequence, aa_columns), axis=1)
    df['Property_Matches'] = df.apply(lambda row: count_property_matches(row, ref_sequence, aa_columns, aa_properties), axis=1)
    
    # Reorder columns
    columns = ['File', 'Entry_Name', 'Confidence', 'pLDDT_ChainB'] + aa_columns + ['Exact_Matches', 'Property_Matches']
    df = df[columns]
    
    # Save as Excel with formatting
    excel_file = f"{base_output_name}.xlsx"
    df.to_excel(excel_file, index=False)
    
    # Add formatting to Excel file
    wb = load_workbook(excel_file)
    ws = wb.active
    
    # Center alignment for all cells
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal='center', vertical='center')
    
    # Make headers bold
    for cell in ws[1]:
        cell.font = Font(bold=True)
    
    # Color amino acids based on physical properties
    start_row = 2
    start_col = 5  # Adjusted for new pLDDT column
    
    # Color header row
    for col, ref_aa in enumerate(ref_sequence):
        header_cell = ws.cell(row=1, column=start_col + col)
        if ref_aa in aa_properties:
            header_cell.fill = PatternFill(start_color=aa_properties[ref_aa]['color'],
                                         end_color=aa_properties[ref_aa]['color'],
                                         fill_type='solid')
    
    # Color amino acids in data rows
    for row in range(start_row, ws.max_row + 1):
        for col in range(len(aa_columns)):
            cell = ws.cell(row=row, column=start_col + col)
            if cell.value in aa_properties:
                cell.fill = PatternFill(start_color=aa_properties[cell.value]['color'],
                                      end_color=aa_properties[cell.value]['color'],
                                      fill_type='solid')
    
    # Save the formatted Excel file
    wb.save(excel_file)
    
    # Save as CSV and TSV
    csv_file = f"{base_output_name}.csv"
    df.to_csv(csv_file, index=False)
    
    tsv_file = f"{base_output_name}.tsv"
    df.to_csv(tsv_file, sep='\t', index=False)
#%%
if __name__ == "__main__":
    # Directory paths
    fa_root_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_new/mBG17_5000"
    pdb_root_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_new/AF2_001"
    base_output_name = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_new/sequence_results"
    
    print(f"Starting to process files from:")
    print(f"FA files directory: {fa_root_directory}")
    print(f"PDB files directory: {pdb_root_directory}")
    print(f"Output will be saved to: {base_output_name}.*\n")
    
    print("Processing FA and PDB files...")
    results = process_all_fa_files(fa_root_directory, pdb_root_directory)
    
    print("\nSaving results...")
    save_results(results, base_output_name)
    
    print(f"\nResults saved as:")
    print(f"- {base_output_name}.xlsx (with color highlighting and formatting)")
    print(f"- {base_output_name}.csv")
    print(f"- {base_output_name}.tsv")
    
    # Print summary
    total_files = len(results)
    total_sequences = sum(len(sequences) for sequences in results.values())
    print(f"\nSummary:")
    print(f"Processed {total_files} FA files")
    print(f"Extracted {total_sequences} sequences")