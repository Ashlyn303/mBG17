#%%
import os
import glob

def analyze_fasta(file_path):
    """
    Analyzes a FASTA file to find sequences where chain B contains at least one of:
    D1, Q6, or Q8.
    
    Args:
        file_path (str): Path to the FASTA file
        
    Returns:
        list: List of sequence numbers that match the criteria
    """
    matching_sequences = []
    current_sequence_num = None
    
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if line.startswith('>'):
                # Extract sequence number from the header
                current_sequence_num = int(line.split('_')[1])
            elif line and current_sequence_num is not None:
                # Split the sequence into chain A and chain B
                chains = line.split(':')
                if len(chains) == 2:
                    chain_b = chains[1]
                    if len(chain_b) >= 8:  # Ensure chain B is long enough
                        # Check if any of the residues match
                        if (chain_b[0] == 'D' or    # D1
                            chain_b[5] == 'Q' or    # Q6
                            chain_b[8] == 'Q'):     # Q9
                            matching_sequences.append(current_sequence_num)
    
    return sorted(matching_sequences)

def delete_pdb_files(pdb_folder_path, sequence_numbers):
    """
    Deletes PDB files corresponding to the given sequence numbers.
    
    Args:
        pdb_folder_path (str): Path to the folder containing PDB files
        sequence_numbers (list): List of sequence numbers to delete
    
    Returns:
        tuple: (number of files deleted, list of deleted files)
    """
    deleted_files = []
    
    for seq_num in sequence_numbers:
        # Construct the pattern for matching PDB files
        pattern = os.path.join(pdb_folder_path, f"Sequence_{seq_num}_*.pdb")
        matching_files = glob.glob(pattern)
        
        # Delete each matching file
        for file_path in matching_files:
            try:
                os.remove(file_path)
                deleted_files.append(os.path.basename(file_path))
            except Exception as e:
                print(f"Error deleting {file_path}: {str(e)}")
    
    return len(deleted_files), deleted_files

def main():
    # Replace these paths with your actual paths
    # fasta_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/output_high_occur.fasta' 
    # pdb_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/Library_Design_without_WT/out.mBG17_comb_library_001_LIB1'
    
    # First, get the list of sequence numbers to delete
    matching_sequences = analyze_fasta(fasta_file)
    print(f"\nFound {len(matching_sequences)} sequences with D1, Q6, or Q9 in chain B.")
    print("Sequence numbers:", matching_sequences)
    
    # Confirm with user before deletion
    response = input(f"\nAre you sure you want to delete PDB files for {len(matching_sequences)} sequences? (yes/no): ")
    if response.lower() != 'yes':
        print("Operation cancelled.")
        return
    
    # Delete the corresponding PDB files
    num_deleted, deleted_files = delete_pdb_files(pdb_folder, matching_sequences)
    
    # Print results
    print(f"\nDeleted {num_deleted} PDB files.")
    print("\nDeleted files:")
    for file in deleted_files:
        print(file)

if __name__ == "__main__":
    main()

# %%
