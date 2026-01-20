#%%
import os
import shutil
import glob
from pathlib import Path

def extract_plddt_from_pdb(pdb_file):
    """
    Extract pLDDT scores from a PDB file for chain B.
    pLDDT scores are typically stored in the B-factor column of ATOM records.
    
    Args:
        pdb_file (str): Path to the PDB file
        
    Returns:
        list: pLDDT scores for chain B atoms, or empty list if no chain B found
    """
    plddt_scores = []
    
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                # Check for ATOM records in chain B
                if line.startswith('ATOM') and len(line) >= 22:
                    chain_id = line[21:22].strip()
                    if chain_id == 'B':
                        # Extract B-factor (pLDDT) from columns 61-66
                        try:
                            plddt = float(line[60:66].strip())
                            plddt_scores.append(plddt)
                        except (ValueError, IndexError):
                            continue
                            
    except Exception as e:
        print(f"Error reading {pdb_file}: {e}")
        return []
    
    return plddt_scores

def calculate_mean_plddt(plddt_scores):
    """
    Calculate mean pLDDT score.
    
    Args:
        plddt_scores (list): List of pLDDT scores
        
    Returns:
        float: Mean pLDDT score, or 0 if empty list
    """
    if not plddt_scores:
        return 0
    return sum(plddt_scores) / len(plddt_scores)

def filter_pdb_files(input_folder, output_folder, min_plddt=80.0):
    """
    Filter PDB files based on chain B mean pLDDT score.
    
    Args:
        input_folder (str): Path to folder containing PDB files
        output_folder (str): Path to output folder for filtered files
        min_plddt (float): Minimum mean pLDDT threshold (default: 80.0)
    """
    # Create output folder if it doesn't exist
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Find all PDB files in input folder
    pdb_pattern = os.path.join(input_folder, "*.pdb")
    pdb_files = glob.glob(pdb_pattern)
    
    if not pdb_files:
        print(f"No PDB files found in {input_folder}")
        return
    
    print(f"Found {len(pdb_files)} PDB files to process...")
    
    copied_count = 0
    no_chain_b_count = 0
    
    for pdb_file in pdb_files:
        filename = os.path.basename(pdb_file)
        print(f"Processing {filename}...", end=" ")
        
        # Extract pLDDT scores for chain B
        plddt_scores = extract_plddt_from_pdb(pdb_file)
        
        if not plddt_scores:
            print(f"No chain B found or no valid pLDDT scores")
            no_chain_b_count += 1
            continue
        
        # Calculate mean pLDDT
        mean_plddt = calculate_mean_plddt(plddt_scores)
        print(f"Chain B mean pLDDT: {mean_plddt:.2f}", end=" ")
        
        # Check if meets threshold
        if mean_plddt >= min_plddt:
            # Copy file to output folder
            output_path = os.path.join(output_folder, filename)
            try:
                shutil.copy2(pdb_file, output_path)
                print("✓ COPIED")
                copied_count += 1
            except Exception as e:
                print(f"✗ COPY FAILED: {e}")
        else:
            print("✗ Below threshold")
    
    print(f"\nSummary:")
    print(f"Total files processed: {len(pdb_files)}")
    print(f"Files copied: {copied_count}")
    print(f"Files without chain B: {no_chain_b_count}")
    print(f"Files below threshold: {len(pdb_files) - copied_count - no_chain_b_count}")

def main():
    """
    Main function to run the PDB filtering script.
    """
    # Configuration - modify these paths as needed
    input_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/AF2_001_FineNet"  # Folder containing PDB files
    output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/pLDDT_90_FineNet"  # Output folder for filtered files
    min_plddt_threshold = 90.0  # Minimum mean pLDDT threshold
    
    print(f"PDB Chain B pLDDT Filter Script")
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Minimum pLDDT threshold: {min_plddt_threshold}")
    print("-" * 50)
    
    # Check if input folder exists
    if not os.path.exists(input_folder):
        print(f"Error: Input folder '{input_folder}' does not exist!")
        print("Please create the folder and add your PDB files, or modify the input_folder variable.")
        return
    
    # Run the filtering
    filter_pdb_files(input_folder, output_folder, min_plddt_threshold)

if __name__ == "__main__":
    main()
#%%