#!/usr/bin/env python3
import os
import sys
import argparse

# Mapping of 3-letter amino acid codes to 1-letter codes
AA_MAP = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'ASX': 'N', 'GLX': 'Q', 'SEC': 'U', 'PYL': 'O', 'XAA': 'X',
}

def get_sequence_from_pdb(pdb_path):
    """
    Extracts sequences from all chains in a PDB file.
    Returns a dictionary mapping chain IDs to sequences.
    """
    chains = {}
    if not os.path.exists(pdb_path):
        print(f"Warning: File {pdb_path} not found.")
        return chains

    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    res_name = line[17:20].strip()
                    chain_id = line[21].strip()
                    if not chain_id:
                        chain_id = "A" # Default to A if empty
                    
                    if chain_id not in chains:
                        chains[chain_id] = []
                    
                    aa = AA_MAP.get(res_name, 'X')
                    chains[chain_id].append(aa)
        
        # Join characters to form strings
        for chain_id in chains:
            chains[chain_id] = "".join(chains[chain_id])
            
    except Exception as e:
        print(f"Error parsing {pdb_path}: {e}")
        
    return chains

def main():
    parser = argparse.ArgumentParser(description="Generate a single FASTA file from a folder of PDB files for AlphaFold2 input.")
    parser.add_argument("input_folder", help="Path to the folder containing .pdb files")
    parser.add_argument("output_fasta", help="Path to the output FASTA file")
    
    # Optional arguments
    parser.add_argument("--exclude_chains", help="Comma-separated chain IDs to exclude", default="")
    
    if len(sys.argv) < 3:
        parser.print_help()
        sys.exit(1)
        
    args = parser.parse_args()
    
    input_folder = args.input_folder
    output_fasta = args.output_fasta
    exclude_chains = set(args.exclude_chains.split(",")) if args.exclude_chains else set()

    if not os.path.isdir(input_folder):
        print(f"Error: {input_folder} is not a directory.")
        sys.exit(1)

    pdb_files = [f for f in os.listdir(input_folder) if f.endswith('.pdb')]
    pdb_files.sort()

    if not pdb_files:
        print(f"No .pdb files found in {input_folder}.")
        sys.exit(1)

    print(f"Found {len(pdb_files)} PDB files. Processing...")

    with open(output_fasta, 'w') as out_f:
        for pdb_file in pdb_files:
            pdb_path = os.path.join(input_folder, pdb_file)
            name = os.path.splitext(pdb_file)[0]
            
            chains = get_sequence_from_pdb(pdb_path)
            
            if not chains:
                print(f"Warning: No sequences found in {pdb_file}. Skipping.")
                continue
                
            # Filter and sort chain IDs to ensure consistent order
            sorted_chain_ids = sorted([cid for cid in chains.keys() if cid not in exclude_chains])
            
            if not sorted_chain_ids:
                print(f"Warning: All chains excluded or no chains found in {pdb_file}. Skipping.")
                continue
                
            # Join sequences with ':' for AlphaFold2 Multimer format
            full_sequence = ":".join([chains[cid] for cid in sorted_chain_ids])
            
            out_f.write(f">{name}\n")
            out_f.write(f"{full_sequence}\n")
            
    print(f"Successfully generated {output_fasta}")

if __name__ == "__main__":
    main()
