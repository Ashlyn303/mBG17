import argparse
import pandas as pd
from pathlib import Path

# Mapping of 3-letter amino acid codes to 1-letter codes
AA_MAP = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'ASX': 'N', 'GLX': 'Q', 'SEC': 'U', 'PYL': 'O', 'XAA': 'X',
}

def extract_pdb_info(pdb_path: Path):
    """
    Extracts sequences and average pLDDT from all chains in a PDB file.
    Returns a dictionary mapping chain-specific keys to values.
    """
    chains_seq = {}
    chains_plddt = {}
    
    if not pdb_path.exists():
        return {}

    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    res_name = line[17:20].strip()
                    chain_id = line[21].strip()
                    if not chain_id:
                        chain_id = "A" # Default
                    
                    # Extract pLDDT (B-factor column)
                    try:
                        plddt = float(line[60:66].strip())
                    except ValueError:
                        plddt = 0.0
                    
                    if chain_id not in chains_seq:
                        chains_seq[chain_id] = []
                        chains_plddt[chain_id] = []
                    
                    chains_seq[chain_id].append(AA_MAP.get(res_name, 'X'))
                    chains_plddt[chain_id].append(plddt)
        
        # Aggregate info
        pdb_info = {}
        for cid in chains_seq:
            pdb_info[f"Sequence_{cid}"] = "".join(chains_seq[cid])
            if chains_plddt[cid]:
                avg_val = sum(chains_plddt[cid]) / len(chains_plddt[cid])
                # Normalize to 0-1 if it looks like 0-100 scale
                if avg_val > 1.0:
                    avg_val /= 100.0
                pdb_info[f"Mean_pLDDT_{cid}"] = avg_val
            else:
                pdb_info[f"Mean_pLDDT_{cid}"] = 0.0
                
        return pdb_info
            
    except Exception as e:
        print(f"Error parsing PDB {pdb_path}: {e}")
        return {}

def parse_ipsae_file(ipsae_path: Path):
    """
    Parses the ipSAE output text file.
    Returns a dataframe of the metrics.
    """
    try:
        with open(ipsae_path, 'r') as f:
            lines = f.readlines()
        
        header_line_idx = -1
        for i, line in enumerate(lines):
            if line.strip().startswith("Chn1"):
                header_line_idx = i
                break
        
        if header_line_idx == -1:
            print(f"Warning: No header found in {ipsae_path}")
            return pd.DataFrame()

        df = pd.read_csv(ipsae_path, skiprows=header_line_idx, sep=r'\s+')
        return df

    except Exception as e:
        print(f"Error parsing {ipsae_path}: {e}")
        return pd.DataFrame()

def main():
    parser = argparse.ArgumentParser(description="Aggregate all ipSAE metrics from a folder and include PDB data.")
    parser.add_argument("input_folder", type=Path, help="Folder containing ipSAE .txt files")
    parser.add_argument("output_csv", type=Path, help="Path to output CSV file")
    parser.add_argument("--pdb_folder", type=Path, help="Folder containing corresponding .pdb files", default=None)
    
    args = parser.parse_args()
    
    input_folder = args.input_folder
    if not input_folder.exists():
        print(f"Error: {input_folder} does not exist.")
        return

    candidate_files = list(input_folder.glob("*.txt"))
    ipsae_files = [p for p in candidate_files if "_byres.txt" not in p.name]
    
    if not ipsae_files:
        print(f"No ipSAE files found in {input_folder}")
        return
        
    print(f"Found {len(ipsae_files)} ipSAE files. Processing...")
    
    all_rows = []
    
    for ipsae_file in ipsae_files:
        df = parse_ipsae_file(ipsae_file)
        if df.empty:
            continue
            
        df["InputFile"] = ipsae_file.name
        
        # Link PDB info if folder provided
        if args.pdb_folder:
            # Try fuzzy matching: find a PDB that is a prefix or has a shared prefix
            # The ipSAE file might have extra suffixes like '_30_08.txt'
            # The PDB might be the 'base' name.
            
            pdb_match = None
            
            # 1. Try exact match first
            pdb_path_exact = args.pdb_folder / (ipsae_file.stem + ".pdb")
            if pdb_path_exact.exists():
                pdb_match = pdb_path_exact
            else:
                # 2. Try stripping known suffixes
                short_name = ipsae_file.stem.replace("ipsae_", "").replace("_output", "")
                pdb_path_short = args.pdb_folder / (short_name + ".pdb")
                if pdb_path_short.exists():
                    pdb_match = pdb_path_short
                else:
                    # 3. Fuzzy search: Find PDBs in the folder and see if ipsae_file.stem starts with PDB stem
                    # or vice versa. Most AlphaFold columns are consistent in the beginning.
                    pdbs_in_folder = list(args.pdb_folder.glob("*.pdb"))
                    for p in pdbs_in_folder:
                        if p.stem in ipsae_file.stem or ipsae_file.stem in p.stem:
                            pdb_match = p
                            break
            
            if pdb_match:
                # print(f"Matched {ipsae_file.name} -> {pdb_match.name}") # DEBUG
                pdb_info = extract_pdb_info(pdb_match)
                for k, v in pdb_info.items():
                    df[k] = v
            else:
                print(f"Warning: Could not find matching PDB for {ipsae_file.name} in {args.pdb_folder}")
        
        all_rows.append(df)
        
    if not all_rows:
        print("No valid data extracted.")
        return
        
    final_df = pd.concat(all_rows, ignore_index=True)
    
    # Reorder columns: InputFile first
    cols = ["InputFile"] + [c for c in final_df.columns if c != "InputFile"]
    final_df = final_df[cols]
    
    final_df.to_csv(args.output_csv, index=False)
    print(f"Saved aggregated metrics with PDB data to {args.output_csv}")

if __name__ == "__main__":
    main()