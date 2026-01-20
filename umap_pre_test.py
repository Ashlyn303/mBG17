#%%
#!/usr/bin/env python3
"""
Quick test to extract and examine peptide data
Run this first to verify your PDB files are being read correctly
"""

import os
import numpy as np
from Bio.PDB import PDBParser
from collections import Counter
import matplotlib.pyplot as plt

def quick_peptide_analysis(pdb_folder):
    """Quick analysis to check peptide extraction"""
    parser = PDBParser(QUIET=True)
    
    peptide_sequences = {}
    peptide_coords = {}
    
    # 3-letter to 1-letter amino acid conversion
    aa_convert = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }
    
    print(f"Scanning folder: {pdb_folder}")
    pdb_files = [f for f in os.listdir(pdb_folder) if f.endswith('.pdb')]
    print(f"Found {len(pdb_files)} PDB files")
    
    for pdb_file in pdb_files[:5]:  # Test first 5 files
        try:
            filepath = os.path.join(pdb_folder, pdb_file)
            structure = parser.get_structure('design', filepath)
            
            print(f"\n--- Processing {pdb_file} ---")
            
            # Check available chains
            for model in structure:
                print(f"Available chains: {list(model.get_chains())}")
                
                if 'B' in model:
                    chain_b = model['B']
                    sequence = ""
                    coords = []
                    
                    print("Chain B residues:")
                    for i, residue in enumerate(chain_b):
                        resname = residue.get_resname()
                        print(f"  {i+1}: {resname}", end="")
                        
                        if residue.has_id('CA'):
                            aa_code = aa_convert.get(resname, 'X')
                            sequence += aa_code
                            ca_atom = residue['CA']
                            coords.append(ca_atom.get_coord())
                            print(f" -> {aa_code} at {ca_atom.get_coord()}")
                        else:
                            print(" (no CA atom)")
                    
                    print(f"Final sequence: {sequence} (length: {len(sequence)})")
                    
                    if len(sequence) == 10:
                        design_name = pdb_file.replace('.pdb', '')
                        peptide_sequences[design_name] = sequence
                        peptide_coords[design_name] = np.array(coords)
                        print("✓ Successfully extracted")
                    else:
                        print(f"✗ Wrong length (expected 10, got {len(sequence)})")
                else:
                    print("No chain B found!")
                    
        except Exception as e:
            print(f"Error processing {pdb_file}: {e}")
    
    print(f"\n=== SUMMARY ===")
    print(f"Successfully extracted {len(peptide_sequences)} peptide sequences")
    
    if peptide_sequences:
        # Show sequence diversity
        sequences = list(peptide_sequences.values())
        print(f"\nSequence examples:")
        for i, (name, seq) in enumerate(list(peptide_sequences.items())[:10]):
            print(f"  {name}: {seq}")
        
        # Amino acid frequency analysis
        print(f"\nAmino acid frequency across all sequences:")
        all_aas = ''.join(sequences)
        aa_counts = Counter(all_aas)
        for aa, count in aa_counts.most_common():
            percentage = (count / len(all_aas)) * 100
            print(f"  {aa}: {count:3d} ({percentage:5.1f}%)")
        
        # Position-specific analysis
        print(f"\nPosition-specific diversity:")
        for pos in range(10):
            pos_aas = [seq[pos] for seq in sequences]
            unique_aas = len(set(pos_aas))
            most_common = Counter(pos_aas).most_common(1)[0]
            print(f"  Pos {pos+1}: {unique_aas} different AAs, most common: {most_common[0]} ({most_common[1]}/{len(sequences)})")
        
        # Simple distance calculation (Hamming)
        print(f"\nPairwise Hamming distances (first 5x5):")
        seq_list = sequences[:5]
        print("     ", end="")
        for i in range(len(seq_list)):
            print(f"{i:6d}", end="")
        print()
        
        for i in range(len(seq_list)):
            print(f"{i:3d}: ", end="")
            for j in range(len(seq_list)):
                hamming_dist = sum(a != b for a, b in zip(seq_list[i], seq_list[j]))
                print(f"{hamming_dist:6d}", end="")
            print()
        
        return peptide_sequences, peptide_coords
    
    else:
        print("No sequences extracted - check your PDB files!")
        return None, None

# Test the function
if __name__ == "__main__":
    pdb_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_plddt_90_all"
    sequences, coords = quick_peptide_analysis(pdb_folder)