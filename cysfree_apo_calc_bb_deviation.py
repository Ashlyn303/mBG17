#%%
#!/usr/bin/env python3

from Bio import PDB
from Bio.PDB import PDBIO, Superimposer, Structure, Model
import numpy as np
from typing import List, Tuple, Any, Dict

def get_sequence_for_range(structure: Any, chain_id: str, start_res: int, end_res: int) -> str:
    """
    Extract sequence for a specified residue range from a structure.
    
    Args:
        structure: BioPython Structure object
        chain_id: Chain identifier
        start_res: Starting residue number
        end_res: Ending residue number
    
    Returns:
        String of one-letter amino acid codes
    """
    three_to_one = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }
    
    sequence = ""
    for model in structure:
        if chain_id in model:
            chain = model[chain_id]
            for residue in chain:
                if start_res <= residue.id[1] <= end_res:
                    resname = residue.get_resname()
                    if resname in three_to_one:
                        sequence += three_to_one[resname]
                    else:
                        sequence += 'X'  # For non-standard residues
    return sequence

def extract_residue_range(structure: Any, chain_id: str, residue_ranges: List[Tuple[int, int]]) -> List[List[Any]]:
    """
    Extract Cα atoms for specified residue ranges from a structure.
    
    Args:
        structure: BioPython Structure object
        chain_id: Chain identifier
        residue_ranges: List of tuples containing (start_res, end_res) for each range
    
    Returns:
        List of lists containing Cα atom objects for each range
    """
    all_ranges_atoms = []
    
    for start_res, end_res in residue_ranges:
        range_atoms = []
        for model in structure:
            if chain_id in model:
                chain = model[chain_id]
                for residue in chain:
                    if start_res <= residue.id[1] <= end_res:
                        if 'CA' in residue:
                            range_atoms.append(residue['CA'])
        all_ranges_atoms.append(range_atoms)
    
    return all_ranges_atoms

def calculate_rmsd(atoms1: List[Any], atoms2: List[Any]) -> float:
    """
    Calculate RMSD between two lists of atoms.
    
    Args:
        atoms1: List of atoms from first structure
        atoms2: List of atoms from second structure
    
    Returns:
        RMSD value
    """
    if len(atoms1) != len(atoms2):
        raise ValueError(f"Number of atoms must be equal in both structures. Got {len(atoms1)} and {len(atoms2)} atoms")
    
    coords1 = np.array([atom.get_coord() for atom in atoms1])
    coords2 = np.array([atom.get_coord() for atom in atoms2])
    
    diff = coords1 - coords2
    rmsd = np.sqrt(np.sum(diff * diff) / len(atoms1))
    return rmsd

def save_aligned_structures(ref_struct, mobile_struct, output_file):
    """
    Save both reference and aligned mobile structure to separate PDB files.
    
    Args:
        ref_struct: Reference structure
        mobile_struct: Aligned mobile structure
        output_file: Base output PDB file path
    """
    # Split the output filename to add suffixes
    base_name = output_file.rsplit('.', 1)[0]
    ext = output_file.rsplit('.', 1)[1] if '.' in output_file else 'pdb'
    
    # Save reference structure
    ref_file = f"{base_name}_ref.{ext}"
    io = PDBIO()
    io.set_structure(ref_struct)
    io.save(ref_file)
    
    # Save aligned mobile structure
    mobile_file = f"{base_name}_aligned.{ext}"
    io = PDBIO()
    io.set_structure(mobile_struct)
    io.save(mobile_file)
    
    print(f"\nStructures saved as:")
    print(f"Reference structure: {ref_file}")
    print(f"Aligned structure: {mobile_file}")

def align_and_calculate(ref_file: str, mobile_file: str, 
                       chain_id_ref: str, chain_id_mobile: str,
                       ref_align_range: List[Tuple[int, int]],
                       mobile_align_range: List[Tuple[int, int]],
                       rmsd_ranges: List[Tuple[int, int]], 
                       output_file: str = None) -> Tuple[List[Tuple[Tuple[int, int], float]], float, Dict[str, str]]:
    """
    Align structures based on different ranges for reference and mobile structures,
    then calculate RMSD for specified ranges.
    """
    parser = PDB.PDBParser(QUIET=True)
    
    ref_struct = parser.get_structure('reference', ref_file)
    mobile_struct = parser.get_structure('mobile', mobile_file)
    
    # Get sequences for all ranges
    sequences = {
        'ref_align': [],
        'mobile_align': [],
        'ref_rmsd': [],
        'mobile_rmsd': []
    }
    
    # Get sequences for alignment ranges
    for (ref_start, ref_end), (mob_start, mob_end) in zip(ref_align_range, mobile_align_range):
        ref_seq = get_sequence_for_range(ref_struct, chain_id_ref, ref_start, ref_end)
        mob_seq = get_sequence_for_range(mobile_struct, chain_id_mobile, mob_start, mob_end)
        sequences['ref_align'].append((ref_seq, (ref_start, ref_end)))
        sequences['mobile_align'].append((mob_seq, (mob_start, mob_end)))
    
    # Get sequences for RMSD ranges
    for start, end in rmsd_ranges:
        ref_seq = get_sequence_for_range(ref_struct, chain_id_ref, start, end)
        mob_seq = get_sequence_for_range(mobile_struct, chain_id_mobile, start, end)
        sequences['ref_rmsd'].append((ref_seq, (start, end)))
        sequences['mobile_rmsd'].append((mob_seq, (start, end)))
    
    # Extract Cα atoms for alignment
    ref_align_atoms = []
    for range_start, range_end in ref_align_range:
        atoms = extract_residue_range(ref_struct, chain_id_ref, [(range_start, range_end)])[0]
        ref_align_atoms.extend(atoms)
    
    mobile_align_atoms = []
    for range_start, range_end in mobile_align_range:
        atoms = extract_residue_range(mobile_struct, chain_id_mobile, [(range_start, range_end)])[0]
        mobile_align_atoms.extend(atoms)
    
    if not ref_align_atoms or not mobile_align_atoms:
        raise ValueError(f"No Cα atoms found in alignment ranges")
    
    if len(ref_align_atoms) != len(mobile_align_atoms):
        raise ValueError(f"Number of alignment atoms must match. Reference: {len(ref_align_atoms)}, Mobile: {len(mobile_align_atoms)}")
    
    # Perform superposition
    sup = Superimposer()
    sup.set_atoms(ref_align_atoms, mobile_align_atoms)
    
    # Apply transformation to the entire mobile structure
    sup.apply(mobile_struct.get_atoms())
    
    # Calculate RMSD for each specified range
    rmsd_results = []
    ref_rmsd_atoms = extract_residue_range(ref_struct, chain_id_ref, rmsd_ranges)
    mobile_rmsd_atoms = extract_residue_range(mobile_struct, chain_id_mobile, rmsd_ranges)
    
    for i, ((start, end), ref_atoms, mobile_atoms) in enumerate(zip(rmsd_ranges, ref_rmsd_atoms, mobile_rmsd_atoms)):
        if not ref_atoms or not mobile_atoms:
            print(f"Warning: No Cα atoms found in RMSD range {start}-{end}")
            continue
        
        if len(ref_atoms) != len(mobile_atoms):
            print(f"Warning: Different number of atoms in range {start}-{end}")
            continue
            
        rmsd = calculate_rmsd(ref_atoms, mobile_atoms)
        rmsd_results.append(((start, end), rmsd))
    
    # Save aligned structures if output file is specified
    if output_file:
        save_aligned_structures(ref_struct, mobile_struct, output_file)
    
    return rmsd_results, sup.rms, sequences

if __name__ == "__main__":
    # Define your input parameters here
    reference_pdb = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/anti-HIV_Utag/apo.pdb"    # Reference structure path
    mobile_pdb = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/anti-HIV_Utag/cysfree.pdb"   # Structure to be aligned
    
    # Chain identifiers
    chain_id_ref = "A"      # Chain in reference structure
    chain_id_mobile = "A"   # Chain in mobile structure
    
    ### Range 1 ###
    # ref_align_ranges = [
    #     (2, 6),       # First alignment region in reference
    # ]
    
    # mobile_align_ranges = [
    #     (2, 6),       # First alignment region in mobile
    # ]
    
    # # Multiple ranges for RMSD calculation
    # rmsd_ranges = [
    #     (20, 24),       # Calculate RMSD for residues 1-50
    #     (94, 98),     # Calculate RMSD for residues 51-100
    # ]
    
    ### Range 2 ###
    # ref_align_ranges = [
    #     (20, 24),       # First alignment region in reference
    # ]
    
    # mobile_align_ranges = [
    #     (20, 24),       # First alignment region in mobile
    # ]
    
    # # Multiple ranges for RMSD calculation
    # rmsd_ranges = [
    #     (2, 6),       # Calculate RMSD for residues 1-50
    #     (94, 98),     # Calculate RMSD for residues 51-100
    # ]
    
    ### Range 3 ###
    # ref_align_ranges = [
    #     (94, 98),       # First alignment region in reference
    # ]
    
    # mobile_align_ranges = [
    #     (94, 98),       # First alignment region in mobile
    # ]
    
    # # Multiple ranges for RMSD calculation
    # rmsd_ranges = [
    #     (2, 6),       # Calculate RMSD for residues 1-50
    #     (20, 24),     # Calculate RMSD for residues 51-100
    # ]
    
    ### Range 4 ###
    # ref_align_ranges = [
    #     (161, 165),       # First alignment region in reference
    # ]
    
    # mobile_align_ranges = [
    #     (161, 165),       # First alignment region in mobile
    # ]
    
    # # Multiple ranges for RMSD calculation
    # rmsd_ranges = [
    #     (230, 234),       # Calculate RMSD for residues 1-50
    # ]
    
    ### Range 5 ###
    ref_align_ranges = [
        (230, 234),       # First alignment region in reference
    ]
    
    mobile_align_ranges = [
        (230, 234),       # First alignment region in mobile
    ]
    
    # Multiple ranges for RMSD calculation
    rmsd_ranges = [
        (161, 165),       # Calculate RMSD for residues 1-50
    ]
    
    output_pdb = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/anti-HIV_Utag/aligned_structure.pdb"  # Output file path
    
    
    try:
        results, alignment_rmsd, sequences = align_and_calculate(
            reference_pdb,
            mobile_pdb,
            chain_id_ref,
            chain_id_mobile,
            ref_align_ranges,
            mobile_align_ranges,
            rmsd_ranges,
            output_pdb
        )
        
        # Print alignment regions
        print("\nAlignment regions:")
        for i in range(len(ref_align_ranges)):
            print(f"\nRegion {i+1}:")
            ref_seq = sequences['ref_align'][i][0]
            mob_seq = sequences['mobile_align'][i][0]
            ref_range = ref_align_ranges[i]
            mob_range = mobile_align_ranges[i]
            print(f"Reference ({ref_range[0]}-{ref_range[1]}): {ref_seq}")
            print(f"Mobile    ({mob_range[0]}-{mob_range[1]}): {mob_seq}")
        print(f"\nAlignment RMSD: {alignment_rmsd:.3f} Å")
        
        # Print RMSD regions
        print("\nRMSD calculation regions:")
        for i, ((start, end), rmsd) in enumerate(results):
            ref_seq = sequences['ref_rmsd'][i][0]
            mob_seq = sequences['mobile_rmsd'][i][0]
            print(f"\nResidues {start}-{end} (RMSD: {rmsd:.3f} Å)")
            print(f"Reference: {ref_seq}")
            print(f"Mobile   : {mob_seq}")
        
        if output_pdb:
            print(f"\nAligned structure saved to: {output_pdb}")
            print("(Model 0: Reference structure, Model 1: Aligned mobile structure)")
            
    except Exception as e:
        print(f"Error: {str(e)}")


#%%