from Bio.PDB import PDBParser, NeighborSearch, PPBuilder
from Bio.PDB.DSSP import DSSP
import os
import subprocess
from colorama import Fore
import colorama
import re
import numpy as np
import csv
import shutil  # For file operations

d0_out = 3
rmsd_cutoff = 10
plddt_cutoff = 0
flip_rmsd_threshold = 5  # New parameter: RMSD threshold for trying flipped sequence
# Path to the MUSCLE executable
MMalign_exe = "/home/tagteam/code/MMalign/MMalign{0}".format(d0_out)

# Load the structure
structure1 = '../mBG17_scFv_epitope.pdb'
colorama.init(autoreset=True)

# Specify the CSV file path
csv_file_2 = 'mmalign_{0}_ansgstrom_alignment_RMSD_{1}_cutoff_pLDDT_{2}.csv'.format(d0_out, rmsd_cutoff, plddt_cutoff) 
with open(csv_file_2, mode='w', newline='') as file2:
    writer2 = csv.writer(file2)
    writer2.writerow(['Model', 'RMSD', 'TM-score', 'pos1', 'pos2', 'pos3', 'pos4', 'pos5', 'pos6', 'pos7', 'pos8', 'pos9', 'pos10', 'Original seq.', '2nd structure','pLDDT', 'Structural Alignment', 'Flipped', 'Flip_RMSD', 'Flip_TM-score', 'Flip_pos1', 'Flip_pos2', 'Flip_pos3', 'Flip_pos4', 'Flip_pos5', 'Flip_pos6', 'Flip_pos7', 'Flip_pos8', 'Flip_pos9', 'Flip_pos10', 'Flip_Structural_Alignment'])

# Function to flip a PDB sequence
def create_flipped_pdb(input_file, output_file):
    """
    Create a flipped version of the PDB file where residues are in reverse order.
    This only works for simple cases and might need custom adjustments for complex structures.
    """
    p = PDBParser(QUIET=True)
    structure = p.get_structure("structure", input_file)
    
    # Create a temporary file with flipped coordinates
    with open(output_file, 'w') as out_file:
        # Get chain B atoms in reverse order by residue
        chain_b = structure[0]['B']
        residue_list = list(chain_b.get_residues())
        residue_list.reverse()  # Reverse the residue order
        
        # Write the header
        out_file.write("HEADER    FLIPPED STRUCTURE\n")
        
        # Write atoms for chain A as they are (if present)
        if 'A' in structure[0]:
            for residue in structure[0]['A']:
                for atom in residue:
                    line = atom.get_full_id()[3][1]
                    atom_line = f"ATOM  {atom.serial_number:5d} {atom.name:^4s}{atom.altloc:1s}{residue.resname:3s} {atom.get_parent().get_full_id()[2]:1s}{residue.id[1]:4d}{residue.id[2]:1s}   {atom.coord[0]:8.3f}{atom.coord[1]:8.3f}{atom.coord[2]:8.3f}{atom.occupancy:6.2f}{atom.bfactor:6.2f}          {atom.element:>2s}  \n"
                    out_file.write(atom_line)
        
        # Write atoms for chain B in reversed residue order
        atom_serial = 1
        for i, residue in enumerate(residue_list):
            new_resnum = i + 1  # Renumber from 1
            for atom in residue:
                atom_line = f"ATOM  {atom_serial:5d} {atom.name:^4s}{atom.altloc:1s}{residue.resname:3s} B{new_resnum:4d}{residue.id[2]:1s}   {atom.coord[0]:8.3f}{atom.coord[1]:8.3f}{atom.coord[2]:8.3f}{atom.occupancy:6.2f}{atom.bfactor:6.2f}          {atom.element:>2s}  \n"
                out_file.write(atom_line)
                atom_serial += 1
        
        out_file.write("END\n")
    
    return output_file

# Create directory for flipped structures if it doesn't exist
flipped_dir = 'flipped_pdb'
if not os.path.exists(flipped_dir):
    os.makedirs(flipped_dir)

# Create directory for MMalign output if it doesn't exist
mmalign_out_dir = 'out.MM_align'
if not os.path.exists(mmalign_out_dir):
    os.makedirs(mmalign_out_dir)

folder_path = 'AF2_001_4370_renamed'  # Replace with your actual folder path
p = PDBParser(QUIET=True)

# Iterate through all files in the folder
for filename in os.listdir(folder_path):
    # Check if the file is a PDB file
    if filename.endswith('.pdb'):
        file = folder_path + "/" + filename
        structure = p.get_structure("Your_Protein", file)
        peptide = structure[0]['B']

        dssp = DSSP(structure[0], file)
        ss = ''.join([dssp[k][2] for k in dssp.keys()])
        peptide_structure = ss[-10:]

        if 1:  # Always process (your original condition)
            ppb = PPBuilder(radius=4.0)  # Default is 3.8, adjust as needed
            # Iterate over all peptides built by PPBuilder
            structure2 = file
            output = f'{mmalign_out_dir}/MM_{filename}'
            bfactor_list=[]
            
            for pp in ppb.build_peptides(peptide):
                model = '{0}'.format(filename)
                print(Fore.GREEN + '{0}: {1}; {2}'.format(filename, pp.get_sequence(), peptide_structure))
                for residue in pp:
                    # Calculate the average B-factor for the atoms in each residue
                    b_factors = [atom.bfactor for atom in residue.get_atoms()]
                    if b_factors:  # Check if b_factors list is not empty
                        avg_bfactor = sum(b_factors) / len(b_factors)
                        print(f"Residue: {residue.resname}{residue.id[1]}, Avg B-factor: {avg_bfactor:.2f}")
                        bfactor_list.append(avg_bfactor)

            # --- Regular MMalign run ---
            # Construct the command as a string
            command = f"{MMalign_exe} {structure1} {structure2} -full T -outfmt -1 -o {output}"

            # Variables to store results
            original_rmsd = None
            original_tm_score = None
            original_struct_align = None
            original_align_list = []
            
            flipped_rmsd = None
            flipped_tm_score = None
            flipped_struct_align = None
            flipped_align_list = []
            is_flipped = "No"

            # Execute the command for original structure
            try:
                result = subprocess.run(command, check=True, shell=True, capture_output=True, text=True)
                
                # Extract the stdout (standard output)
                mmalign_output = result.stdout
                print(mmalign_output)
                
                # Parse the output with regex
                Aligned_lengths_pattern = re.compile(r"Aligned length= (\d+)")
                RMSDs_pattern = re.compile(r"RMSD=   (\d+\.\d+)")
                Seq_IDs_pattern = re.compile(r"Seq_ID=n_identical/n_aligned= (\d+\.\d+)")
                TM_scores_pattern = re.compile(r"TM-score= (\d+\.\d+)")
                Structure_align_pattern = re.compile(r"residues\)\n(.+)\n(.+)\n(.+)?", re.MULTILINE)
                
                # Find all matches in the output
                Aligned_lengths = Aligned_lengths_pattern.findall(mmalign_output)
                RMSDs = RMSDs_pattern.findall(mmalign_output)
                Seq_IDs = Seq_IDs_pattern.findall(mmalign_output)
                TM_scores = TM_scores_pattern.findall(mmalign_output)
                TM_scores = np.reshape(TM_scores, (3,2))
                Structure_align = Structure_align_pattern.findall(mmalign_output)
                
                Aligment_type = ['all chains', 'Chain A', 'Chain B']
                
                # Store original results
                if RMSDs:
                    original_rmsd = RMSDs[-1]
                if TM_scores.size > 0:
                    original_tm_score = TM_scores[-1][-1]
                if Structure_align:
                    original_struct_align = Structure_align[-1]
                
                # Process alignment data
                if original_struct_align:
                    Chain_B_alignment = original_struct_align
                    mbg17_epitope = list(Chain_B_alignment[0])
                    denotes = list(Chain_B_alignment[1])
                    peptide_ = list(Chain_B_alignment[2])
                    print(denotes)
                    
                    for index, aa in enumerate(mbg17_epitope):
                        if aa != '-':
                            if denotes[index] == ":":
                                original_align_list.append(peptide_[index])
                            elif denotes[index] == ".":
                                original_align_list.append('-')
                            elif denotes[index] == " ":
                                original_align_list.append('-')
                
                # --- Try flipped version if RMSD is above threshold ---
                if original_rmsd and float(original_rmsd) > flip_rmsd_threshold:
                    print(Fore.YELLOW + f"RMSD {original_rmsd} > {flip_rmsd_threshold}, trying flipped sequence...")
                    
                    # Create flipped PDB file
                    flipped_file = f"{flipped_dir}/flipped_{filename}"
                    create_flipped_pdb(structure2, flipped_file)
                    flipped_output = f'{mmalign_out_dir}/MM_flipped_{filename}'
                    
                    # Run MMalign with flipped structure
                    flipped_command = f"{MMalign_exe} {structure1} {flipped_file} -full T -outfmt -1 -o {flipped_output}"
                    
                    try:
                        flipped_result = subprocess.run(flipped_command, check=True, shell=True, capture_output=True, text=True)
                        flipped_output = flipped_result.stdout
                        print(Fore.CYAN + "FLIPPED SEQUENCE RESULTS:")
                        print(flipped_output)
                        
                        # Parse flipped results
                        flipped_RMSDs = RMSDs_pattern.findall(flipped_output)
                        flipped_TM_scores_raw = TM_scores_pattern.findall(flipped_output)
                        flipped_TM_scores = np.reshape(flipped_TM_scores_raw, (3,2)) if len(flipped_TM_scores_raw) == 6 else []
                        flipped_Structure_align = Structure_align_pattern.findall(flipped_output)
                        
                        if flipped_RMSDs:
                            flipped_rmsd = flipped_RMSDs[-1]
                        if flipped_TM_scores.size > 0:
                            flipped_tm_score = flipped_TM_scores[-1][-1]
                        if flipped_Structure_align:
                            flipped_struct_align = flipped_Structure_align[-1]
                        
                        # Process flipped alignment data
                        if flipped_struct_align:
                            flipped_Chain_B = flipped_struct_align
                            flipped_mbg17 = list(flipped_Chain_B[0])
                            flipped_denotes = list(flipped_Chain_B[1])
                            flipped_peptide = list(flipped_Chain_B[2])
                            
                            for index, aa in enumerate(flipped_mbg17):
                                if aa != '-':
                                    if flipped_denotes[index] == ":":
                                        flipped_align_list.append(flipped_peptide[index])
                                    elif flipped_denotes[index] == ".":
                                        flipped_align_list.append('-')
                                    elif flipped_denotes[index] == " ":
                                        flipped_align_list.append('-')
                        
                        # Check if flipped is better and flag it
                        if flipped_rmsd and original_rmsd and float(flipped_rmsd) < float(original_rmsd):
                            is_flipped = "Yes-Better"
                            print(Fore.GREEN + f"Flipped sequence has better RMSD: {flipped_rmsd} vs {original_rmsd}")
                        else:
                            is_flipped = "Yes-Worse"
                            print(Fore.RED + f"Flipped sequence has worse RMSD: {flipped_rmsd} vs {original_rmsd}")
                            
                    except Exception as e:
                        print(Fore.RED + f"Error with flipped comparison: {e}")
                
            except Exception as e:
                print(Fore.RED + f"An error occurs: {e}")
            
            print(f"---------------------------------------------------------------------\n")

            # Decide which results to write to CSV
            # Write to CSV if criteria are met
            if (not all(element == "-" for element in original_align_list) or 
                (original_rmsd and float(original_rmsd) < rmsd_cutoff)):
                
                if np.mean(bfactor_list) >= plddt_cutoff:
                    # Prepare data for CSV
                    # Pad alignment lists to ensure they have 10 elements
                    while len(original_align_list) < 10:
                        original_align_list.append('-')
                    
                    # Prepare flipped data for CSV
                    flipped_data = [is_flipped]
                    if flipped_rmsd:
                        flipped_data.append(flipped_rmsd)
                    else:
                        flipped_data.append("N/A")
                        
                    if flipped_tm_score:
                        flipped_data.append(flipped_tm_score)
                    else:
                        flipped_data.append("N/A")
                    
                    # Add flipped alignment positions
                    while len(flipped_align_list) < 10:
                        flipped_align_list.append('-')
                    flipped_data.extend(flipped_align_list)
                    
                    # Add flipped structural alignment
                    flipped_data.append(flipped_struct_align)
                    
                    # Get sequence for CSV
                    seq_str = str(pp.get_sequence()) if pp else "Unknown"
                    
                    # Write row to CSV
                    with open(csv_file_2, mode='a', newline='') as file2:
                        writer2 = csv.writer(file2)
                        row_data = [
                            model, 
                            original_rmsd, 
                            original_tm_score
                        ] + original_align_list + [
                            seq_str,
                            peptide_structure, 
                            bfactor_list,
                            original_struct_align
                        ] + flipped_data
                        
                        writer2.writerow(row_data)
