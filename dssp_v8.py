#%%
from Bio.PDB import PDBParser, MMCIFParser, NeighborSearch, PPBuilder, Vector
from Bio.PDB.vectors import calc_dihedral
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import pandas as pd
import warnings

# Suppress specific warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Three-letter to one-letter amino acid code mapping
AA_THREE_TO_ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}

def get_sequence_from_chain(chain):
    """
    Extract amino acid sequence directly from PDB/CIF chain residues.
    This method is more robust than PPBuilder for poor quality structures.
    """
    sequence = []
    residues = []
    
    for residue in chain:
        # Skip hetero-residues (waters, ligands, etc.) - only process standard amino acids
        if residue.id[0] == " ":  # Standard residue
            resname = residue.get_resname().strip()
            if resname in AA_THREE_TO_ONE:
                sequence.append(AA_THREE_TO_ONE[resname])
                residues.append(residue)
            else:
                # Handle unknown residues
                sequence.append('X')
                residues.append(residue)
    
    return ''.join(sequence), residues

def calculate_secondary_structure_direct(residues):
    """
    Calculate secondary structure based on phi/psi angles using residue list.
    This works with the residues extracted directly from the chain.
    """
    ss = []
    
    for i, residue in enumerate(residues):
        if i == 0:  # First residue doesn't have phi
            ss.append("-")
            continue
        if i == len(residues) - 1:  # Last residue doesn't have psi
            ss.append("-")
            continue
            
        # Get the necessary atoms for phi/psi calculation
        try:
            # Phi: C(i-1), N(i), CA(i), C(i)
            prev_c = residues[i-1]["C"].get_vector()
            n = residue["N"].get_vector()
            ca = residue["CA"].get_vector()
            c = residue["C"].get_vector()
            
            # Psi: N(i), CA(i), C(i), N(i+1)
            next_n = residues[i+1]["N"].get_vector()
            
            # Calculate angles
            phi = calc_dihedral(prev_c, n, ca, c) * 180/np.pi
            psi = calc_dihedral(n, ca, c, next_n) * 180/np.pi
            
            # Determine secondary structure
            if is_helical(phi, psi):
                ss.append("H")  # Alpha helix
            else:
                ss.append("-")  # Other
        except KeyError:
            # Missing atoms for calculation
            ss.append("-")
            
    return "".join(ss)

# Simple function to determine if phi/psi angles are in helical range
def is_helical(phi, psi):
    # Typical alpha helix values: phi ~ -60°, psi ~ -45°
    # Allow some flexibility in the range
    return (-80 < phi < -40) and (-70 < psi < -20)

def extract_plddt_values(chain):
    plddt_values = []
    for residue in chain:
        # Skip hetero-residues and water
        if residue.id[0] != " ":
            continue
        
        # Extract B-factor values (pLDDT stored here)
        for atom in residue:
            plddt_values.append(atom.get_bfactor())

    # --- Auto-detect scale and convert if needed ---
    if len(plddt_values) == 0:
        return plddt_values  # empty protein chain

    max_plddt = max(plddt_values)

    # If max ≤ 1, assume scale 0–1 → convert to 0–100
    if max_plddt <= 1.0:
        plddt_values = [v * 100.0 for v in plddt_values]

    return plddt_values


def parse_structure_file(filepath):
    """
    Parse either PDB or CIF file and return the structure object.
    """
    filename = os.path.basename(filepath)
    file_ext = os.path.splitext(filename)[1].lower()
    
    if file_ext == '.pdb':
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("Protein", filepath)
    elif file_ext in ['.cif', '.mmcif']:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure("Protein", filepath)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}")
    
    return structure

# Set your input and output folders here

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-1/AF2_001"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-1/DSSP"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-2/AF2_001"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-2/DSSP"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-3/AF2_001"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-3/DSSP"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-4/AF2_001"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-4/DSSP"

input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-5/AF2_001"
output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-5/DSSP"


# input_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run1_plain/final_100_designs_aligned"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run1_plain/DSSP_final_100_designs_aligned"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run2_hotspots/final_100_designs_aligned"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run2_hotspots/DSSP_final_100_designs_aligned"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run3_CDRs/final_100_designs_aligned"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run3_CDRs/DSSP_final_100_designs_aligned"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run3_CDRs/out.mBG17_run3/intermediate_designs_inverse_folded"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_boltzgen_snowflake/run3_CDRs/DSSP_intermediate_designs_inverse_folded"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_frost/mBG17/out.mBG17/rf3"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_frost/mBG17/DSSP_rf3"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run2/out.mBG17_run2/rf3"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run2/DSSP_rf3"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run3/out.mBG17_run3/rf3"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run3/DSSP_rf3"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run1/results_boltz/mBG17/high_iptm_pdb"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run1/DSSP_high_iptm_pdb"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run2/results_boltz/mBG17/high_iptm_pdb"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run2/DSSP_high_iptm_pdb"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run3/results_boltz/mBG17/high_iptm_pdb"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run3/DSSP_high_iptm_pdb"

# input_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run4/results_boltz/mBG17/high_iptm_pdb"
# output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run4/DSSP_high_iptm_pdb"

os.makedirs(output_folder, exist_ok=True)

# Initialize CSV file paths
individual_results_path = os.path.join(output_folder, 'individual_results.csv')
grouped_results_path = os.path.join(output_folder, 'grouped_results.csv')

# Create empty DataFrame with headers and initialize CSV if it doesn't exist
empty_df = pd.DataFrame(columns=[
    'Name', 'Chain', 'pLDDT', 'sequence_length', 'sequence', 'secondary_structure', 
    'percentage_helice', 'helical_hbonds', 'total_energy', 
    'average_energy', 'average_distance'
])
if not os.path.exists(individual_results_path):
    empty_df.to_csv(individual_results_path, index=False, quoting=1)

# Create figures
fig1, ax1 = plt.subplots(1, 1, figsize=(8, 6))
fig2, ax2 = plt.subplots(1, 1, figsize=(8, 6))
fig3, ax3 = plt.subplots(1, 1, figsize=(8, 6))
fig4, ax4 = plt.subplots(1, 1, figsize=(8, 6))
fig5, ax5 = plt.subplots(1, 1, figsize=(8, 6))  # New figure for pLDDT plot

# Get both PDB and CIF files
pdb_files = glob.glob(os.path.join(input_folder, '*.pdb'))
cif_files = glob.glob(os.path.join(input_folder, '*.cif'))
mmcif_files = glob.glob(os.path.join(input_folder, '*.mmcif'))

# Combine all structure files
structure_files = pdb_files + cif_files + mmcif_files

# Track count of processed files for progress updates
total_files = len(structure_files)
processed_count = 0

# Lists to store pLDDT data for a new plot
all_mean_plddt_values = []

# Process each structure file
for structure_file in structure_files:
    processed_count += 1
    print(f"Processing file {processed_count}/{total_files}: {structure_file}")
    
    try:
        # Extract filename and peptide length
        filename = os.path.basename(structure_file)
        
        # Extract peptide length from filename
        parts = filename.split('_')
        peptide_length = None
        for part in parts:
            if 'aa' in part:
                try:
                    peptide_length = int(part.replace('aa', ''))
                    break
                except ValueError:
                    pass
        
        # Parse structure (handles both PDB and CIF)
        structure = parse_structure_file(structure_file)
        
        # Find target chains (A and B)
        chains = list(structure[0].get_chains())
        chain_ids = [c.id for c in chains]
        print(f"Debug: Found {len(chains)} chains in structure: {chain_ids}")
        
        target_chain_ids = ['A', 'B']
        processed_chains = []
        
        for ch_id in target_chain_ids:
            if ch_id in chain_ids:
                processed_chains.append(structure[0][ch_id])
                print(f"Debug: Processing chain {ch_id}")
            else:
                print(f"Debug: Chain {ch_id} not found in {filename}")

        if not processed_chains:
            print(f"No target chains (A or B) found in {structure_file}")
            continue

        for peptide in processed_chains:
            print(f"Debug: Processing chain {peptide.id} with {len(list(peptide))} entries")
            
            # Get peptide sequence directly from chain residues
            sequence, residues = get_sequence_from_chain(peptide)
            
            if sequence:
                print(f"Sequence: {sequence}")
                print(f"Sequence length from direct reading: {len(sequence)}")
                
                # Use current sequence length
                sequence_length = len(sequence)
            else:
                print(f"No sequence found in {structure_file} Chain {peptide.id}")
                continue
                
            # Calculate secondary structure using the direct residue list
            peptide_structure = calculate_secondary_structure_direct(residues)
            
            # Verify lengths match
            print(f"Residue count: {len(residues)}")
            print(f"Secondary structure length: {len(peptide_structure)}")
            print(f"Secondary structure: {peptide_structure}")
            
            # Ensure lengths match (safety check)
            if len(peptide_structure) != len(residues):
                print(f"WARNING: Secondary structure length ({len(peptide_structure)}) doesn't match residue count ({len(residues)})")
                # Pad with "-" if too short
                while len(peptide_structure) < len(residues):
                    peptide_structure += "-"
                # Truncate if too long
                peptide_structure = peptide_structure[:len(residues)]
            
            # Count helical residues
            helice = sum(1 for aa in peptide_structure if aa == 'H')
            percentage_helice = (helice / len(peptide_structure)) * 100 if peptide_structure else 0
            
            # Find hydrogen bonds
            all_atoms = list(peptide.get_atoms())
            ns = NeighborSearch(all_atoms)
            donors = [atom for atom in all_atoms if atom.id == 'N']
            acceptors = [atom for atom in all_atoms if atom.id == 'O']
            
            # Identify potential hydrogen bonds
            hbonds = []
            for donor in donors:
                for acceptor in ns.search(donor.coord, 3.5):  # Search within 3.5 Å
                    if acceptor in acceptors:
                        donor_resnum = donor.get_parent().id[1]
                        acceptor_resnum = acceptor.get_parent().id[1]
                        hbonds.append((donor, acceptor, donor_resnum, acceptor_resnum))
            
            # Calculate hydrogen bond energies for helical bonds (i to i+4)
            helice_hbond = 0
            total_energy = 0
            total_distance = 0
            
            for donor, acceptor, donor_resnum, acceptor_resnum in hbonds:
                # Check if it's an i to i+4 bond (characteristic of alpha helix)
                if abs(donor_resnum - acceptor_resnum) == 4:
                    helice_hbond += 1
                    distance = np.linalg.norm(donor.coord - acceptor.coord)
                    D0 = 2.9
                    E0 = -30
                    energy = E0 * np.exp((distance - D0) / 0.1)
                    total_distance += distance
                    total_energy += energy
            
            # Calculate averages
            if helice_hbond == 0:
                average_energy = 0
                average_distance = 0
            else:
                average_energy = total_energy / helice_hbond
                average_distance = total_distance / helice_hbond
                
            # Extract and calculate mean pLDDT for the chain
            plddt_values = extract_plddt_values(peptide)
            mean_chain_plddt = np.mean(plddt_values) if plddt_values else 0
            
            print(f"Chain {peptide.id} length: {len(sequence)}")
            print(f"Helical content: {percentage_helice:.2f}%")
            print(f"Total energy: {total_energy:.2f} kJ/mol")
            print(f"Found {helice_hbond} alpha helice hydrogen bond(s).")
            print(f"Average energy per H-bond: {average_energy:.2f} kJ/mol")
            print(f"Average H-bond distance: {average_distance:.2f} Å")
            print(f"Mean Chain {peptide.id} pLDDT: {mean_chain_plddt:.2f}\n")
            
            # Store pLDDT value for later plotting
            all_mean_plddt_values.append(mean_chain_plddt)
            
            # Save data for this individual file/chain
            try:
                # Create a DataFrame for just this file's data
                file_data = {
                    'Name': [filename],
                    'Chain': [peptide.id],
                    'pLDDT': [mean_chain_plddt],
                    'sequence_length': [sequence_length],
                    'sequence': [str(sequence)],
                    'secondary_structure': [peptide_structure],
                    'percentage_helice': [percentage_helice],
                    'helical_hbonds': [helice_hbond],
                    'total_energy': [total_energy],
                    'average_energy': [average_energy],
                    'average_distance': [average_distance]
                }
                
                # Create DataFrame and append to CSV without rewriting the header
                df_file = pd.DataFrame(file_data)
                df_file.to_csv(individual_results_path, mode='a', header=False, index=False)
                
                print(f"Data for {filename} (Chain {peptide.id}) saved to CSV.")
                
            except Exception as e:
                print(f"Error saving data for {structure_file} Chain {peptide.id}: {e}")
                continue
    except Exception as e:
        print(f"Error processing {structure_file}: {e}")
        import traceback
        traceback.print_exc()
        continue

# After processing all files, read the saved data for plotting and analysis
print("All files processed. Creating plots and summary...")
if os.path.exists(individual_results_path):
    try:
        # Read the complete dataset
        df_individual = pd.read_csv(individual_results_path)
        
        # Extract lists for plotting
        all_mean_plddt_values = df_individual['pLDDT'].tolist()
        all_sequence_lengths = df_individual['sequence_length'].tolist()
        all_percentage_helices = df_individual['percentage_helice'].tolist()
        all_average_energies = df_individual['average_energy'].tolist()
        all_average_distances = df_individual['average_distance'].tolist()
        
        # Plot 1: Helical content vs energy
        ax1.scatter(all_percentage_helices, all_average_energies, marker='o', 
                   facecolors='none', edgecolors='blue')
        ax1.set_xlabel('Percentage of helical a.a. in peptide')
        ax1.set_ylabel('Average H-bond energy [kJ/mol]')
        fig1.tight_layout()
        fig1.savefig(os.path.join(output_folder, 'helical_content_vs_energy.png'))
        
        # Plot 2: Distance vs energy
        ax2.scatter(all_average_distances, all_average_energies, marker='o',
                   facecolors='none', edgecolors='red')
        ax2.set_xlabel('Average H-bond distance (Å)')
        ax2.set_ylabel('Average H-bond energy [kJ/mol]')
        fig2.tight_layout()
        fig2.savefig(os.path.join(output_folder, 'distance_vs_energy.png'))
        
        # Plot 3: Sequence length vs energy (all points)
        ax3.scatter(all_sequence_lengths, all_average_energies, marker='o',
                   facecolors='none', edgecolors='green')
        ax3.set_xlabel('Sequence length')
        ax3.set_ylabel('Average H-bond energy [kJ/mol]')
        fig3.tight_layout()
        fig3.savefig(os.path.join(output_folder, 'sequence_length_vs_energy_all.png'))
        
        # Plot 4: Sequence length vs energy (grouped by length)
        unique_lengths = sorted(set(all_sequence_lengths))
        mean_energies = []
        std_energies = []
        mean_plddts = []
        std_plddts = []
        
        for length in unique_lengths:
            # Calculate statistics for energies
            energies = [e for l, e in zip(all_sequence_lengths, all_average_energies) if l == length]
            mean_energies.append(np.mean(energies))
            std_energies.append(np.std(energies))
            
            # Calculate statistics for pLDDT
            plddts = [p for l, p in zip(all_sequence_lengths, all_mean_plddt_values) if l == length]
            mean_plddts.append(np.mean(plddts))
            std_plddts.append(np.std(plddts))
        
        ax4.errorbar(unique_lengths, mean_energies, yerr=std_energies, fmt='-o', 
                    capsize=5, color='purple')
        ax4.set_xlabel('Sequence length')
        ax4.set_ylabel('Average H-bond energy [kJ/mol]')
        fig4.tight_layout()
        fig4.savefig(os.path.join(output_folder, 'sequence_length_vs_energy_grouped.png'))
        
        # Plot 5: Sequence length vs mean pLDDT (grouped by length)
        ax5.errorbar(unique_lengths, mean_plddts, yerr=std_plddts, fmt='-o',
                    capsize=5, color='teal')
        ax5.set_xlabel('Sequence length')
        ax5.set_ylabel('Mean pLDDT')
        ax5.set_title('Mean pLDDT vs Sequence Length')
        # Set y-axis scale to 0-100 range since pLDDT values are in this range
        ax5.set_ylim([0, 100])
        fig5.tight_layout()
        fig5.savefig(os.path.join(output_folder, 'sequence_length_vs_plddt.png'))
        
        # Save grouped data with pLDDT metrics
        grouped_data = {
            'sequence_length': unique_lengths,
            'mean_energy': mean_energies,
            'std_energy': std_energies,
            'mean_plddt': mean_plddts,
            'std_plddt': std_plddts
        }
        
        df_grouped = pd.DataFrame(grouped_data)
        df_grouped.to_csv(grouped_results_path, index=False)
        
        print(f"Analysis complete. Results saved to {output_folder} folder.")
        print(f"Processed {len(structure_files)} structure files:")
        print(f"  - {len(pdb_files)} PDB files")
        print(f"  - {len(cif_files)} CIF files")
        print(f"  - {len(mmcif_files)} mmCIF files")
        
    except Exception as e:
        print(f"Error in final analysis: {e}")
        import traceback
        traceback.print_exc()
else:
    print("No valid data found to plot.")

plt.close('all')  # Close all figure windows
#%%