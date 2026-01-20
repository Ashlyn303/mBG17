import os
from Bio import PDB
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import glob

# Dictionary to convert 3-letter amino acid codes to 1-letter codes
aa_3to1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
}

def extract_chain_sequence(structure, chain_id):
    chain = structure[0][chain_id]
    return ''.join(aa_3to1.get(residue.resname, 'X') for residue in chain if PDB.is_aa(residue))

def calculate_average_plddt(structure, chain_id):
    chain = structure[0][chain_id]
    plddt_sum = sum(atom.bfactor for residue in chain for atom in residue if atom.name == 'CA')
    residue_count = sum(1 for residue in chain if PDB.is_aa(residue))
    return plddt_sum / residue_count if residue_count > 0 else 0

def perform_point_mutations(sequence):
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    mutated_sequences = []
    for i in range(len(sequence)):
        for aa in amino_acids:
            if aa != sequence[i]:
                mutated_seq = sequence[:i] + aa + sequence[i+1:]
                mutated_sequences.append(mutated_seq)
    return mutated_sequences

def process_pdb_file(pdb_file):
    parser = PDB.PDBParser()
    structure = parser.get_structure('protein', pdb_file)

    chain_b_sequence = extract_chain_sequence(structure, 'B')
    avg_plddt = calculate_average_plddt(structure, 'B')

    if avg_plddt > 80:
        print(f"{pdb_file.split('/')[-1]} has average pLDDT {avg_plddt:.2f}")
        print(f"Sequence: {chain_b_sequence}")
        mutated_sequences = perform_point_mutations(chain_b_sequence)
        return [chain_b_sequence] + mutated_sequences
    else:
        return []

def main(pdb_directory, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'mBG17_mutated_sequences.fasta')

    with open(output_file, 'w') as f:
        seqi = 0
        for pdb_file in glob.glob(os.path.join(pdb_directory, "*.pdb")):
           #print(f"Processing {pdb_file}...")
           sequences = process_pdb_file(pdb_file)
           
           if sequences:
               seqi += 1
               base_name = os.path.basename(pdb_file).split('_')[1]
               
               # Write original sequence
               SeqIO.write(SeqRecord('MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDYWGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:'+Seq(sequences[0]), id=f"{seqi}_Sequence_{base_name}_original", description=""), f, "fasta")
                
               # Write mutated sequences
               for i, seq in enumerate(sequences[1:]):
                   seqi += 1
                   SeqIO.write(SeqRecord('MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDYWGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:'+Seq(seq), id=f"{seqi}_Sequence_{base_name}_mutant_{i+1}", description=""), f, "fasta")

    print(f"All sequences saved to {output_file}")

if __name__ == "__main__":
    pdb_directory = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001"  # Replace with the directory containing your PDB files
    output_dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_LIB2_finenet"  # Replace with your desired output directory
    main(pdb_directory, output_dir)
