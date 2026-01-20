import os

def process_fasta(input_file):
    current_header = ""
    current_sequence = ""
    
    with open(input_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_header:
                    write_separated_fasta(current_header, current_sequence)
                current_header = line
                current_sequence = ""
            else:
                current_sequence += line
    
    # Write the last sequence
    if current_header:
        write_separated_fasta(current_header, current_sequence)

def write_separated_fasta(header, sequence):
    parts = sequence.split(':')
    if len(parts) != 2:
        print(f"Warning: Unexpected format in sequence {header}. Skipping.")
        return
    
    scFv, peptide = parts
    filename = f"/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/output_high_occur_fastas/{header[1:]}.fasta"  # Remove '>' from the header for filename
    
    with open(filename, 'w') as f:
        f.write(f">protein|scFv\n{scFv}\n")
        f.write(f">protein|peptide\n{peptide}\n")
    
    print(f"Created file: {filename}")

def main():
    input_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/output_high_occur.fasta"  # Replace with your input file name
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
    
    process_fasta(input_file)
    print("Processing complete. FASTA files have been created for each sequence.")

if __name__ == "__main__":
    main()
