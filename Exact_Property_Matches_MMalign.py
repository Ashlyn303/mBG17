#%%
import csv
import sys
import ast

# Define amino acid chemical properties
# Properties: Hydrophobic, Polar, Positive charge, Negative charge, Special
AA_PROPERTIES = {
    'A': 'Hydrophobic', 'V': 'Hydrophobic', 'L': 'Hydrophobic', 'I': 'Hydrophobic', 
    'Y': 'Hydrophobic', 'F': 'Hydrophobic', 'W': 'Hydrophobic', 'M': 'Hydrophobic',
    'G': 'Special', 'C': 'Special', 'P': 'Special',
    'S': 'Polar', 'T': 'Polar', 'N': 'Polar', 'Q': 'Polar',
    'D': 'Negative', 'E': 'Negative',
    'K': 'Positive', 'R': 'Positive', 'H': 'Positive'
}

# Define the BLOSUM62 substitution matrix
BLOSUM62 = {
    'A': {'A': 4, 'R': -1, 'N': -2, 'D': -2, 'C': 0, 'Q': -1, 'E': -1, 'G': 0, 'H': -2, 'I': -1,
          'L': -1, 'K': -1, 'M': -1, 'F': -2, 'P': -1, 'S': 1, 'T': 0, 'W': -3, 'Y': -2, 'V': 0},
    'R': {'A': -1, 'R': 5, 'N': 0, 'D': -2, 'C': -3, 'Q': 1, 'E': 0, 'G': -2, 'H': 0, 'I': -3,
          'L': -2, 'K': 2, 'M': -1, 'F': -3, 'P': -2, 'S': -1, 'T': -1, 'W': -3, 'Y': -2, 'V': -3},
    'N': {'A': -2, 'R': 0, 'N': 6, 'D': 1, 'C': -3, 'Q': 0, 'E': 0, 'G': 0, 'H': 1, 'I': -3,
          'L': -3, 'K': 0, 'M': -2, 'F': -3, 'P': -2, 'S': 1, 'T': 0, 'W': -4, 'Y': -2, 'V': -3},
    'D': {'A': -2, 'R': -2, 'N': 1, 'D': 6, 'C': -3, 'Q': 0, 'E': 2, 'G': -1, 'H': -1, 'I': -3,
          'L': -4, 'K': -1, 'M': -3, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -4, 'Y': -3, 'V': -3},
    'C': {'A': 0, 'R': -3, 'N': -3, 'D': -3, 'C': 9, 'Q': -3, 'E': -4, 'G': -3, 'H': -3, 'I': -1,
          'L': -1, 'K': -3, 'M': -1, 'F': -2, 'P': -3, 'S': -1, 'T': -1, 'W': -2, 'Y': -2, 'V': -1},
    'Q': {'A': -1, 'R': 1, 'N': 0, 'D': 0, 'C': -3, 'Q': 5, 'E': 2, 'G': -2, 'H': 0, 'I': -3,
          'L': -2, 'K': 1, 'M': 0, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -2, 'Y': -1, 'V': -2},
    'E': {'A': -1, 'R': 0, 'N': 0, 'D': 2, 'C': -4, 'Q': 2, 'E': 5, 'G': -2, 'H': 0, 'I': -3,
          'L': -3, 'K': 1, 'M': -2, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -3, 'Y': -2, 'V': -2},
    'G': {'A': 0, 'R': -2, 'N': 0, 'D': -1, 'C': -3, 'Q': -2, 'E': -2, 'G': 6, 'H': -2, 'I': -4,
          'L': -4, 'K': -2, 'M': -3, 'F': -3, 'P': -2, 'S': 0, 'T': -2, 'W': -2, 'Y': -3, 'V': -3},
    'H': {'A': -2, 'R': 0, 'N': 1, 'D': -1, 'C': -3, 'Q': 0, 'E': 0, 'G': -2, 'H': 8, 'I': -3,
          'L': -3, 'K': -1, 'M': -2, 'F': -1, 'P': -2, 'S': -1, 'T': -2, 'W': -2, 'Y': 2, 'V': -3},
    'I': {'A': -1, 'R': -3, 'N': -3, 'D': -3, 'C': -1, 'Q': -3, 'E': -3, 'G': -4, 'H': -3, 'I': 4,
          'L': 2, 'K': -3, 'M': 1, 'F': 0, 'P': -3, 'S': -2, 'T': -1, 'W': -3, 'Y': -1, 'V': 3},
    'L': {'A': -1, 'R': -2, 'N': -3, 'D': -4, 'C': -1, 'Q': -2, 'E': -3, 'G': -4, 'H': -3, 'I': 2,
          'L': 4, 'K': -2, 'M': 2, 'F': 0, 'P': -3, 'S': -2, 'T': -1, 'W': -2, 'Y': -1, 'V': 1},
    'K': {'A': -1, 'R': 2, 'N': 0, 'D': -1, 'C': -3, 'Q': 1, 'E': 1, 'G': -2, 'H': -1, 'I': -3,
          'L': -2, 'K': 5, 'M': -1, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -3, 'Y': -2, 'V': -2},
    'M': {'A': -1, 'R': -1, 'N': -2, 'D': -3, 'C': -1, 'Q': 0, 'E': -2, 'G': -3, 'H': -2, 'I': 1,
          'L': 2, 'K': -1, 'M': 5, 'F': 0, 'P': -2, 'S': -1, 'T': -1, 'W': -1, 'Y': -1, 'V': 1},
    'F': {'A': -2, 'R': -3, 'N': -3, 'D': -3, 'C': -2, 'Q': -3, 'E': -3, 'G': -3, 'H': -1, 'I': 0,
          'L': 0, 'K': -3, 'M': 0, 'F': 6, 'P': -4, 'S': -2, 'T': -2, 'W': 1, 'Y': 3, 'V': -1},
    'P': {'A': -1, 'R': -2, 'N': -2, 'D': -1, 'C': -3, 'Q': -1, 'E': -1, 'G': -2, 'H': -2, 'I': -3,
          'L': -3, 'K': -1, 'M': -2, 'F': -4, 'P': 7, 'S': -1, 'T': -1, 'W': -4, 'Y': -3, 'V': -2},
    'S': {'A': 1, 'R': -1, 'N': 1, 'D': 0, 'C': -1, 'Q': 0, 'E': 0, 'G': 0, 'H': -1, 'I': -2,
          'L': -2, 'K': 0, 'M': -1, 'F': -2, 'P': -1, 'S': 4, 'T': 1, 'W': -3, 'Y': -2, 'V': -2},
    'T': {'A': 0, 'R': -1, 'N': 0, 'D': -1, 'C': -1, 'Q': -1, 'E': -1, 'G': -2, 'H': -2, 'I': -1,
          'L': -1, 'K': -1, 'M': -1, 'F': -2, 'P': -1, 'S': 1, 'T': 5, 'W': -2, 'Y': -2, 'V': 0},
    'W': {'A': -3, 'R': -3, 'N': -4, 'D': -4, 'C': -2, 'Q': -2, 'E': -3, 'G': -2, 'H': -2, 'I': -3,
          'L': -2, 'K': -3, 'M': -1, 'F': 1, 'P': -4, 'S': -3, 'T': -2, 'W': 11, 'Y': 2, 'V': -3},
    'Y': {'A': -2, 'R': -2, 'N': -2, 'D': -3, 'C': -2, 'Q': -1, 'E': -2, 'G': -3, 'H': 2, 'I': -1,
          'L': -1, 'K': -2, 'M': -1, 'F': 3, 'P': -3, 'S': -2, 'T': -2, 'W': 2, 'Y': 7, 'V': -1},
    'V': {'A': 0, 'R': -3, 'N': -3, 'D': -3, 'C': -1, 'Q': -2, 'E': -2, 'G': -3, 'H': -3, 'I': 3,
          'L': 1, 'K': -2, 'M': 1, 'F': -1, 'P': -2, 'S': -2, 'T': 0, 'W': -3, 'Y': -1, 'V': 4}
}

def parse_alignment_tuple(alignment_str):
    """Parse the alignment tuple string and extract reference and aligned sequences"""
    try:
        # Use ast.literal_eval to safely parse the tuple string
        alignment_tuple = ast.literal_eval(alignment_str)
        
        if len(alignment_tuple) >= 3:
            reference_seq = alignment_tuple[0]  # First item: reference sequence
            aligned_seq = alignment_tuple[2]    # Third item: aligned sequence
            return reference_seq, aligned_seq
        else:
            print(f"Warning: Alignment tuple has fewer than 3 elements: {alignment_tuple}")
            return None, None
            
    except (ValueError, SyntaxError) as e:
        print(f"Error parsing alignment tuple: {alignment_str}, Error: {e}")
        return None, None

def calculate_exact_matches(seq, reference):
    """Calculate the number of exact matches between sequence and reference"""
    if len(seq) != len(reference):
        print(f"Warning: Sequence lengths don't match. Seq: {len(seq)}, Ref: {len(reference)}")
        # Handle different lengths by comparing up to the shorter length
        min_len = min(len(seq), len(reference))
        matches = sum(1 for i in range(min_len) if seq[i] == reference[i])
        return matches
    
    matches = sum(1 for a, b in zip(seq, reference) if a == b)
    return matches

def calculate_property_matches(seq, reference):
    """Calculate the number of amino acids with matching chemical properties"""
    if len(seq) != len(reference):
        print(f"Warning: Sequence lengths don't match. Seq: {len(seq)}, Ref: {len(reference)}")
        # Handle different lengths by comparing up to the shorter length
        min_len = min(len(seq), len(reference))
        property_matches = sum(1 for i in range(min_len) 
                             if AA_PROPERTIES.get(seq[i], '') == AA_PROPERTIES.get(reference[i], ''))
        return property_matches
    
    property_matches = sum(1 for a, b in zip(seq, reference) 
                          if AA_PROPERTIES.get(a, '') == AA_PROPERTIES.get(b, ''))
    return property_matches

def calculate_blosum62_score(seq, reference):
    """Calculate the BLOSUM62 score between sequence and reference"""
    if len(seq) != len(reference):
        print(f"Warning: Sequence lengths don't match. Seq: {len(seq)}, Ref: {len(reference)}")
        # Handle different lengths by comparing up to the shorter length
        min_len = min(len(seq), len(reference))
        score = 0
        for i in range(min_len):
            a, b = seq[i], reference[i]
            if a in BLOSUM62 and b in BLOSUM62:
                score += BLOSUM62[a][b]
            else:
                score += -4  # Default penalty for unrecognized amino acids
        return score
    
    score = 0
    for a, b in zip(seq, reference):
        # If amino acids are not in the BLOSUM62 matrix (rare or invalid amino acids),
        # use a default penalty score of -4
        if a in BLOSUM62 and b in BLOSUM62:
            score += BLOSUM62[a][b]
        else:
            score += -4  # Default penalty for unrecognized amino acids
            
    return score

def process_csv(input_file, output_file):
    """Process the CSV file by adding Exact_Matches, Property_Matches, and Blosum62 columns"""
    try:
        # Read the input CSV file
        with open(input_file, 'r', newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            fieldnames = reader.fieldnames + ["Exact_Matches", "Property_Matches", "Blosum62"]
            
            # Create the output CSV file
            with open(output_file, 'w', newline='') as outfile:
                writer = csv.DictWriter(outfile, fieldnames=fieldnames)
                writer.writeheader()
                
                # Process each row
                for row_num, row in enumerate(reader, start=1):
                    # Get the alignment data from Final_Structural_Alignment column
                    alignment_data = row.get("Final_Structural_Alignment", "")
                    
                    if not alignment_data:
                        print(f"Warning: No alignment data found in row {row_num}")
                        # Set default values
                        row["Exact_Matches"] = 0
                        row["Property_Matches"] = 0
                        row["Blosum62"] = 0
                    else:
                        # Parse the alignment tuple
                        reference_seq, aligned_seq = parse_alignment_tuple(alignment_data)
                        
                        if reference_seq is None or aligned_seq is None:
                            print(f"Warning: Could not parse alignment data in row {row_num}: {alignment_data}")
                            # Set default values
                            row["Exact_Matches"] = 0
                            row["Property_Matches"] = 0
                            row["Blosum62"] = 0
                        else:
                            # Calculate matches using the extracted sequences
                            exact_matches = calculate_exact_matches(aligned_seq, reference_seq)
                            property_matches = calculate_property_matches(aligned_seq, reference_seq)
                            blosum62_score = calculate_blosum62_score(aligned_seq, reference_seq)
                            
                            # Add new columns to the row
                            row["Exact_Matches"] = exact_matches
                            row["Property_Matches"] = property_matches
                            row["Blosum62"] = blosum62_score
                    
                    # Write the updated row
                    writer.writerow(row)
                    
        print(f"Successfully processed {input_file} and created {output_file}")
    except Exception as e:
        print(f"Error processing file: {e}")
        return False
    
    return True

if __name__ == "__main__":
    # Update these paths as needed
    
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # output_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv'

    # input_file = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # output_file = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv'
    
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # output_file = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv'
    
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # output_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv'
    
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # output_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv'
    
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # output_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv'
    
    process_csv(input_file, output_file)
#%%