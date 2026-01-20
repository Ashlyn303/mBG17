#%%
import pandas as pd
from Bio.Seq import Seq  # (still optional; not strictly used)
import os
from itertools import combinations

# ========================
# USER CONFIG
# ========================

input_files = [
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/mBG17_DDFSKQLQQS_combined_data.csv'
]
output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/DDFSKQLQQS_2points_mutations.fasta"

# pLDDT range filtering (inclusive lower bound, exclusive upper bound)
plddt_min = 70.0
plddt_max = 90.0

# Unique sequence filtering
unique_sequences_only = True      # keep only unique sequences
keep_highest_plddt = True         # for duplicates, keep the one with highest pLDDT

# Numbering for output IDs
starting_number = 192

# Mutation mode: "single" (1-pt), "double" (2-pt), or "both"
mutation_mode = "double"          # change to "double" or "both" as needed

# Amino acids to mutate into (standard 20 AAs)
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Prefix sequence (no line breaks)
prefix_sequence = (
    "MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDY"
    "WGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:"
)

# ========================
# CORE HELPERS
# ========================

def generate_point_mutations(sequence, mode="single", aa_set=AMINO_ACIDS):
    """
    Generate point mutations for a given sequence.
    mode: "single", "double", or "both"
    Returns an iterator of (mutation_name, mutated_seq)
    """
    seq = str(sequence)
    L = len(seq)

    # SINGLE mutations
    def singles():
        for i in range(L):
            orig = seq[i]
            for aa in aa_set:
                if aa != orig:
                    mutated = seq[:i] + aa + seq[i+1:]
                    name = f"{orig}{i+1}{aa}"
                    yield name, mutated

    # DOUBLE mutations (two *distinct* positions)
    def doubles():
        # choose positions i < j
        for i, j in combinations(range(L), 2):
            orig_i, orig_j = seq[i], seq[j]
            for aa_i in aa_set:
                if aa_i == orig_i:
                    continue
                for aa_j in aa_set:
                    if aa_j == orig_j:
                        continue
                    # build mutated sequence efficiently
                    s_list = list(seq)
                    s_list[i] = aa_i
                    s_list[j] = aa_j
                    mutated = "".join(s_list)
                    name = f"{orig_i}{i+1}{aa_i}_{orig_j}{j+1}{aa_j}"
                    yield name, mutated

    if mode == "single":
        return singles()
    elif mode == "double":
        return doubles()
    elif mode == "both":
        # chain generators
        def chained():
            for x in singles():
                yield x
            for x in doubles():
                yield x
        return chained()
    else:
        raise ValueError("mutation_mode must be 'single', 'double', or 'both'")

def estimate_mutations_for_seq(sequence, mode="single", aa_set=AMINO_ACIDS):
    """
    Fast rough estimate of how many mutants will be generated for one sequence.
    """
    L = len(str(sequence))
    n_single = L * (len(aa_set) - 1)
    n_double = (L * (L - 1) // 2) * (len(aa_set) - 1) ** 2
    if mode == "single":
        return n_single
    elif mode == "double":
        return n_double
    elif mode == "both":
        return n_single + n_double
    else:
        return 0

def write_fasta_record(file_handle, sequence_id, sequence):
    """Write a FASTA record directly to the file with proper formatting"""
    file_handle.write(f">{sequence_id}\n")
    file_handle.write(f"{sequence}\n")

def process_csv_file(file_path, file_index):
    """Process a single CSV file and return filtered dataframe"""
    if not os.path.exists(file_path):
        print(f"Warning: Input file '{file_path}' not found. Skipping...")
        return None

    try:
        df = pd.read_csv(file_path, dtype={'sequence': str})
        print(f"Successfully read file {file_index + 1}: {os.path.basename(file_path)} ({len(df)} total sequences)")
    except Exception as e:
        print(f"Error reading CSV file '{file_path}': {e}")
        return None

    if 'pLDDT' not in df.columns:
        print(f"Warning: Column 'pLDDT' not found in '{file_path}'. Skipping...")
        return None
    if 'sequence' not in df.columns:
        print(f"Warning: Column 'sequence' not found in '{file_path}'. Skipping...")
        return None

    df['sequence'] = df['sequence'].astype(str)
    df['source_file'] = os.path.basename(file_path)
    df['file_index'] = file_index

    # Filter by pLDDT window
    filtered_df = df[(df['pLDDT'] >= plddt_min) & (df['pLDDT'] < plddt_max)]
    print(f"  → {len(filtered_df)} sequences with {plddt_min} <= pLDDT < {plddt_max}")
    return filtered_df

def filter_unique_sequences(combined_df, keep_highest_plddt=True):
    original_count = len(combined_df)

    combined_df_clean = combined_df.dropna(subset=['sequence']).copy()
    combined_df_clean = combined_df_clean[combined_df_clean['sequence'].str.strip() != '']
    combined_df_clean = combined_df_clean[combined_df_clean['sequence'] != 'nan']

    if keep_highest_plddt:
        combined_df_clean = combined_df_clean.sort_values('pLDDT', ascending=False)
        filtered_data = combined_df_clean.drop_duplicates(subset='sequence', keep='first')
    else:
        filtered_data = combined_df_clean.drop_duplicates(subset='sequence', keep='first')

    stats = {
        'original_count': original_count,
        'duplicates_removed': original_count - len(filtered_data),
        'unique_sequences': filtered_data['sequence'].nunique(),
        'final_count': len(filtered_data)
    }
    return filtered_data, stats

# ========================
# MAIN
# ========================

def main():
    print(f"Processing {len(input_files)} input files...")
    print(f"pLDDT range: {plddt_min} - {plddt_max}")
    print(f"Unique sequences only: {unique_sequences_only}")
    if unique_sequences_only:
        print(f"Keep highest pLDDT for duplicates: {keep_highest_plddt}")
    print(f"Mutation mode: {mutation_mode}")
    print(f"Starting number: {starting_number}")
    print(f"Output file: {output_file}")
    print("-" * 50)

    all_filtered = []
    for file_index, input_file in enumerate(input_files):
        filtered_df = process_csv_file(input_file, file_index)
        if filtered_df is not None and not filtered_df.empty:
            all_filtered.append(filtered_df)

    if not all_filtered:
        print("No valid data found in any input files.")
        return

    combined_df = pd.concat(all_filtered, ignore_index=True)
    total_before_unique = len(combined_df)

    print("-" * 50)
    print(f"Combined total before unique filtering: {total_before_unique} sequences with {plddt_min} <= pLDDT < {plddt_max}")

    if unique_sequences_only:
        print("\nApplying unique sequence filtering...")
        combined_df, unique_stats = filter_unique_sequences(combined_df, keep_highest_plddt)
        print(f"  Original records: {unique_stats['original_count']}")
        print(f"  Duplicates removed: {unique_stats['duplicates_removed']}")
        print(f"  Unique sequences: {unique_stats['unique_sequences']}")
        print(f"  Final records: {unique_stats['final_count']}")
        total_sequences = unique_stats['final_count']
    else:
        total_sequences = total_before_unique

    print("-" * 50)
    print(f"Final total: {total_sequences} sequences for mutation generation")

    if total_sequences == 0:
        print("No sequences meet the criteria.")
        return

    # Estimate total mutations
    total_mutations_estimated = 0
    for _, row in combined_df.iterrows():
        s = row['sequence']
        if pd.isna(s) or s == '' or s == 'nan':
            continue
        total_mutations_estimated += estimate_mutations_for_seq(s, mode=mutation_mode, aa_set=AMINO_ACIDS)

    print(f"Estimated total mutants to generate ({mutation_mode}): {total_mutations_estimated:,}")
    print(f"Sequence numbering will start from: {starting_number}")
    print("-" * 50)

    mutation_count = 0
    entry_number = starting_number

    with open(output_file, 'w') as out_f:
        for idx, row in combined_df.iterrows():
            sequence = row['sequence']
            if pd.isna(sequence) or sequence == '' or sequence == 'nan':
                print(f"Skipping row {idx} due to empty or NaN sequence")
                continue

            base_id = row['Name'] if 'Name' in row else f"seq_{idx}"
            plddt_value = row['pLDDT']
            # seq_id = f"{base_id}_pLDDT{plddt_value:.1f}"
            seq_id = f"{base_id}"

            # Generate mutations per selected mode
            for mutation_name, mutated_seq in generate_point_mutations(sequence, mode=mutation_mode, aa_set=AMINO_ACIDS):
                numbered_id = f"{entry_number}_{seq_id}_{mutation_name}"
                complete_sequence = prefix_sequence + mutated_seq
                write_fasta_record(out_f, numbered_id, complete_sequence)
                entry_number += 1
                mutation_count += 1

            # Optional: progress by mutants (prints roughly every ~100k mutants)
            if mutation_count and (mutation_count % 100000 == 0):
                print(f"  Generated {mutation_count:,} mutants so far...")

    final_entry_number = entry_number - 1

    print("\n" + "=" * 50)
    print("GENERATION COMPLETE")
    print("=" * 50)
    print(f"Generated {mutation_count:,} mutants from {total_sequences} sequences across {len(input_files)} files")
    print(f"Entry numbers range: {starting_number} to {final_entry_number}")
    print(f"Results saved to: {output_file}")

    # Summary by source file (rough estimate using average length)
    print("\nSummary by source file (rough):")
    for file_index, input_file in enumerate(input_files):
        file_data = combined_df[combined_df['file_index'] == file_index]
        if len(file_data) > 0:
            # Per-sequence estimate aggregated
            est = sum(estimate_mutations_for_seq(s, mutation_mode, AMINO_ACIDS) for s in file_data['sequence'])
            print(f"  File {file_index + 1} ({os.path.basename(input_file)}): {len(file_data)} sequences → ~{est:,} mutants")

    # Filtering summary
    print("\nFiltering Summary:")
    print(f"  pLDDT range: {plddt_min} - {plddt_max}")
    print(f"  Unique sequences only: {unique_sequences_only}")
    if unique_sequences_only:
        print(f"  Duplicates removed: {unique_stats['duplicates_removed']}")
    print(f"  Starting number: {starting_number}")
    print(f"  Ending number: {final_entry_number}")
    print(f"  Total mutants generated: {mutation_count:,}")

if __name__ == "__main__":
    main()
#%%


# #%%
# import pandas as pd
# from Bio.Seq import Seq
# import os

# # Define your parameters directly in the script
# # List of input CSV files - add as many as you need
# # input_files = [
# #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv',
# #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv',
# #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv',
# #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv',
# #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv',
# # ]

# input_files = [
#     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/mBG17_BB10_finenet2_combined_data.csv'
# ]
# output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/DDFSKQLQQS_point_mutations.fasta"  # Output FASTA file path

# # pLDDT range filtering
# plddt_min = 70.0  # Minimum pLDDT threshold
# plddt_max = 90.0  # Maximum pLDDT threshold

# # Unique sequence filtering
# unique_sequences_only = True  # Set to True to keep only unique sequences
# keep_highest_plddt = True     # If True, keep the entry with highest pLDDT for duplicate sequences

# # Starting number for sequence naming
# starting_number = 1  # Customize this to start numbering from any value (e.g., 1, 1000, 5000, etc.)

# # Define the prefix sequence as a continuous string without any line breaks
# prefix_sequence = "MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDYWGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:"

# def generate_point_mutations(sequence):
#     """Generate all possible point mutations for a given sequence"""
#     # Ensure sequence is a string
#     if not isinstance(sequence, str):
#         print(f"Warning: Sequence is not a string: {sequence}, type: {type(sequence)}")
#         if pd.isna(sequence):
#             print("Sequence is NaN, skipping")
#             return []
#         # Try to convert to string
#         sequence = str(sequence)
#         # Remove any decimal part if it was a float
#         if '.' in sequence:
#             sequence = sequence.split('.')[0]
    
#     amino_acids = "ACDEFGHIKLMNPQRSTVWY"
#     mutations = []
    
#     for i in range(len(sequence)):
#         original_aa = sequence[i]
#         for new_aa in amino_acids:
#             if new_aa != original_aa:
#                 mutated_seq = sequence[:i] + new_aa + sequence[i+1:]
#                 mutation_name = f"{original_aa}{i+1}{new_aa}"  # Format: A1G (A at position 1 mutated to G)
#                 mutations.append((mutation_name, mutated_seq))
    
#     return mutations

# def write_fasta_record(file_handle, sequence_id, sequence):
#     """Write a FASTA record directly to the file with proper formatting"""
#     file_handle.write(f">{sequence_id}\n")
#     file_handle.write(f"{sequence}\n")

# def process_csv_file(file_path, file_index):
#     """Process a single CSV file and return filtered dataframe"""
#     # Check if input file exists
#     if not os.path.exists(file_path):
#         print(f"Warning: Input file '{file_path}' not found. Skipping...")
#         return None
    
#     # Read CSV file
#     try:
#         # Use dtype to ensure sequence column is read as string
#         df = pd.read_csv(file_path, dtype={'sequence': str})
#         print(f"Successfully read file {file_index + 1}: {os.path.basename(file_path)} ({len(df)} total sequences)")
#     except Exception as e:
#         print(f"Error reading CSV file '{file_path}': {e}")
#         return None
    
#     # Check if required columns exist
#     if 'pLDDT' not in df.columns:
#         print(f"Warning: Column 'pLDDT' not found in '{file_path}'. Skipping...")
#         return None
    
#     if 'sequence' not in df.columns:
#         print(f"Warning: Column 'sequence' not found in '{file_path}'. Skipping...")
#         return None
    
#     # Convert sequence column to string explicitly, just to be safe
#     df['sequence'] = df['sequence'].astype(str)
    
#     # Add a column to track which file this came from
#     df['source_file'] = os.path.basename(file_path)
#     df['file_index'] = file_index
    
#     # Filter sequences with pLDDT within the specified range - CORRECTED LOGIC
#     filtered_df = df[(df['pLDDT'] >= plddt_min) & (df['pLDDT'] < plddt_max)]
    
#     print(f"  → {len(filtered_df)} sequences with {plddt_min} <= pLDDT < {plddt_max}")
    
#     return filtered_df

# def filter_unique_sequences(combined_df, keep_highest_plddt=True):
#     """
#     Filter to keep only unique sequences.
    
#     Args:
#         combined_df (pandas.DataFrame): Combined DataFrame from all files
#         keep_highest_plddt (bool): If True, keep the entry with highest pLDDT for duplicate sequences
    
#     Returns:
#         pandas.DataFrame: Filtered DataFrame with unique sequences
#         dict: Statistics about duplicates removed
#     """
#     original_count = len(combined_df)
    
#     # Remove rows with missing sequences
#     combined_df_clean = combined_df.dropna(subset=['sequence']).copy()
    
#     # Remove empty sequences
#     combined_df_clean = combined_df_clean[combined_df_clean['sequence'].str.strip() != '']
#     combined_df_clean = combined_df_clean[combined_df_clean['sequence'] != 'nan']
    
#     if keep_highest_plddt:
#         # Sort by pLDDT in descending order, then keep first occurrence of each sequence
#         combined_df_clean = combined_df_clean.sort_values('pLDDT', ascending=False)
#         filtered_data = combined_df_clean.drop_duplicates(subset='sequence', keep='first')
#     else:
#         # Keep first occurrence of each sequence
#         filtered_data = combined_df_clean.drop_duplicates(subset='sequence', keep='first')
    
#     duplicates_removed = original_count - len(filtered_data)
#     unique_sequences = filtered_data['sequence'].nunique()
    
#     stats = {
#         'original_count': original_count,
#         'duplicates_removed': duplicates_removed,
#         'unique_sequences': unique_sequences,
#         'final_count': len(filtered_data)
#     }
    
#     return filtered_data, stats

# def main():
#     print(f"Processing {len(input_files)} input files...")
#     print(f"pLDDT range: {plddt_min} - {plddt_max}")
#     print(f"Unique sequences only: {unique_sequences_only}")
#     if unique_sequences_only:
#         print(f"Keep highest pLDDT for duplicates: {keep_highest_plddt}")
#     print(f"Starting number for naming: {starting_number}")
#     print(f"Output file: {output_file}")
#     print("-" * 50)
    
#     all_filtered_data = []
    
#     # Process each input file
#     for file_index, input_file in enumerate(input_files):
#         filtered_df = process_csv_file(input_file, file_index)
#         if filtered_df is not None and not filtered_df.empty:
#             all_filtered_data.append(filtered_df)
    
#     if not all_filtered_data:
#         print("No valid data found in any input files.")
#         return
    
#     # Combine all filtered dataframes
#     combined_df = pd.concat(all_filtered_data, ignore_index=True)
#     total_sequences_before_unique = len(combined_df)
    
#     print("-" * 50)
#     print(f"Combined total before unique filtering: {total_sequences_before_unique} sequences with {plddt_min} <= pLDDT < {plddt_max}")
    
#     # Apply unique sequence filtering if enabled
#     if unique_sequences_only:
#         print("\nApplying unique sequence filtering...")
#         combined_df, unique_stats = filter_unique_sequences(combined_df, keep_highest_plddt)
        
#         print(f"  Original records: {unique_stats['original_count']}")
#         print(f"  Duplicates removed: {unique_stats['duplicates_removed']}")
#         print(f"  Unique sequences: {unique_stats['unique_sequences']}")
#         print(f"  Final records: {unique_stats['final_count']}")
        
#         total_sequences = unique_stats['final_count']
#     else:
#         total_sequences = total_sequences_before_unique
    
#     print("-" * 50)
#     print(f"Final total: {total_sequences} sequences for mutation generation")
    
#     if total_sequences == 0:
#         print("No sequences meet the criteria.")
#         return
    
#     # Generate mutations and save to FASTA
#     mutation_count = 0
#     entry_number = starting_number  # Use the custom starting number
    
#     # Calculate estimated total mutations for progress tracking
#     total_mutations_estimated = 0
#     for _, row in combined_df.iterrows():
#         sequence = row['sequence']
#         if not pd.isna(sequence) and sequence != '' and sequence != 'nan':
#             seq_length = len(str(sequence))
#             total_mutations_estimated += seq_length * 19  # 19 possible mutations per position
    
#     print(f"Estimated total mutations to generate: {total_mutations_estimated:,}")
#     print(f"Sequence numbering will start from: {starting_number}")
#     print("-" * 50)
    
#     # Open the output file for writing
#     with open(output_file, 'w') as output_handle:
#         for idx, row in combined_df.iterrows():
#             sequence = row['sequence']
            
#             # Skip if sequence is NaN or empty
#             if pd.isna(sequence) or sequence == '' or sequence == 'nan':
#                 print(f"Skipping row {idx} due to empty or NaN sequence")
#                 continue
            
#             # Create a unique sequence ID that includes source file info
#             base_id = row['Name'] if 'Name' in row else f"seq_{idx}"
#             source_file = row['source_file']
#             file_index = row['file_index']
#             plddt_value = row['pLDDT']
#             seq_id = f"{base_id}_pLDDT{plddt_value:.1f}"
            
#             # Generate all point mutations for this sequence
#             mutations = generate_point_mutations(sequence)
            
#             # Create and write FASTA records directly to file
#             for mutation_name, mutated_seq in mutations:
#                 # Create the numbered ID with source file information
#                 numbered_id = f"{entry_number}_{seq_id}_{mutation_name}"
                
#                 # Combine prefix and mutated sequence directly
#                 complete_sequence = prefix_sequence + mutated_seq
                
#                 # Write the FASTA record using our custom function
#                 write_fasta_record(output_handle, numbered_id, complete_sequence)
                
#                 # Increment the counter for the next entry
#                 entry_number += 1
#                 mutation_count += 1
            
#             # Print progress every 100 sequences
#             if (idx + 1) % 100 == 0:
#                 print(f"  Processed {idx + 1}/{total_sequences} sequences... ({mutation_count:,} mutations generated)")
    
#     # Calculate final entry number
#     final_entry_number = starting_number + mutation_count - 1
    
#     print(f"\n" + "=" * 50)
#     print(f"GENERATION COMPLETE")
#     print(f"=" * 50)
#     print(f"Generated {mutation_count:,} mutations from {total_sequences} sequences across {len(input_files)} files")
#     print(f"Entry numbers range: {starting_number} to {final_entry_number}")
#     print(f"Results saved to: {output_file}")
    
#     # Print summary by source file
#     print("\nSummary by source file:")
#     for file_index, input_file in enumerate(input_files):
#         file_data = combined_df[combined_df['file_index'] == file_index]
#         if len(file_data) > 0:
#             # Calculate approximate mutations (19 amino acids * sequence length for each sequence)
#             avg_seq_length = file_data['sequence'].str.len().mean()
#             mutations_from_file = len(file_data) * 19 * int(avg_seq_length)
#             print(f"  File {file_index + 1} ({os.path.basename(input_file)}): {len(file_data)} sequences → ~{mutations_from_file:,} mutations")
    
#     # Print filtering summary
#     print("\nFiltering Summary:")
#     print(f"  pLDDT range: {plddt_min} - {plddt_max}")
#     print(f"  Unique sequences only: {unique_sequences_only}")
#     if unique_sequences_only:
#         print(f"  Duplicates removed: {unique_stats['duplicates_removed']}")
#     print(f"  Starting number: {starting_number}")
#     print(f"  Ending number: {final_entry_number}")
#     print(f"  Total mutations generated: {mutation_count:,}")

# if __name__ == "__main__":
#     main() 
# #%%
# #%%
# # import pandas as pd
# # from Bio.Seq import Seq
# # import os

# # # Define your parameters directly in the script
# # # List of input CSV files - add as many as you need
# # # input_files = [
# # #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv',
# # #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv',
# # #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv',
# # #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv',
# # #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv',
# # # ]

# # input_files = [
# #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv'
# # ]
# # output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/plddt90_point_mutations.fasta"  # Output FASTA file path

# # plddt_threshold = 90.0  # pLDDT threshold

# # # Define the prefix sequence as a continuous string without any line breaks
# # prefix_sequence = "MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDYWGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:"

# # def generate_point_mutations(sequence):
# #     """Generate all possible point mutations for a given sequence"""
# #     # Ensure sequence is a string
# #     if not isinstance(sequence, str):
# #         print(f"Warning: Sequence is not a string: {sequence}, type: {type(sequence)}")
# #         if pd.isna(sequence):
# #             print("Sequence is NaN, skipping")
# #             return []
# #         # Try to convert to string
# #         sequence = str(sequence)
# #         # Remove any decimal part if it was a float
# #         if '.' in sequence:
# #             sequence = sequence.split('.')[0]
    
# #     amino_acids = "ACDEFGHIKLMNPQRSTVWY"
# #     mutations = []
    
# #     for i in range(len(sequence)):
# #         original_aa = sequence[i]
# #         for new_aa in amino_acids:
# #             if new_aa != original_aa:
# #                 mutated_seq = sequence[:i] + new_aa + sequence[i+1:]
# #                 mutation_name = f"{original_aa}{i+1}{new_aa}"  # Format: A1G (A at position 1 mutated to G)
# #                 mutations.append((mutation_name, mutated_seq))
    
# #     return mutations

# # def write_fasta_record(file_handle, sequence_id, sequence):
# #     """Write a FASTA record directly to the file with proper formatting"""
# #     file_handle.write(f">{sequence_id}\n")
# #     file_handle.write(f"{sequence}\n")

# # def process_csv_file(file_path, file_index):
# #     """Process a single CSV file and return filtered dataframe"""
# #     # Check if input file exists
# #     if not os.path.exists(file_path):
# #         print(f"Warning: Input file '{file_path}' not found. Skipping...")
# #         return None
    
# #     # Read CSV file
# #     try:
# #         # Use dtype to ensure sequence column is read as string
# #         df = pd.read_csv(file_path, dtype={'sequence': str})
# #         print(f"Successfully read file {file_index + 1}: {os.path.basename(file_path)} ({len(df)} total sequences)")
# #     except Exception as e:
# #         print(f"Error reading CSV file '{file_path}': {e}")
# #         return None
    
# #     # Check if required columns exist
# #     if 'pLDDT' not in df.columns:
# #         print(f"Warning: Column 'pLDDT' not found in '{file_path}'. Skipping...")
# #         return None
    
# #     if 'sequence' not in df.columns:
# #         print(f"Warning: Column 'sequence' not found in '{file_path}'. Skipping...")
# #         return None
    
# #     # Convert sequence column to string explicitly, just to be safe
# #     df['sequence'] = df['sequence'].astype(str)
    
# #     # Add a column to track which file this came from
# #     df['source_file'] = os.path.basename(file_path)
# #     df['file_index'] = file_index
    
# #     # Filter sequences with pLDDT >= threshold
# #     filtered_df = df[df['pLDDT'] >= plddt_threshold]
    
# #     print(f"  → {len(filtered_df)} sequences with pLDDT >= {plddt_threshold}")
    
# #     return filtered_df

# # def main():
# #     print(f"Processing {len(input_files)} input files...")
# #     print(f"pLDDT threshold: {plddt_threshold}")
# #     print(f"Output file: {output_file}")
# #     print("-" * 50)
    
# #     all_filtered_data = []
    
# #     # Process each input file
# #     for file_index, input_file in enumerate(input_files):
# #         filtered_df = process_csv_file(input_file, file_index)
# #         if filtered_df is not None and not filtered_df.empty:
# #             all_filtered_data.append(filtered_df)
    
# #     if not all_filtered_data:
# #         print("No valid data found in any input files.")
# #         return
    
# #     # Combine all filtered dataframes
# #     combined_df = pd.concat(all_filtered_data, ignore_index=True)
# #     total_sequences = len(combined_df)
    
# #     print("-" * 50)
# #     print(f"Combined total: {total_sequences} sequences with pLDDT >= {plddt_threshold}")
    
# #     if total_sequences == 0:
# #         print("No sequences meet the pLDDT threshold criteria.")
# #         return
    
# #     # Generate mutations and save to FASTA
# #     mutation_count = 0
# #     entry_number = 1  # Initialize counter for sequential numbering
    
# #     # Open the output file for writing
# #     with open(output_file, 'w') as output_handle:
# #         for idx, row in combined_df.iterrows():
# #             sequence = row['sequence']
            
# #             # Skip if sequence is NaN or empty
# #             if pd.isna(sequence) or sequence == '' or sequence == 'nan':
# #                 print(f"Skipping row {idx} due to empty or NaN sequence")
# #                 continue
            
# #             # Create a unique sequence ID that includes source file info
# #             base_id = row['Name'] if 'Name' in row else f"seq_{idx}"
# #             source_file = row['source_file']
# #             file_index = row['file_index']
# #             seq_id = f"{base_id}"
            
# #             # Generate all point mutations for this sequence
# #             mutations = generate_point_mutations(sequence)
            
# #             # Create and write FASTA records directly to file
# #             for mutation_name, mutated_seq in mutations:
# #                 # Create the numbered ID with source file information
# #                 numbered_id = f"{entry_number}_{seq_id}_{mutation_name}"
                
# #                 # Combine prefix and mutated sequence directly
# #                 complete_sequence = prefix_sequence + mutated_seq
                
# #                 # Write the FASTA record using our custom function
# #                 write_fasta_record(output_handle, numbered_id, complete_sequence)
                
# #                 # Increment the counter for the next entry
# #                 entry_number += 1
# #                 mutation_count += 1
    
# #     print(f"\nGenerated {mutation_count} mutations from {total_sequences} sequences across {len(input_files)} files")
# #     print(f"Results saved to {output_file}")
    
# #     # Print summary by source file
# #     print("\nSummary by source file:")
# #     for file_index, input_file in enumerate(input_files):
# #         file_data = combined_df[combined_df['file_index'] == file_index]
# #         if len(file_data) > 0:
# #             mutations_from_file = len(file_data) * 19 * len(file_data.iloc[0]['sequence']) if len(file_data) > 0 else 0
# #             print(f"  File {file_index + 1} ({os.path.basename(input_file)}): {len(file_data)} sequences")

# # if __name__ == "__main__":
# #     main() 
# # #%%