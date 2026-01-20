#%%
import os
import pandas as pd
import itertools
import random
import numpy as np
from collections import Counter
from colorama import Fore
import glob

def generate_full_combinatorial_library():
    """Generate the complete combinatorial library with all possible sequences"""
    # Define the combinatorial positions
    # D1 = ['S', 'D']
    # D2 = ['F', 'R'] 
    # F3 = ['S', 'N', 'D']
    # S4 = ['E', 'K', 'A']
    # K5 = ['E', 'L', 'D', 'A']
    # Q6 = ['L', 'V']
    # L7 = ['E', 'Q']
    # Q8 = ['K', 'A', 'N']
    # Q9 = ['S', 'H']
    # S10 = ['Y', 'D', 'A']
    
    D1 = ['S']
    D2 = ['F', 'R', 'E'] 
    F3 = ['S', 'N', 'D']
    S4 = ['E', 'A', 'K']
    K5 = ['E', 'L', 'D']
    Q6 = ['L', 'V']
    L7 = ['E', 'Q']
    Q8 = ['K', 'A', 'N']
    Q9 = ['S', 'H']
    S10 = ['Y', 'D']
    
    
    # Generate all possible combinations
    all_combinations = list(itertools.product(D1, D2, F3, S4, K5, Q6, L7, Q8, Q9, S10))
    
    # Create sequences by joining amino acids
    sequences = [''.join(combo) for combo in all_combinations]
    
    print(f"Generated {len(sequences)} total combinations")
    return sequences

def find_matching_sequences(csv_files, full_library):
    """
    Find sequences from the combinatorial library that exist in CSV files
    
    Args:
        csv_files: List of CSV file paths to search
        full_library: List of all possible sequences from combinatorial library
    
    Returns:
        matched_data: DataFrame with all matched sequences and their data
        matched_sequences: Set of sequences that were found
    """
    matched_data = []
    matched_sequences = set()
    
    # Convert library to set for faster lookup
    library_set = set(full_library)
    
    if not csv_files:
        print("No CSV files provided")
        return pd.DataFrame(), set()
    
    print(f"Processing {len(csv_files)} CSV files")
    
    for csv_file in csv_files:
        print(f"Processing: {os.path.basename(csv_file)}")
        
        try:
            df = pd.read_csv(csv_file)
            
            # Check if 'sequence' column exists
            if 'sequence' not in df.columns:
                print(f"  Warning: 'sequence' column not found in {os.path.basename(csv_file)}")
                print(f"  Available columns: {list(df.columns)}")
                continue
            
            # Find matches
            matches = df[df['sequence'].isin(library_set)]
            
            if len(matches) > 0:
                # Add source file information
                matches = matches.copy()
                matches['source_file'] = os.path.basename(csv_file)
                matched_data.append(matches)
                matched_sequences.update(matches['sequence'].tolist())
                print(f"  Found {len(matches)} matching sequences")
            else:
                print(f"  No matching sequences found")
                
        except Exception as e:
            print(f"  Error processing {os.path.basename(csv_file)}: {str(e)}")
    
    # Combine all matched data
    if matched_data:
        all_matches = pd.concat(matched_data, ignore_index=True)
        
        # Check for and handle duplicates
        total_rows_before = len(all_matches)
        unique_sequences_before = len(matched_sequences)
        
        # Check for duplicate sequences across files
        duplicate_sequences = all_matches[all_matches.duplicated(subset=['sequence'], keep=False)]
        
        if len(duplicate_sequences) > 0:
            print(f"\nFound {len(duplicate_sequences)} duplicate sequence entries across files:")
            for seq in duplicate_sequences['sequence'].unique():
                seq_data = duplicate_sequences[duplicate_sequences['sequence'] == seq]
                files = seq_data['source_file'].unique()
                print(f"  Sequence '{seq}' appears in: {', '.join(files)}")
            
            # Option 1: Keep all duplicates but mark them
            all_matches['is_duplicate'] = all_matches.duplicated(subset=['sequence'], keep='first')
            
            # Option 2: Create a deduplicated version as well
            deduplicated_matches = all_matches.drop_duplicates(subset=['sequence'], keep='first')
            
            print(f"\nDuplicate handling:")
            print(f"  Total rows with duplicates: {total_rows_before}")
            print(f"  Unique sequences: {unique_sequences_before}")
            print(f"  Rows after deduplication: {len(deduplicated_matches)}")
            
            return all_matches, matched_sequences, deduplicated_matches
        else:
            print(f"\nNo duplicate sequences found across files")
            print(f"Total matched sequences: {len(matched_sequences)}")
            return all_matches, matched_sequences, None
    else:
        print("\nNo matches found in any CSV files")
        return pd.DataFrame(), set(), None

def write_fasta(filename, sequences, prefix="Sequence"):
    """
    Write a FASTA file with sequences
    
    Args:
        filename: Output FASTA filename
        sequences: List of sequences to write
        prefix: Prefix for sequence IDs
    """
    with open(filename, 'w') as f:
        for idx, sequence in enumerate(sequences):
            sequence_id = f"{prefix}_{idx + 1}"
            f.write(f">{sequence_id}\n")
            
            # Write sequence in lines of 60 characters
            for i in range(0, len(sequence), 60):
                f.write(f"{sequence[i:i+60]}\n")

def write_fasta_with_context(filename, sequences, context_sequence):
    """
    Write a FASTA file with sequences embedded in context
    
    Args:
        filename: Output FASTA filename
        sequences: List of 10 AA sequences to embed
        context_sequence: The larger protein context to embed sequences into
    """
    with open(filename, 'w') as f:
        for idx, sequence in enumerate(sequences):
            sequence_id = f"NewSequence_{idx + 1}"
            # Replace the placeholder in context with actual sequence
            full_sequence = context_sequence.replace("PLACEHOLDER", sequence)
            
            f.write(f">{sequence_id}\n")
            # Write sequence in lines of 60 characters
            # for i in range(0, len(full_sequence), 500):
            f.write(f"{full_sequence}\n")

def main():
    # Configuration - Your specific CSV files
    # csv_files = [
    #     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0_SeqAlign/all_files/mBG17_BB1_LIB1_seqalign_combined_data.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/all_files/mBG17_BB1_LIB1_mmalign_combined_data.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/all_files/mBG17_BB1_deduplicated_LIB1_seqalign_combined_data_3888.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_LIB0_MMalign_deDuplicate/all_files/mBG17_BB1_LIB1_mmalign_combined_data_v2.csv',
        
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032/af_reprediction_pdbs_2000_all_files/mBG17_BB1_af_repredict_combined_data.csv'
        
    #     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv',
        
    #     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
        
    # ]
    
    csv_files = [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
    ]
    
    output_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/combinatorial_library_output"  # Update this path if needed
    
    # Create output directory if it doesn't exist
    os.makedirs(output_directory, exist_ok=True)
    
    print("=== Combinatorial Library Processor ===\n")
    
    # Step 1: Generate full combinatorial library
    print("Step 1: Generating combinatorial library...")
    full_library = generate_full_combinatorial_library()
    
    # Step 2: Find matching sequences in CSV files
    print("\nStep 2: Searching for matches in CSV files...")
    result = find_matching_sequences(csv_files, full_library)
    
    if len(result) == 3:
        matched_data, matched_sequences, deduplicated_data = result
    else:
        matched_data, matched_sequences = result
        deduplicated_data = None
    
    # Step 3: Identify new sequences
    print("\nStep 3: Identifying new sequences...")
    new_sequences = [seq for seq in full_library if seq not in matched_sequences]
    print(f"New sequences to process: {len(new_sequences)}")
    
    # Step 4: Save matched data to CSV
    if not matched_data.empty:
        # Save all matches (including duplicates marked)
        matched_csv_path = os.path.join(output_directory, "matched_sequences_all.csv")
        matched_data.to_csv(matched_csv_path, index=False)
        print(f"\nAll matched sequences saved to: {matched_csv_path}")
        
        # Save deduplicated version if duplicates were found
        if deduplicated_data is not None:
            dedup_csv_path = os.path.join(output_directory, "matched_sequences_deduplicated.csv")
            deduplicated_data.to_csv(dedup_csv_path, index=False)
            print(f"Deduplicated matched sequences saved to: {dedup_csv_path}")
        
        # Print summary of matched data
        print("\nMatched data summary:")
        print(f"  Total rows (with duplicates): {len(matched_data)}")
        print(f"  Unique sequences: {len(matched_sequences)}")
        if deduplicated_data is not None:
            print(f"  Rows after deduplication: {len(deduplicated_data)}")
        
        if 'source_file' in matched_data.columns:
            print("  Matches by file:")
            for file, count in matched_data['source_file'].value_counts().items():
                print(f"    {os.path.basename(file)}: {count} sequences")
                
            # Show unique sequences by file
            print("  Unique sequences by file:")
            for file in matched_data['source_file'].unique():
                file_data = matched_data[matched_data['source_file'] == file]
                unique_seqs = file_data['sequence'].nunique()
                print(f"    {os.path.basename(file)}: {unique_seqs} unique sequences")
    else:
        print("\nNo matched sequences found - no CSV file will be created")
    
    # Step 5: Create FASTA file for new sequences
    if new_sequences:
        # Option 1: Simple FASTA with just the 10 AA sequences
        simple_fasta_path = os.path.join(output_directory, "new_sequences_simple.fasta")
        write_fasta(simple_fasta_path, new_sequences, "NewSeq")
        print(f"\nNew sequences (simple) saved to: {simple_fasta_path}")
        
        # Option 2: FASTA with context (based on your original script)
        # This uses the same context as in your original write_fasta function
        context_sequence = "MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDYWGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:PLACEHOLDER"
        
        context_fasta_path = os.path.join(output_directory, "new_sequences_with_context.fasta")
        write_fasta_with_context(context_fasta_path, new_sequences, context_sequence)
        print(f"New sequences (with context) saved to: {context_fasta_path}")
        
        # Create a summary CSV of new sequences
        new_seq_df = pd.DataFrame({'sequence': new_sequences})
        new_seq_df['sequence_id'] = [f"NewSeq_{i+1}" for i in range(len(new_sequences))]
        new_seq_csv_path = os.path.join(output_directory, "new_sequences_list.csv")
        new_seq_df.to_csv(new_seq_csv_path, index=False)
        print(f"New sequences list saved to: {new_seq_csv_path}")
    else:
        print("\nAll sequences from combinatorial library were found in existing CSV files")
    
    # Step 6: Create summary report
    summary_path = os.path.join(output_directory, "processing_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("Combinatorial Library Processing Summary\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Total combinatorial library size: {len(full_library)}\n")
        f.write(f"Unique sequences found in CSV files: {len(matched_sequences)}\n")
        f.write(f"New sequences to process: {len(new_sequences)}\n")
        f.write(f"Coverage: {len(matched_sequences)/len(full_library)*100:.2f}%\n\n")
        
        if matched_data is not None and not matched_data.empty:
            f.write(f"Total rows in matched data: {len(matched_data)}\n")
            if deduplicated_data is not None:
                f.write(f"Rows after deduplication: {len(deduplicated_data)}\n")
                f.write(f"Duplicate entries: {len(matched_data) - len(deduplicated_data)}\n\n")
            
            f.write("Matched sequences by source file:\n")
            for file in matched_data['source_file'].unique():
                file_data = matched_data[matched_data['source_file'] == file]
                total_matches = len(file_data)
                unique_seqs = file_data['sequence'].nunique()
                f.write(f"  {os.path.basename(file)}:\n")
                f.write(f"    Total matches: {total_matches}\n")
                f.write(f"    Unique sequences: {unique_seqs}\n")
                if total_matches != unique_seqs:
                    f.write(f"    Duplicates within file: {total_matches - unique_seqs}\n")
                f.write("\n")
    
    print(f"\nProcessing summary saved to: {summary_path}")
    print("\n=== Processing Complete ===")

if __name__ == "__main__":
    # All paths are now configured - ready to run!
    main()
#%%