#%%
import pandas as pd
from Bio.Seq import Seq
import os
import glob
from collections import Counter

# Define your parameters directly in the script
# input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv'
# output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/plddt90_point_mutations_new_only.fasta"
# output_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/point_mutations_output"

# input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_deduplicated_FineNet_combined_data.csv'
# output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/plddt90_point_mutations_new_only.fasta"
# output_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/point_mutations_output"

# input_file = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet/BB3_finenet_combined_data_1330.csv'
# output_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/plddt90_point_mutations_new_only.fasta'
# output_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/point_mutations_output"

# input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files/mBG17_BB4_combined_data.csv'
# output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files/plddt75_point_mutations_new_only.fasta"
# output_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files/point_mutations_output"

input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files_finenet/mBG17_BB4_finenet_combined_data.csv'
output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files_finenet/plddt80_point_mutations_new_only.fasta"
output_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files_finenet/point_mutations_output"

# CSV files to check for existing sequences
existing_data_files = [
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0_SeqAlign/all_files/mBG17_BB1_LIB1_seqalign_combined_data.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/all_files/mBG17_BB1_LIB1_mmalign_combined_data.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/all_files/mBG17_BB1_deduplicated_LIB1_seqalign_combined_data_3888.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/all_files/mBG17_BB1_deduplicated_LIB1_mmalign_combined_data_10368.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files_Finenet/BB3_finenet_combined_data_1330.csv'
]
plddt_threshold = 80.0

# Define the prefix sequence
prefix_sequence = "MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDYWGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:"

def load_existing_sequences_with_data(csv_files):
    """Load all existing sequences from CSV files with their complete data"""
    existing_sequences = set()
    existing_10aa_sequences = set()
    sequence_data_map = {}  # Maps sequence -> list of row data (in case of duplicates)
    
    print("Loading existing sequences with full data from CSV files...")
    
    for csv_file in csv_files:
        if not os.path.exists(csv_file):
            print(f"  Warning: File not found - {os.path.basename(csv_file)}")
            continue
            
        try:
            df = pd.read_csv(csv_file, dtype={'sequence': str})
            
            if 'sequence' not in df.columns:
                print(f"  Warning: 'sequence' column not found in {os.path.basename(csv_file)}")
                continue
            
            # Process each row
            for idx, row in df.iterrows():
                seq = row['sequence']
                if pd.isna(seq) or seq == '' or seq == 'nan':
                    continue
                    
                seq = str(seq)
                row_data = row.to_dict()
                row_data['source_file'] = os.path.basename(csv_file)
                
                # Handle both full sequences and 10 AA sequences
                if seq.startswith(prefix_sequence.rstrip(':')):
                    # This is a full sequence
                    existing_sequences.add(seq)
                    # Extract the 10 AA part
                    aa_10_seq = seq[len(prefix_sequence):]
                    existing_10aa_sequences.add(aa_10_seq)
                    
                    # Map both full and 10 AA sequences to this data
                    if seq not in sequence_data_map:
                        sequence_data_map[seq] = []
                    sequence_data_map[seq].append(row_data)
                    
                    if aa_10_seq not in sequence_data_map:
                        sequence_data_map[aa_10_seq] = []
                    sequence_data_map[aa_10_seq].append(row_data)
                    
                else:
                    # This is a 10 AA sequence
                    existing_10aa_sequences.add(seq)
                    full_seq = prefix_sequence + seq
                    existing_sequences.add(full_seq)
                    
                    # Map both 10 AA and full sequences to this data
                    if seq not in sequence_data_map:
                        sequence_data_map[seq] = []
                    sequence_data_map[seq].append(row_data)
                    
                    if full_seq not in sequence_data_map:
                        sequence_data_map[full_seq] = []
                    sequence_data_map[full_seq].append(row_data)
            
            print(f"  Loaded {len(df)} sequences from {os.path.basename(csv_file)}")
            
        except Exception as e:
            print(f"  Error loading {os.path.basename(csv_file)}: {str(e)}")
    
    print(f"Total existing full sequences: {len(existing_sequences)}")
    print(f"Total existing 10 AA sequences: {len(existing_10aa_sequences)}")
    print(f"Total sequences mapped to data: {len(sequence_data_map)}")
    
    return existing_sequences, existing_10aa_sequences, sequence_data_map

def generate_point_mutations(sequence):
    """Generate all possible point mutations for a given sequence"""
    if not isinstance(sequence, str):
        print(f"Warning: Sequence is not a string: {sequence}, type: {type(sequence)}")
        if pd.isna(sequence):
            print("Sequence is NaN, skipping")
            return []
        sequence = str(sequence)
        if '.' in sequence:
            sequence = sequence.split('.')[0]
    
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    mutations = []
    
    for i in range(len(sequence)):
        original_aa = sequence[i]
        for new_aa in amino_acids:
            if new_aa != original_aa:
                mutated_seq = sequence[:i] + new_aa + sequence[i+1:]
                mutation_name = f"{original_aa}{i+1}{new_aa}"
                mutations.append((mutation_name, mutated_seq))
    
    return mutations

def write_fasta_record(file_handle, sequence_id, sequence):
    """Write a FASTA record directly to the file with proper formatting"""
    file_handle.write(f">{sequence_id}\n")
    file_handle.write(f"{sequence}\n")

def main():
    # Create output directory if it doesn't exist
    os.makedirs(output_directory, exist_ok=True)
    
    print("=== Point Mutation Generator with Existing Data Check ===\n")
    
    # Step 1: Load existing sequences with their data
    print("Step 1: Loading existing sequences with complete data...")
    existing_full_sequences, existing_10aa_sequences, sequence_data_map = load_existing_sequences_with_data(existing_data_files)
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        return
    
    # Read CSV file
    try:
        df = pd.read_csv(input_file, dtype={'sequence': str})
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    if 'pLDDT' not in df.columns:
        print("Error: Column 'pLDDT' not found in the CSV file.")
        return
    
    if 'sequence' not in df.columns:
        print("Error: Column 'sequence' not found in the CSV file.")
        return
    
    # Convert sequence column to string explicitly
    df['sequence'] = df['sequence'].astype(str)
    
    # Filter sequences with pLDDT >= threshold
    filtered_df = df[df['pLDDT'] >= plddt_threshold]
    
    if filtered_df.empty:
        print(f"No sequences found with pLDDT >= {plddt_threshold}")
        return
    
    print(f"\nStep 2: Found {len(filtered_df)} sequences with pLDDT >= {plddt_threshold}")
    
    # Step 2a: Identify unique sequences
    print("\nStep 2a: Identifying unique sequences...")
    
    # Count duplicates before deduplication
    sequence_counts = filtered_df['sequence'].value_counts()
    duplicated_sequences = sequence_counts[sequence_counts > 1]
    
    print(f"  Total sequences with pLDDT >= {plddt_threshold}: {len(filtered_df)}")
    print(f"  Unique sequences: {len(sequence_counts)}")
    print(f"  Duplicate sequences: {len(duplicated_sequences)}")
    
    if len(duplicated_sequences) > 0:
        print(f"  Top duplicated sequences:")
        for seq, count in duplicated_sequences.head(10).items():
            print(f"    '{seq}': appears {count} times")
    
    # Create deduplicated dataset - keep the entry with highest pLDDT for each sequence
    print(f"\nDeduplicating sequences (keeping highest pLDDT entry for each sequence)...")
    unique_df = filtered_df.loc[filtered_df.groupby('sequence')['pLDDT'].idxmax()].copy()
    
    print(f"  After deduplication: {len(unique_df)} unique sequences")
    print(f"  Sequences removed due to duplication: {len(filtered_df) - len(unique_df)}")
    
    # Step 3: Generate mutations and find existing data
    print("\nStep 3: Generating mutations and finding actual data for existing sequences...")
    
    mutation_count = 0
    new_mutation_count = 0
    existing_mutation_count = 0
    
    # Lists to track statistics
    all_mutations = []
    new_mutations = []
    existing_mutations = []
    existing_mutations_with_actual_data = []  # NEW: Store actual data from database
    
    # Track sequences with existing mutations
    sequences_with_existing_mutations = {}
    
    # Process each unique sequence
    for idx, row in unique_df.iterrows():
        sequence = row['sequence']
        
        # Skip if sequence is NaN or empty
        if pd.isna(sequence) or sequence == '' or sequence == 'nan':
            print(f"Skipping row {idx} due to empty or NaN sequence")
            continue
            
        # Use 'Name' column if available, otherwise use index
        seq_id = row['Name'] if 'Name' in row else f"seq_{idx}"
        
        # Clean up the sequence ID
        if isinstance(seq_id, str):
            parts = seq_id.split('_')
            cleaned_parts = []
            stop_keywords = ['alphafold2', 'relaxed', 'model', 'rank', 'seed']
            
            for part in parts:
                if any(keyword in part.lower() for keyword in stop_keywords):
                    break
                if part.endswith('.pdb'):
                    part = part.replace('.pdb', '')
                    cleaned_parts.append(part)
                    break
                cleaned_parts.append(part)
            
            seq_id = '_'.join(cleaned_parts)
        
        # Generate all point mutations for this sequence
        mutations = generate_point_mutations(sequence)
        
        # Track if this sequence has any existing mutations
        has_existing_mutations = False
        
        # Check each mutation against existing data
        for mutation_name, mutated_seq in mutations:
            # Create complete sequence with prefix
            complete_sequence = prefix_sequence + mutated_seq
            
            # Track all mutations
            mutation_info = {
                'original_seq_id': seq_id,
                'mutation_name': mutation_name,
                'mutated_10aa_seq': mutated_seq,
                'complete_sequence': complete_sequence,
                'is_new': False
            }
            
            # Check if this mutation already exists
            if (complete_sequence in existing_full_sequences or 
                mutated_seq in existing_10aa_sequences):
                existing_mutation_count += 1
                existing_mutations.append(mutation_info)
                has_existing_mutations = True
                
                # NEW: Get the actual data for this existing sequence
                actual_data = None
                
                # Try to find data for this sequence (try both 10AA and full sequence)
                if mutated_seq in sequence_data_map:
                    # Use the first entry (could be enhanced to pick best one)
                    actual_data = sequence_data_map[mutated_seq][0].copy()
                elif complete_sequence in sequence_data_map:
                    actual_data = sequence_data_map[complete_sequence][0].copy()
                
                if actual_data:
                    # Add mutation information to the actual data
                    actual_data.update({
                        'mutation_name': mutation_name,
                        'parent_sequence': sequence,  # Original parent sequence
                        'parent_seq_id': seq_id,      # Original parent ID
                        'mutated_10aa_sequence': mutated_seq,  # The actual mutated sequence
                        'complete_mutated_sequence': complete_sequence
                    })
                    existing_mutations_with_actual_data.append(actual_data)
                else:
                    print(f"Warning: Could not find data for existing sequence {mutated_seq}")
                
            else:
                mutation_info['is_new'] = True
                new_mutation_count += 1
                new_mutations.append(mutation_info)
            
            all_mutations.append(mutation_info)
            mutation_count += 1
        
        # Track sequences with existing mutations
        if has_existing_mutations and seq_id not in sequences_with_existing_mutations:
            sequences_with_existing_mutations[seq_id] = row.to_dict()
    
    print(f"\nMutation Statistics:")
    print(f"  Unique sequences processed: {len(unique_df)}")
    print(f"  Total mutations generated: {mutation_count}")
    print(f"  New mutations (not in existing data): {new_mutation_count}")
    print(f"  Existing mutations (already in data): {existing_mutation_count}")
    print(f"  Coverage: {existing_mutation_count/mutation_count*100:.2f}% already exist")
    print(f"  Sequences with existing mutations: {len(sequences_with_existing_mutations)}")
    print(f"  Found actual data for: {len(existing_mutations_with_actual_data)} existing mutations")
    
    # Step 4: Write new mutations to FASTA
    if new_mutations:
        print(f"\nStep 4: Writing {len(new_mutations)} new mutations to FASTA...")
        
        with open(output_file, 'w') as output_handle:
            for i, mutation_info in enumerate(new_mutations, 1):
                numbered_id = f"{i}_{mutation_info['original_seq_id']}_{mutation_info['mutation_name']}"
                write_fasta_record(output_handle, numbered_id, mutation_info['complete_sequence'])
        
        print(f"New mutations saved to: {output_file}")
    else:
        print("\nNo new mutations found - all mutations already exist in the data!")
    
    # Step 5: Save detailed analysis to CSV files
    print("\nStep 5: Saving detailed analysis...")
    
    # Save unique sequences used for mutation generation
    unique_sequences_path = os.path.join(output_directory, "unique_sequences_used.csv")
    unique_df.to_csv(unique_sequences_path, index=False)
    print(f"Unique sequences used saved to: {unique_sequences_path}")
    
    # Save duplicate analysis
    if len(duplicated_sequences) > 0:
        duplicate_analysis = []
        for seq, count in sequence_counts.items():
            if count > 1:
                seq_entries = filtered_df[filtered_df['sequence'] == seq]
                duplicate_analysis.append({
                    'sequence': seq,
                    'count': count,
                    'min_plddt': seq_entries['pLDDT'].min(),
                    'max_plddt': seq_entries['pLDDT'].max(),
                    'avg_plddt': seq_entries['pLDDT'].mean(),
                    'entries_info': '; '.join([f"{row.get('Name', f'idx_{i}')}({row['pLDDT']})" 
                                             for i, row in seq_entries.iterrows()])
                })
        
        duplicate_df = pd.DataFrame(duplicate_analysis)
        duplicate_path = os.path.join(output_directory, "duplicate_sequences_analysis.csv")
        duplicate_df.to_csv(duplicate_path, index=False)
        print(f"Duplicate sequences analysis saved to: {duplicate_path}")
    
    # Save all mutations with status
    all_mutations_df = pd.DataFrame(all_mutations)
    all_mutations_path = os.path.join(output_directory, "all_mutations_analysis.csv")
    all_mutations_df.to_csv(all_mutations_path, index=False)
    print(f"All mutations analysis saved to: {all_mutations_path}")
    
    # Save all mutations as FASTA file
    all_mutations_fasta_path = os.path.join(output_directory, "all_mutations_analysis.fasta")
    with open(all_mutations_fasta_path, 'w') as fasta_handle:
        for i, mutation_info in enumerate(all_mutations, 1):
            status = "NEW" if mutation_info['is_new'] else "EXISTING"
            numbered_id = f"{i}_{mutation_info['original_seq_id']}_{mutation_info['mutation_name']}_{status}"
            write_fasta_record(fasta_handle, numbered_id, mutation_info['complete_sequence'])
    print(f"All mutations FASTA saved to: {all_mutations_fasta_path}")
    
    # Save only new mutations
    if new_mutations:
        new_mutations_df = pd.DataFrame(new_mutations)
        new_mutations_path = os.path.join(output_directory, "new_mutations_only.csv")
        new_mutations_df.to_csv(new_mutations_path, index=False)
        print(f"New mutations list saved to: {new_mutations_path}")
    
    # *** SAVE THE 3,583 EXISTING SEQUENCES WITH THEIR ACTUAL DATA - THIS IS WHAT YOU NEED ***
    if existing_mutations_with_actual_data:
        print(f"\n*** Saving {len(existing_mutations_with_actual_data)} existing sequences with ACTUAL DATABASE DATA ***")
        existing_actual_df = pd.DataFrame(existing_mutations_with_actual_data)
        existing_actual_path = os.path.join(output_directory, "EXISTING_SEQUENCES_ACTUAL_DATA.csv")
        existing_actual_df.to_csv(existing_actual_path, index=False)
        print(f"*** THIS IS YOUR MAIN FILE: {existing_actual_path} ***")
        print(f"Contains {len(existing_actual_df)} sequences with their REAL experimental/computational data")
        print(f"Each row has the actual pLDDT, energy, structure data etc. for that specific sequence")
        print(f"Columns include: {list(existing_actual_df.columns)[:10]}... (and more)")
    
    # Save sequences with existing mutations (parent data)
    if sequences_with_existing_mutations:
        sequences_df = pd.DataFrame(list(sequences_with_existing_mutations.values()))
        sequences_path = os.path.join(output_directory, "parent_sequences_with_existing_mutations.csv")
        sequences_df.to_csv(sequences_path, index=False)
        print(f"Parent sequences with existing mutations saved to: {sequences_path}")
    
    # Save existing mutations for reference (simple version)
    if existing_mutations:
        existing_mutations_df = pd.DataFrame(existing_mutations)
        existing_mutations_path = os.path.join(output_directory, "existing_mutations_simple.csv")
        existing_mutations_df.to_csv(existing_mutations_path, index=False)
        print(f"Simple existing mutations list saved to: {existing_mutations_path}")
    
    # Step 6: Create summary report
    summary_path = os.path.join(output_directory, "mutation_analysis_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("Point Mutation Analysis Summary\n")
        f.write("=" * 35 + "\n\n")
        f.write(f"Input file: {os.path.basename(input_file)}\n")
        f.write(f"pLDDT threshold: {plddt_threshold}\n")
        f.write(f"Total sequences meeting threshold: {len(filtered_df)}\n")
        f.write(f"Unique sequences: {len(unique_df)}\n")
        f.write(f"Duplicate sequences removed: {len(filtered_df) - len(unique_df)}\n\n")
        
        if len(duplicated_sequences) > 0:
            f.write(f"Duplication Analysis:\n")
            f.write(f"  Number of sequences with duplicates: {len(duplicated_sequences)}\n")
            f.write(f"  Top duplicated sequences:\n")
            for seq, count in duplicated_sequences.head(5).items():
                f.write(f"    '{seq}': {count} copies\n")
            f.write(f"\n")
        
        f.write(f"NEW LIBRARY Analysis:\n")
        f.write(f"  Total sequences in new library: {mutation_count}\n")
        f.write(f"  Sequences that already exist: {existing_mutation_count}\n")
        f.write(f"  Sequences that are novel: {new_mutation_count}\n")
        f.write(f"  Percentage already existing: {existing_mutation_count/mutation_count*100:.2f}%\n")
        f.write(f"  You need to synthesize: {new_mutation_count} sequences\n")
        f.write(f"  You can skip: {existing_mutation_count} sequences (already in database)\n")
        f.write(f"  Found actual data for: {len(existing_mutations_with_actual_data)} existing sequences\n\n")
        
        f.write(f"Existing data sources checked:\n")
        for csv_file in existing_data_files:
            if os.path.exists(csv_file):
                f.write(f"  ✓ {os.path.basename(csv_file)}\n")
            else:
                f.write(f"  ✗ {os.path.basename(csv_file)} (not found)\n")
        f.write(f"\nTotal existing sequences loaded: {len(existing_full_sequences)}\n")
        f.write(f"Total existing 10 AA sequences: {len(existing_10aa_sequences)}\n")
    
    print(f"Summary report saved to: {summary_path}")
    print("\n=== Processing Complete ===")

if __name__ == "__main__":
    main()
#%%