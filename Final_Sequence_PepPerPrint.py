#%%
import pandas as pd
from pathlib import Path
import os
import collections

# --- CONFIGURATION ---
# Add your CSV file paths here
INPUT_CSV_FILES = [
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Final_peptidearray_candidates/peptide_array_library_designs.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Final_peptidearray_candidates/peptide_array_library_controls.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/01_plddt_spatial_analysis/BB10_fancyAF2_high_plddt.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/linear_regression_analysis/top_k_designs_from_modelA.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/new_methods/combined_top_75th_percentile.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/new_methods/combined_outliers.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/BB10/combined_outliers.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/BBWT/combined_outliers.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/double_mutant_candidate.csv"
]

OUTPUT_DIR = Path("/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/Final_Sequence_PepPerPrint")

# Control sequences that require exactly 3 replicates (not counted as duplicates)
# Add sequences here in uppercase
CONTROL_SEQUENCES_3X = [
    "DDFSKQLQQS",
    "EEEEEEEEEE",
    "DDDDDDDDDD",
    "KKKKKKKKKK",
    "AAAAAAAAAA",
    "GGGGGGGGGG"
]
# ---------------------

def normalize_sequence(seq):
    """Normalize sequence: strip whitespace and convert to uppercase."""
    if pd.isna(seq):
        return ""
    return str(seq).strip().upper()

def check_duplicates():
    if not INPUT_CSV_FILES:
        print("Please add CSV file paths to INPUT_CSV_FILES list in the script.")
        return

    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True)
        print(f"Created output directory: {OUTPUT_DIR}")

    print("Loading files...")
    all_rows = []
    
    # Track sequence occurrences
    # Key: Sequence, Value: List of (SourceFile, original_row_data)
    seq_map = collections.defaultdict(list)

    for file_path in INPUT_CSV_FILES:
        path = Path(file_path)
        if not path.exists():
            print(f"Warning: File not found: {path}")
            continue
            
        try:
            df = pd.read_csv(path)
            # Identify Sequence column
            seq_col = next((c for c in ['Sequence', 'sequence', 'seq', 'peptide'] if c in df.columns), None)
            
            if not seq_col:
                print(f"Warning: No 'Sequence' column found in {path.name}. Skipping.")
                print(f"Available columns: {list(df.columns)}")
                continue
                
            print(f"Loaded {len(df)} rows from {path.name}")
            
            for idx, row in df.iterrows():
                seq = normalize_sequence(row[seq_col])
                if not seq:
                    continue
                    
                # Store enough info to identify source
                source_info = {
                    'SourceFile': path.name, 
                    'OriginalIndex': idx,
                    'Sequence': seq
                }
                # Add other useful columns if present? 
                # For now just keeping source tracking simple.
                
                seq_map[seq].append(source_info)
                all_rows.append(row.to_dict()) # Store full row for final combined output
                
        except Exception as e:
            print(f"Error reading {path}: {e}")

    if not seq_map:
        print("No valid sequences found in checked files.")
        return

    # Analyze Duplicates
    duplicates = []
    unique_sequences = []
    
    # Calculate total sequences before deduplication
    total_sequences = sum(len(occurrences) for occurrences in seq_map.values())
    
    # Normalize control sequences for comparison
    normalized_controls = {normalize_sequence(seq) for seq in CONTROL_SEQUENCES_3X}
    
    print(f"\nTotal sequences loaded: {total_sequences}")
    print(f"Analyzing {len(seq_map)} unique sequences...")
    if normalized_controls:
        print(f"Control sequences requiring 3 replicates: {len(normalized_controls)}")

    for seq, occurrences in seq_map.items():
        is_control = seq in normalized_controls
        
        if len(occurrences) > 1:
            # Determine threshold for duplicates
            if is_control:
                # For control sequences, only flag occurrences beyond the 3rd as duplicates
                duplicate_threshold = 3
                for idx, occ in enumerate(occurrences):
                    if idx >= duplicate_threshold:  # 4th occurrence onwards
                        duplicates.append({
                            'Sequence': seq,
                            'SourceFile': occ['SourceFile'],
                            'OriginalIndex': occ['OriginalIndex'],
                            'TotalOccurrences': len(occurrences),
                            'Note': 'Control sequence (>3 reps)'
                        })
            else:
                # Regular sequences: all duplicates are flagged
                for occ in occurrences:
                    duplicates.append({
                        'Sequence': seq,
                        'SourceFile': occ['SourceFile'],
                        'OriginalIndex': occ['OriginalIndex'],
                        'TotalOccurrences': len(occurrences),
                        'Note': ''
                    })
        else:
            unique_sequences.append(occurrences[0])

    # 1. Generate Duplicate Report
    if duplicates:
        dup_df = pd.DataFrame(duplicates)
        # Sort by Sequence to keep duplicates together
        dup_df = dup_df.sort_values(['Sequence', 'SourceFile'])
        
        dup_report_path = OUTPUT_DIR / "duplicate_sequence_report.csv"
        dup_df.to_csv(dup_report_path, index=False)
        print(f"\nALERT: Found {len(dup_df)} duplicate entries corresponding to {dup_df['Sequence'].nunique()} unique sequences.")
        print(f"Duplicate report saved to: {dup_report_path}")
    else:
        print("\nGood news: No duplicates found across any files.")

    # 2. Generate Combined CSV for PepPerPrint with control replicates
    unique_entries = []
    for seq, occurrences in seq_map.items():
        is_control = seq in normalized_controls
        
        if is_control:
            # Include exactly 3 replicates for control sequences
            for idx in range(min(3, len(occurrences))):
                unique_entries.append({
                    'Sequence': seq,
                    'SourceFile': occurrences[idx]['SourceFile'],
                    'Replicate': idx + 1,
                    'Type': 'Control'
                })
        else:
            # Keep only the first occurrence for non-control sequences
            first_occ = occurrences[0]
            unique_entries.append({
                'Sequence': seq,
                'SourceFile': first_occ['SourceFile'],
                'Replicate': 1,
                'Type': 'Sample'
            })
        
    final_df = pd.DataFrame(unique_entries)
    final_path = OUTPUT_DIR / "unique_sequences_combined_for_pepperprint.csv"
    final_df.to_csv(final_path, index=False)
    
    control_count = len(final_df[final_df['Type'] == 'Control'])
    sample_count = len(final_df[final_df['Type'] == 'Sample'])
    print(f"\nSaved {len(final_df)} total entries to: {final_path}")
    print(f"  - Control sequences (3x replicates): {control_count} entries")
    print(f"  - Unique sample sequences: {sample_count} entries")

if __name__ == "__main__":
    check_duplicates()
