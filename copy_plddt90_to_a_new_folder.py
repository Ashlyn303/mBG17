#%%
#!/usr/bin/env python3
"""
PDB pLDDT Filter Script (CSV-based) - Exact Name Matching

This script reads pLDDT values from CSV files and copies PDB files with
pLDDT within a threshold range to a new folder based on the "Name" column.
Uses exact matching - copies files only if the PDB filename exactly matches the CSV name.
Optionally keeps only unique sequences.

Usage:
    Modify the configuration section in main() and run: python pdb_filter_fixed.py
"""

import os
import shutil
import glob
import pandas as pd

def read_csv_files(csv_files):
    """
    Read multiple CSV files and combine them into a single DataFrame.
    
    Args:
        csv_files (list): List of CSV file paths
    
    Returns:
        pandas.DataFrame: Combined DataFrame with Name and pLDDT columns
    """
    all_data = []
    
    for csv_file in csv_files:
        if not os.path.exists(csv_file):
            print(f"Warning: CSV file {csv_file} does not exist, skipping...")
            continue
        
        try:
            df = pd.read_csv(csv_file)
            print(f"Loaded {len(df)} records from {csv_file}")
            
            # Check if required columns exist
            if 'Name' not in df.columns or 'pLDDT' not in df.columns:
                print(f"Warning: {csv_file} missing required columns 'Name' or 'pLDDT', skipping...")
                continue
            
            # Select only Name and pLDDT columns, plus sequence if available
            columns_to_keep = ['Name', 'pLDDT']
            if 'sequence' in df.columns:
                columns_to_keep.append('sequence')
            
            df_subset = df[columns_to_keep].copy()
            all_data.append(df_subset)
            
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")
            continue
    
    if not all_data:
        print("Error: No valid CSV files were loaded")
        return None
    
    # Combine all DataFrames
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Total records loaded: {len(combined_df)}")
    
    return combined_df

def normalize_name(name):
    """
    Normalize file names for comparison.
    Removes .pdb extension if present for comparison purposes.
    
    Args:
        name (str): File name
    
    Returns:
        str: Normalized name without .pdb extension
    """
    if isinstance(name, str):
        # Remove .pdb extension if present
        if name.lower().endswith('.pdb'):
            return name[:-4]
        return name
    return str(name)

def create_pdb_lookup(input_folders):
    """
    Create a dictionary mapping normalized names to PDB file paths.
    If there are duplicates, only the first one found is kept.
    
    Args:
        input_folders (list): List of folder paths
    
    Returns:
        dict: Dictionary mapping normalized_name -> full_file_path
    """
    pdb_lookup = {}
    total_files = 0
    duplicate_count = 0
    
    for folder in input_folders:
        if not os.path.exists(folder):
            print(f"Warning: Folder {folder} does not exist, skipping...")
            continue
        
        folder_pdb_files = glob.glob(os.path.join(folder, "*.pdb"))
        print(f"Found {len(folder_pdb_files)} PDB files in {folder}")
        total_files += len(folder_pdb_files)
        
        for pdb_file in folder_pdb_files:
            filename = os.path.basename(pdb_file)
            normalized_name = normalize_name(filename)
            
            if normalized_name in pdb_lookup:
                duplicate_count += 1
                print(f"Warning: Duplicate PDB file found for '{normalized_name}', keeping first occurrence")
            else:
                pdb_lookup[normalized_name] = pdb_file
    
    print(f"Total PDB files found: {total_files}")
    print(f"Unique PDB names: {len(pdb_lookup)}")
    if duplicate_count > 0:
        print(f"Duplicate PDB names skipped: {duplicate_count}")
    
    return pdb_lookup

def filter_unique_sequences(csv_data, keep_highest_plddt=True):
    """
    Filter to keep only unique sequences.
    
    Args:
        csv_data (pandas.DataFrame): DataFrame with Name, pLDDT, and optionally sequence columns
        keep_highest_plddt (bool): If True, keep the entry with highest pLDDT for duplicate sequences
                                   If False, keep the first occurrence
    
    Returns:
        pandas.DataFrame: Filtered DataFrame with unique sequences
        dict: Statistics about duplicates removed
    """
    if 'sequence' not in csv_data.columns:
        print("Warning: 'sequence' column not found. Cannot filter for unique sequences.")
        return csv_data, {'duplicates_removed': 0, 'unique_sequences': len(csv_data)}
    
    original_count = len(csv_data)
    
    # Remove rows with missing sequences
    csv_data_clean = csv_data.dropna(subset=['sequence']).copy()
    
    if keep_highest_plddt:
        # Sort by pLDDT in descending order, then keep first occurrence of each sequence
        csv_data_clean = csv_data_clean.sort_values('pLDDT', ascending=False)
        filtered_data = csv_data_clean.drop_duplicates(subset='sequence', keep='first')
    else:
        # Keep first occurrence of each sequence
        filtered_data = csv_data_clean.drop_duplicates(subset='sequence', keep='first')
    
    duplicates_removed = original_count - len(filtered_data)
    unique_sequences = filtered_data['sequence'].nunique()
    
    stats = {
        'original_count': original_count,
        'duplicates_removed': duplicates_removed,
        'unique_sequences': unique_sequences,
        'final_count': len(filtered_data)
    }
    
    return filtered_data, stats

def filter_and_copy_files(csv_data, pdb_lookup, output_folder, threshold_max=100.0, threshold_min=90.0, 
                          unique_sequences_only=False, keep_highest_plddt=True):
    """
    Filter CSV data based on pLDDT threshold and copy corresponding PDB files.
    
    Args:
        csv_data (pandas.DataFrame): DataFrame with Name and pLDDT columns
        pdb_lookup (dict): Dictionary mapping normalized_name -> full_file_path
        output_folder (str): Output folder path
        threshold_max (float): Maximum pLDDT threshold
        threshold_min (float): Minimum pLDDT threshold
        unique_sequences_only (bool): If True, keep only unique sequences
        keep_highest_plddt (bool): If True and unique_sequences_only=True, keep entry with highest pLDDT
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Filter data based on pLDDT threshold
    filtered_data = csv_data[(csv_data['pLDDT'] >= threshold_min) & (csv_data['pLDDT'] <= threshold_max)].copy()    
    print(f"Found {len(filtered_data)} records with {threshold_min} <= pLDDT <= {threshold_max}")
    
    # Optionally filter for unique sequences
    if unique_sequences_only:
        print("\nFiltering for unique sequences...")
        filtered_data, unique_stats = filter_unique_sequences(filtered_data, keep_highest_plddt)
        
        print(f"  Original records: {unique_stats['original_count']}")
        print(f"  Duplicates removed: {unique_stats['duplicates_removed']}")
        print(f"  Unique sequences: {unique_stats['unique_sequences']}")
        print(f"  Final records to process: {unique_stats['final_count']}")
    
    copied_count = 0
    not_found_count = 0
    already_copied = set()  # Track which files have been copied to avoid duplicates
    
    for _, row in filtered_data.iterrows():
        name = row['Name']
        plddt = row['pLDDT']
        
        # Normalize the name from CSV
        normalized_csv_name = normalize_name(name)
        
        # Look up the PDB file using exact match
        if normalized_csv_name in pdb_lookup:
            source_file = pdb_lookup[normalized_csv_name]
            
            # Check if we've already copied this exact file
            if source_file in already_copied:
                print(f"Skipping duplicate: '{name}' (pLDDT: {plddt:.2f}) - already copied")
                continue
            
            dest_file = os.path.join(output_folder, os.path.basename(source_file))
            
            # Handle duplicate filenames in output folder (shouldn't happen with exact matching)
            counter = 1
            original_dest = dest_file
            while os.path.exists(dest_file):
                name_part, ext = os.path.splitext(original_dest)
                dest_file = f"{name_part}_{counter}{ext}"
                counter += 1
                
            try:
                shutil.copy2(source_file, dest_file)
                copied_count += 1
                already_copied.add(source_file)
                
                if unique_sequences_only and 'sequence' in row:
                    seq_preview = row.get('sequence', 'N/A')[:30]
                    print(f"Copied: {os.path.basename(source_file)} -> {os.path.basename(dest_file)} (pLDDT: {plddt:.2f}, seq: {seq_preview}...)")
                else:
                    print(f"Copied: {os.path.basename(source_file)} -> {os.path.basename(dest_file)} (pLDDT: {plddt:.2f})")
            except Exception as e:
                print(f"Error copying {source_file}: {e}")
        else:
            not_found_count += 1
            print(f"No PDB file found with exact name: '{normalized_csv_name}' (original: '{name}', pLDDT: {plddt:.2f})")
    
    print(f"\nSummary:")
    print(f"  Records with {threshold_min} <= pLDDT <= {threshold_max}: {len(filtered_data)}")
    if unique_sequences_only:
        print(f"  Unique sequences only: Yes (kept {'highest pLDDT' if keep_highest_plddt else 'first occurrence'})")
    else:
        print(f"  Unique sequences only: No")
    print(f"  Files successfully copied: {copied_count}")
    print(f"  Records with no exact matches: {not_found_count}")
    print(f"  Expected files to copy: {len(filtered_data)}")
    if copied_count != len(filtered_data) - not_found_count:
        print(f"  WARNING: File count mismatch! Check for duplicate names in CSV.")

def main():
    # ==========================================
    # CONFIGURATION - MODIFY THESE VALUES
    # ==========================================
    
    csv_files = [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
    ]
    
    input_folders = [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/mBG17_BB10-1_pdbs_2000",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/mBG17_BB10-2_pdbs_2000",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/mBG17_BB10-3_pdbs_2000",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/mBG17_BB10-4_pdbs_2000",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/mBG17_BB10-5_pdbs_2000", 
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/AF2_001_4370",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/AF2_001_11020"
    ]
    
    output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_plddt75_unique"
    
    # pLDDT threshold (files with pLDDT within this range will be copied)
    threshold_max = 100.0
    threshold_min = 75.0
    
    # Unique sequences filter
    unique_sequences_only = True
    keep_highest_plddt = True

    # ==========================================
    # SCRIPT EXECUTION
    # ==========================================
    
    print("PDB pLDDT Filter Script (CSV-based) - Exact Name Matching")
    print("=" * 60)
    print(f"CSV files: {len(csv_files)} files")
    print(f"PDB folders: {len(input_folders)} folders")
    print(f"Output folder: {output_folder}")
    print(f"pLDDT range: {threshold_min} - {threshold_max}")
    print(f"Unique sequences only: {unique_sequences_only}")
    if unique_sequences_only:
        print(f"Keep highest pLDDT for duplicates: {keep_highest_plddt}")
    print("-" * 60)
    
    # Read CSV files
    print("\nStep 1: Reading CSV files...")
    csv_data = read_csv_files(csv_files)
    if csv_data is None:
        return
    
    # Check if sequence column exists for unique filtering
    if unique_sequences_only and 'sequence' not in csv_data.columns:
        print("\nWarning: 'sequence' column not found in CSV files.")
        print("Unique sequence filtering requires a 'sequence' column.")
        print("Proceeding without unique filtering...")
        unique_sequences_only = False
    
    # Create PDB lookup dictionary
    print("\nStep 2: Creating PDB file lookup...")
    pdb_lookup = create_pdb_lookup(input_folders)
    if not pdb_lookup:
        print("Error: No PDB files found in the specified folders")
        return
    
    # Filter and copy files
    print(f"\nStep 3: Filtering and copying files...")
    filter_and_copy_files(csv_data, pdb_lookup, output_folder, threshold_max, threshold_min, 
                         unique_sequences_only, keep_highest_plddt)
    
    print(f"\nProcess completed! Check the '{output_folder}' folder for results.")

if __name__ == "__main__":
    main()
#%%
# #!/usr/bin/env python3
# """
# PDB pLDDT Filter Script (CSV-based) - Flexible Name Matching

# This script reads pLDDT values from CSV files and copies PDB files with
# pLDDT within a threshold range to a new folder based on the "Name" column.
# Uses flexible matching - copies files if the PDB filename contains the CSV name.
# Optionally keeps only unique sequences.

# Usage:
#     Modify the configuration section in main() and run: python pdb_filter.py
# """

# import os
# import shutil
# import glob
# import pandas as pd

# def read_csv_files(csv_files):
#     """
#     Read multiple CSV files and combine them into a single DataFrame.
    
#     Args:
#         csv_files (list): List of CSV file paths
    
#     Returns:
#         pandas.DataFrame: Combined DataFrame with Name and pLDDT columns
#     """
#     all_data = []
    
#     for csv_file in csv_files:
#         if not os.path.exists(csv_file):
#             print(f"Warning: CSV file {csv_file} does not exist, skipping...")
#             continue
        
#         try:
#             df = pd.read_csv(csv_file)
#             print(f"Loaded {len(df)} records from {csv_file}")
            
#             # Check if required columns exist
#             if 'Name' not in df.columns or 'pLDDT' not in df.columns:
#                 print(f"Warning: {csv_file} missing required columns 'Name' or 'pLDDT', skipping...")
#                 continue
            
#             # Select only Name and pLDDT columns, plus sequence if available
#             columns_to_keep = ['Name', 'pLDDT']
#             if 'sequence' in df.columns:
#                 columns_to_keep.append('sequence')
            
#             df_subset = df[columns_to_keep].copy()
#             all_data.append(df_subset)
            
#         except Exception as e:
#             print(f"Error reading {csv_file}: {e}")
#             continue
    
#     if not all_data:
#         print("Error: No valid CSV files were loaded")
#         return None
    
#     # Combine all DataFrames
#     combined_df = pd.concat(all_data, ignore_index=True)
#     print(f"Total records loaded: {len(combined_df)}")
    
#     return combined_df

# def normalize_name(name):
#     """
#     Normalize file names for comparison.
#     Removes .pdb extension if present and converts to lowercase.
    
#     Args:
#         name (str): File name
    
#     Returns:
#         str: Normalized name without extension, lowercase
#     """
#     if isinstance(name, str):
#         # Remove .pdb extension if present and convert to lowercase
#         if name.lower().endswith('.pdb'):
#             return name[:-4].lower()
#         return name.lower()
#     return str(name).lower()

# def find_pdb_files(input_folders):
#     """
#     Find all PDB files in the input folders and create a list.
    
#     Args:
#         input_folders (list): List of folder paths
    
#     Returns:
#         list: List of tuples (normalized_name, full_file_path)
#     """
#     pdb_files = []
    
#     for folder in input_folders:
#         if not os.path.exists(folder):
#             print(f"Warning: Folder {folder} does not exist, skipping...")
#             continue
        
#         folder_pdb_files = glob.glob(os.path.join(folder, "*.pdb"))
#         print(f"Found {len(folder_pdb_files)} PDB files in {folder}")
        
#         for pdb_file in folder_pdb_files:
#             filename = os.path.basename(pdb_file)
#             normalized_name = normalize_name(filename)
#             pdb_files.append((normalized_name, pdb_file))
    
#     return pdb_files

# def find_matching_pdb_files(csv_name, pdb_files):
#     """
#     Find all PDB files that contain the CSV name.
    
#     Args:
#         csv_name (str): Name from CSV to search for
#         pdb_files (list): List of tuples (normalized_name, full_file_path)
    
#     Returns:
#         list: List of matching file paths
#     """
#     normalized_csv_name = normalize_name(csv_name)
#     matching_files = []
    
#     for normalized_pdb_name, pdb_path in pdb_files:
#         # Check if the CSV name is contained in the PDB filename
#         if normalized_csv_name in normalized_pdb_name:
#             matching_files.append(pdb_path)
    
#     return matching_files

# def filter_unique_sequences(csv_data, keep_highest_plddt=True):
#     """
#     Filter to keep only unique sequences.
    
#     Args:
#         csv_data (pandas.DataFrame): DataFrame with Name, pLDDT, and optionally sequence columns
#         keep_highest_plddt (bool): If True, keep the entry with highest pLDDT for duplicate sequences
#                                    If False, keep the first occurrence
    
#     Returns:
#         pandas.DataFrame: Filtered DataFrame with unique sequences
#         dict: Statistics about duplicates removed
#     """
#     if 'sequence' not in csv_data.columns:
#         print("Warning: 'sequence' column not found. Cannot filter for unique sequences.")
#         return csv_data, {'duplicates_removed': 0, 'unique_sequences': len(csv_data)}
    
#     original_count = len(csv_data)
    
#     # Remove rows with missing sequences
#     csv_data_clean = csv_data.dropna(subset=['sequence']).copy()
    
#     if keep_highest_plddt:
#         # Sort by pLDDT in descending order, then keep first occurrence of each sequence
#         csv_data_clean = csv_data_clean.sort_values('pLDDT', ascending=False)
#         filtered_data = csv_data_clean.drop_duplicates(subset='sequence', keep='first')
#     else:
#         # Keep first occurrence of each sequence
#         filtered_data = csv_data_clean.drop_duplicates(subset='sequence', keep='first')
    
#     duplicates_removed = original_count - len(filtered_data)
#     unique_sequences = filtered_data['sequence'].nunique()
    
#     stats = {
#         'original_count': original_count,
#         'duplicates_removed': duplicates_removed,
#         'unique_sequences': unique_sequences,
#         'final_count': len(filtered_data)
#     }
    
#     return filtered_data, stats

# def filter_and_copy_files(csv_data, pdb_files, output_folder, threshold_max=100.0, threshold_min=90.0, 
#                           unique_sequences_only=False, keep_highest_plddt=True):
#     """
#     Filter CSV data based on pLDDT threshold and copy corresponding PDB files.
    
#     Args:
#         csv_data (pandas.DataFrame): DataFrame with Name and pLDDT columns
#         pdb_files (list): List of tuples (normalized_name, full_file_path)
#         output_folder (str): Output folder path
#         threshold_max (float): Maximum pLDDT threshold
#         threshold_min (float): Minimum pLDDT threshold
#         unique_sequences_only (bool): If True, keep only unique sequences
#         keep_highest_plddt (bool): If True and unique_sequences_only=True, keep entry with highest pLDDT
#     """
#     # Create output folder if it doesn't exist
#     os.makedirs(output_folder, exist_ok=True)
    
#     # Filter data based on pLDDT threshold
#     filtered_data = csv_data[(csv_data['pLDDT'] >= threshold_min) & (csv_data['pLDDT'] < threshold_max)].copy()    
#     print(f"Found {len(filtered_data)} records with {threshold_min} <= pLDDT < {threshold_max}")
    
#     # Optionally filter for unique sequences
#     if unique_sequences_only:
#         print("\nFiltering for unique sequences...")
#         filtered_data, unique_stats = filter_unique_sequences(filtered_data, keep_highest_plddt)
        
#         print(f"  Original records: {unique_stats['original_count']}")
#         print(f"  Duplicates removed: {unique_stats['duplicates_removed']}")
#         print(f"  Unique sequences: {unique_stats['unique_sequences']}")
#         print(f"  Final records to process: {unique_stats['final_count']}")
        
#     copied_count = 0
#     not_found_count = 0
#     multiple_matches_count = 0
    
#     for _, row in filtered_data.iterrows():
#         name = row['Name']
#         plddt = row['pLDDT']
        
#         # Find all matching PDB files
#         matching_files = find_matching_pdb_files(name, pdb_files)
        
#         if matching_files:
#             if len(matching_files) > 1:
#                 multiple_matches_count += 1
#                 print(f"Multiple matches found for '{name}' (pLDDT: {plddt:.2f}): {len(matching_files)} files")
            
#             # Copy all matching files
#             for source_file in matching_files:
#                 dest_file = os.path.join(output_folder, os.path.basename(source_file))
                
#                 # Handle duplicate filenames in output folder
#                 counter = 1
#                 original_dest = dest_file
#                 while os.path.exists(dest_file):
#                     name_part, ext = os.path.splitext(original_dest)
#                     dest_file = f"{name_part}_{counter}{ext}"
#                     counter += 1
                
#                 try:
#                     shutil.copy2(source_file, dest_file)
#                     copied_count += 1
#                     if unique_sequences_only:
#                         seq_preview = row.get('sequence', 'N/A')[:30] if 'sequence' in row else 'N/A'
#                         print(f"Copied: {os.path.basename(source_file)} -> {os.path.basename(dest_file)} (pLDDT: {plddt:.2f}, seq: {seq_preview}...)")
#                     else:
#                         print(f"Copied: {os.path.basename(source_file)} -> {os.path.basename(dest_file)} (pLDDT: {plddt:.2f})")
#                 except Exception as e:
#                     print(f"Error copying {source_file}: {e}")
#         else:
#             not_found_count += 1
#             print(f"No PDB files found containing: '{name}' (pLDDT: {plddt:.2f})")
    
#     print(f"\nSummary:")
#     print(f"  Records with {threshold_min} <= pLDDT <= {threshold_max}: {len(filtered_data)}")
#     if unique_sequences_only:
#         print(f"  Unique sequences only: Yes (kept {'highest pLDDT' if keep_highest_plddt else 'first occurrence'})")
#     else:
#         print(f"  Unique sequences only: No")
#     print(f"  Files successfully copied: {copied_count}")
#     print(f"  Records with multiple matches: {multiple_matches_count}")
#     print(f"  Records with no matches: {not_found_count}")

# def main():
#     # ==========================================
#     # CONFIGURATION - MODIFY THESE VALUES
#     # ==========================================
    
#     # List of CSV files containing Name and pLDDT columns
#     # csv_files = [
#     #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
#     #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
#     #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv'
#     # ]
    
#     # # List of input folders containing PDB files
#     # input_folders = [
#     #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_aligned',
#     #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_FineNet_aligned',
#     #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_FineNet2_aligned'
#     # ]
    
#     # Output folder name
#     # output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_plddt_90_all_aligned"
    
#     # csv_files = [
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-1/all_files/mBG17_BB8-1_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-2/all_files/mBG17_BB8-2_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-3/all_files/mBG17_BB8-3_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-4/all_files/mBG17_BB8-4_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-5/all_files/mBG17_BB8-5_combined_data.csv"
#     # ]
    
#     # # List of input folders containing PDB files
#     # input_folders = [
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-1/mBG17_BB8-1_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-2/mBG17_BB8-2_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-3/mBG17_BB8-3_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-4/mBG17_BB8-4_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-5/mBG17_BB8-5_pdbs_2000_aligned"   
#     # ]
    
#     # # Output folder name
#     # output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8_all_plddt_75_aligned"
    
    
#     csv_files = [
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
#     ]
    
#     input_folders = [
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/mBG17_BB10-1_pdbs_2000",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/mBG17_BB10-2_pdbs_2000",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/mBG17_BB10-3_pdbs_2000",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/mBG17_BB10-4_pdbs_2000",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/mBG17_BB10-5_pdbs_2000", 
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/AF2_001_4370",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/AF2_001_11020"
#     ]
    
#     # csv_files = ["/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv"]
#     # input_folders = ["/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/AF2_001_4370_aligned"]
    
#     # # csv_files = ["/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"]
#     # # input_folders = ["/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/AF2_001_760_aligned"]
    
#     # # Output folder name
#     output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_plddt75"
    
#     # csv_files = [
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-1/all_files/mBG17_BB9-1_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-2/all_files/mBG17_BB9-2_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-3/all_files/mBG17_BB9-3_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-4/all_files/mBG17_BB9-4_combined_data.csv",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-5/all_files/mBG17_BB9-5_combined_data.csv"
#     # ]
    
#     # # List of input folders containing PDB files
#     # input_folders = [
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-1/mBG17_BB9-1_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-2/mBG17_BB9-2_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-3/mBG17_BB9-3_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-4/mBG17_BB9-4_pdbs_2000_aligned",
#     #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-5/mBG17_BB9-5_pdbs_2000_aligned"
        
#     # # ]
    
#     # # Output folder name
#     # output_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9_all_plddt_75_aligned"
    
#     # pLDDT threshold (files with pLDDT within this range will be copied)
#     threshold_max = 100.0
#     threshold_min = 75.0
    
#     # Unique sequences filter
#     # Set to True to keep only unique sequences (requires 'sequence' column in CSV)
#     # Set to False to keep all sequences (including duplicates)
#     unique_sequences_only = False
#     # If unique_sequences_only is True, this determines which duplicate to keep:
#     # True = keep the entry with highest pLDDT
#     # False = keep the first occurrence
#     keep_highest_plddt = True

#     # ==========================================
#     # SCRIPT EXECUTION
#     # ==========================================
    
#     print("PDB pLDDT Filter Script (CSV-based) - Flexible Name Matching")
#     print("=" * 60)
#     print(f"CSV files: {csv_files}")
#     print(f"PDB folders: {input_folders}")
#     print(f"Output folder: {output_folder}")
#     print(f"pLDDT range: {threshold_min} - {threshold_max}")
#     print(f"Unique sequences only: {unique_sequences_only}")
#     if unique_sequences_only:
#         print(f"Keep highest pLDDT for duplicates: {keep_highest_plddt}")
#     print("-" * 60)
    
#     # Read CSV files
#     print("\nStep 1: Reading CSV files...")
#     csv_data = read_csv_files(csv_files)
#     if csv_data is None:
#         return
    
#     # Check if sequence column exists for unique filtering
#     if unique_sequences_only and 'sequence' not in csv_data.columns:
#         print("\nWarning: 'sequence' column not found in CSV files.")
#         print("Unique sequence filtering requires a 'sequence' column.")
#         print("Proceeding without unique filtering...")
#         unique_sequences_only = False
    
#     # Find PDB files
#     print("\nStep 2: Scanning for PDB files...")
#     pdb_files = find_pdb_files(input_folders)
#     if not pdb_files:
#         print("Error: No PDB files found in the specified folders")
#         return
    
#     print(f"Total PDB files found: {len(pdb_files)}")
    
#     # Filter and copy files
#     print(f"\nStep 3: Filtering and copying files...")
#     filter_and_copy_files(csv_data, pdb_files, output_folder, threshold_max, threshold_min, 
#                          unique_sequences_only, keep_highest_plddt)
    
#     print(f"\nProcess completed! Check the '{output_folder}' folder for results.")

# if __name__ == "__main__":
#     main()
# #%%