#%%
#!/usr/bin/env python3
"""
Script to count unique sequences with pLDDT within a range from multiple CSV files.
Combines all CSV files and finds unique sequences across all datasets.
"""

import pandas as pd
import os
import glob
from pathlib import Path

def count_unique_sequences_multiple_csvs(csv_files, plddt_min=80, plddt_max=90):
    """
    Count unique sequences with pLDDT within specified range across multiple CSV files.
    
    Args:
        csv_files (list): List of CSV file paths
        plddt_min (float): Minimum pLDDT value (default: 80)
        plddt_max (float): Maximum pLDDT value (default: 90)
    """
    
    if not csv_files:
        print("Error: No CSV files provided.")
        return
    
    # Check if all files exist
    missing_files = [f for f in csv_files if not os.path.exists(f)]
    if missing_files:
        print(f"Error: The following files not found:")
        for f in missing_files:
            print(f"  - {f}")
        return
    
    all_dataframes = []
    file_summaries = []
    
    print(f"Processing {len(csv_files)} CSV files...")
    print("=" * 80)
    
    try:
        # Read and process each CSV file
        for i, csv_file in enumerate(csv_files, 1):
            print(f"\n[{i}/{len(csv_files)}] Processing: {os.path.basename(csv_file)}")
            print(f"Full path: {csv_file}")
            
            # Read the CSV file
            try:
                df = pd.read_csv(csv_file)
                print(f"  - Shape: {df.shape}")
                
                # Check if required columns exist
                required_columns = ['pLDDT', 'sequence']
                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    print(f"  - ERROR: Missing columns: {missing_columns}")
                    print(f"  - Available columns: {list(df.columns)}")
                    continue
                
                # Add source file column for tracking
                df['source_file'] = os.path.basename(csv_file)
                
                # Data quality check
                original_count = len(df)
                plddt_na = df['pLDDT'].isna().sum()
                seq_na = df['sequence'].isna().sum()
                
                print(f"  - Missing pLDDT: {plddt_na}, Missing sequences: {seq_na}")
                
                # Clean data
                df_clean = df.dropna(subset=['pLDDT', 'sequence'])
                clean_count = len(df_clean)
                
                if clean_count < original_count:
                    print(f"  - Rows removed due to missing values: {original_count - clean_count}")
                
                # Filter by pLDDT range - CORRECTED LOGIC
                df_filtered = df_clean[(df_clean['pLDDT'] >= plddt_min) & (df_clean['pLDDT'] <= plddt_max)]
                filtered_count = len(df_filtered)
                unique_seqs_in_file = df_filtered['sequence'].nunique()
                
                print(f"  - Entries with {plddt_min} <= pLDDT <= {plddt_max}: {filtered_count}")
                print(f"  - Unique sequences in this file: {unique_seqs_in_file}")
                
                if filtered_count > 0:
                    all_dataframes.append(df_filtered)
                    file_summaries.append({
                        'file': os.path.basename(csv_file),
                        'total_rows': original_count,
                        'clean_rows': clean_count,
                        'filtered_rows': filtered_count,
                        'unique_sequences': unique_seqs_in_file,
                        'plddt_min': df_filtered['pLDDT'].min(),
                        'plddt_max': df_filtered['pLDDT'].max(),
                        'plddt_mean': df_filtered['pLDDT'].mean()
                    })
                else:
                    print(f"  - No entries found with {plddt_min} <= pLDDT <= {plddt_max}")
                
            except Exception as e:
                print(f"  - ERROR reading file: {e}")
                continue
        
        if not all_dataframes:
            print(f"\nNo valid data found across all files!")
            return
        
        # Combine all dataframes
        print(f"\n" + "=" * 80)
        print(f"COMBINING ALL FILES")
        print(f"=" * 80)
        
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        print(f"Combined dataset shape: {combined_df.shape}")
        
        # Analyze combined data
        total_entries = len(combined_df)
        unique_sequences_combined = combined_df['sequence'].nunique()
        
        print(f"\nCombined analysis:")
        print(f"- Total entries across all files: {total_entries}")
        print(f"- Unique sequences across all files: {unique_sequences_combined}")
        print(f"- Duplicate sequences across all files: {total_entries - unique_sequences_combined}")
        
        # pLDDT statistics for combined data
        plddt_stats = combined_df['pLDDT'].describe()
        print(f"\nCombined pLDDT statistics:")
        print(f"- Min: {plddt_stats['min']:.2f}")
        print(f"- Max: {plddt_stats['max']:.2f}")
        print(f"- Mean: {plddt_stats['mean']:.2f}")
        print(f"- Median: {plddt_stats['50%']:.2f}")
        print(f"- Std: {plddt_stats['std']:.2f}")
        
        # File-by-file summary
        print(f"\n" + "=" * 80)
        print(f"PER-FILE SUMMARY")
        print(f"=" * 80)
        for summary in file_summaries:
            print(f"\nFile: {summary['file']}")
            print(f"  - Total rows: {summary['total_rows']:,}")
            print(f"  - Clean rows: {summary['clean_rows']:,}")
            print(f"  - Filtered rows ({plddt_min} <= pLDDT <= {plddt_max}): {summary['filtered_rows']:,}")
            print(f"  - Unique sequences: {summary['unique_sequences']:,}")
            print(f"  - pLDDT range: {summary['plddt_min']:.1f} - {summary['plddt_max']:.1f} (mean: {summary['plddt_mean']:.1f})")
        
        # Distribution across pLDDT ranges (adjusted for the filtered range)
        print(f"\n" + "=" * 80)
        print(f"COMBINED pLDDT DISTRIBUTION (within {plddt_min}-{plddt_max} range)")
        print(f"=" * 80)
        
        # Create dynamic bins based on the range
        range_size = plddt_max - plddt_min
        if range_size <= 10:
            # For small ranges, use 2-unit bins
            num_bins = int(range_size / 2) if range_size > 2 else 2
        else:
            # For larger ranges, use 5-unit bins
            num_bins = int(range_size / 5)
        
        bins = [plddt_min + i * (range_size / num_bins) for i in range(num_bins + 1)]
        
        for i in range(len(bins)-1):
            mask = (combined_df['pLDDT'] >= bins[i]) & (combined_df['pLDDT'] < bins[i+1])
            count = len(combined_df[mask])
            unique_count = combined_df[mask]['sequence'].nunique()
            print(f"pLDDT {bins[i]:.1f}-{bins[i+1]:.1f}: {count:,} total entries, {unique_count:,} unique sequences")
        
        # Check for sequences appearing in multiple files
        seq_file_counts = combined_df.groupby('sequence')['source_file'].nunique()
        multi_file_sequences = seq_file_counts[seq_file_counts > 1]
        
        print(f"\nSequences appearing in multiple files: {len(multi_file_sequences):,}")
        if len(multi_file_sequences) > 0:
            print("Examples (first 5):")
            for seq in multi_file_sequences.head(5).index:
                files = combined_df[combined_df['sequence'] == seq]['source_file'].unique()
                print(f"  Sequence: {seq[:30]}... -> Files: {list(files)}")
        
        # Show some example sequences
        print(f"\nExample unique sequences (first 10, showing first 50 chars):")
        unique_seqs = combined_df['sequence'].drop_duplicates().head(10)
        for i, seq in enumerate(unique_seqs, 1):
            seq_data = combined_df[combined_df['sequence'] == seq].iloc[0]
            print(f"  {i}. pLDDT={seq_data['pLDDT']:.2f} from {seq_data['source_file']}: {seq[:50]}...")
        
        # Final result
        print(f"\n" + "=" * 80)
        print(f"FINAL RESULT")
        print(f"=" * 80)
        print(f"Files processed: {len(file_summaries)}")
        print(f"Total entries with {plddt_min} <= pLDDT <= {plddt_max}: {total_entries:,}")
        print(f"UNIQUE SEQUENCES with {plddt_min} <= pLDDT <= {plddt_max}: {unique_sequences_combined:,}")
        print(f"=" * 80)
        
        return unique_sequences_combined, combined_df, file_summaries
        
    except Exception as e:
        print(f"Error processing files: {e}")
        import traceback
        traceback.print_exc()
        return None, None, []

def save_results_to_csv(combined_df, file_summaries, unique_count, plddt_min, plddt_max, output_dir=None):
    """
    Save analysis results to CSV files.
    
    Args:
        combined_df (DataFrame): Combined dataframe with all sequences
        file_summaries (list): List of per-file summary dictionaries
        unique_count (int): Number of unique sequences
        plddt_min (float): Minimum pLDDT threshold used
        plddt_max (float): Maximum pLDDT threshold used
        output_dir (str): Directory to save results (default: current directory)
    """
    
    if output_dir is None:
        output_dir = os.getcwd()
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 1. Save unique sequences with their best pLDDT scores
        print(f"\nSaving results to CSV files...")
        
        # Get unique sequences with their highest pLDDT score and source info
        unique_sequences_df = combined_df.loc[combined_df.groupby('sequence')['pLDDT'].idxmax()]
        unique_sequences_df = unique_sequences_df.sort_values('pLDDT', ascending=False)
        
        unique_sequences_file = os.path.join(output_dir, f"unique_sequences_plddt_{plddt_min}_{plddt_max}.csv")
        unique_sequences_df.to_csv(unique_sequences_file, index=False)
        print(f"✓ Unique sequences saved to: {unique_sequences_file}")
        
        # 2. Save summary statistics
        summary_data = []
        
        # Overall summary
        summary_data.append({
            'Metric': 'Total Files Processed',
            'Value': len(file_summaries),
            'Description': 'Number of CSV files successfully processed'
        })
        
        summary_data.append({
            'Metric': f'pLDDT Range',
            'Value': f'{plddt_min} - {plddt_max}',
            'Description': 'pLDDT threshold range used for filtering'
        })
        
        summary_data.append({
            'Metric': f'Total Entries (pLDDT {plddt_min}-{plddt_max})',
            'Value': len(combined_df),
            'Description': f'Total number of entries across all files with {plddt_min} <= pLDDT <= {plddt_max}'
        })
        
        summary_data.append({
            'Metric': f'Unique Sequences (pLDDT {plddt_min}-{plddt_max})',
            'Value': unique_count,
            'Description': f'Number of unique sequences across all files with {plddt_min} <= pLDDT <= {plddt_max}'
        })
        
        summary_data.append({
            'Metric': 'Duplicate Sequences',
            'Value': len(combined_df) - unique_count,
            'Description': 'Number of duplicate sequence entries across all files'
        })
        
        # pLDDT statistics
        plddt_stats = combined_df['pLDDT'].describe()
        summary_data.append({
            'Metric': 'pLDDT Min',
            'Value': f"{plddt_stats['min']:.2f}",
            'Description': 'Minimum pLDDT score in filtered dataset'
        })
        
        summary_data.append({
            'Metric': 'pLDDT Max', 
            'Value': f"{plddt_stats['max']:.2f}",
            'Description': 'Maximum pLDDT score in filtered dataset'
        })
        
        summary_data.append({
            'Metric': 'pLDDT Mean',
            'Value': f"{plddt_stats['mean']:.2f}",
            'Description': 'Average pLDDT score in filtered dataset'
        })
        
        summary_data.append({
            'Metric': 'pLDDT Median',
            'Value': f"{plddt_stats['50%']:.2f}",
            'Description': 'Median pLDDT score in filtered dataset'
        })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(output_dir, f"analysis_summary_plddt_{plddt_min}_{plddt_max}.csv")
        summary_df.to_csv(summary_file, index=False)
        print(f"✓ Analysis summary saved to: {summary_file}")
        
        # 3. Save per-file breakdown
        file_summary_df = pd.DataFrame(file_summaries)
        file_summary_file = os.path.join(output_dir, f"per_file_summary_plddt_{plddt_min}_{plddt_max}.csv")
        file_summary_df.to_csv(file_summary_file, index=False)
        print(f"✓ Per-file summary saved to: {file_summary_file}")
        
        # 4. Save pLDDT distribution
        range_size = plddt_max - plddt_min
        if range_size <= 10:
            num_bins = int(range_size / 2) if range_size > 2 else 2
        else:
            num_bins = int(range_size / 5)
        
        bins = [plddt_min + i * (range_size / num_bins) for i in range(num_bins + 1)]
        distribution_data = []
        
        for i in range(len(bins)-1):
            mask = (combined_df['pLDDT'] >= bins[i]) & (combined_df['pLDDT'] < bins[i+1])
            total_count = len(combined_df[mask])
            unique_count_bin = combined_df[mask]['sequence'].nunique()
            
            distribution_data.append({
                'pLDDT_Range': f"{bins[i]:.1f}-{bins[i+1]:.1f}",
                'Total_Entries': total_count,
                'Unique_Sequences': unique_count_bin,
                'Percentage_of_Total': f"{(total_count/len(combined_df)*100):.1f}%" if len(combined_df) > 0 else "0%"
            })
        
        distribution_df = pd.DataFrame(distribution_data)
        distribution_file = os.path.join(output_dir, f"plddt_distribution_{plddt_min}_{plddt_max}.csv")
        distribution_df.to_csv(distribution_file, index=False)
        print(f"✓ pLDDT distribution saved to: {distribution_file}")
        
        # 5. Save complete combined dataset
        combined_file = os.path.join(output_dir, f"combined_data_plddt_{plddt_min}_{plddt_max}.csv")
        combined_df.to_csv(combined_file, index=False)
        print(f"✓ Complete combined dataset saved to: {combined_file}")
        
        print(f"\n" + "=" * 80)
        print(f"ALL RESULTS SAVED TO: {output_dir}")
        print(f"=" * 80)
        print(f"Files created:")
        print(f"  1. {os.path.basename(unique_sequences_file)} - Unique sequences with best pLDDT")
        print(f"  2. {os.path.basename(summary_file)} - Overall analysis summary")
        print(f"  3. {os.path.basename(file_summary_file)} - Per-file breakdown")
        print(f"  4. {os.path.basename(distribution_file)} - pLDDT distribution")
        print(f"  5. {os.path.basename(combined_file)} - Complete combined dataset")
        
        return {
            'unique_sequences': unique_sequences_file,
            'summary': summary_file,
            'file_breakdown': file_summary_file,
            'distribution': distribution_file,
            'combined_data': combined_file
        }
        
    except Exception as e:
        print(f"Error saving results: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    # Define CSV files to process
    csv_files = [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-1/all_files/mBG17_BB8-1_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-2/all_files/mBG17_BB8-2_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-3/all_files/mBG17_BB8-3_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-4/all_files/mBG17_BB8-4_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-5/all_files/mBG17_BB8-5_combined_data.csv"
    ]
    
    output_dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/plddt_75_all_unique_sequences"
    
    
    # csv_files = [
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
    # ]
    
    # csv_files = [
    #     "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv"
    # ]
    
    # # Define output directory for results
    # output_dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/plddt_80_90_all_unique_sequences"
    
    # Define pLDDT range
    plddt_min = 75
    plddt_max = 100
    
    print("Analyzing unique sequences across multiple CSV files...")
    print(f"pLDDT range: {plddt_min} - {plddt_max}")
    print(f"Files to process: {len(csv_files)}")
    for i, f in enumerate(csv_files, 1):
        print(f"  {i}. {f}")
    print(f"Results will be saved to: {output_dir}")
    print("-" * 80)
    
    # Run the analysis
    result, combined_df, file_summaries = count_unique_sequences_multiple_csvs(csv_files, plddt_min=plddt_min, plddt_max=plddt_max)
    
    if result is not None and combined_df is not None:
        print(f"\nAnalysis completed successfully!")
        print(f"Final answer: {result:,} unique sequences")
        
        # Save results to CSV files
        saved_files = save_results_to_csv(combined_df, file_summaries, result, plddt_min, plddt_max, output_dir)
        
        if saved_files:
            print(f"\n🎉 All results have been saved to CSV files!")
        else:
            print(f"\n⚠️  Analysis completed but there was an error saving results.")
    else:
        print(f"\nAnalysis failed!")

if __name__ == "__main__":
    main()
#%%
# #!/usr/bin/env python3
# """
# Script to count unique sequences with pLDDT >= threshold from multiple CSV files.
# Combines all CSV files and finds unique sequences across all datasets.
# """

# import pandas as pd
# import os
# import glob
# from pathlib import Path

# def count_unique_sequences_multiple_csvs(csv_files, plddt_threshold=85):
#     """
#     Count unique sequences with pLDDT >= threshold across multiple CSV files.
    
#     Args:
#         csv_files (list): List of CSV file paths
#         plddt_threshold (float): Minimum pLDDT value (default: 85)
#     """
    
#     if not csv_files:
#         print("Error: No CSV files provided.")
#         return
    
#     # Check if all files exist
#     missing_files = [f for f in csv_files if not os.path.exists(f)]
#     if missing_files:
#         print(f"Error: The following files not found:")
#         for f in missing_files:
#             print(f"  - {f}")
#         return
    
#     all_dataframes = []
#     file_summaries = []
    
#     print(f"Processing {len(csv_files)} CSV files...")
#     print("=" * 80)
    
#     try:
#         # Read and process each CSV file
#         for i, csv_file in enumerate(csv_files, 1):
#             print(f"\n[{i}/{len(csv_files)}] Processing: {os.path.basename(csv_file)}")
#             print(f"Full path: {csv_file}")
            
#             # Read the CSV file
#             try:
#                 df = pd.read_csv(csv_file)
#                 print(f"  - Shape: {df.shape}")
                
#                 # Check if required columns exist
#                 required_columns = ['pLDDT', 'sequence']
#                 missing_columns = [col for col in required_columns if col not in df.columns]
#                 if missing_columns:
#                     print(f"  - ERROR: Missing columns: {missing_columns}")
#                     print(f"  - Available columns: {list(df.columns)}")
#                     continue
                
#                 # Add source file column for tracking
#                 df['source_file'] = os.path.basename(csv_file)
                
#                 # Data quality check
#                 original_count = len(df)
#                 plddt_na = df['pLDDT'].isna().sum()
#                 seq_na = df['sequence'].isna().sum()
                
#                 print(f"  - Missing pLDDT: {plddt_na}, Missing sequences: {seq_na}")
                
#                 # Clean data
#                 df_clean = df.dropna(subset=['pLDDT', 'sequence'])
#                 clean_count = len(df_clean)
                
#                 if clean_count < original_count:
#                     print(f"  - Rows removed due to missing values: {original_count - clean_count}")
                
#                 # Filter by pLDDT threshold
#                 df_filtered = df_clean[df_clean['pLDDT'] >= plddt_threshold]
#                 filtered_count = len(df_filtered)
#                 unique_seqs_in_file = df_filtered['sequence'].nunique()
                
#                 print(f"  - Entries with pLDDT >= {plddt_threshold}: {filtered_count}")
#                 print(f"  - Unique sequences in this file: {unique_seqs_in_file}")
                
#                 if filtered_count > 0:
#                     all_dataframes.append(df_filtered)
#                     file_summaries.append({
#                         'file': os.path.basename(csv_file),
#                         'total_rows': original_count,
#                         'clean_rows': clean_count,
#                         'filtered_rows': filtered_count,
#                         'unique_sequences': unique_seqs_in_file,
#                         'plddt_min': df_filtered['pLDDT'].min(),
#                         'plddt_max': df_filtered['pLDDT'].max(),
#                         'plddt_mean': df_filtered['pLDDT'].mean()
#                     })
#                 else:
#                     print(f"  - No entries found with pLDDT >= {plddt_threshold}")
                
#             except Exception as e:
#                 print(f"  - ERROR reading file: {e}")
#                 continue
        
#         if not all_dataframes:
#             print(f"\nNo valid data found across all files!")
#             return
        
#         # Combine all dataframes
#         print(f"\n" + "=" * 80)
#         print(f"COMBINING ALL FILES")
#         print(f"=" * 80)
        
#         combined_df = pd.concat(all_dataframes, ignore_index=True)
#         print(f"Combined dataset shape: {combined_df.shape}")
        
#         # Analyze combined data
#         total_entries = len(combined_df)
#         unique_sequences_combined = combined_df['sequence'].nunique()
        
#         print(f"\nCombined analysis:")
#         print(f"- Total entries across all files: {total_entries}")
#         print(f"- Unique sequences across all files: {unique_sequences_combined}")
#         print(f"- Duplicate sequences across all files: {total_entries - unique_sequences_combined}")
        
#         # pLDDT statistics for combined data
#         plddt_stats = combined_df['pLDDT'].describe()
#         print(f"\nCombined pLDDT statistics:")
#         print(f"- Min: {plddt_stats['min']:.2f}")
#         print(f"- Max: {plddt_stats['max']:.2f}")
#         print(f"- Mean: {plddt_stats['mean']:.2f}")
#         print(f"- Median: {plddt_stats['50%']:.2f}")
#         print(f"- Std: {plddt_stats['std']:.2f}")
        
#         # File-by-file summary
#         print(f"\n" + "=" * 80)
#         print(f"PER-FILE SUMMARY")
#         print(f"=" * 80)
#         for summary in file_summaries:
#             print(f"\nFile: {summary['file']}")
#             print(f"  - Total rows: {summary['total_rows']:,}")
#             print(f"  - Clean rows: {summary['clean_rows']:,}")
#             print(f"  - Filtered rows (pLDDT >= {plddt_threshold}): {summary['filtered_rows']:,}")
#             print(f"  - Unique sequences: {summary['unique_sequences']:,}")
#             print(f"  - pLDDT range: {summary['plddt_min']:.1f} - {summary['plddt_max']:.1f} (mean: {summary['plddt_mean']:.1f})")
        
#         # Distribution across pLDDT ranges
#         print(f"\n" + "=" * 80)
#         print(f"COMBINED pLDDT DISTRIBUTION")
#         print(f"=" * 80)
#         bins = [85, 90, 95, 100]
#         for i in range(len(bins)-1):
#             mask = (combined_df['pLDDT'] >= bins[i]) & (combined_df['pLDDT'] < bins[i+1])
#             count = len(combined_df[mask])
#             unique_count = combined_df[mask]['sequence'].nunique()
#             print(f"pLDDT {bins[i]}-{bins[i+1]}: {count:,} total entries, {unique_count:,} unique sequences")
        
#         # Handle the last bin (>= 95)
#         mask = combined_df['pLDDT'] >= 95
#         count = len(combined_df[mask])
#         unique_count = combined_df[mask]['sequence'].nunique()
#         print(f"pLDDT >= 95: {count:,} total entries, {unique_count:,} unique sequences")
        
#         # Check for sequences appearing in multiple files
#         seq_file_counts = combined_df.groupby('sequence')['source_file'].nunique()
#         multi_file_sequences = seq_file_counts[seq_file_counts > 1]
        
#         print(f"\nSequences appearing in multiple files: {len(multi_file_sequences):,}")
#         if len(multi_file_sequences) > 0:
#             print("Examples (first 5):")
#             for seq in multi_file_sequences.head(5).index:
#                 files = combined_df[combined_df['sequence'] == seq]['source_file'].unique()
#                 print(f"  Sequence: {seq[:30]}... -> Files: {list(files)}")
        
#         # Show some example sequences
#         print(f"\nExample unique sequences (first 10, showing first 50 chars):")
#         unique_seqs = combined_df['sequence'].drop_duplicates().head(10)
#         for i, seq in enumerate(unique_seqs, 1):
#             seq_data = combined_df[combined_df['sequence'] == seq].iloc[0]
#             print(f"  {i}. pLDDT={seq_data['pLDDT']:.2f} from {seq_data['source_file']}: {seq[:50]}...")
        
#         # Final result
#         print(f"\n" + "=" * 80)
#         print(f"FINAL RESULT")
#         print(f"=" * 80)
#         print(f"Files processed: {len(file_summaries)}")
#         print(f"Total entries with pLDDT >= {plddt_threshold}: {total_entries:,}")
#         print(f"UNIQUE SEQUENCES with pLDDT >= {plddt_threshold}: {unique_sequences_combined:,}")
#         print(f"=" * 80)
        
#         return unique_sequences_combined, combined_df, file_summaries
        
#     except Exception as e:
#         print(f"Error processing files: {e}")
#         import traceback
#         traceback.print_exc()
#         return None, None, []

# def save_results_to_csv(combined_df, file_summaries, unique_count, plddt_threshold, output_dir=None):
#     """
#     Save analysis results to CSV files.
    
#     Args:
#         combined_df (DataFrame): Combined dataframe with all sequences
#         file_summaries (list): List of per-file summary dictionaries
#         unique_count (int): Number of unique sequences
#         plddt_threshold (float): pLDDT threshold used
#         output_dir (str): Directory to save results (default: current directory)
#     """
    
#     if output_dir is None:
#         output_dir = os.getcwd()
    
#     # Ensure output directory exists
#     os.makedirs(output_dir, exist_ok=True)
    
#     try:
#         # 1. Save unique sequences with their best pLDDT scores
#         print(f"\nSaving results to CSV files...")
        
#         # Get unique sequences with their highest pLDDT score and source info
#         unique_sequences_df = combined_df.loc[combined_df.groupby('sequence')['pLDDT'].idxmax()]
#         unique_sequences_df = unique_sequences_df.sort_values('pLDDT', ascending=False)
        
#         unique_sequences_file = os.path.join(output_dir, f"unique_sequences_plddt_{plddt_threshold}.csv")
#         unique_sequences_df.to_csv(unique_sequences_file, index=False)
#         print(f"✓ Unique sequences saved to: {unique_sequences_file}")
        
#         # 2. Save summary statistics
#         summary_data = []
        
#         # Overall summary
#         summary_data.append({
#             'Metric': 'Total Files Processed',
#             'Value': len(file_summaries),
#             'Description': 'Number of CSV files successfully processed'
#         })
        
#         summary_data.append({
#             'Metric': f'Total Entries (pLDDT >= {plddt_threshold})',
#             'Value': len(combined_df),
#             'Description': f'Total number of entries across all files with pLDDT >= {plddt_threshold}'
#         })
        
#         summary_data.append({
#             'Metric': f'Unique Sequences (pLDDT >= {plddt_threshold})',
#             'Value': unique_count,
#             'Description': f'Number of unique sequences across all files with pLDDT >= {plddt_threshold}'
#         })
        
#         summary_data.append({
#             'Metric': 'Duplicate Sequences',
#             'Value': len(combined_df) - unique_count,
#             'Description': 'Number of duplicate sequence entries across all files'
#         })
        
#         # pLDDT statistics
#         plddt_stats = combined_df['pLDDT'].describe()
#         summary_data.append({
#             'Metric': 'pLDDT Min',
#             'Value': f"{plddt_stats['min']:.2f}",
#             'Description': 'Minimum pLDDT score in dataset'
#         })
        
#         summary_data.append({
#             'Metric': 'pLDDT Max', 
#             'Value': f"{plddt_stats['max']:.2f}",
#             'Description': 'Maximum pLDDT score in dataset'
#         })
        
#         summary_data.append({
#             'Metric': 'pLDDT Mean',
#             'Value': f"{plddt_stats['mean']:.2f}",
#             'Description': 'Average pLDDT score in dataset'
#         })
        
#         summary_data.append({
#             'Metric': 'pLDDT Median',
#             'Value': f"{plddt_stats['50%']:.2f}",
#             'Description': 'Median pLDDT score in dataset'
#         })
        
#         summary_df = pd.DataFrame(summary_data)
#         summary_file = os.path.join(output_dir, f"analysis_summary_plddt_{plddt_threshold}.csv")
#         summary_df.to_csv(summary_file, index=False)
#         print(f"✓ Analysis summary saved to: {summary_file}")
        
#         # 3. Save per-file breakdown
#         file_summary_df = pd.DataFrame(file_summaries)
#         file_summary_file = os.path.join(output_dir, f"per_file_summary_plddt_{plddt_threshold}.csv")
#         file_summary_df.to_csv(file_summary_file, index=False)
#         print(f"✓ Per-file summary saved to: {file_summary_file}")
        
#         # 4. Save pLDDT distribution
#         bins = [85, 90, 95, 100]
#         distribution_data = []
        
#         for i in range(len(bins)-1):
#             mask = (combined_df['pLDDT'] >= bins[i]) & (combined_df['pLDDT'] < bins[i+1])
#             total_count = len(combined_df[mask])
#             unique_count_bin = combined_df[mask]['sequence'].nunique()
            
#             distribution_data.append({
#                 'pLDDT_Range': f"{bins[i]}-{bins[i+1]}",
#                 'Total_Entries': total_count,
#                 'Unique_Sequences': unique_count_bin,
#                 'Percentage_of_Total': f"{(total_count/len(combined_df)*100):.1f}%"
#             })
        
#         # Handle the last bin (>= 95)
#         mask = combined_df['pLDDT'] >= 95
#         total_count = len(combined_df[mask])
#         unique_count_bin = combined_df[mask]['sequence'].nunique()
        
#         distribution_data.append({
#             'pLDDT_Range': "≥95",
#             'Total_Entries': total_count,
#             'Unique_Sequences': unique_count_bin,
#             'Percentage_of_Total': f"{(total_count/len(combined_df)*100):.1f}%"
#         })
        
#         distribution_df = pd.DataFrame(distribution_data)
#         distribution_file = os.path.join(output_dir, f"plddt_distribution_plddt_{plddt_threshold}.csv")
#         distribution_df.to_csv(distribution_file, index=False)
#         print(f"✓ pLDDT distribution saved to: {distribution_file}")
        
#         # 5. Save complete combined dataset
#         combined_file = os.path.join(output_dir, f"combined_data_plddt_{plddt_threshold}.csv")
#         combined_df.to_csv(combined_file, index=False)
#         print(f"✓ Complete combined dataset saved to: {combined_file}")
        
#         print(f"\n" + "=" * 80)
#         print(f"ALL RESULTS SAVED TO: {output_dir}")
#         print(f"=" * 80)
#         print(f"Files created:")
#         print(f"  1. {os.path.basename(unique_sequences_file)} - Unique sequences with best pLDDT")
#         print(f"  2. {os.path.basename(summary_file)} - Overall analysis summary")
#         print(f"  3. {os.path.basename(file_summary_file)} - Per-file breakdown")
#         print(f"  4. {os.path.basename(distribution_file)} - pLDDT distribution")
#         print(f"  5. {os.path.basename(combined_file)} - Complete combined dataset")
        
#         return {
#             'unique_sequences': unique_sequences_file,
#             'summary': summary_file,
#             'file_breakdown': file_summary_file,
#             'distribution': distribution_file,
#             'combined_data': combined_file
#         }
        
#     except Exception as e:
#         print(f"Error saving results: {e}")
#         import traceback
#         traceback.print_exc()
#         return None

# def main():
#     # Define CSV files to process
#     # You can modify this list to include the files you want to analyze
#     csv_files = [
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
#     ]
    
#     # Alternative: Use glob pattern to find multiple CSV files
#     # Uncomment and modify the pattern below if you want to process multiple files automatically
#     # csv_pattern = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/*.csv"
#     # csv_files = glob.glob(csv_pattern)
    
#     # Alternative: Specify multiple files manually
#     # csv_files = [
#     #     "/path/to/file1.csv",
#     #     "/path/to/file2.csv",
#     #     "/path/to/file3.csv"
#     # ]
    
#     # Define output directory for results
#     output_dir = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/plddt_85_all_uniques_sequences"
    
#     print("Analyzing unique sequences across multiple CSV files...")
#     print(f"pLDDT threshold: >= 85")
#     print(f"Files to process: {len(csv_files)}")
#     for i, f in enumerate(csv_files, 1):
#         print(f"  {i}. {f}")
#     print(f"Results will be saved to: {output_dir}")
#     print("-" * 80)
    
#     # Run the analysis
#     result, combined_df, file_summaries = count_unique_sequences_multiple_csvs(csv_files, plddt_threshold=80)
    
#     if result is not None and combined_df is not None:
#         print(f"\nAnalysis completed successfully!")
#         print(f"Final answer: {result:,} unique sequences")
        
#         # Save results to CSV files
#         saved_files = save_results_to_csv(combined_df, file_summaries, result, 85, output_dir)
        
#         if saved_files:
#             print(f"\n🎉 All results have been saved to CSV files!")
#         else:
#             print(f"\n⚠️  Analysis completed but there was an error saving results.")
#     else:
#         print(f"\nAnalysis failed!")

# if __name__ == "__main__":
#     main()
# #%%