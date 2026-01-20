#%%
import pandas as pd

def compare_csv_sequences(file1_path, file2_path, output_path):
    """
    Compare sequences between two CSV files and create a new CSV with matches.
    
    Args:
        file1_path (str): Path to first CSV file (contains 'sequence' column)
        file2_path (str): Path to second CSV file (contains 'mutated_10aa_seq' column)
        output_path (str): Path for output CSV file
    """
    try:
        # Read both CSV files
        print(f"Reading {file1_path}...")
        df1 = pd.read_csv(file1_path)
        
        print(f"Reading {file2_path}...")
        df2 = pd.read_csv(file2_path)
        
        # Check if required columns exist
        if 'sequence' not in df1.columns:
            raise ValueError(f"Column 'sequence' not found in {file1_path}")
        
        if 'mutated_10aa_seq' not in df2.columns:
            raise ValueError(f"Column 'mutated_10aa_seq' not found in {file2_path}")
        
        print(f"File 1 has {len(df1)} rows")
        print(f"File 2 has {len(df2)} rows")
        
        # Get unique sequences from file 2 for faster lookup
        file2_sequences = set(df2['mutated_10aa_seq'].dropna())
        print(f"Found {len(file2_sequences)} unique sequences in file 2")
        
        # Filter file 1 data where sequence matches any sequence in file 2
        matches = df1[df1['sequence'].isin(file2_sequences)]
        
        print(f"Found {len(matches)} matching sequences")
        
        # Save the matching data to new CSV
        matches.to_csv(output_path, index=False)
        print(f"Matching data saved to {output_path}")
        
        return matches
        
    except FileNotFoundError as e:
        print(f"Error: File not found - {e}")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    # Specify your file paths here
    file1_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv'  # CSV with 'sequence' column
    file2_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/point_mutations_output/all_mutations_analysis.csv"  # CSV with 'mutated_10aa_seq' column
    output_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/mBG17_BB2_deduplicated_FineNet_combined_data.csv"
    
    # Run the comparison
    result = compare_csv_sequences(file1_path, file2_path, output_path)
    
    if result is not None:
        print("\nSample of matched data:")
        print(result.head())

if __name__ == "__main__":
    main()
#%%