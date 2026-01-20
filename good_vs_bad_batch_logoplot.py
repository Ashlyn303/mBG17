#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import re
from Bio import motifs
from Bio.Seq import Seq
import logomaker
import os
import glob

def load_multiple_csvs(file_paths):
    """
    Load multiple CSV files and combine them into a single DataFrame.
    """
    dataframes = []
    
    # Handle different input types
    if isinstance(file_paths, str):
        if '*' in file_paths or '?' in file_paths:
            actual_files = glob.glob(file_paths)
            if not actual_files:
                raise ValueError(f"No files found matching pattern: {file_paths}")
            file_paths = actual_files
        else:
            file_paths = [file_paths]
    
    # Load each file
    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"Warning: File not found: {file_path}")
            continue
            
        try:
            df = pd.read_csv(file_path)
            df['source_file'] = os.path.basename(file_path)
            dataframes.append(df)
            print(f"Loaded {file_path}: {df.shape[0]} rows")
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
            continue
    
    if not dataframes:
        raise ValueError("No CSV files could be loaded successfully")
    
    combined_df = pd.concat(dataframes, ignore_index=True)
    print(f"Combined dataset: {combined_df.shape[0]} total rows from {len(dataframes)} files")
    
    return combined_df

def analyze_individual_sequences(df, good_threshold=75, bad_threshold=50):
    """
    Analyze individual sequences based on their pLDDT scores.
    
    Args:
        df: DataFrame with the data
        good_threshold: pLDDT threshold for "good" sequences (default: 75)
        bad_threshold: pLDDT threshold for "bad" sequences (default: 50)
    """
    print(f"\n=== INDIVIDUAL SEQUENCE ANALYSIS ===")
    print(f"Good threshold: pLDDT >= {good_threshold}")
    print(f"Bad threshold: pLDDT <= {bad_threshold}")
    
    # Check for required columns
    required_columns = ['pLDDT', 'sequence']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Error: Missing required columns: {missing_columns}")
        return None, None
    
    # Remove rows with missing pLDDT or sequence data
    df_clean = df.dropna(subset=['pLDDT', 'sequence']).copy()
    print(f"Clean dataset (after removing missing values): {len(df_clean)} sequences")
    
    # Overall pLDDT distribution
    print(f"\n=== OVERALL pLDDT DISTRIBUTION ===")
    print(f"Total sequences: {len(df_clean)}")
    print(f"pLDDT range: {df_clean['pLDDT'].min():.2f} - {df_clean['pLDDT'].max():.2f}")
    print(f"pLDDT mean: {df_clean['pLDDT'].mean():.2f}")
    print(f"pLDDT median: {df_clean['pLDDT'].median():.2f}")
    
    # Distribution by ranges
    print(f"\n=== SEQUENCE COUNT BY pLDDT RANGES ===")
    ranges = [
        (0, 30, "Very Low"),
        (30, 40, "Low"), 
        (40, 50, "Below Average"),
        (50, 60, "Average"),
        (60, 70, "Above Average"),
        (70, 75, "Good"),
        (75, 80, "Very Good"),
        (80, 85, "Excellent"),
        (85, 100, "Outstanding")
    ]
    
    for low, high, label in ranges:
        count = ((df_clean['pLDDT'] >= low) & (df_clean['pLDDT'] < high)).sum()
        percentage = (count / len(df_clean)) * 100
        print(f"{label} ({low}-{high}): {count} sequences ({percentage:.1f}%)")
    
    # Classify sequences into good and bad groups
    good_sequences_df = df_clean[df_clean['pLDDT'] >= good_threshold].copy()
    bad_sequences_df = df_clean[df_clean['pLDDT'] <= bad_threshold].copy()
    
    print(f"\n=== CLASSIFICATION RESULTS ===")
    print(f"Good sequences (pLDDT >= {good_threshold}): {len(good_sequences_df)}")
    print(f"Bad sequences (pLDDT <= {bad_threshold}): {len(bad_sequences_df)}")
    print(f"Intermediate sequences: {len(df_clean) - len(good_sequences_df) - len(bad_sequences_df)}")
    
    if len(good_sequences_df) > 0:
        print(f"\nGood sequences details:")
        print(f"  pLDDT range: {good_sequences_df['pLDDT'].min():.2f} - {good_sequences_df['pLDDT'].max():.2f}")
        print(f"  pLDDT mean: {good_sequences_df['pLDDT'].mean():.2f}")
        
        # Show file distribution of good sequences
        if 'source_file' in good_sequences_df.columns:
            file_dist = good_sequences_df['source_file'].value_counts()
            print(f"  File distribution:")
            for file_name, count in file_dist.items():
                print(f"    {file_name}: {count} sequences")
    
    if len(bad_sequences_df) > 0:
        print(f"\nBad sequences details:")
        print(f"  pLDDT range: {bad_sequences_df['pLDDT'].min():.2f} - {bad_sequences_df['pLDDT'].max():.2f}")
        print(f"  pLDDT mean: {bad_sequences_df['pLDDT'].mean():.2f}")
        
        # Show file distribution of bad sequences
        if 'source_file' in bad_sequences_df.columns:
            file_dist = bad_sequences_df['source_file'].value_counts()
            print(f"  File distribution (showing top 5):")
            for file_name, count in file_dist.head().items():
                print(f"    {file_name}: {count} sequences")
    
    return good_sequences_df, bad_sequences_df

def extract_sequences_for_logo(good_sequences_df, bad_sequences_df):
    """
    Extract and clean sequences for logo creation.
    """
    print(f"\n=== SEQUENCE EXTRACTION FOR LOGO CREATION ===")
    
    # Extract sequences
    good_sequences = good_sequences_df['sequence'].tolist() if len(good_sequences_df) > 0 else []
    bad_sequences = bad_sequences_df['sequence'].tolist() if len(bad_sequences_df) > 0 else []
    
    # Clean sequences - remove any trailing characters and filter out invalid sequences
    def clean_sequence(seq):
        if not isinstance(seq, str):
            return None
        # Remove common trailing characters
        seq = seq.rstrip('n').rstrip('*').rstrip('X').strip()
        # Check if sequence contains only valid amino acids
        valid_aa = set('ACDEFGHIKLMNPQRSTVWY')
        if len(seq) > 0 and all(aa.upper() in valid_aa for aa in seq):
            return seq.upper()
        return None
    
    good_sequences_clean = [clean_sequence(seq) for seq in good_sequences]
    good_sequences_clean = [seq for seq in good_sequences_clean if seq is not None]
    
    bad_sequences_clean = [clean_sequence(seq) for seq in bad_sequences]
    bad_sequences_clean = [seq for seq in bad_sequences_clean if seq is not None]
    
    print(f"Good sequences after cleaning: {len(good_sequences_clean)}")
    print(f"Bad sequences after cleaning: {len(bad_sequences_clean)}")
    
    # Check sequence lengths
    if good_sequences_clean:
        good_lengths = [len(seq) for seq in good_sequences_clean]
        print(f"Good sequence lengths: {min(good_lengths)} - {max(good_lengths)} (most common: {max(set(good_lengths), key=good_lengths.count)})")
        print(f"Sample good sequence: {good_sequences_clean[0]}")
    
    if bad_sequences_clean:
        bad_lengths = [len(seq) for seq in bad_sequences_clean]
        print(f"Bad sequence lengths: {min(bad_lengths)} - {max(bad_lengths)} (most common: {max(set(bad_lengths), key=bad_lengths.count)})")
        print(f"Sample bad sequence: {bad_sequences_clean[0]}")
    
    return good_sequences_clean, bad_sequences_clean

def create_sequence_logos(good_sequences, bad_sequences, good_threshold=75, bad_threshold=50):
    """
    Create sequence logos for good and bad sequences with custom color schemes.
    """
    print(f"\n=== CREATING SEQUENCE LOGOS ===")
    
    def sequences_to_matrix(sequences, label):
        """Convert list of sequences to position frequency matrix."""
        if not sequences:
            print(f"No sequences available for {label}")
            return None
            
        # Filter sequences to same length (use the most common length)
        lengths = [len(seq) for seq in sequences]
        most_common_length = max(set(lengths), key=lengths.count)
        sequences_filtered = [seq for seq in sequences if len(seq) == most_common_length]
        
        print(f"{label}: Using {len(sequences_filtered)}/{len(sequences)} sequences of length {most_common_length}")
        
        if len(sequences_filtered) < 2:
            print(f"Not enough sequences of consistent length for {label}")
            return None
            
        # Create position frequency matrix
        matrix_data = []
        for pos in range(most_common_length):
            pos_counts = defaultdict(int)
            for seq in sequences_filtered:
                pos_counts[seq[pos]] += 1
            matrix_data.append(pos_counts)
        
        # Convert to DataFrame format for logomaker
        all_aa = set()
        for pos_data in matrix_data:
            all_aa.update(pos_data.keys())
        all_aa = sorted(list(all_aa))
        
        # Create matrix DataFrame
        matrix_df = pd.DataFrame(index=range(1, most_common_length + 1), columns=all_aa)
        for pos, pos_data in enumerate(matrix_data):
            for aa in all_aa:
                matrix_df.loc[pos + 1, aa] = pos_data.get(aa, 0)
        
        # Convert counts to frequencies
        matrix_df = matrix_df.div(matrix_df.sum(axis=1), axis=0).fillna(0)
        
        return matrix_df
    
    # Define color schemes for amino acids
    # Color scheme based on amino acid properties
    aa_color_scheme_1 = {
        # Hydrophobic (shades of blue)
        'A': '#1f77b4', 'V': '#2ca02c', 'L': '#d62728', 'I': '#ff7f0e',
        'M': '#9467bd', 'F': '#8c564b', 'W': '#e377c2', 'P': '#7f7f7f',
        # Polar (shades of green)
        'S': '#bcbd22', 'T': '#17becf', 'N': '#aec7e8', 'Q': '#ffbb78',
        # Charged positive (shades of red)
        'K': '#ff9896', 'R': '#c5b0d5', 'H': '#c49c94',
        # Charged negative (shades of orange)
        'D': '#f7b6d3', 'E': '#c7c7c7',
        # Special (distinctive colors)
        'G': '#dbdb8d', 'C': '#9edae5', 'Y': '#393b79'
    }
    
    # Alternative color scheme based on chemical properties
    aa_color_scheme_2 = {
        # Aliphatic (blues)
        'A': '#3182bd', 'V': '#6baed6', 'L': '#9ecae1', 'I': '#c6dbef',
        # Aromatic (purples)
        'F': '#756bb1', 'W': '#9e9ac8', 'Y': '#bcbddc',
        # Polar (greens)
        'S': '#31a354', 'T': '#74c476', 'N': '#a1d99b', 'Q': '#c7e9c0',
        # Positive (reds)
        'K': '#de2d26', 'R': '#fc9272', 'H': '#feb24c',
        # Negative (oranges)
        'D': '#fd8d3c', 'E': '#fdae6b',
        # Special (distinct colors)
        'G': '#969696', 'C': '#d9d9d9', 'P': '#525252', 'M': '#8c6bb1'
    }
    
    # Create matrices
    good_matrix = sequences_to_matrix(good_sequences, "Good sequences")
    bad_matrix = sequences_to_matrix(bad_sequences, "Bad sequences")
    
    # Determine how many plots we can create
    plots_to_create = []
    if good_matrix is not None:
        plots_to_create.append(("good", good_matrix, good_sequences))
    if bad_matrix is not None:
        plots_to_create.append(("bad", bad_matrix, bad_sequences))
    
    if not plots_to_create:
        print("Could not create any sequence logos - no valid matrices")
        return None, None
    
    # Create figure with white background
    n_plots = len(plots_to_create)
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 6*n_plots))
    fig.patch.set_facecolor('white')
    if n_plots == 1:
        axes = [axes]
    
    # Create logos with different color schemes
    for i, (seq_type, matrix, sequences) in enumerate(plots_to_create):
        # Choose color scheme based on sequence type
        if seq_type == "good":
            color_scheme = aa_color_scheme_1
            title = f'Sequence Logo - "Good Batch" (Individual sequences with pLDDT ≥ {good_threshold})'
            title_color = '#2d5a27'  # Dark green
        else:
            color_scheme = aa_color_scheme_2
            title = f'Sequence Logo - "Bad Batch" (Individual sequences with pLDDT ≤ {bad_threshold})'
            title_color = '#8b1a1a'  # Dark red
        
        # Create logo with custom colors
        logo = logomaker.Logo(matrix, 
                            ax=axes[i],
                            color_scheme=color_scheme,
                            font_name='Arial Black')
        
        # Customize the plot
        axes[i].set_title(f'{title}\n{len(sequences)} total sequences', 
                         fontsize=16, fontweight='bold', color=title_color, pad=20)
        axes[i].set_ylabel('Frequency', fontsize=14, fontweight='bold')
        axes[i].set_facecolor('white')
        
        # Customize grid and spines
        axes[i].grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        axes[i].spines['top'].set_visible(False)
        axes[i].spines['right'].set_visible(False)
        axes[i].spines['left'].set_linewidth(1.5)
        axes[i].spines['bottom'].set_linewidth(1.5)
        
        # Customize ticks
        axes[i].tick_params(axis='both', which='major', labelsize=12, width=1.5)
        axes[i].tick_params(axis='x', which='major', length=6)
        axes[i].tick_params(axis='y', which='major', length=6)
        
        if i == len(plots_to_create) - 1:  # Last plot
            axes[i].set_xlabel('Position', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Print color legend
    print("\n=== COLOR SCHEME LEGEND ===")
    print("Good batch colors (by amino acid properties):")
    property_groups = {
        'Hydrophobic': ['A', 'V', 'L', 'I', 'M', 'F', 'W', 'P'],
        'Polar': ['S', 'T', 'N', 'Q'],
        'Positive': ['K', 'R', 'H'],
        'Negative': ['D', 'E'],
        'Special': ['G', 'C', 'Y']
    }
    
    for prop, aas in property_groups.items():
        print(f"  {prop}: {', '.join(aas)}")
    
    return good_matrix, bad_matrix

def create_plddt_distribution_plot(df_clean, good_threshold=75, bad_threshold=50):
    """
    Create a visualization of the pLDDT distribution.
    """
    plt.figure(figsize=(12, 8))
    
    # Main histogram
    plt.subplot(2, 2, 1)
    plt.hist(df_clean['pLDDT'], bins=50, edgecolor='black', alpha=0.7, color='skyblue', density=True)
    plt.axvline(good_threshold, color='green', linestyle='--', linewidth=2, label=f'Good threshold ({good_threshold})')
    plt.axvline(bad_threshold, color='red', linestyle='--', linewidth=2, label=f'Bad threshold ({bad_threshold})')
    plt.xlabel('pLDDT Score')
    plt.ylabel('Density')
    plt.title('Distribution of Individual pLDDT Scores')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Zoomed view of high scores
    plt.subplot(2, 2, 2)
    high_scores = df_clean[df_clean['pLDDT'] >= 60]['pLDDT']
    if len(high_scores) > 0:
        plt.hist(high_scores, bins=30, edgecolor='black', alpha=0.7, color='lightgreen', density=True)
        plt.axvline(good_threshold, color='green', linestyle='--', linewidth=2, label=f'Good threshold ({good_threshold})')
        plt.xlabel('pLDDT Score')
        plt.ylabel('Density')
        plt.title('Distribution of Higher pLDDT Scores (≥60)')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Box plot by source file
    plt.subplot(2, 2, 3)
    if 'source_file' in df_clean.columns:
        df_clean.boxplot(column='pLDDT', by='source_file', ax=plt.gca())
        plt.xticks(rotation=45)
        plt.title('pLDDT Distribution by Source File')
        plt.suptitle('')  # Remove automatic title
    
    # Summary statistics
    plt.subplot(2, 2, 4)
    good_count = (df_clean['pLDDT'] >= good_threshold).sum()
    bad_count = (df_clean['pLDDT'] <= bad_threshold).sum()
    intermediate_count = len(df_clean) - good_count - bad_count
    
    categories = ['Good\n(≥75)', 'Intermediate\n(50-75)', 'Bad\n(≤50)']
    counts = [good_count, intermediate_count, bad_count]
    colors = ['green', 'orange', 'red']
    
    bars = plt.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black')
    plt.ylabel('Number of dequence')
    plt.title('Sequence Classification Summary')
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def run_individual_sequence_analysis(file_inputs, good_threshold=75, bad_threshold=50):
    """
    Main function to run individual sequence analysis.
    """
    print("=== INDIVIDUAL SEQUENCE ANALYSIS (NOT BATCH-BASED) ===")
    print(f"This analysis groups individual sequences by pLDDT scores:")
    print(f"  'Good batch' = All sequences with pLDDT >= {good_threshold}")
    print(f"  'Bad batch' = All sequences with pLDDT <= {bad_threshold}")
    
    # Load data
    try:
        df = load_multiple_csvs(file_inputs)
    except Exception as e:
        print(f"Error loading CSV files: {str(e)}")
        return
    
    # Analyze sequences
    good_sequences_df, bad_sequences_df = analyze_individual_sequences(df, good_threshold, bad_threshold)
    
    if good_sequences_df is None:
        return
    
    # Create distribution plot
    create_plddt_distribution_plot(df.dropna(subset=['pLDDT']), good_threshold, bad_threshold)
    
    # Extract sequences for logo creation
    good_sequences, bad_sequences = extract_sequences_for_logo(good_sequences_df, bad_sequences_df)
    
    # Create sequence logos
    if len(good_sequences) > 0 or len(bad_sequences) > 0:
        good_matrix, bad_matrix = create_sequence_logos(good_sequences, bad_sequences, good_threshold, bad_threshold)
        print("\n=== ANALYSIS COMPLETE ===")
        print("Sequence logos have been generated!")
        
        if len(good_sequences) == 0:
            print(f"Note: No sequences found with pLDDT >= {good_threshold}")
        if len(bad_sequences) == 0:
            print(f"Note: No sequences found with pLDDT <= {bad_threshold}")
            
    else:
        print("No sequences available for logo creation")
    
    return df, good_sequences_df, bad_sequences_df

def main():
    """
    Main function.
    """
    # input_files = [
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-1/all_files/mBG17_BB8-1_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-2/all_files/mBG17_BB8-2_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-3/all_files/mBG17_BB8-3_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-4/all_files/mBG17_BB8-4_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-5/all_files/mBG17_BB8-5_combined_data.csv"
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-1/all_files/mBG17_BB9-1_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-2/all_files/mBG17_BB9-2_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-3/all_files/mBG17_BB9-3_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-4/all_files/mBG17_BB9-4_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-5/all_files/mBG17_BB9-5_combined_data.csv',
    # ]

    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv',
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
    #     "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/mBG17_100_CDRs/all_files/mBG17_bindcraft_combined_data.csv'
    # ]

    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/run1_plain/all_files/mBG17_boltzgen_run1_combined_data.csv'
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/run2_hotspots/all_files/mBG17_boltzgen_run2_combined_data.csv'
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/run3_CDRs/all_files/mBG17_boltzgen_run3_combined_data.csv'
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/run1_plain/all_files/mBG17_boltzgen_run1_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/run2_hotspots/all_files/mBG17_boltzgen_run2_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/run3_CDRs/all_files/mBG17_boltzgen_run3_combined_data.csv'
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/mBG17_100_CDRs/all_files/mBG17_bindcraft_combined_data.csv'
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_frost/mBG17/all_files/mBG17_rfd3_combined_data.csv'
    # ]

    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run2/all_files/mBG17_rfd3_run2_combined_data.csv'
    # ]
    

    # input_files = [
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/mBG17_run3/all_files/mBG17_rfd3_run3_combined_data.csv'
    # ]

    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run1/all_files/mBG17_proteinhunter_run1_combined_data.csv'
    # ]
    
    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run2/all_files/mBG17_proteinhunter_run2_combined_data.csv'
    # ]

    # input_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run3/all_files/mBG17_proteinhunter_run3_combined_data.csv'
    # ]


    input_files = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/mBG17_run4/all_files/mBG17_proteinhunter_run4_combined_data.csv'
    ]

    # Run the analysis
    results = run_individual_sequence_analysis(input_files, good_threshold=60, bad_threshold=60)
    
    return results

if __name__ == "__main__":
    results = main()

#%%