#%%
import csv
import re
import pandas as pd
from collections import Counter
import textwrap
import matplotlib.pyplot as plt
import numpy as np

def parse_alignment(alignment_str):
    """Parse alignment string in format ('seq1', 'match', 'seq2')"""
    # Extract the third item (seq2) using regex
    pattern = r"\('.*?', '.*?', '(.*?)'\)"
    match = re.search(pattern, alignment_str)
    if match:
        return match.group(1)
    return None

def calculate_aa_percentages(sequences):
    """Calculate amino acid percentages at each position, excluding gaps"""
    # Find the maximum length among sequences
    max_length = max(len(seq) for seq in sequences)
    
    # Initialize result dictionary
    position_percentages = {}
    
    # Analyze each position
    for pos in range(max_length):
        position_percentages[pos] = {}
        
        # Count amino acids at this position (excluding gaps)
        aa_counter = Counter()
        total_non_gap = 0
        
        for seq in sequences:
            # Check if sequence is long enough for this position
            if pos < len(seq):
                aa = seq[pos]
                if aa != '-':
                    aa_counter[aa] += 1
                    total_non_gap += 1
        
        # Calculate percentages
        if total_non_gap > 0:
            for aa, count in aa_counter.items():
                position_percentages[pos][aa] = (count / total_non_gap) * 100
    
    return position_percentages

def save_sequences_to_csv(df, sequences, output_file):
    """Save the extracted sequences to a new column in the CSV file"""
    # Create a copy of the dataframe
    df_output = df.copy()
    
    # Process sequences to prevent Excel formula interpretation
    processed_sequences = []
    for seq in sequences:
        if seq and (seq.startswith('-') or seq.startswith('=')):
            # Add single quote prefix to prevent Excel from treating as formula
            processed_sequences.append(f"'{seq}")
        else:
            processed_sequences.append(seq)
    
    # Pad with None if there are fewer sequences than rows
    extracted_sequences = processed_sequences + [None] * (len(df) - len(processed_sequences))
    df_output['Extracted_Sequence'] = extracted_sequences
    
    # Save to new CSV file
    df_output.to_csv(output_file, index=False)
    print(f"\nSequences saved to new CSV file: {output_file}")
    print(f"New column 'Extracted_Sequence' added with {len(sequences)} sequences")

def plot_aa_distribution(percentages, max_length, sequences, save_plot=True, output_file=None):
    """Create a stacked bar chart showing amino acid distribution across positions"""
    
    # Get all unique amino acids across all positions and sort them
    all_aa = set()
    for pos_data in percentages.values():
        all_aa.update(pos_data.keys())
    all_aa = sorted(list(all_aa))
    
    # Create consistent color mapping using tab20 colormap
    colors = plt.cm.tab20(np.linspace(0, 1, len(all_aa)))
    aa_color_map = {aa: colors[i] for i, aa in enumerate(all_aa)}
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(max(14, max_length * 1.2), 8))
    
    # Prepare data for each position
    positions = list(range(1, max_length + 1))
    width = 0.8
    
    # For each position, sort amino acids by abundance (largest at bottom)
    for pos_idx, pos in enumerate(positions):
        pos_data = percentages.get(pos_idx, {})
        
        if pos_data:
            # Sort amino acids by percentage (descending = largest at bottom)
            sorted_aa = sorted(pos_data.items(), key=lambda x: x[1], reverse=True)
            
            bottom = 0
            for j, (aa, pct) in enumerate(sorted_aa):
                if pct > 0:  # Only plot if there's some percentage
                    color = aa_color_map[aa]
                    
                    # Create bar segment
                    bar = ax.bar([pos], [pct], width=width, bottom=[bottom], 
                               color=color, alpha=0.9, edgecolor='white', linewidth=0.3)
                    
                    # Add amino acid label if segment is large enough
                    if pct > 8:  # Only label if >8%
                        ax.text(pos, bottom + pct/2, aa, ha='center', va='center', 
                               fontweight='bold', fontsize=10, color='white' if pct > 15 else 'black')
                    
                    bottom += pct
    
    # Customize the plot to match the provided image
    ax.set_xlabel('All positions', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage [%]', fontsize=12, fontweight='bold')
    ax.set_title(f'Amino acid distribution across all positions (n={len(sequences)} sequences)', 
                fontsize=14, fontweight='bold', pad=20)
    
    # Set x-axis ticks
    position_labels = []
    for i in positions:
        if max_length <= 10:
            position_labels.append(f'P{i}')
        else:
            position_labels.append(f'{i}')
    
    ax.set_xticks(positions)
    ax.set_xticklabels(position_labels)
    
    # Set y-axis limits and ticks
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    
    # Style the plot
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot if requested
    if save_plot:
        if output_file is None:
            plot_file = 'amino_acid_distribution.png'
        else:
            base_name = output_file.rsplit('.', 1)[0]
            plot_file = f"{base_name}_aa_distribution.png"
        
        plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Plot saved as: {plot_file}")
    
    plt.show()
    
    return fig, ax
    """Print extracted sequences in a formatted way"""
    print("\n" + "="*60)
    print(" EXTRACTED SEQUENCES ".center(60, "="))
    print("="*60)
    
    for i, seq in enumerate(sequences[:20]):
        print(f"{i+1:2d}. {seq}")
    
    print("="*60)
    print(f"Total: {len(sequences)} sequences")

def create_sequence_logo(percentages, max_length):
    """Create a simple ASCII sequence logo"""
    print("\n" + "="*80)
    print(" SEQUENCE CONSERVATION PROFILE ".center(80, "="))
    print("="*80 + "\n")
    
    # For each position, find the most common amino acids
    for pos in range(max_length):
        if pos in percentages:
            # Get amino acids sorted by frequency
            sorted_aa = sorted(percentages[pos].items(), key=lambda x: x[1], reverse=True)
            
            # Print conservation line
            line = f"Pos {pos+1:2d}:    "
            
            # Show up to 3 most common amino acids
            for i, (aa, pct) in enumerate(sorted_aa):
                line += f"{aa}({pct:.1f}%) "

            
            print(line)
    
    print("\n" + "="*80)

def print_combinatorial_library(percentages, max_length, threshold=10.0):
    """Print a combinatorial library representation with amino acids above threshold"""
    print("\n" + "="*80)
    print(" COMBINATORIAL LIBRARY REPRESENTATION ".center(80, "="))
    print("="*80 + "\n")
    
    # Create the combinatorial library string
    library = ""
    
    for pos in range(max_length):
        if pos in percentages and percentages[pos]:
            # Get amino acids with percentage above threshold
            significant_aa = [aa for aa, pct in percentages[pos].items() if pct >= 0]
            # Sort by percentage (highest first)
            significant_aa.sort(key=lambda aa: percentages[pos][aa], reverse=True)
            # Add to library string
            if significant_aa:
                library += f"[{''.join(significant_aa)}]"
            else:
                # If no amino acids meet the threshold, include X for unknown
                library += "[X]"
        else:
            # Position has no amino acids (only gaps), use X
            library += "[X]"
    print(f"\nCombinatorial library:")
    print(f"{library}\n")
    # Count total theoretical combinations
    total_combinations = 1
    for pos in range(max_length):
        if pos in percentages and percentages[pos]:
            aa_count = sum(1 for _, pct in percentages[pos].items() if pct >= 0)
            if aa_count == 0:
                aa_count = 1  # For positions where no AA meets threshold
            total_combinations *= aa_count
        else:
            total_combinations *= 1  # X represents 1 possibility
    
    print(f"Total theoretical combinations: {total_combinations:,}")
    print("="*80)
    
    # Create the combinatorial library string
    library = ""
    
    for pos in range(max_length):
        if pos in percentages and percentages[pos]:
            # Get amino acids with percentage above threshold
            significant_aa = [aa for aa, pct in percentages[pos].items() if pct >= threshold]
            
            # Sort by percentage (highest first)
            significant_aa.sort(key=lambda aa: percentages[pos][aa], reverse=True)
            
            # Add to library string
            if significant_aa:
                library += f"[{''.join(significant_aa)}]"
            else:
                # If no amino acids meet the threshold, include the most common one
                top_aa = max(percentages[pos].items(), key=lambda x: x[1])[0]
                library += f"[{top_aa}]"
        else:
            # Position has no amino acids (only gaps), use X
            library += "[X]"
    
    print(f"Threshold: {threshold}% or higher frequency")
    print(f"\nCombinatorial library:")
    print(f"{library}\n")
    
    # Count total theoretical combinations
    total_combinations = 1
    for pos in range(max_length):
        if pos in percentages and percentages[pos]:
            aa_count = sum(1 for _, pct in percentages[pos].items() if pct >= threshold)
            if aa_count == 0:
                aa_count = 1  # For positions where no AA meets threshold
            total_combinations *= aa_count
        else:
            total_combinations *= 1  # X represents 1 possibility
    
    print(f"Total theoretical combinations: {total_combinations:,}")
    print("="*80)

def main(csv_file, threshold=10.0, output_file=None):
    # Read CSV file
    df = pd.read_csv(csv_file)
    
    print(f"\nProcessing file: {csv_file}")
    print(f"Found {len(df)} entries in the CSV file.")
    
    # Extract and parse the third item from each alignment tuple
    sequences = []
    for alignment_str in df['Final_Structural_Alignment']:
        seq = parse_alignment(alignment_str)
        if seq:
            sequences.append(seq)
    
    # Generate output filename if not provided
    if output_file is None:
        base_name = csv_file.rsplit('.', 1)[0]  # Remove .csv extension
        output_file = f"{base_name}_with_sequences.csv"
    
    # Save sequences to CSV file
    save_sequences_to_csv(df, sequences, output_file)
    
    
    # Find maximum sequence length
    max_length = max(len(seq) for seq in sequences)
    
    # Calculate amino acid percentages
    percentages = calculate_aa_percentages(sequences)
    
    # Create sequence logo/profile
    create_sequence_logo(percentages, max_length)
    
    # Create amino acid distribution plot
    plot_aa_distribution(percentages, max_length, sequences, save_plot=True, output_file=output_file)
    
    # Print combinatorial library representation
    print_combinatorial_library(percentages, max_length, threshold)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_75.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_v2/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'
    input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_90.csv'

    main(input_file)
#%%