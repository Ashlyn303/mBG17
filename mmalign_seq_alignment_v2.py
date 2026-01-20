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

def save_sequences_to_csv(df, aligned_sequences, original_sequences, output_file):
    """Save the extracted sequences to new columns in the CSV file"""
    # Create a copy of the dataframe
    df_output = df.copy()
    
    # Process aligned sequences to prevent Excel formula interpretation
    processed_aligned = []
    for seq in aligned_sequences:
        if seq and (seq.startswith('-') or seq.startswith('=')):
            # Add single quote prefix to prevent Excel from treating as formula
            processed_aligned.append(f"'{seq}")
        else:
            processed_aligned.append(seq)
    
    # Process original sequences to prevent Excel formula interpretation
    processed_original = []
    for seq in original_sequences:
        if seq and (seq.startswith('-') or seq.startswith('=')):
            # Add single quote prefix to prevent Excel from treating as formula
            processed_original.append(f"'{seq}")
        else:
            processed_original.append(seq)
    
    # Pad with None if there are fewer sequences than rows
    extracted_aligned = processed_aligned + [None] * (len(df) - len(processed_aligned))
    extracted_original = processed_original + [None] * (len(df) - len(processed_original))
    
    df_output['Extracted_Aligned_Sequence'] = extracted_aligned
    df_output['Extracted_Original_Sequence'] = extracted_original
    
    # Save to new CSV file
    df_output.to_csv(output_file, index=False)
    print(f"\nSequences saved to new CSV file: {output_file}")
    print(f"New columns 'Extracted_Aligned_Sequence' and 'Extracted_Original_Sequence' added")
    print(f"Aligned sequences: {len(aligned_sequences)}, Original sequences: {len(original_sequences)}")

def plot_aa_distribution(percentages, max_length, sequences, title_suffix="", save_plot=True, output_file=None, file_suffix=""):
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
    
    # Customize the plot
    ax.set_xlabel('All positions', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage [%]', fontsize=12, fontweight='bold')
    ax.set_title(f'Amino acid distribution across all positions{title_suffix} (n={len(sequences)} sequences)', 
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
            plot_file = f'amino_acid_distribution{file_suffix}.png'
        else:
            base_name = output_file.rsplit('.', 1)[0]
            plot_file = f"{base_name}_aa_distribution{file_suffix}.png"
        
        plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Plot saved as: {plot_file}")
    
    plt.show()
    
    return fig, ax

def print_extracted_sequences(sequences, title="EXTRACTED SEQUENCES"):
    """Print extracted sequences in a formatted way"""
    print("\n" + "="*60)
    print(f" {title} ".center(60, "="))
    print("="*60)
    
    for i, seq in enumerate(sequences[:20]):
        print(f"{i+1:2d}. {seq}")
    
    if len(sequences) > 20:
        print(f"... and {len(sequences) - 20} more sequences")
    
    print("="*60)
    print(f"Total: {len(sequences)} sequences")

def create_sequence_logo(percentages, max_length, title="SEQUENCE CONSERVATION PROFILE"):
    """Create a simple ASCII sequence logo"""
    print("\n" + "="*80)
    print(f" {title} ".center(80, "="))
    print("="*80 + "\n")
    
    # For each position, find the most common amino acids
    for pos in range(max_length):
        if pos in percentages:
            # Get amino acids sorted by frequency
            sorted_aa = sorted(percentages[pos].items(), key=lambda x: x[1], reverse=True)
            
            # Print conservation line
            line = f"Pos {pos+1:2d}:    "
            
            # Show up to 3 most common amino acids
            for i, (aa, pct) in enumerate(sorted_aa[:3]):
                line += f"{aa}({pct:.1f}%) "
            
            print(line)
    
    print("\n" + "="*80)

def print_combinatorial_library(percentages, max_length, threshold=10.0, title="COMBINATORIAL LIBRARY REPRESENTATION"):
    """Print a combinatorial library representation with amino acids above threshold"""
    print("\n" + "="*80)
    print(f" {title} ".center(80, "="))
    print("="*80 + "\n")
    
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

def analyze_sequences(sequences, sequence_type, max_length, threshold, output_file):
    """Analyze a set of sequences and generate all outputs"""
    print(f"\n{'='*80}")
    print(f" ANALYZING {sequence_type.upper()} SEQUENCES ".center(80, "="))
    print(f"{'='*80}")
    
    # Print extracted sequences
    print_extracted_sequences(sequences, f"EXTRACTED {sequence_type.upper()} SEQUENCES")
    
    # Calculate amino acid percentages
    percentages = calculate_aa_percentages(sequences)
    
    # Create sequence logo/profile
    create_sequence_logo(percentages, max_length, f"{sequence_type.upper()} SEQUENCE CONSERVATION PROFILE")
    
    # Create amino acid distribution plot
    title_suffix = f" - {sequence_type.title()}"
    file_suffix = f"_{sequence_type.lower()}"
    plot_aa_distribution(percentages, max_length, sequences, 
                        title_suffix=title_suffix, save_plot=True, 
                        output_file=output_file, file_suffix=file_suffix)
    
    # Print combinatorial library representation
    print_combinatorial_library(percentages, max_length, threshold, 
                               f"{sequence_type.upper()} COMBINATORIAL LIBRARY REPRESENTATION")

def main(csv_file, threshold=11.0, output_file=None):
    # Read CSV file
    df = pd.read_csv(csv_file)
    
    print(f"\nProcessing file: {csv_file}")
    print(f"Found {len(df)} entries in the CSV file.")
    
    # Extract and parse the third item from each alignment tuple
    aligned_sequences = []
    for alignment_str in df['Final_Structural_Alignment']:
        seq = parse_alignment(alignment_str)
        if seq:
            aligned_sequences.append(seq)
    
    # Extract original sequences
    original_sequences = []
    for orig_seq in df['Original seq.']:
        if pd.notna(orig_seq) and orig_seq.strip():  # Check for non-null and non-empty sequences
            original_sequences.append(str(orig_seq).strip())
    
    # Generate output filename if not provided
    if output_file is None:
        base_name = csv_file.rsplit('.', 1)[0]  # Remove .csv extension
        output_file = f"{base_name}_with_sequences.csv"
    
    # Save sequences to CSV file
    save_sequences_to_csv(df, aligned_sequences, original_sequences, output_file)
    
    # Find maximum sequence length for both types
    max_length_aligned = max(len(seq) for seq in aligned_sequences) if aligned_sequences else 0
    max_length_original = max(len(seq) for seq in original_sequences) if original_sequences else 0
    
    print(f"\nSequence counts:")
    print(f"Aligned sequences: {len(aligned_sequences)} (max length: {max_length_aligned})")
    print(f"Original sequences: {len(original_sequences)} (max length: {max_length_original})")
    
    # Analyze aligned sequences
    if aligned_sequences:
        analyze_sequences(aligned_sequences, "aligned", max_length_aligned, threshold, output_file)
    
    # Analyze original sequences
    if original_sequences:
        analyze_sequences(original_sequences, "original", max_length_original, threshold, output_file)
    
    print(f"\n{'='*80}")
    print(" ANALYSIS COMPLETE ".center(80, "="))
    print(f"{'='*80}")
    print(f"Aligned sequences analyzed: {len(aligned_sequences)}")
    print(f"Original sequences analyzed: {len(original_sequences)}")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_75.csv'
    input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_75_noDuplicate.csv'

    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_v2/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_90.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80_noDuplicate.csv'

    main(input_file)
#%%