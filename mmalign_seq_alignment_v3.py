#%%
import pandas as pd
import numpy as np
import re
from collections import Counter

def parse_alignment(alignment_str):
    """Parse alignment string in format ('seq1', 'match', 'seq2')"""
    pattern = r"\('.*?', '.*?', '(.*?)'\)"
    match = re.search(pattern, alignment_str)
    if match:
        return match.group(1)
    return None

def calculate_wt_recovery(csv_file, wt_sequence="DDFSKQLQQS", threshold=10.0):
    """
    Calculate how well the combinatorial library recovers the WT sequence
    
    Parameters:
    csv_file: Path to the CSV file with alignment data
    wt_sequence: Wild-type sequence to analyze (default: "DDFSKQLQQS")
    threshold: Minimum percentage threshold for including amino acids in library
    
    Returns:
    Dictionary with recovery statistics
    """
    
    print(f"Analyzing WT sequence recovery for: {wt_sequence}")
    print(f"Using threshold: {threshold}%")
    print("="*60)
    
    # Read CSV and extract sequences
    df = pd.read_csv(csv_file)
    aligned_sequences = []
    
    for alignment_str in df['Final_Structural_Alignment']:
        seq = parse_alignment(alignment_str)
        if seq:
            aligned_sequences.append(seq)
    
    if not aligned_sequences:
        print("ERROR: No sequences found!")
        return None
    
    print(f"Total sequences analyzed: {len(aligned_sequences)}")
    
    # Calculate amino acid frequencies at each position
    max_length = max(len(seq) for seq in aligned_sequences)
    position_percentages = {}
    
    for pos in range(max_length):
        aa_counter = Counter()
        total_non_gap = 0
        
        for seq in aligned_sequences:
            if pos < len(seq) and seq[pos] != '-':
                aa_counter[seq[pos]] += 1
                total_non_gap += 1
        
        if total_non_gap > 0:
            position_percentages[pos] = {aa: (count / total_non_gap) * 100 
                                       for aa, count in aa_counter.items()}
    
    # Analyze WT sequence recovery
    wt_length = len(wt_sequence)
    analysis_length = min(wt_length, max_length)
    
    print(f"\nPosition-by-position analysis:")
    print(f"{'Pos':<4} {'WT_AA':<6} {'Found':<6} {'%':<8} {'In_Lib':<7} {'Status'}")
    print("-" * 45)
    
    position_percentages_list = []
    covered_positions = 0
    total_recovery_prob = 1.0
    
    for pos in range(analysis_length):
        wt_aa = wt_sequence[pos]
        
        if pos in position_percentages and wt_aa in position_percentages[pos]:
            aa_percentage = position_percentages[pos][wt_aa]
            in_library = aa_percentage >= threshold
            
            if in_library:
                covered_positions += 1
                status = "✓"
            else:
                status = "Below threshold"
                
            position_percentages_list.append(aa_percentage)
            total_recovery_prob *= (aa_percentage / 100.0)
            
            print(f"{pos+1:<4} {wt_aa:<6} {'Yes':<6} {aa_percentage:<8.2f} {in_library:<7} {status}")
            
        else:
            # WT amino acid not found at this position
            position_percentages_list.append(0.0)
            total_recovery_prob = 0.0  # If any position is 0%, total probability is 0
            print(f"{pos+1:<4} {wt_aa:<6} {'No':<6} {0.0:<8.2f} {False:<7} ✗")
    
    print("-" * 45)
    
    # Calculate summary statistics
    positional_coverage = (covered_positions / analysis_length) * 100
    
    print(f"\nSUMMARY STATISTICS:")
    print(f"Sequence length analyzed: {analysis_length} positions")
    print(f"Positions covered in library: {covered_positions}/{analysis_length} ({positional_coverage:.1f}%)")
    print(f"Individual position percentages: {[f'{p:.2f}%' for p in position_percentages_list]}")
    print(f"Total recovery probability: {total_recovery_prob:.2e}")
    
    # Additional statistics
    if position_percentages_list:
        non_zero_percentages = [p for p in position_percentages_list if p > 0]
        if non_zero_percentages:
            geometric_mean = np.prod([p/100 for p in non_zero_percentages]) ** (1/len(non_zero_percentages))
            arithmetic_mean = np.mean(non_zero_percentages)
            print(f"Arithmetic mean of found positions: {arithmetic_mean:.2f}%")
            print(f"Geometric mean of found positions: {geometric_mean*100:.2f}%")
    
    # Create combinatorial library representation for covered positions
    print(f"\nCOMBINATORIAL LIBRARY (threshold ≥ {threshold}%):")
    library_string = ""
    for pos in range(analysis_length):
        if pos in position_percentages:
            significant_aa = [aa for aa, pct in position_percentages[pos].items() if pct >= threshold]
            significant_aa.sort(key=lambda aa: position_percentages[pos][aa], reverse=True)
            
            if significant_aa:
                library_string += f"[{''.join(significant_aa)}]"
            else:
                library_string += "[X]"
        else:
            library_string += "[X]"
    
    print(f"Library: {library_string}")
    
    # Show which WT amino acids are included
    print(f"\nWT sequence coverage in library:")
    coverage_string = ""
    for pos in range(analysis_length):
        wt_aa = wt_sequence[pos]
        if (pos in position_percentages and 
            wt_aa in position_percentages[pos] and 
            position_percentages[pos][wt_aa] >= threshold):
            coverage_string += wt_aa
        else:
            coverage_string += "."
    
    print(f"WT sequence: {wt_sequence[:analysis_length]}")
    print(f"Covered:     {coverage_string}")
    print(f"(. = not covered, letter = covered)")
    
    return {
        'wt_sequence': wt_sequence,
        'analysis_length': analysis_length,
        'total_sequences': len(aligned_sequences),
        'covered_positions': covered_positions,
        'positional_coverage_percent': positional_coverage,
        'position_percentages': position_percentages_list,
        'total_recovery_probability': total_recovery_prob,
        'library_string': library_string,
        'coverage_string': coverage_string,
        'threshold': threshold
    }

# Quick execution function
def quick_analysis(csv_file):
    """Run analysis with default parameters"""
    print("="*60)
    print(" WT SEQUENCE RECOVERY ANALYSIS ")
    print("="*60)
    
    # Run with default WT sequence and threshold
    results = calculate_wt_recovery(csv_file, "DDFSKQLQQS", 10.0)
    
    if results:
        print(f"\n" + "="*60)
        print(" FINAL RESULTS ")
        print("="*60)
        print(f"Recovery probability: {results['total_recovery_probability']:.2e}")
        print(f"Positions covered: {results['covered_positions']}/{results['analysis_length']}")
        print(f"Coverage percentage: {results['positional_coverage_percent']:.1f}%")
    
    return results

# Example usage:
if __name__ == "__main__":
    # Replace with your actual file path
    # csv_file_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_75.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_v2/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'
    # input_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'
    csv_file_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_90.csv'
    # csv_file_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv'

    
    # Run the analysis
    # results = quick_analysis(csv_file_path)
    
    # You can also run with custom parameters:
    results = calculate_wt_recovery(csv_file_path, "DDFSKQLQQS", 5.0)  # Lower threshold
    # results = calculate_wt_recovery(csv_file_path, "YOURSEQUENCE", 10.0)  # Different sequence
#%%