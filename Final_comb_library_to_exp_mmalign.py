#%%
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from itertools import product
import os
import re
from typing import List, Dict, Tuple, Set
import warnings

warnings.filterwarnings('ignore')

class MMalignLibraryGenerator:
    def __init__(self, plddt_threshold: float = 90.0):
        """
        Initialize the MMalign-based sequence library generator.
        
        Args:
            plddt_threshold: Minimum pLDDT score to consider a sequence high-confidence
        """
        self.plddt_threshold = plddt_threshold
        self.high_confidence_sequences = []
        self.position_frequencies = defaultdict(Counter)
        self.sequence_length = None
        
    def parse_alignment(self, alignment_str):
        """Parse alignment string in format ('seq1', 'match', 'seq2')"""
        pattern = r"\('.*?', '.*?', '(.*?)'\)"
        match = re.search(pattern, alignment_str)
        return match.group(1) if match else None

    def process_aligned_sequence(self, sequence):
        """Process aligned sequence while preserving gaps for positional information"""
        if pd.isna(sequence):
            return None
        sequence = str(sequence).strip()
        return sequence if sequence else None

    def parse_plddt_value(self, plddt_str):
        """Parse pLDDT value which might be a single number or a list of numbers"""
        if pd.isna(plddt_str):
            return None
        
        plddt_str = str(plddt_str).strip()
        
        try:
            return float(plddt_str)
        except ValueError:
            pass
        
        # Handle list format
        if plddt_str.startswith('[') and plddt_str.endswith(']'):
            try:
                values_str = plddt_str[1:-1]
                values = [float(x.strip()) for x in values_str.split(',') if x.strip()]
                return np.mean(values) if values else None
            except (ValueError, IndexError):
                pass
        
        # Extract numbers using regex as fallback
        numbers = re.findall(r'-?\d+\.?\d*', plddt_str)
        if numbers:
            try:
                values = [float(x) for x in numbers]
                return np.mean(values)
            except ValueError:
                pass
        
        return None

    def _find_plddt_column(self, df):
        """Find pLDDT column in dataframe"""
        for col in df.columns:
            if 'plddt' in col.lower() or 'pLDDT' in col:
                return col
        return None

    def load_csv_files(self, file_paths: List[str]) -> None:
        """
        Load and process CSV files containing MMalign alignment and pLDDT data.
        
        Args:
            file_paths: List of paths to CSV files
        """
        print(f"Loading {len(file_paths)} CSV files with MMalign data...")
        
        combined_data = []
        file_info = []
        
        for file_path in file_paths:
            if not os.path.exists(file_path):
                print(f"Warning: File {file_path} not found. Skipping...")
                continue
                
            try:
                df = pd.read_csv(file_path)
                print(f"Processing {os.path.basename(file_path)}: {len(df)} sequences")
                
                # Check required columns
                required_columns = ['Final_Structural_Alignment', 'Original seq.']
                plddt_column = self._find_plddt_column(df)
                
                if not plddt_column or not all(col in df.columns for col in required_columns):
                    print(f"Warning: Required columns missing in {os.path.basename(file_path)}")
                    continue
                
                df['source_file'] = os.path.basename(file_path)
                df['pLDDT_column_name'] = plddt_column
                combined_data.append(df)
                file_info.append((file_path, len(df)))
                
            except Exception as e:
                print(f"Error loading {os.path.basename(file_path)}: {e}")
        
        if not combined_data:
            raise ValueError("No valid CSV files were loaded")
        
        data = pd.concat(combined_data, ignore_index=True)
        print(f"\nCombined dataset: {len(data)} total rows from {len(combined_data)} files")
        
        # Process sequences and extract pLDDT values
        sequences = []
        plddt_values = []
        alignment_examples = []
        
        print("\nProcessing sequences with MMalign alignment data...")
        
        for idx, row in data.iterrows():
            alignment_str = row['Final_Structural_Alignment']
            plddt_col = row['pLDDT_column_name']
            plddt_val = row[plddt_col]
            
            if pd.isna(alignment_str):
                continue
            
            parsed_plddt = self.parse_plddt_value(plddt_val)
            if parsed_plddt is None or parsed_plddt < self.plddt_threshold:
                continue
            
            aligned_seq = self.parse_alignment(alignment_str)
            if aligned_seq is None:
                orig_seq = row.get('Original seq.', None)
                if pd.notna(orig_seq):
                    aligned_seq = str(orig_seq).strip()
            
            if aligned_seq:
                if len(alignment_examples) < 3:
                    orig_seq = row.get('Original seq.', 'N/A')
                    alignment_examples.append({
                        'index': idx,
                        'original': str(orig_seq) if pd.notna(orig_seq) else 'N/A',
                        'alignment_full': alignment_str,
                        'aligned_seq': aligned_seq,
                        'plddt': parsed_plddt
                    })
                
                processed_seq = self.process_aligned_sequence(aligned_seq)
                if processed_seq and len(processed_seq) > 0:
                    sequences.append(processed_seq)
                    plddt_values.append(parsed_plddt)
        
        print(f"Found {len(sequences)} high-confidence sequences (pLDDT >= {self.plddt_threshold})")
        self._print_alignment_examples(alignment_examples)
        
        # Standardize sequence lengths by padding
        if sequences:
            seq_lengths = [len(seq) for seq in sequences]
            max_length = max(seq_lengths)
            self.sequence_length = max_length
            
            print(f"\nSequence length analysis:")
            length_counts = Counter(seq_lengths)
            for length, count in sorted(length_counts.items()):
                percentage = (count / len(sequences)) * 100
                print(f"  Length {length}: {count} sequences ({percentage:.1f}%)")
            
            # Pad sequences to uniform length
            padded_sequences = []
            for seq in sequences:
                if len(seq) < max_length:
                    padded_seq = seq + '-' * (max_length - len(seq))
                    padded_sequences.append(padded_seq)
                else:
                    padded_sequences.append(seq)
            
            # Store high-confidence sequences and update position frequencies
            for seq, plddt in zip(padded_sequences, plddt_values):
                self.high_confidence_sequences.append((seq, plddt))
                self._update_position_frequencies(seq)
            
            print(f"Sequences padded to uniform length of {max_length}")
        
    def _print_alignment_examples(self, examples):
        """Print alignment examples for verification"""
        if not examples:
            return
            
        print(f"\n{'='*80}")
        print(" MMALIGN EXAMPLES ".center(80, "="))
        print(f"{'='*80}")
        for i, example in enumerate(examples):
            print(f"\nExample {i+1} (Row {example['index']}):")
            print(f"Original sequence:  {example['original']}")
            print(f"Full alignment:     {example['alignment_full']}")
            print(f"Aligned sequence:   {example['aligned_seq']}")
            print(f"Processed sequence: {self.process_aligned_sequence(example['aligned_seq'])}")
            print(f"pLDDT (avg):        {example['plddt']:.2f}")
            print("-" * 60)

    def _update_position_frequencies(self, sequence: str) -> None:
        """Update amino acid frequency counts for each position."""
        for position, aa in enumerate(sequence):
            if aa != '-':  # Skip gaps when counting frequencies
                self.position_frequencies[position][aa] += 1

    def generate_combinatorial_library(self, max_library_size: int = 10000, min_frequency_threshold: float = 0.1) -> Tuple[str, List[str]]:
        """
        Generate an optimized combinatorial library based on amino acid occurrence frequencies.
        Each position can have different numbers of amino acids based on their occurrence patterns.
        
        Args:
            max_library_size: Maximum allowed library size to prevent explosion
            min_frequency_threshold: Minimum frequency (0-1) for an amino acid to be included
            
        Returns:
            Tuple of (bracket_notation, list_of_sequences)
        """
        if not self.high_confidence_sequences:
            print("No high-confidence sequences found. Cannot generate library.")
            return "", []
        
        print(f"\nGenerating frequency-based combinatorial library...")
        print(f"Minimum frequency threshold: {min_frequency_threshold:.1%}")
        
        # Get unique high-confidence sequences
        unique_sequences = list(set([seq for seq, _ in self.high_confidence_sequences]))
        total_sequences = len(self.high_confidence_sequences)
        print(f"Unique high-confidence sequences: {len(unique_sequences)}")
        print(f"Total high-confidence sequences: {total_sequences}")
        
        # Analyze position content
        print(f"\nPosition analysis (excluding gaps):")
        print(f"{'Pos':>3} | {'AA count':>8} | {'Most common':>12} | {'Diversity':>9}")
        print("-" * 45)
        
        valid_positions = []
        for pos in range(self.sequence_length):
            aa_counts = self.position_frequencies[pos]
            total_aa_count = sum(aa_counts.values())
            
            if aa_counts and total_aa_count >= 10:  # At least 10 observations
                most_common_aa, most_common_count = aa_counts.most_common(1)[0]
                aa_diversity = len(aa_counts)
                valid_positions.append(pos)
                print(f"{pos+1:3d} | {total_aa_count:8d} | {most_common_aa}({most_common_count:3d}) | {aa_diversity:9d}")
            else:
                print(f"{pos+1:3d} | {total_aa_count:8d} | {'None':>12} | {0:9d} [SKIP]")
        
        print(f"\nValid positions for library: {len(valid_positions)} out of {self.sequence_length}")
        
        if len(valid_positions) < 5:
            print("Warning: Very few valid positions found. Library may not be meaningful.")
        
        # Generate library using the specified frequency threshold
        position_variants = []
        total_combinations = 1
        
        print(f"\nUsing frequency threshold: {min_frequency_threshold:.1%}")
        
        for pos in valid_positions:
            if pos in self.position_frequencies:
                # Include amino acids above frequency threshold
                position_aas = []
                for aa, count in self.position_frequencies[pos].most_common():
                    frequency = count / total_sequences
                    if frequency >= min_frequency_threshold:
                        position_aas.append(aa)
                    else:
                        break
                
                # Ensure at least 1 amino acid per position (the most frequent one)
                if not position_aas:
                    top_aa = self.position_frequencies[pos].most_common(1)[0][0]
                    position_aas = [top_aa]
                
                position_variants.append(position_aas)
                total_combinations *= len(position_aas)
                
                print(f"  Position {pos + 1}: {len(position_aas)} AAs - {position_aas}")
            else:
                # If no data for this position, skip
                continue
        
        print(f"  Total combinations: {total_combinations}")
        
        # Check if library size is reasonable
        if total_combinations > max_library_size:
            print(f"Library size ({total_combinations}) exceeds maximum ({max_library_size}). Using adaptive approach...")
            best_library_bracket, best_library_sequences = self._generate_adaptive_library(max_library_size, unique_sequences, valid_positions)
        else:
            # Generate all combinations for valid positions only
            if position_variants:
                library_sequences = []
                for combination in product(*position_variants):
                    # Create sequence with gaps for non-valid positions
                    full_sequence = ['-'] * self.sequence_length
                    for i, aa in enumerate(combination):
                        full_sequence[valid_positions[i]] = aa
                    library_sequences.append(''.join(full_sequence))
                
                # Calculate coverage (remove gaps for comparison)
                library_sequences_no_gaps = [''.join([c for c in seq if c != '-']) for seq in library_sequences]
                unique_sequences_no_gaps = [''.join([c for c in seq if c != '-']) for seq in unique_sequences]
                
                covered_sequences = sum(1 for seq in unique_sequences_no_gaps if seq in library_sequences_no_gaps)
                coverage_percentage = (covered_sequences / len(unique_sequences)) * 100
                
                print(f"  Coverage: {covered_sequences}/{len(unique_sequences)} ({coverage_percentage:.1f}%)")
                
                # Create bracket notation for valid positions only
                bracket_notation = ""
                for i, variants in enumerate(position_variants):
                    bracket_notation += "[" + "".join(variants) + "]"
                best_library_bracket = bracket_notation
                best_library_sequences = library_sequences
            else:
                print("No valid positions found for library generation.")
                best_library_bracket = ""
                best_library_sequences = []
        
        print(f"\n" + "="*50)
        print(f"COMBINATORIAL LIBRARY GENERATED")
        print(f"="*50)
        print(f"Frequency threshold used: {min_frequency_threshold:.1%}")
        print(f"Bracket notation: {best_library_bracket}")
        print(f"Library size: {len(best_library_sequences)} sequences")
        print(f"Based on {len(valid_positions)} informative positions")
        
        if unique_sequences and best_library_sequences:
            library_sequences_no_gaps = [''.join([c for c in seq if c != '-']) for seq in best_library_sequences]
            unique_sequences_no_gaps = [''.join([c for c in seq if c != '-']) for seq in unique_sequences]
            covered_sequences = sum(1 for seq in unique_sequences_no_gaps if seq in library_sequences_no_gaps)
            coverage = (covered_sequences / len(unique_sequences)) * 100
            print(f"Coverage: {covered_sequences}/{len(unique_sequences)} ({coverage:.1f}%)")
        
        return best_library_bracket, best_library_sequences
    
    def _generate_adaptive_library(self, max_library_size: int, unique_sequences: List[str], valid_positions: List[int]) -> Tuple[str, List[str]]:
        """
        Generate library using adaptive approach when frequency-based approach fails.
        """
        print("Using adaptive approach to maximize coverage within size constraints...")
        
        position_variants = []
        
        # For each valid position, find the optimal number of amino acids
        for pos in valid_positions:
            if pos not in self.position_frequencies:
                continue
            
            # Try including 1-4 amino acids for this position
            best_n = 1
            aa_counts = self.position_frequencies[pos].most_common()
            
            for n in range(1, min(5, len(aa_counts) + 1)):
                # Calculate what the total library size would be with n amino acids at this position
                temp_variants = position_variants + [[aa for aa, _ in aa_counts[:n]]]
                
                # Add remaining positions with at least 1 amino acid each
                remaining_positions = valid_positions[len(position_variants)+1:]
                for remaining_pos in remaining_positions:
                    if remaining_pos in self.position_frequencies:
                        temp_variants.append([self.position_frequencies[remaining_pos].most_common(1)[0][0]])
                
                temp_size = 1
                for variants in temp_variants:
                    temp_size *= len(variants)
                
                if temp_size <= max_library_size:
                    best_n = n
                else:
                    break
            
            # Use the best number of amino acids for this position
            selected_aas = [aa for aa, _ in aa_counts[:best_n]]
            position_variants.append(selected_aas)
            print(f"Position {pos + 1}: {best_n} AAs - {selected_aas}")
        
        # Create bracket notation
        bracket_notation = ""
        for variants in position_variants:
            bracket_notation += "[" + "".join(variants) + "]"
        
        # Generate all sequences
        library_sequences = []
        if position_variants:
            for combination in product(*position_variants):
                # Create sequence with gaps for non-valid positions
                full_sequence = ['-'] * self.sequence_length
                for i, aa in enumerate(combination):
                    if i < len(valid_positions):
                        full_sequence[valid_positions[i]] = aa
                library_sequences.append(''.join(full_sequence))
        
        return bracket_notation, library_sequences

    def calculate_library_coverage(self, library_sequences: List[str]) -> Dict[str, float]:
        """Calculate how well the library covers the high-confidence sequences."""
        if not self.high_confidence_sequences:
            return {}
        
        # Remove gaps for comparison
        library_set = set([''.join([c for c in seq if c != '-']) for seq in library_sequences])
        high_conf_sequences = [''.join([c for c in seq if c != '-']) for seq, _ in self.high_confidence_sequences]
        unique_high_conf = list(set(high_conf_sequences))
        
        # Direct matches
        direct_matches = sum(1 for seq in unique_high_conf if seq in library_set)
        
        # Calculate coverage statistics
        coverage_stats = {
            'total_high_confidence': len(high_conf_sequences),
            'unique_high_confidence': len(unique_high_conf),
            'direct_matches': direct_matches,
            'direct_coverage': direct_matches / len(unique_high_conf) * 100 if unique_high_conf else 0,
            'library_size': len(library_sequences),
        }
        
        return coverage_stats

    def save_results(self, library_sequences: List[str], bracket_notation: str, output_prefix: str = "mmalign_library") -> None:
        """Save the results to files."""
        # Save high-confidence sequences
        high_conf_df = pd.DataFrame(self.high_confidence_sequences, columns=['sequence', 'pLDDT'])
        high_conf_df.to_csv(f"{output_prefix}_high_confidence.csv", index=False)
        print(f"Saved high-confidence sequences to {output_prefix}_high_confidence.csv")
        
        # Save combinatorial library (remove gaps for practical use)
        library_no_gaps = [''.join([c for c in seq if c != '-']) for seq in library_sequences]
        library_df = pd.DataFrame(library_no_gaps, columns=['sequence'])
        library_df.to_csv(f"{output_prefix}_combinatorial_library.csv", index=False)
        print(f"Saved combinatorial library to {output_prefix}_combinatorial_library.csv")
        
        # Save bracket notation
        with open(f"{output_prefix}_bracket_notation.txt", 'w') as f:
            f.write("Combinatorial Library Bracket Notation:\n")
            f.write(bracket_notation + "\n\n")
            f.write("Instructions:\n")
            f.write("Each bracket [] contains amino acids for that position.\n")
            f.write("To generate sequences, take one amino acid from each bracket.\n")
            f.write(f"Total possible sequences: {len(library_sequences)}\n")
            f.write(f"Note: Gaps (-) have been removed from the saved library sequences.\n\n")
            f.write(f"Example sequences:\n")
            for i, seq in enumerate(library_no_gaps[:5]):
                f.write(f"  {seq}\n")
            if len(library_sequences) > 5:
                f.write("  ...\n")
        
        print(f"Saved bracket notation to {output_prefix}_bracket_notation.txt")
        
        # Save position frequencies
        freq_data = []
        for position in range(self.sequence_length):
            for aa, count in self.position_frequencies[position].items():
                freq_data.append({
                    'position': position + 1,
                    'amino_acid': aa,
                    'count': count,
                    'frequency': count / len(self.high_confidence_sequences)
                })
        
        if freq_data:
            freq_df = pd.DataFrame(freq_data)
            freq_df.to_csv(f"{output_prefix}_position_frequencies.csv", index=False)
            print(f"Saved position frequencies to {output_prefix}_position_frequencies.csv")

    def print_summary(self, library_sequences: List[str], bracket_notation: str) -> None:
        """Print a summary of the analysis."""
        print("\n" + "="*60)
        print("MMALIGN LIBRARY ANALYSIS SUMMARY")
        print("="*60)
        print(f"pLDDT Threshold: {self.plddt_threshold}")
        print(f"High-confidence sequences found: {len(self.high_confidence_sequences)}")
        
        if self.high_confidence_sequences:
            plddt_scores = [score for _, score in self.high_confidence_sequences]
            print(f"pLDDT range: {min(plddt_scores):.1f} - {max(plddt_scores):.1f}")
            print(f"Average pLDDT: {np.mean(plddt_scores):.1f}")
        
        if library_sequences:
            coverage_stats = self.calculate_library_coverage(library_sequences)
            print(f"\nCombinatorial Library:")
            print(f"Bracket notation: {bracket_notation}")
            print(f"Library size: {coverage_stats['library_size']}")
            print(f"Coverage: {coverage_stats['direct_matches']}/{coverage_stats['unique_high_confidence']} unique sequences ({coverage_stats['direct_coverage']:.1f}%)")
            print(f"Total high-confidence sequences: {coverage_stats['total_high_confidence']}")
            
            # Show example sequences (without gaps)
            library_no_gaps = [''.join([c for c in seq if c != '-']) for seq in library_sequences]
            print(f"\nExample sequences from library (gaps removed):")
            for i, seq in enumerate(library_no_gaps[:5]):
                print(f"  {seq}")
            if len(library_sequences) > 5:
                print(f"  ... and {len(library_sequences) - 5} more")


def main():
    # =============================================================================
    # CONFIGURATION - MODIFY THESE SETTINGS AS NEEDED
    # =============================================================================
    
    # Your MMalign CSV files (same as in your regression script)
    csv_files = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_27439.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_3558.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files_Finenet/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files_Finenet2/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_855.csv'
    ]
    
    # Set your pLDDT threshold (90, 80, or any value you want)
    plddt_threshold = 90.0
    
    # Maximum library size (to prevent explosion of combinations)
    max_library_size = 10000
    
    # Minimum frequency threshold for including amino acids (0.1 = 10%)
    # Lower values = more amino acids included, larger library
    # Higher values = fewer amino acids, smaller but more focused library
    min_frequency_threshold = 0.07
    
    # Output file prefix
    output_prefix = 'mBG17_mmalign_library'
    
    # =============================================================================
    # ANALYSIS - NO NEED TO MODIFY BELOW THIS LINE
    # =============================================================================
    
    # Initialize generator
    generator = MMalignLibraryGenerator(plddt_threshold=plddt_threshold)
    
    # Load CSV files and process MMalign data
    generator.load_csv_files(csv_files)
    
    # Generate optimized combinatorial library based on amino acid frequencies
    bracket_notation, library_sequences = generator.generate_combinatorial_library(
        max_library_size=max_library_size,
        min_frequency_threshold=min_frequency_threshold
    )
    
    # Save results
    if library_sequences:
        generator.save_results(library_sequences, bracket_notation, output_prefix)
    
    # Print summary
    generator.print_summary(library_sequences, bracket_notation)


if __name__ == "__main__":
    main()
#%%