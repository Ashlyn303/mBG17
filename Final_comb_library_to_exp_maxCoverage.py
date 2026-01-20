#%%
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from itertools import product
import os
from typing import List, Dict, Tuple, Set
import matplotlib.pyplot as plt
import seaborn as sns

class SequenceLibraryGenerator:
    def __init__(self, plddt_threshold: float = 90.0):
        """
        Initialize the sequence library generator.
        
        Args:
            plddt_threshold: Minimum pLDDT score to consider a sequence high-confidence
        """
        self.plddt_threshold = plddt_threshold
        self.high_confidence_sequences = []
        self.position_frequencies = defaultdict(Counter)
        self.sequence_sources = {}  # Track which file each sequence came from
        
    def load_csv_files(self, file_paths: List[str]) -> None:
        """
        Load and process CSV files containing sequence and pLDDT data.
        
        Args:
            file_paths: List of paths to CSV files
        """
        print(f"Loading {len(file_paths)} CSV files...")
        
        for file_path in file_paths:
            if not os.path.exists(file_path):
                print(f"Warning: File {file_path} not found. Skipping...")
                continue
                
            try:
                df = pd.read_csv(file_path)
                print(f"Processing {file_path}: {len(df)} sequences")
                
                # Extract source type from filename (BB2 or BB3)
                filename = os.path.basename(file_path)
                source_type = "BB2" if "BB2" in filename else "BB3" if "BB3" in filename else "Unknown"
                
                # Try to identify sequence and pLDDT columns automatically
                seq_col = self._find_sequence_column(df)
                plddt_col = self._find_plddt_column(df)
                
                if seq_col is None or plddt_col is None:
                    print(f"Warning: Could not identify sequence or pLDDT column in {file_path}")
                    continue
                
                # Filter sequences with pLDDT above threshold
                high_conf_df = df[df[plddt_col] >= self.plddt_threshold]
                
                for _, row in high_conf_df.iterrows():
                    sequence = str(row[seq_col]).strip()
                    plddt = float(row[plddt_col])
                    
                    # Validate sequence length (should be 10 amino acids)
                    if len(sequence) == 10:
                        self.high_confidence_sequences.append((sequence, plddt))
                        self._update_position_frequencies(sequence)
                        # Track source for this sequence
                        if sequence not in self.sequence_sources:
                            self.sequence_sources[sequence] = []
                        self.sequence_sources[sequence].append(source_type)
                    else:
                        print(f"Warning: Sequence {sequence} has length {len(sequence)}, expected 10")
                
                print(f"Found {len(high_conf_df)} high-confidence sequences (pLDDT >= {self.plddt_threshold}) from {source_type}")
                
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
    
    def _find_sequence_column(self, df: pd.DataFrame) -> str:
        """Try to automatically identify the sequence column."""
        possible_names = ['sequence', 'seq', 'protein_sequence', 'aa_sequence', 'peptide']
        
        for col in df.columns:
            if col.lower() in possible_names:
                return col
        
        # If not found by name, look for column with string data that looks like sequences
        for col in df.columns:
            if df[col].dtype == 'object':
                sample_val = str(df[col].iloc[0]) if len(df) > 0 else ""
                if len(sample_val) >= 8 and sample_val.isalpha():
                    return col
        
        return None
    
    def _find_plddt_column(self, df: pd.DataFrame) -> str:
        """Try to automatically identify the pLDDT column."""
        possible_names = ['plddt', 'pLDDT', 'confidence', 'score']
        
        for col in df.columns:
            if any(name in col.lower() for name in possible_names):
                return col
        
        # Look for numeric columns that might be pLDDT scores
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                if df[col].max() <= 100 and df[col].min() >= 0:
                    return col
        
        return None
    
    def _update_position_frequencies(self, sequence: str) -> None:
        """Update amino acid frequency counts for each position."""
        for position, aa in enumerate(sequence):
            self.position_frequencies[position][aa] += 1
    
    def generate_combinatorial_library(self, max_library_size: int = 10000, min_frequency_threshold: float = 0.1, 
                                     optimize_coverage: bool = True) -> Tuple[str, List[str]]:
        """
        Generate a combinatorial library with options for frequency-based or coverage-optimized approaches.
        
        Args:
            max_library_size: Maximum allowed library size to prevent explosion
            min_frequency_threshold: Minimum frequency (0-1) for an amino acid to be included (frequency approach)
            optimize_coverage: If True, optimize for maximum coverage; if False, use frequency threshold
            
        Returns:
            Tuple of (bracket_notation, list_of_sequences)
        """
        if not self.high_confidence_sequences:
            print("No high-confidence sequences found. Cannot generate library.")
            return "", []
        
        # Get unique high-confidence sequences
        unique_sequences = list(set([seq for seq, _ in self.high_confidence_sequences]))
        total_sequences = len(self.high_confidence_sequences)
        print(f"Unique high-confidence sequences: {len(unique_sequences)}")
        print(f"Total high-confidence sequences: {total_sequences}")
        
        if optimize_coverage:
            print(f"\nGenerating COVERAGE-OPTIMIZED combinatorial library...")
            print(f"Target: Maximize coverage within {max_library_size} sequences")
            best_library_bracket, best_library_sequences = self._generate_coverage_optimized_library(max_library_size, unique_sequences)
        else:
            print(f"\nGenerating frequency-based combinatorial library...")
            print(f"Using frequency threshold: {min_frequency_threshold:.1%}")
            best_library_bracket, best_library_sequences = self._generate_frequency_based_library(max_library_size, min_frequency_threshold, unique_sequences)
        
        print(f"\n" + "="*50)
        print(f"COMBINATORIAL LIBRARY GENERATED")
        print(f"="*50)
        if optimize_coverage:
            print(f"Method: Coverage-optimized")
        else:
            print(f"Method: Frequency-based (threshold: {min_frequency_threshold:.1%})")
        print(f"Bracket notation: {best_library_bracket}")
        print(f"Library size: {len(best_library_sequences)} sequences")
        
        if unique_sequences:
            covered_sequences = sum(1 for seq in unique_sequences if seq in best_library_sequences)
            coverage = (covered_sequences / len(unique_sequences)) * 100
            print(f"Coverage: {covered_sequences}/{len(unique_sequences)} ({coverage:.1f}%)")
        
        return best_library_bracket, best_library_sequences
    
    def _generate_frequency_based_library(self, max_library_size: int, min_frequency_threshold: float, 
                                        unique_sequences: List[str]) -> Tuple[str, List[str]]:
        """Generate library using frequency threshold approach (original method)."""
        total_sequences = len(self.high_confidence_sequences)
        
        # Generate library using the specified frequency threshold
        position_variants = []
        total_combinations = 1
        
        for position in range(10):
            if position in self.position_frequencies:
                # Include amino acids above frequency threshold
                position_aas = []
                for aa, count in self.position_frequencies[position].most_common():
                    frequency = count / total_sequences
                    if frequency >= min_frequency_threshold:
                        position_aas.append(aa)
                    else:
                        break
                
                # Ensure at least 1 amino acid per position (the most frequent one)
                if not position_aas:
                    top_aa = self.position_frequencies[position].most_common(1)[0][0]
                    position_aas = [top_aa]
                
                position_variants.append(position_aas)
                total_combinations *= len(position_aas)
                
                print(f"  Position {position + 1}: {len(position_aas)} AAs - {position_aas} (freq ≥ {min_frequency_threshold:.1%})")
            else:
                # If no data for this position, use most common amino acid
                position_variants.append(['A'])
                print(f"  Position {position + 1}: No data, using [A]")
        
        print(f"  Total combinations: {total_combinations}")
        
        # Check if library size is reasonable
        if total_combinations > max_library_size:
            print(f"Library size ({total_combinations}) exceeds maximum ({max_library_size}). Using adaptive approach...")
            return self._generate_adaptive_library(max_library_size, unique_sequences)
        else:
            # Generate all combinations
            library_sequences = []
            for combination in product(*position_variants):
                library_sequences.append(''.join(combination))
            
            # Calculate coverage
            covered_sequences = sum(1 for seq in unique_sequences if seq in library_sequences)
            coverage_percentage = (covered_sequences / len(unique_sequences)) * 100
            
            print(f"  Coverage: {covered_sequences}/{len(unique_sequences)} ({coverage_percentage:.1f}%)")
            
            # Create bracket notation
            bracket_notation = ""
            for variants in position_variants:
                bracket_notation += "[" + "".join(variants) + "]"
            
            return bracket_notation, library_sequences
    
    def _generate_coverage_optimized_library(self, max_library_size: int, unique_sequences: List[str]) -> Tuple[str, List[str]]:
        """
        Generate library optimized for maximum coverage of unique high-confidence sequences.
        Uses a greedy approach to select amino acids that maximize coverage.
        """
        print("Using coverage optimization algorithm...")
        
        # Get all amino acids present at each position in high-confidence sequences
        position_aas_in_data = defaultdict(set)
        for seq in unique_sequences:
            for pos, aa in enumerate(seq):
                position_aas_in_data[pos].add(aa)
        
        print("Amino acids present in high-confidence sequences by position:")
        for pos in range(10):
            aas = sorted(list(position_aas_in_data[pos]))
            print(f"  Position {pos + 1}: {len(aas)} AAs - {aas}")
        
        # Try different combinations to maximize coverage within size limit
        best_coverage = 0
        best_position_variants = None
        best_bracket_notation = ""
        
        # Strategy 1: Include ALL amino acids found in high-confidence sequences
        print(f"\nStrategy 1: Include all amino acids from high-confidence sequences...")
        position_variants_all = []
        total_combinations_all = 1
        
        for position in range(10):
            if position in position_aas_in_data:
                aas = sorted(list(position_aas_in_data[position]))
                position_variants_all.append(aas)
                total_combinations_all *= len(aas)
            else:
                position_variants_all.append(['A'])
        
        print(f"  Total combinations with all AAs: {total_combinations_all}")
        
        if total_combinations_all <= max_library_size:
            # We can include all amino acids!
            library_sequences = []
            for combination in product(*position_variants_all):
                library_sequences.append(''.join(combination))
            
            coverage = sum(1 for seq in unique_sequences if seq in set(library_sequences))
            print(f"  Coverage with all AAs: {coverage}/{len(unique_sequences)} ({coverage/len(unique_sequences)*100:.1f}%)")
            
            best_coverage = coverage
            best_position_variants = position_variants_all
            
            # Create bracket notation
            bracket_notation = ""
            for variants in position_variants_all:
                bracket_notation += "[" + "".join(variants) + "]"
            best_bracket_notation = bracket_notation
            
        else:
            print(f"  Too many combinations ({total_combinations_all} > {max_library_size}), trying greedy optimization...")
            
            # Strategy 2: Greedy optimization - iteratively add amino acids that increase coverage most
            position_variants_greedy = [[] for _ in range(10)]
            
            # Start with most frequent amino acid at each position
            for position in range(10):
                if position in self.position_frequencies:
                    most_common_aa = self.position_frequencies[position].most_common(1)[0][0]
                    position_variants_greedy[position].append(most_common_aa)
                else:
                    position_variants_greedy[position].append('A')
            
            print(f"Starting with most frequent AAs: {[''.join(variants) for variants in position_variants_greedy]}")
            
            # Iteratively add amino acids that maximize coverage gain
            while True:
                best_gain = 0
                best_addition = None
                current_size = 1
                for variants in position_variants_greedy:
                    current_size *= len(variants)
                
                if current_size >= max_library_size:
                    break
                
                # Try adding each possible amino acid to each position
                for position in range(10):
                    if position not in position_aas_in_data:
                        continue
                    
                    for aa in position_aas_in_data[position]:
                        if aa in position_variants_greedy[position]:
                            continue  # Already included
                        
                        # Calculate what the new size would be
                        new_size = current_size * (len(position_variants_greedy[position]) + 1) // len(position_variants_greedy[position])
                        
                        if new_size > max_library_size:
                            continue  # Would exceed size limit
                        
                        # Test adding this amino acid
                        test_variants = [variants.copy() for variants in position_variants_greedy]
                        test_variants[position].append(aa)
                        
                        # Generate test library and calculate coverage
                        test_library = []
                        for combination in product(*test_variants):
                            test_library.append(''.join(combination))
                        
                        test_coverage = sum(1 for seq in unique_sequences if seq in set(test_library))
                        
                        # Calculate current coverage for comparison
                        current_library = []
                        for combination in product(*position_variants_greedy):
                            current_library.append(''.join(combination))
                        current_coverage = sum(1 for seq in unique_sequences if seq in set(current_library))
                        
                        gain = test_coverage - current_coverage
                        
                        if gain > best_gain:
                            best_gain = gain
                            best_addition = (position, aa)
                
                if best_gain > 0:
                    position, aa = best_addition
                    position_variants_greedy[position].append(aa)
                    print(f"  Added {aa} to position {position + 1}, coverage gain: +{best_gain}")
                else:
                    print("  No more beneficial additions found.")
                    break
            
            # Generate final library
            library_sequences = []
            for combination in product(*position_variants_greedy):
                library_sequences.append(''.join(combination))
            
            coverage = sum(1 for seq in unique_sequences if seq in set(library_sequences))
            print(f"  Final coverage: {coverage}/{len(unique_sequences)} ({coverage/len(unique_sequences)*100:.1f}%)")
            
            best_coverage = coverage
            best_position_variants = position_variants_greedy
            
            # Create bracket notation
            bracket_notation = ""
            for variants in position_variants_greedy:
                bracket_notation += "[" + "".join(variants) + "]"
            best_bracket_notation = bracket_notation
        
        # Final summary
        print(f"\nOptimized library design:")
        for i, variants in enumerate(best_position_variants):
            print(f"  Position {i + 1}: {len(variants)} AAs - {variants}")
        
        # Generate final library sequences
        final_library_sequences = []
        for combination in product(*best_position_variants):
            final_library_sequences.append(''.join(combination))
        
        print(f"  Total library size: {len(final_library_sequences)}")
        print(f"  Final coverage: {best_coverage}/{len(unique_sequences)} ({best_coverage/len(unique_sequences)*100:.1f}%)")
        
        return best_bracket_notation, final_library_sequences
    
    def _generate_adaptive_library(self, max_library_size: int, unique_sequences: List[str]) -> Tuple[str, List[str]]:
        """
        Generate library using adaptive approach when frequency-based approach fails.
        Intelligently selects different numbers of amino acids per position.
        """
        print("Using adaptive approach to maximize coverage within size constraints...")
        
        position_variants = []
        
        # For each position, find the optimal number of amino acids
        for position in range(10):
            if position not in self.position_frequencies:
                position_variants.append(['A'])
                continue
            
            # Try including 1-5 amino acids for this position
            best_n = 1
            aa_counts = self.position_frequencies[position].most_common()
            
            for n in range(1, min(6, len(aa_counts) + 1)):
                # Calculate what the total library size would be with n amino acids at this position
                temp_variants = position_variants + [[aa for aa, _ in aa_counts[:n]]]
                
                # Add remaining positions with at least 1 amino acid each
                for remaining_pos in range(position + 1, 10):
                    if remaining_pos in self.position_frequencies:
                        temp_variants.append([self.position_frequencies[remaining_pos].most_common(1)[0][0]])
                    else:
                        temp_variants.append(['A'])
                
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
            print(f"Position {position + 1}: {best_n} AAs - {selected_aas}")
        
        # Create bracket notation
        bracket_notation = ""
        for variants in position_variants:
            bracket_notation += "[" + "".join(variants) + "]"
        
        # Generate all sequences
        library_sequences = []
        for combination in product(*position_variants):
            library_sequences.append(''.join(combination))
        
        return bracket_notation, library_sequences

    def calculate_library_coverage(self, library_sequences: List[str]) -> Dict[str, float]:
        """
        Calculate how well the library covers the high-confidence sequences.
        
        Args:
            library_sequences: List of sequences in the combinatorial library
            
        Returns:
            Dictionary with coverage statistics
        """
        if not self.high_confidence_sequences:
            return {}
        
        library_set = set(library_sequences)
        high_conf_sequences = [seq for seq, _ in self.high_confidence_sequences]
        unique_high_conf = list(set(high_conf_sequences))
        
        # Direct matches
        direct_matches = sum(1 for seq in unique_high_conf if seq in library_set)
        
        # Calculate coverage statistics
        coverage_stats = {
            'total_high_confidence': len(high_conf_sequences),
            'unique_high_confidence': len(unique_high_conf),
            'direct_matches': direct_matches,
            'direct_coverage': direct_matches / len(unique_high_conf) * 100,
            'library_size': len(library_sequences),
        }
        
        return coverage_stats

    def plot_original_data_distribution(self, output_prefix: str = "sequence_library") -> None:
        """
        Create a standalone plot for the original unique high-confidence sequences 
        amino acid distribution.
        
        Args:
            output_prefix: Prefix for output files
        """
        if not self.high_confidence_sequences:
            print("No high-confidence sequences found. Cannot create original data plot.")
            return
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Get unique high-confidence sequences for original data analysis
        unique_high_conf_sequences = list(set([seq for seq, _ in self.high_confidence_sequences]))
        
        # Get all amino acid types present in the original data
        all_aa_types = set()
        for seq in unique_high_conf_sequences:
            all_aa_types.update(seq)
        all_aa_types = sorted(list(all_aa_types))
        
        # Create a prettier color scheme without red and with brighter colors
        # Custom bright colors excluding red tones
        pretty_colors = [
            '#1f77b4',  # bright blue
            '#2ca02c',  # bright green
            '#ff7f0e',  # bright orange
            '#9467bd',  # bright purple
            '#17becf',  # bright cyan
            '#bcbd22',  # bright olive
            '#e377c2',  # bright pink (magenta, not red)
            '#7f7f7f',  # bright gray
            '#8c564b',  # bright brown
            '#ffbb78',  # light orange
            '#98df8a',  # light green
            '#aec7e8',  # light blue
            '#c5b0d5',  # light purple
            '#c49c94',  # light brown
            '#f7b6d3',  # light pink
            '#c7c7c7',  # light gray
            '#dbdb8d',  # light olive
            '#9edae5',  # light cyan
            '#ffdd71',  # bright yellow
            '#87ceeb'   # sky blue
        ]
        
        # Assign colors to amino acids, cycling through the color list if needed
        aa_colors = {}
        for i, aa in enumerate(all_aa_types):
            aa_colors[aa] = pretty_colors[i % len(pretty_colors)]
        
        # Create figure for original data
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        
        # Calculate amino acid distribution for original data
        original_position_data = defaultdict(Counter)
        for seq in unique_high_conf_sequences:
            for pos, aa in enumerate(seq):
                original_position_data[pos][aa] += 1
        
        positions = list(range(1, 11))
        bottom_original = np.zeros(10)
        
        # Convert counts to percentages
        total_sequences = len(unique_high_conf_sequences)
        
        # Store bar objects for text placement
        bar_segments = {}
        
        for aa in all_aa_types:
            counts = [original_position_data[pos][aa] for pos in range(10)]
            percentages = [(count / total_sequences) * 100 for count in counts]  # Convert to percentage
            if sum(percentages) > 0:  # Only plot if amino acid appears in data
                bars = ax.bar(positions, percentages, bottom=bottom_original, label=aa, 
                             color=aa_colors[aa], alpha=0.8)
                bar_segments[aa] = (bars, bottom_original.copy(), percentages)
                bottom_original += percentages
        
        # Add amino acid labels on bars with black text and no background
        for aa, (bars, bottom_values, percentages) in bar_segments.items():
            for i, (bar, bottom_val, percentage) in enumerate(zip(bars, bottom_values, percentages)):
                if percentage > 0:  # Only add text if there's a segment
                    # Calculate center position of the segment
                    segment_center = bottom_val + percentage / 2
                    # Add text if segment is tall enough (reduced threshold for better coverage)
                    if percentage >= max(bottom_original) * 0.015:  # Show more labels
                        ax.text(bar.get_x() + bar.get_width()/2., segment_center, aa,
                               ha='center', va='center', fontweight='bold', 
                               fontsize=10, color='black')
        
        ax.set_xlabel('Position', fontsize=12)
        ax.set_ylabel('Percentage (%)', fontsize=12)
        ax.set_title(f'Original Data: Amino Acid Distribution Across Positions\n(Unique high-confidence sequences: {len(unique_high_conf_sequences)})', 
                    fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 100)  # Set y-axis limit to 0-100%
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(f"{output_prefix}_original_data_distribution.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_prefix}_original_data_distribution.pdf", bbox_inches='tight')
        print(f"Saved original data distribution plot to {output_prefix}_original_data_distribution.png and .pdf")
        
        plt.show()

    def plot_library_analysis(self, library_sequences: List[str], output_prefix: str = "sequence_library") -> None:
        """
        Create plots analyzing the combinatorial library sequences and their properties.
        
        Args:
            library_sequences: List of sequences in the combinatorial library
            output_prefix: Prefix for output files
        """
        if not library_sequences:
            print("No library sequences found. Cannot create plots.")
            return
        
        if not self.high_confidence_sequences:
            print("No high-confidence sequences found. Cannot create plots.")
            return
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Combinatorial Library Analysis (n={len(library_sequences)} sequences)', 
                     fontsize=16, fontweight='bold')
        
        # Get unique high-confidence sequences for comparison
        unique_high_conf_sequences = list(set([seq for seq, _ in self.high_confidence_sequences]))
        
        # Get all amino acid types present in the library
        all_aa_types = set()
        for seq in library_sequences:
            all_aa_types.update(seq)
        all_aa_types = sorted(list(all_aa_types))
        
        # Create the same prettier color scheme as original data plot
        pretty_colors = [
            '#1f77b4',  # bright blue
            '#2ca02c',  # bright green
            '#ff7f0e',  # bright orange
            '#9467bd',  # bright purple
            '#17becf',  # bright cyan
            '#bcbd22',  # bright olive
            '#e377c2',  # bright pink (magenta, not red)
            '#7f7f7f',  # bright gray
            '#8c564b',  # bright brown
            '#ffbb78',  # light orange
            '#98df8a',  # light green
            '#aec7e8',  # light blue
            '#c5b0d5',  # light purple
            '#c49c94',  # light brown
            '#f7b6d3',  # light pink
            '#c7c7c7',  # light gray
            '#dbdb8d',  # light olive
            '#9edae5',  # light cyan
            '#ffdd71',  # bright yellow
            '#87ceeb'   # sky blue
        ]
        
        # Assign colors to amino acids, cycling through the color list if needed
        aa_colors = {}
        for i, aa in enumerate(all_aa_types):
            aa_colors[aa] = pretty_colors[i % len(pretty_colors)]
        
        # 1. LIBRARY: Amino Acid Distribution for Library Sequences
        library_position_data = defaultdict(Counter)
        for seq in library_sequences:
            for pos, aa in enumerate(seq):
                library_position_data[pos][aa] += 1
        
        positions = list(range(1, 11))
        bottom_library = np.zeros(10)
        
        # Convert counts to percentages
        total_library_sequences = len(library_sequences)
        
        # Store bar objects for text placement
        bar_segments = {}
        
        for aa in all_aa_types:
            counts = [library_position_data[pos][aa] for pos in range(10)]
            percentages = [(count / total_library_sequences) * 100 for count in counts]  # Convert to percentage
            if sum(percentages) > 0:  # Only plot if amino acid appears in library
                bars = ax1.bar(positions, percentages, bottom=bottom_library, label=aa, 
                              color=aa_colors[aa], alpha=0.8)
                bar_segments[aa] = (bars, bottom_library.copy(), percentages)
                bottom_library += percentages
        
        # Add amino acid labels on bars with black text and no background
        for aa, (bars, bottom_values, percentages) in bar_segments.items():
            for i, (bar, bottom_val, percentage) in enumerate(zip(bars, bottom_values, percentages)):
                if percentage > 0:  # Only add text if there's a segment
                    # Calculate center position of the segment
                    segment_center = bottom_val + percentage / 2
                    # Add text if segment is tall enough (reduced threshold for better coverage)
                    if percentage >= max(bottom_library) * 0.015:  # Show more labels
                        ax1.text(bar.get_x() + bar.get_width()/2., segment_center, aa,
                                ha='center', va='center', fontweight='bold', 
                                fontsize=10, color='black')
        
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Percentage (%)')
        ax1.set_title(f'Library: AA Distribution Across Positions\n(Library sequences: {len(library_sequences)})')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 100)  # Set y-axis limit to 0-100%
        
        # Get data for remaining plots
        library_set = set(library_sequences)
        library_plddt_scores = []
        library_sources = []
        high_conf_dict = {seq: plddt for seq, plddt in self.high_confidence_sequences}
        
        for lib_seq in library_sequences:
            if lib_seq in high_conf_dict:
                library_plddt_scores.append(high_conf_dict[lib_seq])
                # Determine source for this sequence
                sources = self.sequence_sources.get(lib_seq, [])
                if 'BB2' in sources and 'BB3' in sources:
                    library_sources.append('Both')
                elif 'BB2' in sources:
                    library_sources.append('BB2')
                elif 'BB3' in sources:
                    library_sources.append('BB3')
                else:
                    library_sources.append('Unknown')
        
        # 2. BB2 vs BB3 Source Distribution for Library Sequences
        source_counts = Counter(library_sources)
        
        if source_counts and any(count > 0 for count in source_counts.values()):
            # Remove zero counts
            filtered_sources = {k: v for k, v in source_counts.items() if v > 0}
            
            labels = list(filtered_sources.keys())
            sizes = list(filtered_sources.values())
            colors_pie = ['lightcoral', 'lightblue', 'lightgreen', 'lightyellow'][:len(labels)]
            
            wedges, texts, autotexts = ax2.pie(sizes, labels=labels, colors=colors_pie, 
                                               autopct='%1.1f%%', startangle=90, 
                                               textprops={'fontsize': 10})
            ax2.set_title(f'Source Distribution in Library\n({sum(sizes)} sequences with known pLDDT)')
            
            # Add count information
            for i, (size, label) in enumerate(zip(sizes, labels)):
                if size > 0:
                    texts[i].set_text(f'{label}\n(n={size})')
        else:
            ax2.text(0.5, 0.5, f'Library sequences:\n{len(library_sequences)}\nWith known pLDDT: {len(library_plddt_scores)}', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
            ax2.set_title('Library Sequence Information')
        
        # 3. pLDDT Distribution for Library Sequences
        if library_plddt_scores:
            ax3.hist(library_plddt_scores, bins=20, alpha=0.7, color='green', edgecolor='black')
            ax3.set_xlabel('pLDDT Score')
            ax3.set_ylabel('Frequency')
            ax3.set_title(f'pLDDT Distribution in Library\n({len(library_plddt_scores)} sequences)')
            ax3.grid(True, alpha=0.3)
            
            # Add statistics
            if len(library_plddt_scores) > 0:
                mean_plddt = np.mean(library_plddt_scores)
                ax3.axvline(mean_plddt, color='red', linestyle='--', linewidth=2, 
                           label=f'Mean: {mean_plddt:.1f}')
                ax3.legend()
                
                # Add statistics text box
                stats_text = f'Count: {len(library_plddt_scores)}\nMean: {mean_plddt:.1f}\nStd: {np.std(library_plddt_scores):.1f}'
                ax3.text(0.02, 0.98, stats_text, transform=ax3.transAxes, fontsize=9,
                        verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        else:
            ax3.text(0.5, 0.5, f'No library sequences\nfound in high-confidence data\n\nLibrary size: {len(library_sequences)}', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=12,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="orange", alpha=0.7))
            ax3.set_title('pLDDT Distribution in Library')
        
        # 4. Library Coverage and Statistics
        coverage_stats = self.calculate_library_coverage(library_sequences)
        
        # Create comprehensive statistics visualization
        stats_labels = ['Total Library\nSequences', 'High-Conf\nSequences', 'Unique High-Conf\nSequences', 
                       'Library Matches\n(Coverage)']
        stats_values = [len(library_sequences), coverage_stats.get('total_high_confidence', 0), 
                       coverage_stats.get('unique_high_confidence', 0), coverage_stats.get('direct_matches', 0)]
        
        bars = ax4.bar(stats_labels, stats_values, color=['skyblue', 'orange', 'purple', 'green'], alpha=0.7)
        ax4.set_ylabel('Count')
        ax4.set_title('Library Statistics Summary')
        ax4.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, stats_values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{value}', ha='center', va='bottom', fontweight='bold')
        
        # Add coverage percentage text
        if coverage_stats:
            coverage_pct = coverage_stats.get('direct_coverage', 0)
            efficiency = (len(library_plddt_scores) / len(library_sequences)) * 100 if library_sequences else 0
            
            stats_text = f'Coverage: {coverage_pct:.1f}%\nEfficiency: {efficiency:.1f}%\n(sequences with known pLDDT)'
            ax4.text(0.02, 0.98, stats_text, transform=ax4.transAxes, fontsize=10,
                    verticalalignment='top', 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(f"{output_prefix}_library_analysis_plots.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_prefix}_library_analysis_plots.pdf", bbox_inches='tight')
        print(f"Saved library analysis plots to {output_prefix}_library_analysis_plots.png and .pdf")
        
        plt.show()

    def save_results(self, library_sequences: List[str], bracket_notation: str, output_prefix: str = "sequence_library") -> None:
        """
        Save the results to files.
        
        Args:
            library_sequences: List of sequences in the combinatorial library
            bracket_notation: Bracket notation for the library
            output_prefix: Prefix for output files
        """
        # Save high-confidence sequences with source information
        high_conf_data = []
        for seq, plddt in self.high_confidence_sequences:
            sources = self.sequence_sources.get(seq, [])
            source_str = ','.join(set(sources)) if sources else 'Unknown'
            high_conf_data.append({'sequence': seq, 'pLDDT': plddt, 'source': source_str})
        
        high_conf_df = pd.DataFrame(high_conf_data)
        high_conf_df.to_csv(f"{output_prefix}_high_confidence.csv", index=False)
        print(f"Saved high-confidence sequences to {output_prefix}_high_confidence.csv")
        
        # Save combinatorial library
        library_df = pd.DataFrame(library_sequences, columns=['sequence'])
        library_df.to_csv(f"{output_prefix}_combinatorial_library.csv", index=False)
        print(f"Saved combinatorial library to {output_prefix}_combinatorial_library.csv")
        
        # Save bracket notation
        with open(f"{output_prefix}_bracket_notation.txt", 'w') as f:
            f.write("Combinatorial Library Bracket Notation:\n")
            f.write(bracket_notation + "\n\n")
            f.write("Instructions:\n")
            f.write("Each bracket [] contains amino acids for that position (1-10).\n")
            f.write("To generate sequences, take one amino acid from each bracket.\n")
            f.write(f"Total possible sequences: {len(library_sequences)}\n")
            f.write(f"Example sequences:\n")
            for i, seq in enumerate(library_sequences[:5]):
                f.write(f"  {seq}\n")
            if len(library_sequences) > 5:
                f.write("  ...\n")
        
        print(f"Saved bracket notation to {output_prefix}_bracket_notation.txt")
        
        # Save position frequencies
        freq_data = []
        for position in range(10):
            for aa, count in self.position_frequencies[position].items():
                freq_data.append({
                    'position': position + 1,
                    'amino_acid': aa,
                    'count': count,
                    'frequency': count / len(self.high_confidence_sequences)
                })
        
        freq_df = pd.DataFrame(freq_data)
        freq_df.to_csv(f"{output_prefix}_position_frequencies.csv", index=False)
        print(f"Saved position frequencies to {output_prefix}_position_frequencies.csv")

    def print_summary(self, library_sequences: List[str], bracket_notation: str) -> None:
        """Print a summary of the analysis."""
        print("\n" + "="*60)
        print("SEQUENCE LIBRARY ANALYSIS SUMMARY")
        print("="*60)
        print(f"pLDDT Threshold: {self.plddt_threshold}")
        print(f"High-confidence sequences found: {len(self.high_confidence_sequences)}")
        
        if self.high_confidence_sequences:
            plddt_scores = [score for _, score in self.high_confidence_sequences]
            print(f"pLDDT range: {min(plddt_scores):.1f} - {max(plddt_scores):.1f}")
            print(f"Average pLDDT: {np.mean(plddt_scores):.1f}")
            
            # Print source distribution
            bb2_sequences = set()
            bb3_sequences = set()
            
            for seq, sources in self.sequence_sources.items():
                if 'BB2' in sources:
                    bb2_sequences.add(seq)
                if 'BB3' in sources:
                    bb3_sequences.add(seq)
            
            bb2_only = bb2_sequences - bb3_sequences
            bb3_only = bb3_sequences - bb2_sequences
            bb2_and_bb3 = bb2_sequences & bb3_sequences
            
            print(f"\nSource Distribution:")
            print(f"BB2 only: {len(bb2_only)} sequences")
            print(f"BB3 only: {len(bb3_only)} sequences")
            print(f"Both BB2 & BB3: {len(bb2_and_bb3)} sequences")
        
        if library_sequences:
            coverage_stats = self.calculate_library_coverage(library_sequences)
            print(f"\nCombinatorial Library:")
            print(f"Bracket notation: {bracket_notation}")
            print(f"Library size: {coverage_stats['library_size']}")
            print(f"Coverage: {coverage_stats['direct_matches']}/{coverage_stats['unique_high_confidence']} unique sequences ({coverage_stats['direct_coverage']:.1f}%)")
            print(f"Total high-confidence sequences: {coverage_stats['total_high_confidence']}")
            print(f"Unique high-confidence sequences: {coverage_stats['unique_high_confidence']}")
            
            # Show position breakdown
            print(f"\nPosition breakdown:")
            for i, char in enumerate(bracket_notation):
                if char == '[':
                    pos_start = i
                elif char == ']':
                    pos_content = bracket_notation[pos_start+1:i]
                    position_num = bracket_notation[:pos_start].count('[')
                    print(f"Position {position_num + 1}: {len(pos_content)} amino acids ({pos_content})")
            
            # Calculate total theoretical sequences
            total_combinations = 1
            for i, char in enumerate(bracket_notation):
                if char == '[':
                    pos_start = i
                elif char == ']':
                    pos_content = bracket_notation[pos_start+1:i]
                    total_combinations *= len(pos_content)
            
            print(f"\nTotal theoretical sequences: {total_combinations}")
            print(f"Actual sequences generated: {len(library_sequences)}")
            
            # Show example sequences
            print(f"\nExample sequences from library:")
            for i, seq in enumerate(library_sequences[:5]):
                print(f"  {seq}")
            if len(library_sequences) > 5:
                print(f"  ... and {len(library_sequences) - 5} more")


def main():
    # =============================================================================
    # CONFIGURATION - MODIFY THESE SETTINGS AS NEEDED
    # =============================================================================
    
    # Your CSV files
    # csv_files = [
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
    #     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet/BB3_finenet_combined_data_1330.csv',
    #     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet2/BB3_finenet2_combined_data_950.csv'
    # ]
    
    csv_files = [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
    ]
    
    # Set your pLDDT threshold (90, 80, or any value you want)
    plddt_threshold = 90.0
    
    # Maximum library size (to prevent explosion of combinations)
    max_library_size = 10000
    
    # Minimum frequency threshold for including amino acids (0.1 = 10%)
    # Lower values = more amino acids included, larger library
    # Higher values = fewer amino acids, smaller but more focused library
    min_frequency_threshold = 0.09
    
    # Output file prefix
    output_prefix = 'mBG17_sequence_library'
    
    # =============================================================================
    # ANALYSIS - NO NEED TO MODIFY BELOW THIS LINE
    # =============================================================================
    
    # Initialize generator
    generator = SequenceLibraryGenerator(plddt_threshold=plddt_threshold)
    
    # Load CSV files
    generator.load_csv_files(csv_files)
    
    # Generate optimized combinatorial library for maximum coverage
    bracket_notation, library_sequences = generator.generate_combinatorial_library(
        max_library_size=max_library_size,
        min_frequency_threshold=min_frequency_threshold,
        optimize_coverage=True  # Set to True for coverage optimization, False for frequency-based
    )
    
    # Create analysis plots - BOTH original data plot AND library analysis plots
    generator.plot_original_data_distribution(output_prefix)
    generator.plot_library_analysis(library_sequences, output_prefix)
    
    # Save results
    if library_sequences:
        generator.save_results(library_sequences, bracket_notation, output_prefix)
    
    # Print summary
    generator.print_summary(library_sequences, bracket_notation)


if __name__ == "__main__":
    main()
#%%