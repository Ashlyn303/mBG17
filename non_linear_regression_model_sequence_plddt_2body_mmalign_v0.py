# %%
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import re
from collections import Counter
import openpyxl
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION AND SETUP
# =============================================================================

# Matplotlib settings for high-quality plots
def setup_plotting():
    """Configure matplotlib for publication-quality plots"""
    size = 25
    plt.rc('axes', titlesize=size)
    plt.rc('axes', labelsize=size)
    plt.rc('xtick', labelsize=size)
    plt.rc('ytick', labelsize=size)
    plt.rc('legend', fontsize=size)
    plt.rc('figure', titlesize=size)
    plt.rc('xtick.major', width=3)
    plt.rc('ytick.major', width=3)
    plt.rc('xtick.major', size=8)
    plt.rc('ytick.major', size=8)
    plt.rc('xtick.minor', width=1.5)
    plt.rc('ytick.minor', width=1.5)
    plt.rc('xtick.minor', size=4)
    plt.rc('ytick.minor', size=4)
    mpl.rcParams['axes.linewidth'] = 2
    mpl.rcParams['lines.linewidth'] = 3
    mpl.rcParams['lines.markersize'] = 10

# Data paths and configuration

# CSV_FILES = [
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-1/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-2/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-4/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv",
#         "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-5/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv"
#     ]
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB8/linear_regression_analysis'

CSV_FILES = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_760/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_761-11020/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv'
    ]

# CSV_FILES = [
#         '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
#         '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_760/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
#     ]

# CSV_FILES = [
#         '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
#         '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_760/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
#         '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_761-11020/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv'
#     ]
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/linear_regression_analysis'

MIN_AA_THRESHOLD = 50  # Minimum amino acid observations per position
AA_LIST = list('ACDEFGHIKLMNPQRSTVWY-')  # Include gap character

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def parse_alignment(alignment_str):
    """Parse alignment string in format ('seq1', 'match', 'seq2')"""
    pattern = r"\('.*?', '.*?', '(.*?)'\)"
    match = re.search(pattern, alignment_str)
    return match.group(1) if match else None

def process_aligned_sequence(sequence):
    """Process aligned sequence while preserving gaps for positional information"""
    if pd.isna(sequence):
        return None
    sequence = str(sequence).strip()
    return sequence if sequence else None

def parse_plddt_value(plddt_str):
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

# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

class ProteinDataLoader:
    """Handle loading and preprocessing of protein sequence data"""
    
    def __init__(self, csv_files):
        self.csv_files = csv_files
        self.data = None
        self.sequences = None
        self.plddt_values = None
        
    def load_data(self):
        """Load and combine data from multiple CSV files"""
        combined_data = []
        file_info = []
        
        print("Loading CSV files with alignment data...")
        for file_path in self.csv_files:
            try:
                df = pd.read_csv(file_path)
                print(f"Loaded {os.path.basename(file_path)}: {len(df)} rows")
                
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
        
        self.data = pd.concat(combined_data, ignore_index=True)
        print(f"\nCombined dataset: {len(self.data)} total rows from {len(combined_data)} files")
        
        for file_path, row_count in file_info:
            print(f"  {os.path.basename(file_path)}: {row_count} rows")
        
        return self.data
    
    def _find_plddt_column(self, df):
        """Find pLDDT column in dataframe"""
        for col in df.columns:
            if 'plddt' in col.lower() or 'pLDDT' in col:
                return col
        return None
    
    def process_sequences(self):
        """Process sequences and extract pLDDT values"""
        sequences = []
        plddt_values = []
        alignment_examples = []
        
        print("\nProcessing sequences with alignment data...")
        
        for idx, row in self.data.iterrows():
            alignment_str = row['Final_Structural_Alignment']
            plddt_col = row['pLDDT_column_name']
            plddt_val = row[plddt_col]
            
            if pd.isna(alignment_str):
                continue
            
            parsed_plddt = parse_plddt_value(plddt_val)
            if parsed_plddt is None:
                continue
            
            aligned_seq = parse_alignment(alignment_str)
            if aligned_seq is None:
                orig_seq = row.get('Original seq.', None)
                if pd.notna(orig_seq):
                    aligned_seq = str(orig_seq).strip()
            
            if aligned_seq:
                if len(alignment_examples) < 5:
                    orig_seq = row.get('Original seq.', 'N/A')
                    alignment_examples.append({
                        'index': idx,
                        'original': str(orig_seq) if pd.notna(orig_seq) else 'N/A',
                        'alignment_full': alignment_str,
                        'aligned_seq': aligned_seq,
                        'plddt': parsed_plddt
                    })
                
                processed_seq = process_aligned_sequence(aligned_seq)
                if processed_seq and len(processed_seq) > 0:
                    sequences.append(processed_seq)
                    plddt_values.append(parsed_plddt)
        
        self.sequences = np.array(sequences)
        self.plddt_values = np.array(plddt_values)
        
        print(f"Processed sequences: {len(self.sequences)} valid sequence-pLDDT pairs")
        self._print_alignment_examples(alignment_examples)
        
        return self.sequences, self.plddt_values
    
    def _print_alignment_examples(self, examples):
        """Print alignment examples for verification"""
        print(f"\n{'='*80}")
        print(" ALIGNMENT EXAMPLES ".center(80, "="))
        print(f"{'='*80}")
        for i, example in enumerate(examples):
            print(f"\nExample {i+1} (Row {example['index']}):")
            print(f"Original sequence:  {example['original']}")
            print(f"Full alignment:     {example['alignment_full']}")
            print(f"Aligned sequence:   {example['aligned_seq']}")
            print(f"Processed sequence: {process_aligned_sequence(example['aligned_seq'])}")
            print(f"pLDDT (avg):        {example['plddt']:.2f}")
            print("-" * 60)

# =============================================================================
# SEQUENCE ANALYSIS
# =============================================================================

class SequenceAnalyzer:
    """Analyze sequence properties and prepare for modeling"""
    
    def __init__(self, sequences, plddt_values):
        self.sequences = sequences
        self.plddt_values = plddt_values
        self.sequence_length = None
        self.valid_positions = None
        self.position_aa_counts = {}
        self.position_gap_counts = {}
        
    def analyze_sequence_lengths(self):
        """Analyze and standardize sequence lengths"""
        seq_lengths = [len(seq) for seq in self.sequences]
        length_counts = Counter(seq_lengths)
        
        print(f"\n{'='*80}")
        print(" SEQUENCE LENGTH ANALYSIS ".center(80, "="))
        print(f"{'='*80}")
        
        print(f"Sequence length distribution:")
        for length, count in sorted(length_counts.items()):
            percentage = (count / len(self.sequences)) * 100
            print(f"  Length {length}: {count} sequences ({percentage:.1f}%)")
        
        max_length = max(seq_lengths)
        min_length = min(seq_lengths)
        mean_length = np.mean(seq_lengths)
        
        print(f"\nLength statistics:")
        print(f"  Mean: {mean_length:.2f} amino acids")
        print(f"  Range: {min_length} to {max_length} amino acids")
        print(f"  Standard deviation: {np.std(seq_lengths):.2f}")
        
        # Pad sequences to uniform length
        print(f"\nPadding sequences to uniform length of {max_length}...")
        padded_sequences = []
        for seq in self.sequences:
            if len(seq) < max_length:
                padded_seq = seq + '-' * (max_length - len(seq))
                padded_sequences.append(padded_seq)
            else:
                padded_sequences.append(seq)
        
        self.sequences = np.array(padded_sequences)
        self.sequence_length = max_length
        
        return self.sequences
    
    def analyze_position_content(self):
        """Analyze amino acid content at each position"""
        print(f"\n{'='*80}")
        print(" POSITION-WISE AMINO ACID ANALYSIS ".center(80, "="))
        print(f"{'='*80}")
        
        total_sequences = len(self.sequences)
        
        for pos in range(self.sequence_length):
            aa_counter = Counter()
            gap_count = 0
            
            for seq in self.sequences:
                char = seq[pos]
                if char == '-':
                    gap_count += 1
                else:
                    aa_counter[char] += 1
            
            self.position_aa_counts[pos] = aa_counter
            self.position_gap_counts[pos] = gap_count
        
        # Print detailed analysis
        print(f"Position analysis (Total sequences: {total_sequences}):")
        print(f"{'Pos':>3} | {'Gap%':>5} | {'AA count':>8} | {'Most common AA':>15} | {'AA diversity':>12}")
        print("-" * 65)
        
        positions_to_exclude = []
        
        for pos in range(self.sequence_length):
            gap_count = self.position_gap_counts[pos]
            aa_counts = self.position_aa_counts[pos]
            total_aa_count = sum(aa_counts.values())
            gap_percentage = (gap_count / total_sequences) * 100
            
            if aa_counts:
                most_common_aa, most_common_count = aa_counts.most_common(1)[0]
                aa_diversity = len(aa_counts)
                most_common_info = f"{most_common_aa}({most_common_count})"
            else:
                most_common_info = "None"
                aa_diversity = 0
            
            exclude_reason = ""
            if total_aa_count < MIN_AA_THRESHOLD:
                positions_to_exclude.append(pos)
                exclude_reason = " [EXCLUDE: low AA count]"
            elif gap_percentage > 90:
                positions_to_exclude.append(pos)
                exclude_reason = " [EXCLUDE: >90% gaps]"
            
            print(f"{pos+1:3d} | {gap_percentage:5.1f} | {total_aa_count:8d} | {most_common_info:>15} | {aa_diversity:12d}{exclude_reason}")
        
        self.valid_positions = [pos for pos in range(self.sequence_length) if pos not in positions_to_exclude]
        
        print(f"\nPositions to include in modeling: {len(self.valid_positions)} out of {self.sequence_length}")
    
        # Add this line in analyze_position_content method before the return
        self.create_sequence_logos()

        return self.valid_positions    
    
    def validate_sequences(self):
        """Validate amino acid content"""
        valid_aa_set = set(AA_LIST)
        valid_seq_indices = []
        
        for i, seq in enumerate(self.sequences):
            if all(aa in valid_aa_set for aa in seq):
                valid_seq_indices.append(i)
            else:
                invalid_aas = set(seq) - valid_aa_set
                print(f"Invalid characters found in sequence {i}: {invalid_aas}")
        
        if len(valid_seq_indices) < len(self.sequences):
            print(f"Filtering out {len(self.sequences) - len(valid_seq_indices)} sequences with invalid characters")
            self.sequences = self.sequences[valid_seq_indices]
            self.plddt_values = self.plddt_values[valid_seq_indices]
        
        print(f"Final dataset: {len(self.sequences)} sequences of length {self.sequence_length}")
        
        return self.sequences, self.plddt_values
    
    def create_sequence_logos(self):
        """Create sequence logo plots for high vs low pLDDT sequences"""
        print(f"\n{'='*80}")
        print(" SEQUENCE LOGO ANALYSIS ".center(80, "="))
        print(f"{'='*80}")
        
        # Separate sequences by pLDDT thresholds
        high_plddt_indices = self.plddt_values >= 75
        low_plddt_indices = self.plddt_values <= 50
        
        high_plddt_sequences = self.sequences[high_plddt_indices]
        low_plddt_sequences = self.sequences[low_plddt_indices]
        
        print(f"High confidence sequences (pLDDT ≥ 75): {len(high_plddt_sequences)}")
        print(f"Low confidence sequences (pLDDT ≤ 50): {len(low_plddt_sequences)}")
        
        if len(high_plddt_sequences) == 0 or len(low_plddt_sequences) == 0:
            print("Insufficient sequences for logo comparison - skipping sequence logos")
            return
    
        # Create position frequency matrices for valid positions only
        def create_frequency_matrix(sequences, valid_positions):
            """Create frequency matrix for sequence logo"""
            matrix = {}
            
            for pos in valid_positions:
                aa_counts = Counter()
                total_seqs = 0
                
                for seq in sequences:
                    if pos < len(seq):
                        aa = seq[pos]
                        if aa != '-':  # Skip gaps
                            aa_counts[aa] += 1
                            total_seqs += 1
                
                # Convert to frequencies
                if total_seqs > 0:
                    matrix[pos] = {aa: count/total_seqs for aa, count in aa_counts.items()}
                else:
                    matrix[pos] = {}
            
            return matrix
        
        # Create frequency matrices
        high_freq_matrix = create_frequency_matrix(high_plddt_sequences, self.valid_positions)
        low_freq_matrix = create_frequency_matrix(low_plddt_sequences, self.valid_positions)
        
        # Create sequence logo plots
        fig, axes = plt.subplots(2, 1, figsize=(20, 12))
        
        # Plot high pLDDT logo
        self._plot_sequence_logo(high_freq_matrix, axes[0], 'High Confidence (pLDDT ≥ 75)', 'blue')
        
        # Plot low pLDDT logo
        self._plot_sequence_logo(low_freq_matrix, axes[1], 'Low Confidence (pLDDT ≤ 50)', 'red')
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/sequence_logos_plddt_comparison.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print amino acid preferences comparison
        print(f"\nAmino acid preference comparison:")
        print(f"{'Position':<8} {'High pLDDT Top AA':<18} {'Low pLDDT Top AA':<18} {'Difference':<10}")
        print("-" * 65)
        
        for pos in self.valid_positions[:10]:  # Show first 10 positions
            high_top = max(high_freq_matrix.get(pos, {}).items(), key=lambda x: x[1], default=('', 0))
            low_top = max(low_freq_matrix.get(pos, {}).items(), key=lambda x: x[1], default=('', 0))
            
            difference = "Same" if high_top[0] == low_top[0] else "Different"
            
            print(f"Pos {pos+1:<4} {high_top[0]+'('+str(round(high_top[1]*100,1))+'%)':<18} "
                f"{low_top[0]+'('+str(round(low_top[1]*100,1))+'%)':<18} {difference:<10}")

    def _plot_sequence_logo(self, freq_matrix, ax, title, color):
        """Plot sequence logo for given frequency matrix"""
        import numpy as np
        
        positions = sorted(freq_matrix.keys())
        
        # Create stacked bar chart resembling sequence logo
        bottom = np.zeros(len(positions))
        
        # Get all unique amino acids
        all_aas = set()
        for pos_freqs in freq_matrix.values():
            all_aas.update(pos_freqs.keys())
        all_aas = sorted(list(all_aas))
        
        # Color map for amino acids
        aa_colors = {
            # Hydrophobic
            'A': '#1f77b4', 'V': '#1f77b4', 'L': '#1f77b4', 'I': '#1f77b4', 'M': '#1f77b4',
            # Aromatic
            'F': '#ff7f0e', 'W': '#ff7f0e', 'Y': '#ff7f0e',
            # Polar
            'S': '#2ca02c', 'T': '#2ca02c', 'N': '#2ca02c', 'Q': '#2ca02c', 'C': '#2ca02c',
            # Positive
            'K': '#d62728', 'R': '#d62728', 'H': '#d62728',
            # Negative
            'D': '#9467bd', 'E': '#9467bd',
            # Special
            'G': '#8c564b', 'P': '#8c564b'
        }
        
        # # Plot each amino acid as stacked bars
        # for aa in all_aas:
        #     heights = []
        #     for pos in positions:
        #         freq = freq_matrix[pos].get(aa, 0)
        #         heights.append(freq)
            
        #     ax.bar(range(len(positions)), heights, bottom=bottom, 
        #         label=aa, color=aa_colors.get(aa, 'gray'), alpha=0.5, width=0.8)
        #     bottom += np.array(heights)
        
        threshold = 0.1  # minimum frequency to show label

        for aa in all_aas:
            heights = []
            for pos in positions:
                freq = freq_matrix[pos].get(aa, 0)
                heights.append(freq)
            
            bars = ax.bar(
                range(len(positions)), heights, bottom=bottom,
                color=aa_colors.get(aa, 'gray'), alpha=0.5, width=0.8
            )

            # Add text label if the bar segment is big enough
            for i, (bar, h) in enumerate(zip(bars, heights)):
                if h > threshold:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,   # center of bar
                        bottom[i] + h / 2,                   # middle of the segment
                        aa, ha='center', va='center', fontsize=25, color='black'
                    )

            bottom += np.array(heights)

        
        # Customize plot
        ax.set_xlabel('Position')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{title} - Sequence Logo')
        ax.set_xticks(range(len(positions)))
        ax.set_xticklabels([str(pos+1) for pos in positions])
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        # Add legend (only for first 10 most common amino acids to avoid clutter)
        if len(all_aas) <= 10:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        return ax

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

class FeatureEncoder:
    """Handle feature encoding with custom reference sequence"""
    
    def __init__(self, sequences, valid_positions, reference_sequence=None):
        self.sequences = sequences
        self.valid_positions = valid_positions
        self.reference_sequence = reference_sequence
        self.position_encoders = []
        self.pair_encoders = []
        self.scaler = StandardScaler()
        self.feature_names = []
    
    def encode_features(self):
        """Encode sequences with custom reference"""
        print("Encoding sequences with custom reference...")
        
        if self.reference_sequence:
            print(f"Using custom reference: {self.reference_sequence}")
            print(f"Reference length: {len(self.reference_sequence)}")
            print(f"Valid positions: {len(self.valid_positions)}")
        
        # Individual position encoding
        encoded_positions = []
        feature_names_individual = []
        
        for idx, pos in enumerate(self.valid_positions):
            seq_chars = [seq[pos] for seq in self.sequences]
            
            # Get all unique amino acids at this position (excluding gaps)
            unique_aas = sorted(set(char for char in seq_chars if char != '-'))
            
            # Determine reference AA for this position
            if self.reference_sequence and pos < len(self.reference_sequence):
                ref_aa = self.reference_sequence[pos]
                # Make sure reference is in the category list
                if ref_aa not in unique_aas:
                    unique_aas.append(ref_aa)
                    unique_aas = sorted(unique_aas)
            else:
                # If position is beyond reference, use first AA alphabetically
                ref_aa = unique_aas[0] if unique_aas else 'A'
            
            print(f"Position {pos+1}: Reference AA = {ref_aa}, Categories = {unique_aas[:5]}...")
            
            # Create encoder with reference as the dropped category
            # We need to ensure ref_aa is first in the categories list
            if ref_aa in unique_aas:
                unique_aas.remove(ref_aa)
            categories_ordered = [ref_aa] + unique_aas
            
            pos_encoder = OneHotEncoder(
                sparse_output=False, 
                drop='first',  # This will drop ref_aa
                categories=[categories_ordered]
            )
            
            # Fit the encoder
            pos_encoder.fit([[char] for char in categories_ordered])
            
            # Transform sequences, handling gaps
            encoded_list = []
            for char in seq_chars:
                if char == '-':
                    # Encode gaps as all zeros (neutral)
                    zero_vec = np.zeros(len(categories_ordered) - 1)
                    encoded_list.append(zero_vec)
                elif char in categories_ordered:
                    encoded = pos_encoder.transform([[char]])
                    encoded_list.append(encoded[0])
                else:
                    # Handle unexpected characters
                    zero_vec = np.zeros(len(categories_ordered) - 1)
                    encoded_list.append(zero_vec)
            
            encoded = np.array(encoded_list)
            encoded_positions.append(encoded)
            self.position_encoders.append(pos_encoder)
            
            # Create feature names
            for aa in unique_aas:  # These are the non-reference AAs
                feature_names_individual.append(f'pos{pos+1}_{aa}')
        
        # Consecutive pair encoding (keep your original code)
        encoded_pairs = []
        feature_names_pairs = []
        
        for i in range(len(self.valid_positions) - 1):
            pos1 = self.valid_positions[i]
            pos2 = self.valid_positions[i + 1]
            seq_pairs = [self.sequences[j][pos1:pos2+1] for j in range(len(self.sequences))]
            
            # Filter out pairs with gaps
            valid_pairs = [p for p in seq_pairs if '-' not in p]
            if len(valid_pairs) < 10:  # Skip if too few valid pairs
                continue
            
            pair_encoder = OneHotEncoder(sparse_output=False, drop='first')
            
            # Encode all sequences (gaps become zeros)
            encoded_list = []
            for pair in seq_pairs:
                if '-' in pair:
                    # Need to fit encoder first to know size
                    if not hasattr(pair_encoder, 'categories_'):
                        pair_encoder.fit([[p] for p in valid_pairs])
                    zero_vec = np.zeros(len(pair_encoder.categories_[0]) - 1)
                    encoded_list.append(zero_vec)
                else:
                    if not hasattr(pair_encoder, 'categories_'):
                        pair_encoder.fit([[p] for p in valid_pairs])
                    encoded = pair_encoder.transform([[pair]])
                    encoded_list.append(encoded[0])
            
            encoded = np.array(encoded_list)
            encoded_pairs.append(encoded)
            self.pair_encoders.append(pair_encoder)
            
            # Create feature names
            if hasattr(pair_encoder, 'categories_'):
                categories = pair_encoder.categories_[0]
                used_categories = categories[1:]
                for pair in used_categories:
                    feature_names_pairs.append(f'pos{pos1+1}{pos2+1}_{pair}')
        
        # Combine features
        X_individual = np.hstack(encoded_positions) if encoded_positions else np.empty((len(self.sequences), 0))
        X_pairs = np.hstack(encoded_pairs) if encoded_pairs else np.empty((len(self.sequences), 0))
        X = np.hstack([X_individual, X_pairs]) if X_pairs.size > 0 else X_individual
        
        self.feature_names = feature_names_individual + feature_names_pairs
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"\nFeature encoding complete:")
        print(f"  Individual position features: {len(feature_names_individual)}")
        print(f"  Consecutive pair features: {len(feature_names_pairs)}")
        print(f"  Total features: {len(self.feature_names)}")
        
        return X_scaled

# =============================================================================
# ENHANCED MODEL TRAINING AND EVALUATION
# =============================================================================
# Add these imports at the top of your script (after existing imports)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV
import time

# =============================================================================
# ENHANCED MODEL TRAINER WITH MULTIPLE ALGORITHMS
# =============================================================================

class EnhancedModelTrainer:
    """Enhanced model trainer supporting multiple algorithms"""
    
    def __init__(self, X, y, feature_names):
        self.X = X
        self.y = y
        self.feature_names = feature_names
        self.best_model = None
        self.best_name = ""
        self.model_results = {}
        self.feature_selector = None
        
    def train_validation_test_split(self, test_size=0.2, val_size=0.2, random_state=42):
        """Create train/validation/test split with stratification"""
        print(f"\n{'='*80}")
        print(" TRAIN-VALIDATION-TEST SPLIT ".center(80, "="))
        print(f"{'='*80}")
        
        # Stratified sampling based on pLDDT quartiles
        plddt_quartiles = np.percentile(self.y, [25, 50, 75])
        stratify_labels = np.digitize(self.y, plddt_quartiles)
        
        # First split: separate test set
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_labels
        )
        
        # Second split: separate train and validation
        temp_quartiles = np.percentile(y_temp, [25, 50, 75])
        temp_stratify = np.digitize(y_temp, temp_quartiles)
        adjusted_val_size = val_size / (1 - test_size)
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp,
            test_size=adjusted_val_size,
            random_state=random_state,
            stratify=temp_stratify
        )
        
        print(f"Dataset split:")
        print(f"  Total samples: {len(self.X)}")
        print(f"  Training samples: {len(self.X_train)} ({len(self.X_train)/len(self.X)*100:.1f}%)")
        print(f"  Validation samples: {len(self.X_val)} ({len(self.X_val)/len(self.X)*100:.1f}%)")
        print(f"  Testing samples: {len(self.X_test)} ({len(self.X_test)/len(self.X)*100:.1f}%)")
        
        print(f"\npLDDT distribution:")
        print(f"  Training:   mean={np.mean(self.y_train):.2f}, std={np.std(self.y_train):.2f}")
        print(f"  Validation: mean={np.mean(self.y_val):.2f}, std={np.std(self.y_val):.2f}")
        print(f"  Test:       mean={np.mean(self.y_test):.2f}, std={np.std(self.y_test):.2f}")
    
    def feature_selection(self, k=200):
        """Apply feature selection using SelectKBest"""
        print(f"\n{'='*80}")
        print(" FEATURE SELECTION ".center(80, "="))
        print(f"{'='*80}")
        
        original_features = self.X_train.shape[1]
        k = min(k, original_features)
        
        selector = SelectKBest(score_func=f_regression, k=k)
        self.X_train_selected = selector.fit_transform(self.X_train, self.y_train)
        self.X_val_selected = selector.transform(self.X_val)
        self.X_test_selected = selector.transform(self.X_test)
        
        selected_features = selector.get_support()
        selected_feature_names = [self.feature_names[i] for i in range(len(selected_features)) if selected_features[i]]
        
        print(f"SelectKBest feature selection:")
        print(f"  Original features: {original_features}")
        print(f"  Selected features: {k}")
        print(f"  Top 10 feature names: {selected_feature_names[:10]}")
        
        self.feature_selector = selector
        self.selected_feature_names = selected_feature_names
        
        return self.X_train_selected, self.X_val_selected, self.X_test_selected
    
    def train_all_models(self, use_grid_search=False):
        """Train multiple models and compare performance"""
        print(f"\n{'='*80}")
        print(" TRAINING MULTIPLE MODELS ".center(80, "="))
        print(f"{'='*80}")
        
        models_to_train = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ),
            'Neural Network': MLPRegressor(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42
            )
        }
        
        # Optionally use grid search for hyperparameter tuning
        if use_grid_search:
            print("\nUsing GridSearchCV for hyperparameter tuning (this may take a while)...")
            models_to_train = self._get_grid_search_models()
        
        best_val_r2 = -np.inf
        
        for model_name, model in models_to_train.items():
            print(f"\n--- Training {model_name} ---")
            start_time = time.time()
            
            # Train model
            model.fit(self.X_train_selected, self.y_train)
            
            training_time = time.time() - start_time
            print(f"Training time: {training_time:.2f} seconds")
            
            # Make predictions
            y_train_pred = model.predict(self.X_train_selected)
            y_val_pred = model.predict(self.X_val_selected)
            y_test_pred = model.predict(self.X_test_selected)
            
            # Calculate metrics
            train_r2 = r2_score(self.y_train, y_train_pred)
            val_r2 = r2_score(self.y_val, y_val_pred)
            test_r2 = r2_score(self.y_test, y_test_pred)
            
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
            val_rmse = np.sqrt(mean_squared_error(self.y_val, y_val_pred))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            
            # Store results
            self.model_results[model_name] = {
                'model': model,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'training_time': training_time,
                'train_predictions': y_train_pred,
                'val_predictions': y_val_pred,
                'test_predictions': y_test_pred
            }
            
            # Display results
            print(f"{model_name} Performance:")
            print(f"  Training R²:   {train_r2:.4f}")
            print(f"  Validation R²: {val_r2:.4f}")
            print(f"  Test R²:       {test_r2:.4f}")
            print(f"  Test RMSE:     {test_rmse:.4f}")
            print(f"  Test MAE:      {test_mae:.4f}")
            
            # Track best model based on validation performance
            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                self.best_model = model
                self.best_name = model_name
        
        print(f"\n{'='*60}")
        print(f"Best Model: {self.best_name} (Validation R² = {best_val_r2:.4f})")
        print(f"{'='*60}")
        
        return self.best_model
    
    def _get_grid_search_models(self):
        """Get models with grid search for hyperparameter tuning"""
        models = {}
        
        # Random Forest with grid search
        rf_params = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        }
        models['Random Forest (GridSearch)'] = GridSearchCV(
            RandomForestRegressor(random_state=42, n_jobs=-1),
            rf_params,
            cv=3,
            scoring='r2',
            n_jobs=-1
        )
        
        # Gradient Boosting with grid search
        gb_params = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }
        models['Gradient Boosting (GridSearch)'] = GridSearchCV(
            GradientBoostingRegressor(random_state=42),
            gb_params,
            cv=3,
            scoring='r2',
            n_jobs=-1
        )
        
        return models
    
    def analyze_plddt_range_performance(self):
        """Analyze model performance across different pLDDT ranges"""
        print(f"\n{'='*80}")
        print(" PERFORMANCE BY pLDDT RANGE ".center(80, "="))
        print(f"{'='*80}")
        
        # Define pLDDT bins
        bins = [0, 50, 60, 70, 80, 100]
        bin_labels = ['<50', '50-60', '60-70', '70-80', '80+']
        
        results_by_model = {}
        
        for model_name, results in self.model_results.items():
            y_test_pred = results['test_predictions']
            
            # Bin the test data
            test_bins = np.digitize(self.y_test, bins) - 1
            
            bin_performance = {}
            for i, label in enumerate(bin_labels):
                mask = test_bins == i
                if np.sum(mask) > 0:
                    y_true_bin = self.y_test[mask]
                    y_pred_bin = y_test_pred[mask]
                    
                    r2_bin = r2_score(y_true_bin, y_pred_bin)
                    rmse_bin = np.sqrt(mean_squared_error(y_true_bin, y_pred_bin))
                    count = np.sum(mask)
                    
                    bin_performance[label] = {
                        'r2': r2_bin,
                        'rmse': rmse_bin,
                        'count': count
                    }
            
            results_by_model[model_name] = bin_performance
        
        # Display results
        print(f"\n{'Model':<25} {'Range':<10} {'Count':<8} {'R²':<8} {'RMSE':<8}")
        print("-" * 70)
        
        for model_name in self.model_results.keys():
            for i, label in enumerate(bin_labels):
                if label in results_by_model[model_name]:
                    perf = results_by_model[model_name][label]
                    model_display = model_name if i == 0 else ""
                    print(f"{model_display:<25} {label:<10} {perf['count']:<8} "
                          f"{perf['r2']:>7.3f} {perf['rmse']:>7.2f}")
            print("-" * 70)
        
        return results_by_model
    
    def evaluate_performance(self):
        """Final comprehensive performance evaluation"""
        print(f"\n{'='*80}")
        print(" FINAL PERFORMANCE COMPARISON ".center(80, "="))
        print(f"{'='*80}")
        
        # Create comparison table
        print(f"\n{'Model':<25} {'Train R²':<10} {'Val R²':<10} {'Test R²':<10} {'Test RMSE':<12} {'Test MAE':<12}")
        print("-" * 90)
        
        for model_name, results in self.model_results.items():
            print(f"{model_name:<25} {results['train_r2']:<10.4f} {results['val_r2']:<10.4f} "
                  f"{results['test_r2']:<10.4f} {results['test_rmse']:<12.4f} {results['test_mae']:<12.4f}")
        
        # Return best model metrics
        best_results = self.model_results[self.best_name]
        
        return {
            'best_model_name': self.best_name,
            'train_r2': best_results['train_r2'],
            'val_r2': best_results['val_r2'],
            'test_r2': best_results['test_r2'],
            'test_rmse': best_results['test_rmse'],
            'test_mae': best_results['test_mae'],
            'y_train_pred': best_results['train_predictions'],
            'y_val_pred': best_results['val_predictions'],
            'y_test_pred': best_results['test_predictions']
        }


# =============================================================================
# ENHANCED VISUALIZATION FOR MODEL COMPARISON
# =============================================================================

class EnhancedResultsVisualizer:
    """Create visualizations comparing multiple models"""
    
    def __init__(self, trainer, output_dir):
        self.trainer = trainer
        self.output_dir = output_dir
        
    def plot_model_comparison(self):
        """Compare all models side by side"""
        n_models = len(self.trainer.model_results)
        fig, axes = plt.subplots(n_models, 3, figsize=(24, 8*n_models))
        
        if n_models == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (model_name, results) in enumerate(self.trainer.model_results.items()):
            y_train = self.trainer.y_train
            y_val = self.trainer.y_val
            y_test = self.trainer.y_test
            y_train_pred = results['train_predictions']
            y_val_pred = results['val_predictions']
            y_test_pred = results['test_predictions']
            
            # Training set
            hexbin1 = axes[idx, 0].hexbin(y_train, y_train_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
            axes[idx, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
            axes[idx, 0].set_xlabel('Actual pLDDT')
            axes[idx, 0].set_ylabel('Predicted pLDDT')
            axes[idx, 0].set_title(f'{model_name} - Training (R²={results["train_r2"]:.3f})')
            axes[idx, 0].grid(True, alpha=0.3)
            plt.colorbar(hexbin1, ax=axes[idx, 0])
            
            # Validation set
            hexbin2 = axes[idx, 1].hexbin(y_val, y_val_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
            axes[idx, 1].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
            axes[idx, 1].set_xlabel('Actual pLDDT')
            axes[idx, 1].set_ylabel('Predicted pLDDT')
            axes[idx, 1].set_title(f'{model_name} - Validation (R²={results["val_r2"]:.3f})')
            axes[idx, 1].grid(True, alpha=0.3)
            plt.colorbar(hexbin2, ax=axes[idx, 1])
            
            # Test set
            hexbin3 = axes[idx, 2].hexbin(y_test, y_test_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
            axes[idx, 2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            axes[idx, 2].set_xlabel('Actual pLDDT')
            axes[idx, 2].set_ylabel('Predicted pLDDT')
            axes[idx, 2].set_title(f'{model_name} - Test (R²={results["test_r2"]:.3f})')
            axes[idx, 2].grid(True, alpha=0.3)
            plt.colorbar(hexbin3, ax=axes[idx, 2])
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/all_models_comparison.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_performance_summary(self):
        """Create summary bar charts comparing all models"""
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        model_names = list(self.trainer.model_results.keys())
        train_r2s = [self.trainer.model_results[m]['train_r2'] for m in model_names]
        val_r2s = [self.trainer.model_results[m]['val_r2'] for m in model_names]
        test_r2s = [self.trainer.model_results[m]['test_r2'] for m in model_names]
        test_rmses = [self.trainer.model_results[m]['test_rmse'] for m in model_names]
        
        x = np.arange(len(model_names))
        width = 0.25
        
        # R² comparison
        axes[0, 0].bar(x - width, train_r2s, width, label='Train', alpha=0.8)
        axes[0, 0].bar(x, val_r2s, width, label='Validation', alpha=0.8)
        axes[0, 0].bar(x + width, test_r2s, width, label='Test', alpha=0.8)
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].set_title('R² Score Comparison')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # RMSE comparison
        axes[0, 1].bar(model_names, test_rmses, alpha=0.8, color='coral')
        axes[0, 1].set_ylabel('RMSE')
        axes[0, 1].set_title('Test RMSE Comparison')
        axes[0, 1].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Generalization gap (train - test R²)
        gen_gaps = [train_r2s[i] - test_r2s[i] for i in range(len(model_names))]
        colors = ['green' if gap < 0.1 else 'orange' if gap < 0.2 else 'red' for gap in gen_gaps]
        axes[1, 0].bar(model_names, gen_gaps, alpha=0.8, color=colors)
        axes[1, 0].set_ylabel('Train R² - Test R²')
        axes[1, 0].set_title('Generalization Gap (lower is better)')
        axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[1, 0].axhline(y=0.1, color='orange', linestyle='--', label='Acceptable')
        axes[1, 0].axhline(y=0.2, color='red', linestyle='--', label='Concerning')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Training time comparison
        training_times = [self.trainer.model_results[m]['training_time'] for m in model_names]
        axes[1, 1].bar(model_names, training_times, alpha=0.8, color='skyblue')
        axes[1, 1].set_ylabel('Training Time (seconds)')
        axes[1, 1].set_title('Training Time Comparison')
        axes[1, 1].set_xticklabels(model_names, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/performance_summary.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_residuals_by_plddt_range(self):
        """Plot residuals for different pLDDT ranges"""
        bins = [0, 50, 60, 70, 80, 100]
        bin_labels = ['<50', '50-60', '60-70', '70-80', '80+']
        
        n_models = len(self.trainer.model_results)
        fig, axes = plt.subplots(1, n_models, figsize=(8*n_models, 6))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, results) in enumerate(self.trainer.model_results.items()):
            y_test = self.trainer.y_test
            y_test_pred = results['test_predictions']
            residuals = y_test - y_test_pred
            
            # Bin the data
            test_bins = np.digitize(y_test, bins) - 1
            
            residuals_by_bin = []
            labels_by_bin = []
            
            for i, label in enumerate(bin_labels):
                mask = test_bins == i
                if np.sum(mask) > 0:
                    residuals_by_bin.append(residuals[mask])
                    labels_by_bin.append(f"{label}\n(n={np.sum(mask)})")
            
            # Create box plot
            bp = axes[idx].boxplot(residuals_by_bin, labels=labels_by_bin, patch_artist=True)
            axes[idx].axhline(y=0, color='red', linestyle='--')
            axes[idx].set_xlabel('pLDDT Range')
            axes[idx].set_ylabel('Residuals (Actual - Predicted)')
            axes[idx].set_title(f'{model_name}\nResiduals by pLDDT Range')
            axes[idx].grid(True, alpha=0.3)
            
            # Color boxes
            for patch in bp['boxes']:
                patch.set_facecolor('lightblue')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/residuals_by_plddt_range.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
# =============================================================================
# ENHANCED VISUALIZATION
# =============================================================================

class ResultsVisualizer:
    """Create visualizations for model results with validation set"""
    
    def __init__(self, trainer, output_dir):
        self.trainer = trainer
        self.output_dir = output_dir
        
    def plot_comprehensive_analysis(self, performance_metrics):
        """Create comprehensive analysis plots in original hexbin style"""
        # Create main comparison plot with original style
        fig, axes = plt.subplots(1, 3, figsize=(30, 8))
        
        y_train = self.trainer.y_train
        y_val = self.trainer.y_val
        y_test = self.trainer.y_test
        y_train_pred = performance_metrics['y_train_pred']
        y_val_pred = performance_metrics['y_val_pred']
        y_test_pred = performance_metrics['y_test_pred']
        
        # 1. Training set predictions (hexbin style)
        hexbin1 = axes[0].hexbin(y_train, y_train_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual pLDDT')
        axes[0].set_ylabel('Predicted pLDDT')
        axes[0].set_title(f'Training Set (R² = {performance_metrics["train_r2"]:.3f})')
        axes[0].grid(True, alpha=0.3)
        
        # 2. Validation set predictions (hexbin style)
        hexbin2 = axes[1].hexbin(y_val, y_val_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[1].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
        axes[1].set_xlabel('Actual pLDDT')
        axes[1].set_ylabel('Predicted pLDDT')
        axes[1].set_title(f'Validation Set (R² = {performance_metrics["val_r2"]:.3f})')
        axes[1].grid(True, alpha=0.3)
        
        # 3. Test set predictions (hexbin style)
        hexbin3 = axes[2].hexbin(y_test, y_test_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[2].set_xlabel('Actual pLDDT')
        axes[2].set_ylabel('Predicted pLDDT')
        axes[2].set_title(f'Test Set (R² = {performance_metrics["test_r2"]:.3f})')
        axes[2].grid(True, alpha=0.3)
        
        # Add colorbars with original style
        cbar1 = plt.colorbar(hexbin1, ax=axes[0])
        cbar1.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)
        cbar2 = plt.colorbar(hexbin2, ax=axes[1])
        cbar2.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)
        cbar3 = plt.colorbar(hexbin3, ax=axes[2])
        cbar3.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/enhanced_comprehensive_analysis.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create 2x2 layout for diagnostic plots
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        y_train = self.trainer.y_train
        y_val = self.trainer.y_val
        y_test = self.trainer.y_test
        y_train_pred = performance_metrics['y_train_pred']
        y_val_pred = performance_metrics['y_val_pred']
        y_test_pred = performance_metrics['y_test_pred']
        
        # 1. Residuals comparison
        train_residuals = y_train - y_train_pred
        val_residuals = y_val - y_val_pred
        test_residuals = y_test - y_test_pred
        
        axes[0, 0].scatter(y_train_pred, train_residuals, alpha=0.6, s=20, label='Training', color='blue')
        axes[0, 0].scatter(y_val_pred, val_residuals, alpha=0.6, s=20, label='Validation', color='green')
        axes[0, 0].scatter(y_test_pred, test_residuals, alpha=0.6, s=20, label='Test', color='red')
        axes[0, 0].axhline(y=0, color='black', linestyle='--')
        axes[0, 0].set_xlabel('Predicted pLDDT')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals: Train/Val/Test')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Residuals distribution
        axes[0, 1].hist(train_residuals, bins=30, alpha=0.7, label='Training', color='blue', density=True)
        axes[0, 1].hist(val_residuals, bins=30, alpha=0.7, label='Validation', color='green', density=True)
        axes[0, 1].hist(test_residuals, bins=30, alpha=0.7, label='Test', color='red', density=True)
        axes[0, 1].axvline(x=0, color='black', linestyle='--')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Performance summary bar chart
        performance_data = ['Train R²', 'Val R²', 'Test R²']
        performance_values = [performance_metrics['train_r2'], performance_metrics['val_r2'], performance_metrics['test_r2']]
        colors = ['blue', 'green', 'red']
        
        bars = axes[1, 0].bar(performance_data, performance_values, color=colors, alpha=0.7)
        axes[1, 0].set_ylabel('R² Score')
        axes[1, 0].set_title('Linear Regression Performance Summary')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, performance_values):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 4. Feature importance (top 15)
        if hasattr(self.trainer.best_model, 'coef_'):
            coef_abs = np.abs(self.trainer.best_model.coef_)
            top_indices = np.argsort(coef_abs)[-15:]
            top_coefs = self.trainer.best_model.coef_[top_indices]
            top_features = [self.trainer.selected_feature_names[i] for i in top_indices]
            
            # Shorten feature names
            top_features_short = []
            for feat in top_features:
                if len(feat) > 15:
                    parts = feat.split('_')
                    if len(parts) >= 2:
                        top_features_short.append(f"{parts[0]}_{parts[1]}")
                    else:
                        top_features_short.append(feat[:15])
                else:
                    top_features_short.append(feat)
            
            colors = ['red' if coef < 0 else 'blue' for coef in top_coefs]
            axes[1, 1].barh(range(len(top_coefs)), top_coefs, color=colors, alpha=0.7)
            axes[1, 1].set_yticks(range(len(top_coefs)))
            axes[1, 1].set_yticklabels(top_features_short, fontsize=10)
            axes[1, 1].set_xlabel('Coefficient Value')
            axes[1, 1].set_title('Top 15 Feature Coefficients')
            axes[1, 1].axvline(x=0, color='black', linestyle='-', linewidth=1)
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/validation_diagnostics.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_position_effects_heatmap(self, analyzer):
        """Create heatmap of position-specific amino acid effects"""
        print(f"\n{'='*80}")
        print(" POSITION EFFECTS HEATMAP ".center(80, "="))
        print(f"{'='*80}")
        
        # Extract position effects from individual coefficients
        individual_features = [f for f in self.trainer.selected_feature_names if not any(f.startswith(f'pos{p1}{p2}') 
                              for p1 in range(1, 20) for p2 in range(p1+1, 20))]
        
        # Get coefficients for selected features
        feature_indices = []
        for i, fname in enumerate(self.trainer.feature_names):
            if fname in self.trainer.selected_feature_names:
                feature_indices.append(i)
        
        selected_coefs = self.trainer.best_model.coef_
        
        position_effects = {}
        for i, feature in enumerate(individual_features):
            coef = selected_coefs[i]
            if abs(coef) > 0.01:  # Only significant effects
                pos_aa = feature.split('_')
                if len(pos_aa) >= 2:
                    pos = pos_aa[0]
                    aa = pos_aa[1]
                    if pos not in position_effects:
                        position_effects[pos] = []
                    position_effects[pos].append((aa, coef))
        
        if not position_effects:
            print("No significant position effects found for heatmap")
            return None
        
        # Extract position numbers and sort them
        position_numbers = []
        for pos_key in position_effects.keys():
            pos_num = int(pos_key.replace('pos', ''))
            position_numbers.append(pos_num)
        
        sorted_position_numbers = sorted(set(position_numbers))
        sorted_positions = [f'pos{num}' for num in sorted_position_numbers]
        
        # Define amino acid order by property groups (matching your reference image)
        aa_property_order = [
            # Hydrophobic
            'A', 'V', 'L', 'I', 'M',
            # Aromatic  
            'F', 'W', 'Y',
            # Polar
            'S', 'T', 'N', 'Q', 'C',
            # Positive
            'K', 'R', 'H',
            # Negative
            'D', 'E',
            # Special
            'G', 'P'
        ]
        
        # Get amino acids that appear in effects, ordered by property groups
        all_aas_in_effects = set(aa for effects in position_effects.values() for aa, _ in effects)
        all_aas = [aa for aa in aa_property_order if aa in all_aas_in_effects]
        
        if len(sorted_positions) > 20 or len(all_aas) > 20:
            print(f"Heatmap creation limited: {len(sorted_positions)} positions, {len(all_aas)} amino acids")
            # Take top positions by effect magnitude
            pos_effects_magnitude = {}
            for pos in sorted_positions:
                if pos in position_effects:
                    total_magnitude = sum(abs(coef) for _, coef in position_effects[pos])
                    pos_effects_magnitude[pos] = total_magnitude
            
            sorted_positions = sorted(pos_effects_magnitude.keys(), 
                                    key=lambda x: pos_effects_magnitude[x], reverse=True)[:15]
            sorted_position_numbers = [int(pos.replace('pos', '')) for pos in sorted_positions]
        
        # Create coefficient matrix
        coef_matrix = np.zeros((len(all_aas), len(sorted_positions)))
        
        for j, pos in enumerate(sorted_positions):
            if pos in position_effects:
                for aa, coef in position_effects[pos]:
                    if aa in all_aas:
                        i = all_aas.index(aa)
                        coef_matrix[i, j] = coef
        
        # Create heatmap
        plt.figure(figsize=(max(12, len(sorted_positions) * 0.8), max(10, len(all_aas) * 0.4)))
        
        max_abs_coef = np.max(np.abs(coef_matrix))
        vmin, vmax = -max_abs_coef, max_abs_coef
        
        im = plt.imshow(coef_matrix, cmap='RdYlBu_r', aspect='auto', vmin=vmin, vmax=vmax)
        
        cbar = plt.colorbar(im)
        cbar.set_label('Effect on pLDDT (Coefficient Value)', rotation=270, labelpad=20)
        
        plt.yticks(range(len(all_aas)), all_aas)
        position_labels = [str(num) for num in sorted_position_numbers]
        plt.xticks(range(len(sorted_positions)), position_labels)
        plt.xlabel('Position')
        plt.ylabel('Amino Acid')
        title = (f'Position-Specific Amino Acid Effects on pLDDT\n'
             f'(Top {len(self.trainer.selected_feature_names)} features, |coef| > 0.01, '
             f'{len(sorted_positions)} positions shown)')
        plt.title(title)    
        
        # Add coefficient values as text for significant effects
        for i in range(len(all_aas)):
            for j in range(len(sorted_positions)):
                coef_val = coef_matrix[i, j]
                if abs(coef_val) > 0.02:  # Only show significant values
                    normalized_val = abs(coef_val) / max_abs_coef
                    text_color = 'white' if normalized_val > 0.6 else 'black'
                    text_val = f'{coef_val:.2f}'
                    plt.text(j, i, text_val, ha='center', va='center', 
                            color=text_color, fontsize=8, weight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/position_effects_heatmap.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        return position_effects

class EquationVisualizer:
    """Visualize and display the regression equation"""
    
    def __init__(self, trainer, output_dir):
        self.trainer = trainer
        self.output_dir = output_dir
        self.model = trainer.best_model
        
    def print_equation(self, n_terms=5):
        """Print the regression equation with top n terms"""
        print(f"\n{'='*80}")
        print(" LINEAR REGRESSION EQUATION ".center(80, "="))
        print(f"{'='*80}")
        
        intercept = self.model.intercept_
        coefficients = self.model.coef_
        feature_names = self.trainer.selected_feature_names
        
        print(f"\nIntercept (C0): {intercept:.4f}")
        print(f"\nFull equation form:")
        print(f"pLDDT = {intercept:.4f} + Σ(coefficient × feature)")
        
        # Get top positive and negative coefficients
        coef_with_names = list(zip(feature_names, coefficients))
        coef_sorted = sorted(coef_with_names, key=lambda x: abs(x[1]), reverse=True)
        
        print(f"\n--- Top {n_terms} terms by absolute magnitude ---")
        print(f"{'Feature':<30} {'Coefficient':>12} {'Effect':>10}")
        print("-" * 55)
        
        for i, (feature, coef) in enumerate(coef_sorted[:n_terms]):
            effect = "Positive" if coef > 0 else "Negative"
            print(f"{feature:<30} {coef:>12.4f} {effect:>10}")
        
        # Statistical summary
        print(f"\n--- Coefficient Statistics ---")
        print(f"Mean coefficient: {np.mean(coefficients):.4f}")
        print(f"Std coefficient:  {np.std(coefficients):.4f}")
        print(f"Min coefficient:  {np.min(coefficients):.4f}")
        print(f"Max coefficient:  {np.max(coefficients):.4f}")
        
        positive_coefs = coefficients[coefficients > 0]
        negative_coefs = coefficients[coefficients < 0]
        
        print(f"\nPositive coefficients: {len(positive_coefs)} ({len(positive_coefs)/len(coefficients)*100:.1f}%)")
        print(f"Negative coefficients: {len(negative_coefs)} ({len(negative_coefs)/len(coefficients)*100:.1f}%)")
        
        return intercept, coef_sorted[:n_terms]
    
    def plot_equation_terms(self, n_terms=15):
        """Create a visual representation of the equation terms"""
        intercept = self.model.intercept_
        coefficients = self.model.coef_
        feature_names = self.trainer.selected_feature_names
        
        # Get top terms by absolute value
        coef_with_names = list(zip(feature_names, coefficients))
        coef_sorted = sorted(coef_with_names, key=lambda x: abs(x[1]), reverse=True)
        
        top_features = [x[0] for x in coef_sorted[:n_terms]]
        top_coefs = [x[1] for x in coef_sorted[:n_terms]]
        
        # Create figure with equation text and bar plot
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 1, height_ratios=[1, 0.5, 2])
        
        # Equation text at top
        ax_text = fig.add_subplot(gs[0])
        ax_text.axis('off')
        
        equation_text = f"pLDDT = {intercept:.3f}"
        for i, (feature, coef) in enumerate(coef_sorted[:5]):
            sign = "+" if coef > 0 else ""
            equation_text += f" {sign}{coef:.3f}×{feature}"
            if i < 4:
                equation_text += "\n              "
        equation_text += "\n              + ... (remaining terms)"
        
        ax_text.text(0.5, 0.5, equation_text, 
                    ha='center', va='center', 
                    fontsize=14, family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Intercept visualization
        ax_intercept = fig.add_subplot(gs[1])
        ax_intercept.barh([0], [intercept], color='purple', alpha=0.7)
        ax_intercept.set_yticks([0])
        ax_intercept.set_yticklabels(['Intercept (C0)'])
        ax_intercept.set_xlabel('Value')
        ax_intercept.set_title(f'Intercept: {intercept:.4f}')
        ax_intercept.grid(True, alpha=0.3)
        
        # Top coefficients bar plot
        ax_bars = fig.add_subplot(gs[2])
        
        # Shorten feature names for display
        short_names = []
        for feat in top_features:
            if len(feat) > 20:
                parts = feat.split('_')
                if len(parts) >= 2:
                    short_names.append(f"{parts[0]}_{parts[1]}")
                else:
                    short_names.append(feat[:20])
            else:
                short_names.append(feat)
        
        colors = ['red' if c < 0 else 'blue' for c in top_coefs]
        bars = ax_bars.barh(range(len(top_coefs)), top_coefs, color=colors, alpha=0.7)
        
        ax_bars.set_yticks(range(len(top_coefs)))
        ax_bars.set_yticklabels(short_names)
        ax_bars.set_xlabel('Coefficient Value')
        ax_bars.set_title(f'Top {n_terms} Regression Terms by Magnitude')
        ax_bars.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax_bars.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, coef) in enumerate(zip(bars, top_coefs)):
            label_x = coef + (0.01 if coef > 0 else -0.01)
            ha = 'left' if coef > 0 else 'right'
            ax_bars.text(label_x, bar.get_y() + bar.get_height()/2, 
                        f'{coef:.3f}', ha=ha, va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/regression_equation.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def analyze_intercept_impact(self):
        """Analyze the impact of the intercept value"""
        print(f"\n{'='*80}")
        print(" INTERCEPT ANALYSIS ".center(80, "="))
        print(f"{'='*80}")
        
        intercept = self.model.intercept_
        mean_plddt = np.mean(self.trainer.y_train)
        
        print(f"Intercept (C0):     {intercept:.4f}")
        print(f"Mean training pLDDT: {mean_plddt:.4f}")
        print(f"Difference:         {intercept - mean_plddt:.4f}")
        
        print(f"\nInterpretation:")
        if abs(intercept - mean_plddt) < 5:
            print("  The intercept is close to the mean pLDDT, which is expected.")
        else:
            print("  The intercept differs from mean pLDDT, suggesting the features")
            print("  provide systematic corrections to the baseline.")
        
        # Check what happens with all zeros (reference categories)
        X_zeros = np.zeros((1, self.trainer.X_train_selected.shape[1]))
        X_zeros_scaled = X_zeros  # Already "scaled" to zeros
        baseline_pred = self.model.predict(X_zeros_scaled)[0]
        
        print(f"\nBaseline prediction (all reference categories): {baseline_pred:.4f}")
        print("  This represents the predicted pLDDT when all amino acids")
        print("  are in their reference (dropped) categories.")

class ReferenceAnalyzer:
    """Analyze and display reference categories used in one-hot encoding"""
    
    def __init__(self, encoder, trainer, output_dir):
        self.encoder = encoder
        self.trainer = trainer
        self.output_dir = output_dir
        
    def identify_reference_categories(self):
        """Identify which categories were dropped as references"""
        print(f"\n{'='*80}")
        print(" REFERENCE CATEGORIES ANALYSIS ".center(80, "="))
        print(f"{'='*80}")
        
        print("\nOne-hot encoding uses 'drop=first', meaning the first category")
        print("(alphabetically) at each position becomes the reference baseline.")
        print("All coefficients represent effects RELATIVE to these references.\n")
        
        # Analyze position encoders
        reference_map = {}
        
        for i, pos in enumerate(self.encoder.valid_positions):
            encoder = self.encoder.position_encoders[i]
            
            if hasattr(encoder, 'categories_'):
                all_categories = encoder.categories_[0]
                
                # The dropped category (reference)
                if encoder.drop == 'first':
                    reference = all_categories[0]
                else:
                    reference = "Unknown"
                
                # Categories with coefficients
                encoded_categories = all_categories[1:] if encoder.drop == 'first' else all_categories
                
                reference_map[pos] = {
                    'reference': reference,
                    'all_categories': list(all_categories),
                    'encoded_categories': list(encoded_categories)
                }
        
        # Display reference information
        print(f"{'Position':<10} {'Reference':<12} {'Encoded Categories':<50}")
        print("-" * 75)
        
        for pos in sorted(reference_map.keys()):
            info = reference_map[pos]
            encoded_str = ', '.join(info['encoded_categories'][:8])
            if len(info['encoded_categories']) > 8:
                encoded_str += f", ... ({len(info['encoded_categories'])} total)"
            
            print(f"{pos+1:<10} {info['reference']:<12} {encoded_str:<50}")
        
        self.reference_map = reference_map
        return reference_map
    
    def analyze_coefficients_vs_reference(self):
        """Analyze coefficients in context of their reference categories"""
        print(f"\n{'='*80}")
        print(" COEFFICIENT INTERPRETATION ".center(80, "="))
        print(f"{'='*80}")
        
        print("\nInterpreting coefficients relative to references:\n")
        
        # Get coefficients for one-body features only
        position_effects = {}
        
        for i, feature_name in enumerate(self.trainer.selected_feature_names):
            if feature_name in self.trainer.one_body_features:
                coef = self.trainer.best_model.coef_[i]
                
                # Parse position and amino acid
                if '_' in feature_name:
                    pos_part, aa = feature_name.split('_', 1)
                    if pos_part.startswith('pos'):
                        pos_num = int(pos_part[3:])  # Extract position number
                        
                        # Find the corresponding valid_position index
                        if pos_num - 1 in self.reference_map:
                            pos_idx = pos_num - 1
                            
                            if pos_idx not in position_effects:
                                position_effects[pos_idx] = []
                            position_effects[pos_idx].append((aa, coef))
        
        # Display interpretation for positions with significant effects
        displayed_count = 0
        for pos_idx in sorted(position_effects.keys()):
            if displayed_count >= 10:  # Limit to first 10 positions
                break
                
            aa_effects = sorted(position_effects[pos_idx], key=lambda x: x[1], reverse=True)
            
            if len(aa_effects) == 0:
                continue
                
            reference_aa = self.reference_map[pos_idx]['reference']
            
            print(f"\n--- Position {pos_idx + 1} (Reference: {reference_aa}) ---")
            
            # Show most positive and most negative
            if len(aa_effects) > 0:
                best = aa_effects[0]
                worst = aa_effects[-1]
                
                print(f"  Best:  {best[0]} (coef={best[1]:+.4f}) → {best[1]:+.2f} pLDDT vs {reference_aa}")
                print(f"  Worst: {worst[0]} (coef={worst[1]:+.4f}) → {worst[1]:+.2f} pLDDT vs {reference_aa}")
                
                # Interpret the reference
                avg_coef = np.mean([c for _, c in aa_effects])
                if avg_coef > 0:
                    print(f"  → Reference {reference_aa} appears to be below average at this position")
                elif avg_coef < 0:
                    print(f"  → Reference {reference_aa} appears to be above average at this position")
                else:
                    print(f"  → Reference {reference_aa} appears to be average at this position")
            
            displayed_count += 1
        
        if len(position_effects) > 10:
            print(f"\n... and {len(position_effects) - 10} more positions")
    
    def create_reference_visualization(self):
        """Create a visualization showing references and their context"""
        print(f"\n{'='*80}")
        print(" CREATING REFERENCE VISUALIZATION ".center(80, "="))
        print(f"{'='*80}")
        
        # Collect data for visualization
        positions = []
        references = []
        avg_coefs = []
        
        for pos_idx in sorted(self.reference_map.keys()):
            reference_aa = self.reference_map[pos_idx]['reference']
            
            # Calculate average coefficient for this position
            pos_coefs = []
            for i, feature_name in enumerate(self.trainer.selected_feature_names):
                if feature_name in self.trainer.one_body_features:
                    if f"pos{pos_idx+1}_" in feature_name:
                        pos_coefs.append(self.trainer.best_model.coef_[i])
            
            if len(pos_coefs) > 0:
                positions.append(pos_idx + 1)
                references.append(reference_aa)
                avg_coefs.append(np.mean(pos_coefs))
        
        if len(positions) == 0:
            print("No position data available for visualization")
            return
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        
        # Plot 1: Reference amino acids by position
        colors_ref = ['green' if avg < 0 else 'orange' if avg > 0 else 'gray' 
                      for avg in avg_coefs]
        
        ax1.scatter(positions, [0]*len(positions), c=colors_ref, s=200, alpha=0.7)
        for i, (pos, ref) in enumerate(zip(positions, references)):
            ax1.text(pos, 0, ref, ha='center', va='center', fontsize=12, fontweight='bold')
        
        ax1.set_xlabel('Position')
        ax1.set_ylabel('')
        ax1.set_ylim(-0.5, 0.5)
        ax1.set_xlim(min(positions)-0.5, max(positions)+0.5)
        ax1.set_yticks([])
        ax1.set_title('Reference Amino Acids by Position\n(Green=above avg, Orange=below avg)')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Plot 2: Average coefficient by position (showing reference quality)
        colors_bar = ['green' if avg < 0 else 'orange' for avg in avg_coefs]
        ax2.bar(positions, avg_coefs, color=colors_bar, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Average Coefficient\n(of non-reference AAs)')
        ax2.set_title('Average Effect of Non-Reference AAs\n(Negative = Reference is good, Positive = Reference is poor)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/reference_categories_analysis.svg', 
                   format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\nInterpretation Guide:")
        print("  - Negative avg coefficient → Other AAs are worse than reference → Reference is GOOD")
        print("  - Positive avg coefficient → Other AAs are better than reference → Reference is POOR")
        print("  - Near-zero avg coefficient → Reference is average for that position")

def save_top3_favorable_unfavorable_amino_acids(trainer, analyzer, output_dir):
    """Save top 3 favorable and unfavorable amino acids per position to CSV"""
    print(f"\n{'='*80}")
    print(" SAVING TOP 3 FAVORABLE & UNFAVORABLE AMINO ACIDS ".center(80, "="))
    print(f"{'='*80}")
    
    # Extract position effects from one-body features only
    position_effects = {}
    
    # Get coefficients for one-body features
    for i, feature_name in enumerate(trainer.selected_feature_names):
        if feature_name in trainer.one_body_features:
            coef = trainer.best_model.coef_[i]
            
            # Parse position and amino acid
            if '_' in feature_name:
                pos_part, aa = feature_name.split('_', 1)
                if pos_part.startswith('pos'):
                    pos_num = int(pos_part[3:])  # Extract position number
                    
                    if pos_num not in position_effects:
                        position_effects[pos_num] = []
                    position_effects[pos_num].append((aa, coef))
    
    # Create DataFrame for top 3 favorable and unfavorable amino acids
    results = []
    
    for pos_num in sorted(position_effects.keys()):
        # Sort amino acids by coefficient (descending = most favorable first)
        aa_effects = sorted(position_effects[pos_num], key=lambda x: x[1], reverse=True)
        
        # Separate favorable (positive) and unfavorable (negative) effects
        favorable = [(aa, coef) for aa, coef in aa_effects if coef > 0]
        unfavorable = [(aa, coef) for aa, coef in aa_effects if coef < 0]
        
        # Get top 3 favorable and top 3 unfavorable (most negative)
        top3_favorable = favorable[:3]
        top3_unfavorable = unfavorable[-3:]  # Most negative (worst 3)
        
        # Prepare row data
        row_data = {'Position': pos_num}
        
        # Add favorable amino acids
        for i, (aa, coef) in enumerate(top3_favorable, 1):
            row_data[f'Fav_{i}_AA'] = aa
            row_data[f'Fav_{i}_Coeff'] = round(coef, 4)
        
        # Fill remaining favorable slots if less than 3
        for i in range(len(top3_favorable) + 1, 4):
            row_data[f'Fav_{i}_AA'] = ''
            row_data[f'Fav_{i}_Coeff'] = ''
        
        # Add unfavorable amino acids
        for i, (aa, coef) in enumerate(top3_unfavorable, 1):
            row_data[f'Unfav_{i}_AA'] = aa
            row_data[f'Unfav_{i}_Coeff'] = round(coef, 4)
        
        # Fill remaining unfavorable slots if less than 3
        for i in range(len(top3_unfavorable) + 1, 4):
            row_data[f'Unfav_{i}_AA'] = ''
            row_data[f'Unfav_{i}_Coeff'] = ''
        
        # Add summary statistics
        row_data['Total_Favorable'] = len(favorable)
        row_data['Total_Unfavorable'] = len(unfavorable)
        row_data['Max_Favorable_Coeff'] = round(max([coef for aa, coef in favorable], default=0), 4)
        row_data['Max_Unfavorable_Coeff'] = round(min([coef for aa, coef in unfavorable], default=0), 4)
        
        results.append(row_data)
    
    # Create DataFrame and save
    df = pd.DataFrame(results)
    
    # Reorder columns for better readability
    columns = ['Position']
    
    # Favorable columns
    for i in range(1, 4):
        columns.extend([f'Fav_{i}_AA', f'Fav_{i}_Coeff'])
    
    # Unfavorable columns
    for i in range(1, 4):
        columns.extend([f'Unfav_{i}_AA', f'Unfav_{i}_Coeff'])
    
    # Summary columns
    columns.extend(['Total_Favorable', 'Total_Unfavorable', 'Max_Favorable_Coeff', 'Max_Unfavorable_Coeff'])
    
    df = df[columns]
    
    # Save to CSV
    csv_filename = f'{output_dir}/top3_favorable_unfavorable_amino_acids.csv'
    df.to_csv(csv_filename, index=False)
    
    print(f"Saved amino acid effects to: {csv_filename}")
    print(f"Total positions analyzed: {len(results)}")
    
    # Display summary statistics
    total_favorable = sum(df['Total_Favorable'])
    total_unfavorable = sum(df['Total_Unfavorable'])
    print(f"\nSummary statistics:")
    print(f"  Total favorable effects across all positions: {total_favorable}")
    print(f"  Total unfavorable effects across all positions: {total_unfavorable}")
    print(f"  Average favorable effects per position: {total_favorable/len(results):.1f}")
    print(f"  Average unfavorable effects per position: {total_unfavorable/len(results):.1f}")
    
    # Display sample results
    print(f"\nSample results:")
    display_cols = ['Position', 'Fav_1_AA', 'Fav_1_Coeff', 'Unfav_1_AA', 'Unfav_1_Coeff']
    print(df[display_cols].head().to_string(index=False))
    
    return df

# =============================================================================
# MAIN ANALYSIS PIPELINE
# =============================================================================
def diagnose_reference_encoding(encoder, trainer, sequences, plddt_values, reference_seq):
    """Diagnose why reference prediction doesn't match expected pLDDT"""
    print(f"\n{'='*80}")
    print(" DIAGNOSING REFERENCE ENCODING ".center(80, "="))
    print(f"{'='*80}")
    
    # Find the reference sequence in dataset
    ref_clean = reference_seq.replace('-', '')
    print(f"Looking for: {ref_clean}")
    
    ref_indices = []
    for i, seq in enumerate(sequences):
        seq_clean = seq.replace('-', '')
        if seq_clean == ref_clean or seq_clean == ref_clean[::-1]:  # Check reverse too
            ref_indices.append(i)
            print(f"Found at index {i}: {seq} → pLDDT = {plddt_values[i]:.2f}")
    
    if len(ref_indices) == 0:
        print("ERROR: Reference sequence not found in dataset!")
        return
    
    # Get the actual encoded features for the reference sequence
    ref_idx = ref_indices[0]
    ref_actual_seq = sequences[ref_idx]
    
    print(f"\n--- Checking Encoding ---")
    print(f"Reference sequence (padded): {ref_actual_seq}")
    print(f"Expected reference:          {reference_seq}")
    print(f"Match: {ref_actual_seq == reference_seq}")
    
    # Manually check what each position encodes to
    print(f"\n--- Position-by-Position Encoding Check ---")
    for idx, pos in enumerate(encoder.valid_positions):
        ref_aa = ref_actual_seq[pos]
        expected_ref = reference_seq[pos] if pos < len(reference_seq) else '?'
        
        # Get the encoder's reference (first category)
        pos_encoder = encoder.position_encoders[idx]
        if hasattr(pos_encoder, 'categories_'):
            encoder_ref = pos_encoder.categories_[0][0]
            print(f"Pos {pos+1}: seq={ref_aa}, expected={expected_ref}, encoder_ref={encoder_ref}, match={ref_aa==encoder_ref}")
    
    # Now check the actual features before and after scaling
    print(f"\n--- Feature Values ---")
    
    # Get unscaled features (need to re-encode without scaling)
    # This is tricky - we need to access the unscaled X
    # For now, let's check the scaled features
    
    ref_features_scaled = trainer.X_train_selected[ref_idx] if ref_idx < len(trainer.X_train_selected) else None
    
    if ref_features_scaled is not None:
        print(f"Reference features (scaled) - should be close to zero if encoding is correct:")
        print(f"  Mean: {np.mean(ref_features_scaled):.4f}")
        print(f"  Std:  {np.std(ref_features_scaled):.4f}")
        print(f"  Min:  {np.min(ref_features_scaled):.4f}")
        print(f"  Max:  {np.max(ref_features_scaled):.4f}")
        print(f"  Non-zero features: {np.sum(np.abs(ref_features_scaled) > 0.01)}/{len(ref_features_scaled)}")
        
        # Make prediction
        pred = trainer.best_model.predict([ref_features_scaled])[0]
        actual = plddt_values[ref_idx]
        
        print(f"\n--- Prediction Check ---")
        print(f"Model prediction: {pred:.2f}")
        print(f"Actual pLDDT:     {actual:.2f}")
        print(f"Intercept (C0):   {trainer.best_model.intercept_:.2f}")
        print(f"Difference (pred - actual): {pred - actual:.2f}")
        print(f"Difference (C0 - actual):   {trainer.best_model.intercept_ - actual:.2f}")
        
        # Check contribution from features
        feature_contribution = np.sum(trainer.best_model.coef_ * ref_features_scaled)
        print(f"\nFeature contribution: {feature_contribution:.2f}")
        print(f"C0 + features:        {trainer.best_model.intercept_ + feature_contribution:.2f}")

def test_zero_vector_prediction(trainer):
    """Test what the model predicts for a true zero vector"""
    print(f"\n{'='*80}")
    print(" ZERO VECTOR PREDICTION TEST ".center(80, "="))
    print(f"{'='*80}")
    
    # Create a vector of all zeros
    zero_vec = np.zeros((1, trainer.X_train_selected.shape[1]))
    
    pred = trainer.best_model.predict(zero_vec)[0]
    intercept = trainer.best_model.intercept_
    
    print(f"Zero vector prediction: {pred:.4f}")
    print(f"Intercept (C0):         {intercept:.4f}")
    print(f"Difference:             {abs(pred - intercept):.6f}")
    
    if abs(pred - intercept) < 0.001:
        print("✓ Zero vector correctly predicts C0")
    else:
        print("✗ ERROR: Zero vector doesn't predict C0!")

def main():
    """Enhanced main analysis pipeline with multiple models"""
    # Setup
    setup_plotting()
    
    print("Starting Enhanced Protein pLDDT Analysis Pipeline...")
    print(f"{'='*80}")
    
    # 1. Load and preprocess data
    print("Step 1: Loading data...")
    loader = ProteinDataLoader(CSV_FILES)
    data = loader.load_data()
    sequences, plddt_values = loader.process_sequences()
    
    # 2. Analyze sequences
    print("\nStep 2: Analyzing sequences...")
    analyzer = SequenceAnalyzer(sequences, plddt_values)
    sequences = analyzer.analyze_sequence_lengths()
    valid_positions = analyzer.analyze_position_content()
    sequences, plddt_values = analyzer.validate_sequences()
    
    # 3. Feature engineering with custom reference
    print("\nStep 3: Feature engineering...")
    # reference_seq = "E-REKLGQERE"  #BB10f 3141_BB10-4_177
    reference_seq = "DDFSKQLQQS"
    reference_seq_padded = reference_seq + "-" * (18 - len(reference_seq))
    
    print(f"Using reference sequence: {reference_seq}")
    print(f"Padded to: {reference_seq_padded}")
    
    encoder = FeatureEncoder(sequences, valid_positions, reference_sequence=reference_seq_padded)
    X_scaled = encoder.encode_features()
    
    # 4. ENHANCED MODEL TRAINING WITH MULTIPLE ALGORITHMS
    print("\nStep 4: Training multiple models...")
    trainer = EnhancedModelTrainer(X_scaled, plddt_values, encoder.feature_names)
    trainer.train_validation_test_split(test_size=0.2, val_size=0.2)
    trainer.feature_selection(k=500)
    
    # Train all models (set use_grid_search=True for hyperparameter tuning, but it's slower)
    best_model = trainer.train_all_models(use_grid_search=False)
    
    # Analyze performance by pLDDT range
    range_performance = trainer.analyze_plddt_range_performance()
    
    # Final performance evaluation
    performance_metrics = trainer.evaluate_performance()
    
    # 5. ENHANCED VISUALIZATION
    print("\nStep 5: Creating enhanced visualizations...")
    visualizer = EnhancedResultsVisualizer(trainer, OUTPUT_DIR)
    visualizer.plot_model_comparison()
    visualizer.plot_performance_summary()
    visualizer.plot_residuals_by_plddt_range()
    
    # 6. ANALYZE BEST MODEL IN DETAIL
    print(f"\n{'='*80}")
    print(f" DETAILED ANALYSIS OF BEST MODEL: {trainer.best_name} ".center(80, "="))
    print(f"{'='*80}")
    
    # For tree-based models, show feature importance
    if hasattr(trainer.best_model, 'feature_importances_'):
        print("\nFeature Importance Analysis:")
        importances = trainer.best_model.feature_importances_
        indices = np.argsort(importances)[-15:]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(indices)), importances[indices], alpha=0.8)
        plt.yticks(range(len(indices)), [trainer.selected_feature_names[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.title(f'{trainer.best_name} - Top 15 Important Features')
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/best_model_feature_importance.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print top features
        print("Top 15 features:")
        for i in indices[::-1]:
            print(f"  {trainer.selected_feature_names[i]:<40} {importances[i]:.4f}")
    
    # For linear models, show coefficients
    elif hasattr(trainer.best_model, 'coef_'):
        print("\nCoefficient Analysis:")
        eq_visualizer = EquationVisualizer(trainer, OUTPUT_DIR)
        intercept, top_terms = eq_visualizer.print_equation(n_terms=10)
        eq_visualizer.plot_equation_terms(n_terms=15)
    
    # 7. RECOMMENDATIONS BASED ON RESULTS
    print(f"\n{'='*80}")
    print(" RECOMMENDATIONS ".center(80, "="))
    print(f"{'='*80}")
    
    best_test_r2 = performance_metrics['test_r2']
    best_model_name = performance_metrics['best_model_name']
    
    print(f"\nBest performing model: {best_model_name}")
    print(f"Test R²: {best_test_r2:.4f}")
    
    if best_test_r2 > 0.65:
        print("\n✓ EXCELLENT PERFORMANCE")
        print("  Your model performs well. Consider:")
        print("  - Using this model for predictions")
        print("  - Collecting more high-pLDDT data only if you need better performance at high values")
    elif best_test_r2 > 0.55:
        print("\n✓ GOOD PERFORMANCE")
        print("  Your model shows solid predictive power. Recommendations:")
        print("  - This is acceptable for many applications")
        print("  - Try ensemble methods (combining multiple models)")
        print("  - Consider collecting targeted high-pLDDT data if performance is poor in that range")
    else:
        print("\n⚠ MODERATE PERFORMANCE")
        print("  There's room for improvement. Consider:")
        print("  1. Collecting more data, especially in underrepresented pLDDT ranges")
        print("  2. Adding interaction features (beyond consecutive pairs)")
        print("  3. Trying deep learning models if dataset size permits")
        print("  4. Reviewing feature engineering strategy")
    
    # Check if high pLDDT prediction is problematic
    print("\n--- High pLDDT Range Analysis ---")
    for model_name, perf_by_range in range_performance.items():
        if '80+' in perf_by_range:
            high_plddt_perf = perf_by_range['80+']
            print(f"{model_name}:")
            print(f"  High pLDDT (80+) R²: {high_plddt_perf['r2']:.3f}")
            print(f"  Sample count: {high_plddt_perf['count']}")
            
            if high_plddt_perf['r2'] < 0.3 and high_plddt_perf['count'] < 100:
                print("  ⚠ Poor performance + low sample count")
                print("  → Recommendation: Collect more high-pLDDT sequences")
            elif high_plddt_perf['r2'] < 0.3:
                print("  ⚠ Poor performance despite adequate samples")
                print("  → Recommendation: High pLDDT may require different features")
    
    # 8. Save results summary
    print(f"\n{'='*80}")
    print(" SAVING RESULTS ".center(80, "="))
    print(f"{'='*80}")
    
    # Save model comparison to CSV
    model_comparison_data = []
    for model_name, results in trainer.model_results.items():
        model_comparison_data.append({
            'Model': model_name,
            'Train_R2': results['train_r2'],
            'Val_R2': results['val_r2'],
            'Test_R2': results['test_r2'],
            'Test_RMSE': results['test_rmse'],
            'Test_MAE': results['test_mae'],
            'Training_Time_sec': results['training_time'],
            'Generalization_Gap': results['train_r2'] - results['test_r2']
        })
    
    comparison_df = pd.DataFrame(model_comparison_data)
    comparison_df.to_csv(f'{OUTPUT_DIR}/model_comparison_summary.csv', index=False)
    print(f"Saved model comparison to: {OUTPUT_DIR}/model_comparison_summary.csv")
    
    # Save performance by pLDDT range
    range_perf_data = []
    for model_name, perf_by_range in range_performance.items():
        for plddt_range, metrics in perf_by_range.items():
            range_perf_data.append({
                'Model': model_name,
                'pLDDT_Range': plddt_range,
                'Sample_Count': metrics['count'],
                'R2': metrics['r2'],
                'RMSE': metrics['rmse']
            })
    
    range_perf_df = pd.DataFrame(range_perf_data)
    range_perf_df.to_csv(f'{OUTPUT_DIR}/performance_by_plddt_range.csv', index=False)
    print(f"Saved range performance to: {OUTPUT_DIR}/performance_by_plddt_range.csv")
    
    # 9. Final summary
    print(f"\n{'='*80}")
    print(" ANALYSIS COMPLETE ".center(80, "="))
    print(f"{'='*80}")
    
    print(f"\n📊 MODEL COMPARISON SUMMARY:")
    print(f"{'Model':<25} {'Test R²':<10} {'Status':<15}")
    print("-" * 50)
    for model_name, results in trainer.model_results.items():
        test_r2 = results['test_r2']
        status = "⭐ Best" if model_name == trainer.best_name else ""
        print(f"{model_name:<25} {test_r2:<10.4f} {status:<15}")
    
    print(f"\n📈 IMPROVEMENT OVER LINEAR REGRESSION:")
    if 'Linear Regression' in trainer.model_results:
        linear_r2 = trainer.model_results['Linear Regression']['test_r2']
        best_r2 = trainer.model_results[trainer.best_name]['test_r2']
        improvement = ((best_r2 - linear_r2) / linear_r2) * 100
        
        if improvement > 5:
            print(f"  {trainer.best_name} improved by {improvement:.1f}% over Linear Regression!")
            print(f"  → Non-linear models are capturing important patterns")
        elif improvement > 0:
            print(f"  {trainer.best_name} improved by {improvement:.1f}% over Linear Regression")
            print(f"  → Modest improvement suggests mostly linear relationships")
        else:
            print(f"  Linear Regression performed best (no improvement from non-linear models)")
            print(f"  → Relationships appear to be primarily linear")
    
    print(f"\n📁 Results saved to: {OUTPUT_DIR}")
    print(f"   - All visualization plots (SVG format)")
    print(f"   - Model comparison CSV")
    print(f"   - Performance by pLDDT range CSV")
    
    return {
        'loader': loader,
        'analyzer': analyzer,
        'encoder': encoder,
        'trainer': trainer,
        'visualizer': visualizer,
        'performance': performance_metrics,
        'range_performance': range_performance
    }


# =============================================================================
# OPTIONAL: QUICK COMPARISON FUNCTION
# =============================================================================

def quick_model_comparison(X, y, feature_names, n_features=200):
    """Quick function to compare models without full pipeline"""
    print("Running quick model comparison...")
    
    trainer = EnhancedModelTrainer(X, y, feature_names)
    trainer.train_validation_test_split()
    trainer.feature_selection(k=n_features)
    trainer.train_all_models(use_grid_search=False)
    
    print("\n" + "="*60)
    print("QUICK COMPARISON RESULTS")
    print("="*60)
    
    for model_name, results in trainer.model_results.items():
        print(f"\n{model_name}:")
        print(f"  Test R²: {results['test_r2']:.4f}")
        print(f"  Test RMSE: {results['test_rmse']:.4f}")
    
    return trainer


if __name__ == "__main__":
    results = main()
#%%