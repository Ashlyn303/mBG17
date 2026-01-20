# %%
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import re
from collections import Counter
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

# -------------------------------------------------------------------------
# Update this list to your files.
CSV_FILES = [
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/usalign_alignment_pLDDT_0_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/usalign_alignment_pLDDT_0_16436_combined_data.csv'
]

# Where to save results
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/linear_regression_analysis_BBWT'

os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_AA_THRESHOLD = 50  # Minimum amino acid observations per position
AA_LIST = list('ACDEFGHIKLMNPQRSTVWY-')  # Include gap character

# --- NEW: feature toggles ---
USE_SECONDARY_STRUCTURE_FILTER = False     # apply the H-threshold filter
USE_TM_SCORE_WEIGHTING = False            # scaffold for later; keep off for now

# --- NEW: helicity filter thresholds ---
SS_HELIX_WINDOW = 10      # look at the first 10 secondary-structure symbols
SS_HELIX_FRAC_MIN = 0.30  # require ≥40% 'H' (≈ "4 H out of 10")

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def parse_plddt_value(plddt_str):
    """Parse pLDDT which might be already a float or a string list of floats."""
    if pd.isna(plddt_str):
        return None
    plddt_str = str(plddt_str).strip()
    try:
        return float(plddt_str)
    except ValueError:
        pass
    if plddt_str.startswith('[') and plddt_str.endswith(']'):
        try:
            values_str = plddt_str[1:-1]
            values = [float(x.strip()) for x in values_str.split(',') if x.strip()]
            return np.mean(values) if values else None
        except (ValueError, IndexError):
            pass
    numbers = re.findall(r'-?\d+\.?\d*', plddt_str)
    if numbers:
        try:
            values = [float(x) for x in numbers]
            return np.mean(values)
        except ValueError:
            pass
    return None

VALID_AA_PATTERN = re.compile(r"[ACDEFGHIKLMNPQRSTVWY\-]+")

def _is_valid_seq(s):
    if pd.isna(s):
        return False
    s = str(s).strip()
    if not s:
        return False
    return bool(VALID_AA_PATTERN.fullmatch(s))

def process_aligned_sequence(sequence):
    """Return cleaned sequence; preserve gaps for positional information."""
    if pd.isna(sequence):
        return None
    sequence = str(sequence).strip()
    return sequence if sequence else None

def pick_final_query_seq(row):
    """
    NEW SCHEMA (preferred):
      - Final_Query_Peptide (preferred)
      - else orient-based: Final_Orientation -> Query_Peptide_Alignment / Query_Peptide_Flipped
      - else Query_Peptide_Alignment
      - else sequence
    LEGACY (fallback):
      - Original seq. or parse from Final_Structural_Alignment (handled in loader)
    """
    cand = row.get("Final_Query_Peptide")
    if _is_valid_seq(cand):
        return cand

    orient = row.get("Final_Orientation", "")
    if orient == "Original":
        cand = row.get("Query_Peptide_Alignment")
    elif orient == "Flipped":
        cand = row.get("Query_Peptide_Flipped")
    if _is_valid_seq(cand):
        return cand

    cand = row.get("Query_Peptide_Alignment")
    if _is_valid_seq(cand):
        return cand

    cand = row.get("sequence") or row.get("Original seq.") or row.get("Original Seq.")
    if _is_valid_seq(cand):
        return cand

    return None

# --- NEW: secondary-structure helicity filter ---
def row_passes_ss_filter(row):
    """
    Return True if the row passes the helicity threshold in `secondary_structure`.
    Uses the first SS_HELIX_WINDOW characters (or shorter if the string is shorter).
    Strict: missing/empty SS fails the filter.
    """
    ss = row.get("secondary_structure")
    if pd.isna(ss):
        return False
    ss = str(ss).strip()
    if not ss:
        return False
    window = ss[:SS_HELIX_WINDOW]
    denom = max(1, min(len(ss), SS_HELIX_WINDOW))
    h_count = sum(1 for ch in window if ch == 'H')
    return (h_count / denom) >= SS_HELIX_FRAC_MIN

# --- NEW: TM-score weighting scaffold ---
def tm_score_to_weight(tm):
    """
    Maps TM in [0,1] → weight. Currently identity mapping (clamped).
    Customize if you want a nonlinear emphasis (e.g., weight=tm**2).
    """
    if tm is None or pd.isna(tm):
        return 1.0
    try:
        tm = float(tm)
    except Exception:
        return 1.0
    tm = max(0.0, min(1.0, tm))
    return tm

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
        self.sample_weights = None  # NEW

    def load_data(self):
        """Load and combine data from multiple CSV files"""
        combined_data = []
        file_info = []

        print("Loading CSV files with alignment data...")
        for file_path in self.csv_files:
            try:
                df = pd.read_csv(file_path)
                print(f"Loaded {os.path.basename(file_path)}: {len(df)} rows")

                plddt_column = self._find_plddt_column(df)

                new_required_any = [
                    "Final_Query_Peptide", "Query_Peptide_Alignment",
                    "Query_Peptide_Flipped", "sequence"
                ]
                has_new = (plddt_column in df.columns) and any(col in df.columns for col in new_required_any)

                has_legacy = ("Final_Structural_Alignment" in df.columns and
                              ("Original seq." in df.columns or "Original Seq." in df.columns))

                if not (has_new or has_legacy):
                    print(f"Warning: Unrecognized schema in {os.path.basename(file_path)}")
                    continue

                df['source_file'] = os.path.basename(file_path)
                df['pLDDT_column_name'] = plddt_column
                df['__schema__'] = 'new' if has_new else 'legacy'

                combined_data.append(df)
                file_info.append((file_path, len(df), 'new' if has_new else 'legacy'))

            except Exception as e:
                print(f"Error loading {os.path.basename(file_path)}: {e}")

        if not combined_data:
            raise ValueError("No valid CSV files were loaded")

        self.data = pd.concat(combined_data, ignore_index=True)
        print(f"\nCombined dataset: {len(self.data)} total rows from {len(combined_data)} files")
        for file_path, row_count, schema in file_info:
            print(f"  {os.path.basename(file_path)}: {row_count} rows [{schema}]")

        return self.data

    def _find_plddt_column(self, df):
        """Find pLDDT column in dataframe (prefer exact 'pLDDT')."""
        if "pLDDT" in df.columns:
            return "pLDDT"
        for col in df.columns:
            if 'plddt' in col.lower():
                return col
        return None

    def process_sequences(self):
        """Process sequences and extract pLDDT values (new + legacy schema)."""
        sequences = []
        plddt_values = []
        alignment_examples = []
        sample_weights = []  # NEW

        # Counters for SS-filter reporting
        ss_checked = 0
        ss_kept = 0
        ss_dropped = 0

        print("\nProcessing sequences with alignment data...")

        for idx, row in self.data.iterrows():
            plddt_col = row['pLDDT_column_name']
            plddt_val = parse_plddt_value(row[plddt_col])
            if plddt_val is None:
                continue

            # Optional secondary-structure filter
            if USE_SECONDARY_STRUCTURE_FILTER:
                ss_checked += 1
                if not row_passes_ss_filter(row):
                    ss_dropped += 1
                    continue
                ss_kept += 1

            # Determine aligned sequence (new or legacy)
            aligned_seq = None
            if row.get('__schema__') == 'new':
                aligned_seq = pick_final_query_seq(row)
            else:
                alignment_str = row.get('Final_Structural_Alignment')
                if pd.notna(alignment_str):
                    m = re.search(r"\('.*?', '.*?', '(.*?)'\)", str(alignment_str))
                    if m:
                        aligned_seq = m.group(1)
                if not aligned_seq:
                    aligned_seq = row.get('Original seq.') or row.get('Original Seq.')

            aligned_seq = process_aligned_sequence(aligned_seq)
            if not aligned_seq:
                continue

            if len(alignment_examples) < 5:
                src_seq = row.get('sequence', row.get('Original seq.', row.get('Original Seq.', 'N/A')))
                alignment_examples.append({
                    'index': idx,
                    'original': str(src_seq) if pd.notna(src_seq) else 'N/A',
                    'alignment_full': row.get('Final_Structural_Alignment', '(new schema)'),
                    'aligned_seq': aligned_seq,
                    'plddt': plddt_val
                })

            sequences.append(aligned_seq)
            plddt_values.append(plddt_val)

            # NEW: collect per-row weight for TM-score weighting
            if USE_TM_SCORE_WEIGHTING:
                w = tm_score_to_weight(row.get("tm_score") or row.get("TM_score") or row.get("TMScore"))
            else:
                w = 1.0
            sample_weights.append(w)

        self.sequences = np.array(sequences)
        self.plddt_values = np.array(plddt_values)
        self.sample_weights = np.array(sample_weights) if sample_weights else None

        print(f"Processed sequences: {len(self.sequences)} valid sequence-pLDDT pairs")
        if USE_SECONDARY_STRUCTURE_FILTER:
            print(f"Secondary-structure filter: checked={ss_checked}, kept={ss_kept}, dropped={ss_dropped}")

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

    # def analyze_position_content(self):
    #     """Analyze amino acid content at each position"""
    #     print(f"\n{'='*80}")
    #     print(" POSITION-WISE AMINO ACID ANALYSIS ".center(80, "="))
    #     print(f"{'='*80}")

    #     total_sequences = len(self.sequences)

    #     for pos in range(self.sequence_length):
    #         aa_counter = Counter()
    #         gap_count = 0

    #         for seq in self.sequences:
    #             char = seq[pos]
    #             if char == '-':
    #                 gap_count += 1
    #             else:
    #                 aa_counter[char] += 1

    #         self.position_aa_counts[pos] = aa_counter
    #         self.position_gap_counts[pos] = gap_count

    #     print(f"Position analysis (Total sequences: {total_sequences}):")
    #     print(f"{'Pos':>3} | {'Gap%':>5} | {'AA count':>8} | {'Most common AA':>15} | {'AA diversity':>12}")
    #     print("-" * 65)

    #     positions_to_exclude = []

    #     for pos in range(self.sequence_length):
    #         gap_count = self.position_gap_counts[pos]
    #         aa_counts = self.position_aa_counts[pos]
    #         total_aa_count = sum(aa_counts.values())
    #         gap_percentage = (gap_count / total_sequences) * 100

    #         if aa_counts:
    #             most_common_aa, most_common_count = aa_counts.most_common(1)[0]
    #             aa_diversity = len(aa_counts)
    #             most_common_info = f"{most_common_aa}({most_common_count})"
    #         else:
    #             most_common_info = "None"
    #             aa_diversity = 0

    #         exclude_reason = ""
    #         if total_aa_count < MIN_AA_THRESHOLD:
    #             positions_to_exclude.append(pos)
    #             exclude_reason = " [EXCLUDE: low AA count]"
    #         elif gap_percentage > 90:
    #             positions_to_exclude.append(pos)
    #             exclude_reason = " [EXCLUDE: >90% gaps]"

    #         print(f"{pos+1:3d} | {gap_percentage:5.1f} | {total_aa_count:8d} | {most_common_info:>15} | {aa_diversity:12d}{exclude_reason}")

    #     self.valid_positions = [pos for pos in range(self.sequence_length) if pos not in positions_to_exclude]

    #     print(f"\nPositions to include in modeling: {len(self.valid_positions)} out of {self.sequence_length}")

    #     self.create_sequence_logos()
    #     return self.valid_positions


    # def analyze_position_content(self, n_top_positions=10):
    #     """
    #     Analyze amino acid content at each position and select top N most informative
        
    #     Parameters
    #     ----------
    #     n_top_positions : int
    #         Number of top positions to keep (default: 10)
    #     """
    #     print(f"\n{'='*80}")
    #     print(" POSITION-WISE AMINO ACID ANALYSIS ".center(80, "="))
    #     print(f"{'='*80}")
        
    #     total_sequences = len(self.sequences)
        
    #     # First pass: analyze all positions
    #     for pos in range(self.sequence_length):
    #         aa_counter = Counter()
    #         gap_count = 0
            
    #         for seq in self.sequences:
    #             char = seq[pos]
    #             if char == '-':
    #                 gap_count += 1
    #             else:
    #                 aa_counter[char] += 1
            
    #         self.position_aa_counts[pos] = aa_counter
    #         self.position_gap_counts[pos] = gap_count
        
    #     print(f"Position analysis (Total sequences: {total_sequences}):")
    #     print(f"{'Pos':>3} | {'Gap%':>5} | {'AA count':>8} | {'Most common AA':>15} | {'AA diversity':>12}")
    #     print("-" * 65)
        
    #     # Exclude positions with too few AAs or too many gaps (basic filtering)
    #     positions_to_exclude = []
    #     for pos in range(self.sequence_length):
    #         gap_count = self.position_gap_counts[pos]
    #         aa_counts = self.position_aa_counts[pos]
    #         total_aa_count = sum(aa_counts.values())
    #         gap_percentage = (gap_count / total_sequences) * 100
            
    #         if aa_counts:
    #             most_common_aa, most_common_count = aa_counts.most_common(1)[0]
    #             aa_diversity = len(aa_counts)
    #             most_common_info = f"{most_common_aa}({most_common_count})"
    #         else:
    #             most_common_info = "None"
    #             aa_diversity = 0
            
    #         exclude_reason = ""
    #         if total_aa_count < MIN_AA_THRESHOLD:
    #             positions_to_exclude.append(pos)
    #             exclude_reason = " [EXCLUDE: low AA count]"
    #         elif gap_percentage > 90:
    #             positions_to_exclude.append(pos)
    #             exclude_reason = " [EXCLUDE: >90% gaps]"
            
    #         print(f"{pos+1:3d} | {gap_percentage:5.1f} | {total_aa_count:8d} | {most_common_info:>15} | {aa_diversity:12d}{exclude_reason}")
        
    #     # Get candidate positions (after basic filtering)
    #     candidate_positions = [pos for pos in range(self.sequence_length) if pos not in positions_to_exclude]
        
    #     print(f"\nCandidate positions after basic filtering: {len(candidate_positions)} out of {self.sequence_length}")
        
    #     # =========================================================================
    #     # NEW: Rank positions by informativeness and select top N
    #     # =========================================================================
        
    #     if len(candidate_positions) <= n_top_positions:
    #         print(f"⚠️  Only {len(candidate_positions)} candidates, keeping all")
    #         self.valid_positions = candidate_positions
    #     else:
    #         print(f"\n{'='*80}")
    #         print(f" SELECTING TOP {n_top_positions} MOST INFORMATIVE POSITIONS ".center(80, "="))
    #         print(f"{'='*80}")
            
    #         # Score each candidate position
    #         position_scores = {}
            
    #         for pos in candidate_positions:
    #             # Calculate multiple metrics
    #             aa_counts = self.position_aa_counts[pos]
    #             gap_count = self.position_gap_counts[pos]
    #             total_aa_count = sum(aa_counts.values())
                
    #             # Metric 1: Entropy (diversity)
    #             if total_aa_count > 0:
    #                 aa_probs = np.array([count / total_aa_count for count in aa_counts.values()])
    #                 entropy = -np.sum(aa_probs * np.log2(aa_probs + 1e-10))
    #             else:
    #                 entropy = 0.0
                
    #             # Metric 2: Non-gap percentage (prefer positions with fewer gaps)
    #             non_gap_pct = (total_sequences - gap_count) / total_sequences
                
    #             # Metric 3: F-statistic (correlation with pLDDT)
    #             # One-hot encode this position
    #             unique_aas = list(aa_counts.keys())
    #             if len(unique_aas) > 1:  # Need at least 2 different AAs
    #                 X_pos = np.zeros((len(self.sequences), len(unique_aas)))
    #                 aa_to_idx = {aa: i for i, aa in enumerate(unique_aas)}
                    
    #                 for seq_idx, seq in enumerate(self.sequences):
    #                     char = seq[pos]
    #                     if char != '-' and char in aa_to_idx:
    #                         X_pos[seq_idx, aa_to_idx[char]] = 1
                    
    #                 try:
    #                     # Get pLDDT values
    #                     y = np.array(self.plddt_values)
    #                     f_scores, _ = f_regression(X_pos, y)
    #                     f_statistic = np.max(f_scores)
    #                 except:
    #                     f_statistic = 0.0
    #             else:
    #                 f_statistic = 0.0
                
    #             # Combined score (weighted average)
    #             # F-statistic is most important, then entropy, then non-gap percentage
    #             combined_score = (
    #                 0.60 * f_statistic +  # Most important: correlation with pLDDT
    #                 0.25 * entropy * 100 +  # Diversity (scaled up)
    #                 0.15 * non_gap_pct * 100  # Few gaps (scaled up)
    #             )
                
    #             position_scores[pos] = {
    #                 'combined': combined_score,
    #                 'f_statistic': f_statistic,
    #                 'entropy': entropy,
    #                 'non_gap_pct': non_gap_pct,
    #                 'aa_diversity': len(aa_counts)
    #             }
            
    #         # Sort by combined score
    #         sorted_positions = sorted(position_scores.items(), 
    #                                 key=lambda x: x[1]['combined'], 
    #                                 reverse=True)
            
    #         # Select top N
    #         top_positions = [pos for pos, scores in sorted_positions[:n_top_positions]]
            
    #         # Print ranking
    #         print(f"\nTop {n_top_positions} positions by combined score:")
    #         print(f"{'Rank':>4} | {'Pos':>3} | {'Combined':>10} | {'F-stat':>10} | {'Entropy':>8} | {'Non-gap%':>9} | {'AA Div':>7}")
    #         print("-" * 75)
            
    #         for rank, (pos, scores) in enumerate(sorted_positions[:n_top_positions], 1):
    #             print(f"{rank:4d} | {pos+1:3d} | {scores['combined']:10.2f} | "
    #                 f"{scores['f_statistic']:10.2f} | {scores['entropy']:8.3f} | "
    #                 f"{scores['non_gap_pct']*100:8.1f}% | {scores['aa_diversity']:7d}")
            
    #         # Store selected positions
    #         self.valid_positions = sorted(top_positions)  # Sort for consistency
            
    #         print(f"\n✓ Selected {len(self.valid_positions)} positions: {[p+1 for p in self.valid_positions]}")
    #         print(f"  (0-indexed: {self.valid_positions})")
            
    #         # Save position selection info
    #         if hasattr(self, 'output_dir'):
    #             import os
    #             selection_file = os.path.join(self.output_dir, 'selected_positions_info.txt')
    #             with open(selection_file, 'w') as f:
    #                 f.write(f"Top {n_top_positions} Selected Positions\n")
    #                 f.write("="*70 + "\n\n")
    #                 f.write("Selection Criteria:\n")
    #                 f.write("  - F-statistic (60%): Correlation with pLDDT\n")
    #                 f.write("  - Entropy (25%): Amino acid diversity\n")
    #                 f.write("  - Non-gap % (15%): Fewer gaps preferred\n\n")
    #                 f.write("Rank | Pos | Combined | F-stat | Entropy | Non-gap% | AA Div\n")
    #                 f.write("-"*70 + "\n")
    #                 for rank, (pos, scores) in enumerate(sorted_positions[:n_top_positions], 1):
    #                     f.write(f"{rank:4d} | {pos+1:3d} | {scores['combined']:8.2f} | "
    #                         f"{scores['f_statistic']:7.2f} | {scores['entropy']:7.3f} | "
    #                         f"{scores['non_gap_pct']*100:7.1f}% | {scores['aa_diversity']:6d}\n")
                    
    #                 f.write(f"\nSelected positions (1-indexed): {[p+1 for p in self.valid_positions]}\n")
    #                 f.write(f"Selected positions (0-indexed): {self.valid_positions}\n")
                
    #             print(f"\n  Selection info saved to: {selection_file}")
        
    #     print(f"\n{'='*80}")
    #     print(f"FINAL: Using {len(self.valid_positions)} positions for modeling")
    #     print(f"{'='*80}")
        
    #     self.create_sequence_logos()
        
    #     return self.valid_positions

    def analyze_position_content(self, n_top_positions=10):
        """
        Analyze amino acid content at each position and select a consecutive block
        of top N most informative positions for modeling.

        Parameters
        ----------
        n_top_positions : int
            Length of the consecutive window to keep (default: 10)
        """
        print(f"\n{'='*80}")
        print(" POSITION-WISE AMINO ACID ANALYSIS ".center(80, "="))
        print(f"{'='*80}")

        total_sequences = len(self.sequences)

        # First pass: analyze all positions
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

        print(f"Position analysis (Total sequences: {total_sequences}):")
        print(f"{'Pos':>3} | {'Gap%':>5} | {'AA count':>8} | {'Most common AA':>15} | {'AA diversity':>12}")
        print("-" * 65)

        # Exclude positions with too few AAs or too many gaps (basic filtering)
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

        # Candidate positions (after basic filtering)
        candidate_positions = [pos for pos in range(self.sequence_length) if pos not in positions_to_exclude]
        print(f"\nCandidate positions after basic filtering: {len(candidate_positions)} out of {self.sequence_length}")

        # Edge cases: not enough length left to form a full window
        if self.sequence_length < n_top_positions:
            print(f"⚠️  Sequence length ({self.sequence_length}) < requested window ({n_top_positions}). Keeping all candidates.")
            self.valid_positions = candidate_positions
            print(f"\n{'='*80}")
            print(f"FINAL: Using {len(self.valid_positions)} positions for modeling (non-consecutive fallback)")
            print(f"{'='*80}")
            self.create_sequence_logos()
            return self.valid_positions

        # =========================================================================
        # Compute per-position informativeness scores (same metrics as before)
        # =========================================================================
        position_scores = {}
        for pos in range(self.sequence_length):
            if pos in positions_to_exclude:
                # Mark excluded with sentinel values to make window scoring easy
                position_scores[pos] = {
                    'combined': -np.inf,
                    'f_statistic': 0.0,
                    'entropy': 0.0,
                    'non_gap_pct': 0.0,
                    'aa_diversity': 0
                }
                continue

            aa_counts = self.position_aa_counts[pos]
            gap_count = self.position_gap_counts[pos]
            total_aa_count = sum(aa_counts.values())

            # Metric 1: Entropy (diversity)
            if total_aa_count > 0:
                aa_probs = np.array([count / total_aa_count for count in aa_counts.values()])
                entropy = -np.sum(aa_probs * np.log2(aa_probs + 1e-10))
            else:
                entropy = 0.0

            # Metric 2: Non-gap percentage
            non_gap_pct = (total_sequences - gap_count) / total_sequences

            # Metric 3: F-statistic vs pLDDT (one-hot for this position)
            unique_aas = list(aa_counts.keys())
            if len(unique_aas) > 1:
                X_pos = np.zeros((len(self.sequences), len(unique_aas)))
                aa_to_idx = {aa: i for i, aa in enumerate(unique_aas)}
                for seq_idx, seq in enumerate(self.sequences):
                    ch = seq[pos]
                    if ch != '-' and ch in aa_to_idx:
                        X_pos[seq_idx, aa_to_idx[ch]] = 1
                try:
                    y = np.array(self.plddt_values)
                    f_scores, _ = f_regression(X_pos, y)
                    f_statistic = float(np.max(f_scores)) if f_scores is not None else 0.0
                except Exception:
                    f_statistic = 0.0
            else:
                f_statistic = 0.0

            combined = 0.60 * f_statistic + 0.25 * entropy * 100 + 0.15 * non_gap_pct * 100

            position_scores[pos] = {
                'combined': combined,
                'f_statistic': f_statistic,
                'entropy': entropy,
                'non_gap_pct': non_gap_pct,
                'aa_diversity': len(aa_counts)
            }

        # =========================================================================
        # NEW: Choose the best consecutive window of length n_top_positions
        # =========================================================================
        best = None  # (score, avg_non_gap, avg_entropy, start_idx, window_positions, window_stats)
        for start in range(0, self.sequence_length - n_top_positions + 1):
            window = list(range(start, start + n_top_positions))
            # If any excluded (combined = -inf), skip this window
            if any(position_scores[p]['combined'] == -np.inf for p in window):
                continue

            # Primary objective: maximize sum of combined scores
            combined_sum = float(np.sum([position_scores[p]['combined'] for p in window]))

            # Tie-breakers (in order):
            # 1) higher average non-gap%
            avg_non_gap = float(np.mean([position_scores[p]['non_gap_pct'] for p in window]))
            # 2) higher average entropy
            avg_entropy = float(np.mean([position_scores[p]['entropy'] for p in window]))
            # 3) earlier start (implicit by comparison ordering)

            candidate = (combined_sum, avg_non_gap, avg_entropy, start, window, {
                'combined_sum': combined_sum,
                'avg_non_gap_pct': 100.0 * avg_non_gap,
                'avg_entropy': avg_entropy,
                'avg_f_stat': float(np.mean([position_scores[p]['f_statistic'] for p in window])),
            })

            if best is None or candidate > best:
                best = candidate

        if best is None:
            # No valid fully-consecutive window survived filtering → graceful fallback:
            print("⚠️  No valid fully-consecutive window after filtering.")
            print("    Falling back to the longest consecutive run of candidates up to N.")
            # Build longest run(s) from candidate_positions
            runs = []
            cur = []
            prev = None
            for p in candidate_positions:
                if prev is None or p == prev + 1:
                    cur.append(p)
                else:
                    if cur:
                        runs.append(cur)
                    cur = [p]
                prev = p
            if cur:
                runs.append(cur)
            # Choose the run with best sum of combined scores (capped at N)
            best_run = None
            best_score = -np.inf
            for run in runs:
                for i in range(0, max(1, len(run) - n_top_positions + 1)):
                    w = run[i:i + n_top_positions]
                    s = float(np.sum([position_scores[p]['combined'] for p in w]))
                    if s > best_score:
                        best_score = s
                        best_run = w
            if not best_run:
                best_run = runs[0] if runs else []
            self.valid_positions = sorted(best_run)
        else:
            _, _, _, start_idx, window_positions, window_stats = best
            self.valid_positions = sorted(window_positions)

            print(f"\n{'='*80}")
            print(f" SELECTED CONSECUTIVE WINDOW (length={n_top_positions}) ".center(80, "="))
            print(f"{'='*80}")
            print(f"Start–End (1-indexed): {start_idx+1}–{start_idx+n_top_positions}")
            print(f"Selected positions (1-indexed): {[p+1 for p in self.valid_positions]}")
            print(f"Scores: sum(combined)={window_stats['combined_sum']:.2f}, "
                f"avg(non-gap%)={window_stats['avg_non_gap_pct']:.1f}%, "
                f"avg(entropy)={window_stats['avg_entropy']:.3f}, "
                f"avg(F-stat)={window_stats['avg_f_stat']:.2f}")

            # Optional: print a small table for the window
            print(f"\n{'Pos':>3} | {'Combined':>10} | {'F-stat':>10} | {'Entropy':>8} | {'Non-gap%':>9} | {'AA Div':>7}")
            print("-" * 75)
            for p in self.valid_positions:
                s = position_scores[p]
                print(f"{p+1:3d} | {s['combined']:10.2f} | {s['f_statistic']:10.2f} | "
                    f"{s['entropy']:8.3f} | {s['non_gap_pct']*100:8.1f}% | {s['aa_diversity']:7d}")

        # Save selection info
        if hasattr(self, 'output_dir'):
            import os
            selection_file = os.path.join(self.output_dir, 'selected_positions_info.txt')
            with open(selection_file, 'w') as f:
                f.write(f"Consecutive Window Selection (N={n_top_positions})\n")
                f.write("="*70 + "\n\n")
                f.write("Per-position score = 0.60*F + 0.25*Entropy*100 + 0.15*NonGap%*100\n")
                if len(self.valid_positions) > 0:
                    start = min(self.valid_positions)
                    f.write(f"Start–End (1-indexed): {start+1}–{start+n_top_positions}\n")
                    f.write(f"Selected positions (1-indexed): {[p+1 for p in self.valid_positions]}\n\n")
                    f.write("Pos | Combined | F-stat | Entropy | Non-gap% | AA Div\n")
                    f.write("-"*60 + "\n")
                    for p in self.valid_positions:
                        s = position_scores[p]
                        f.write(f"{p+1:3d} | {s['combined']:8.2f} | {s['f_statistic']:7.2f} | "
                                f"{s['entropy']:7.3f} | {s['non_gap_pct']*100:7.1f}% | {s['aa_diversity']:6d}\n")

            print(f"\n  Selection info saved to: {selection_file}")

        print(f"\n{'='*80}")
        print(f"FINAL: Using {len(self.valid_positions)} consecutive positions for modeling")
        print(f"{'='*80}")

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

        high_plddt_indices = self.plddt_values >= 75
        low_plddt_indices = self.plddt_values <= 50

        high_plddt_sequences = self.sequences[high_plddt_indices]
        low_plddt_sequences = self.sequences[low_plddt_indices]

        print(f"High confidence sequences (pLDDT ≥ 75): {len(high_plddt_sequences)}")
        print(f"Low confidence sequences (pLDDT ≤ 50): {len(low_plddt_sequences)}")

        if len(high_plddt_sequences) == 0 or len(low_plddt_sequences) == 0:
            print("Insufficient sequences for logo comparison - skipping sequence logos")
            return

        def create_frequency_matrix(sequences, valid_positions):
            matrix = {}
            for pos in valid_positions:
                aa_counts = Counter()
                total_seqs = 0
                for seq in sequences:
                    if pos < len(seq):
                        aa = seq[pos]
                        if aa != '-':
                            aa_counts[aa] += 1
                            total_seqs += 1
                if total_seqs > 0:
                    matrix[pos] = {aa: count/total_seqs for aa, count in aa_counts.items()}
                else:
                    matrix[pos] = {}
            return matrix

        high_freq_matrix = create_frequency_matrix(high_plddt_sequences, self.valid_positions)
        low_freq_matrix = create_frequency_matrix(low_plddt_sequences, self.valid_positions)

        fig, axes = plt.subplots(2, 1, figsize=(20, 12))
        self._plot_sequence_logo(high_freq_matrix, axes[0], 'High Confidence (pLDDT ≥ 75)', 'blue')
        self._plot_sequence_logo(low_freq_matrix, axes[1], 'Low Confidence (pLDDT ≤ 50)', 'red')
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/sequence_logos_plddt_comparison.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()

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
        positions = sorted(freq_matrix.keys())
        bottom = np.zeros(len(positions))
        all_aas = set()
        for pos_freqs in freq_matrix.values():
            all_aas.update(pos_freqs.keys())
        all_aas = sorted(list(all_aas))

        aa_colors = {
            'A': '#1f77b4', 'V': '#1f77b4', 'L': '#1f77b4', 'I': '#1f77b4', 'M': '#1f77b4',
            'F': '#ff7f0e', 'W': '#ff7f0e', 'Y': '#ff7f0e',
            'S': '#2ca02c', 'T': '#2ca02c', 'N': '#2ca02c', 'Q': '#2ca02c', 'C': '#2ca02c',
            'K': '#d62728', 'R': '#d62728', 'H': '#d62728',
            'D': '#9467bd', 'E': '#9467bd',
            'G': '#8c564b', 'P': '#8c564b'
        }

        threshold = 0.1  # label threshold
        for aa in all_aas:
            heights = []
            for pos in positions:
                heights.append(freq_matrix[pos].get(aa, 0))
            bars = ax.bar(range(len(positions)), heights, bottom=bottom,
                          color=aa_colors.get(aa, 'gray'), alpha=0.5, width=0.8)
            for i, (bar, h) in enumerate(zip(bars, heights)):
                if h > threshold:
                    ax.text(bar.get_x() + bar.get_width()/2, bottom[i] + h/2,
                            aa, ha='center', va='center', fontsize=25, color='black')
            bottom += np.array(heights)

        ax.set_xlabel('Position')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{title} - Sequence Logo')
        ax.set_xticks(range(len(positions)))
        ax.set_xticklabels([str(pos+1) for pos in positions])
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        if len(all_aas) <= 10:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        return ax

class DeviationFeatureEncoder:
    """
    Encodes 1-, 2-, and 3-body categorical features as deviations from a reference
    so the reference sequence encodes to a zero vector and predicts the intercept.

    Parameters
    ----------
    sequences : list[str]
    valid_positions : list[int]
    reference_sequence : str
    drop_aa : str, default '-'
        Character treated as gap; excluded from vocab and interactions.
    pair_mode : {'none','adjacent','all'}, default 'adjacent'
    pair_vocab : {'observed','full','topk'}, default 'observed'
    pair_topk : int, default 200
        Used only when pair_vocab='topk': keep top-K dipeptides per (i,j).
    triplet_mode : {'none','adjacent','all'}, default 'adjacent'
    triplet_vocab : {'observed','full','topk'}, default 'observed'
    triplet_topk : int, default 200
        Used only when triplet_vocab='topk': keep top-K tripeptides per (i,j,k).
    """

    def __init__(self,
                 sequences,
                 valid_positions,
                 reference_sequence,
                 drop_aa='-',
                 pair_mode='adjacent',
                 pair_vocab='observed',
                 pair_topk=200,
                 triplet_mode='adjacent',
                 triplet_vocab='observed',
                 triplet_topk=200):

        self.sequences = sequences
        self.valid_positions = list(valid_positions)
        self.reference_sequence = reference_sequence
        self.drop_aa = drop_aa

        self.pair_mode = pair_mode
        self.pair_vocab = pair_vocab
        self.pair_topk = pair_topk

        self.triplet_mode = triplet_mode
        self.triplet_vocab = triplet_vocab
        self.triplet_topk = triplet_topk

        # ---------- Build 1-body alphabet (exclude gaps) ----------
        aa_set = set()
        for seq in sequences:
            for pos in self.valid_positions:
                if pos < len(seq):
                    aa = seq[pos]
                    if aa != self.drop_aa:
                        aa_set.add(aa)
        self.amino_acids = sorted(aa_set)  # usually 20

        # ---------- Define position pairs and triples ----------
        vp = self.valid_positions
        if pair_mode == 'none':
            self.pairs = []
        elif pair_mode == 'adjacent':
            self.pairs = [(vp[i], vp[i+1]) for i in range(len(vp)-1)]
        elif pair_mode == 'all':
            self.pairs = [(vp[i], vp[j]) for i in range(len(vp)) for j in range(i+1, len(vp))]
        else:
            raise ValueError("pair_mode must be 'none','adjacent','all'")

        if triplet_mode == 'none':
            self.triples = []
        elif triplet_mode == 'adjacent':
            self.triples = [(vp[i], vp[i+1], vp[i+2]) for i in range(len(vp)-2)]
        elif triplet_mode == 'all':
            self.triples = []
            for i in range(len(vp)):
                for j in range(i+1, len(vp)):
                    for k in range(j+1, len(vp)):
                        self.triples.append((vp[i], vp[j], vp[k]))
        else:
            raise ValueError("triplet_mode must be 'none','adjacent','all'")

        # ---------- Reference per-site / per-pair / per-triple ----------
        self.ref_pos_aa = {pos: (reference_sequence[pos] if pos < len(reference_sequence) else self.drop_aa)
                           for pos in self.valid_positions}

        def safe_cat(a, b):   return None if (a == self.drop_aa or b == self.drop_aa) else (a + b)
        def safe_cat3(a, b, c): return None if (a == self.drop_aa or b == self.drop_aa or c == self.drop_aa) else (a + b + c)

        self.ref_pair_aa = {}
        for (i, j) in self.pairs:
            ai = self.ref_pos_aa.get(i, self.drop_aa)
            aj = self.ref_pos_aa.get(j, self.drop_aa)
            self.ref_pair_aa[(i, j)] = safe_cat(ai, aj)

        self.ref_triplet_aa = {}
        for (i, j, k) in self.triples:
            ai = self.ref_pos_aa.get(i, self.drop_aa)
            aj = self.ref_pos_aa.get(j, self.drop_aa)
            ak = self.ref_pos_aa.get(k, self.drop_aa)
            self.ref_triplet_aa[(i, j, k)] = safe_cat3(ai, aj, ak)

        # ---------- Build vocabularies ----------
        from collections import Counter

        # 2-body vocab
        if self.pairs:
            if self.pair_vocab == 'full':
                self.dipeptides = [a+b for a in self.amino_acids for b in self.amino_acids]
                self.pair_to_vocab = {p: set(self.dipeptides) for p in self.pairs}
            else:
                # observed/topk
                self.pair_to_vocab = {}
                for (i, j) in self.pairs:
                    cnt = Counter()
                    for seq in sequences:
                        if i < len(seq) and j < len(seq):
                            ai, aj = seq[i], seq[j]
                            if ai != self.drop_aa and aj != self.drop_aa:
                                cnt[ai+aj] += 1
                    if self.pair_vocab == 'observed':
                        vocab = set(cnt.keys())
                    elif self.pair_vocab == 'topk':
                        vocab = set([p for p, _ in cnt.most_common(self.pair_topk)])
                    else:
                        raise ValueError("pair_vocab must be 'observed','full','topk'")
                    # always include the reference dp if defined
                    ref_dp = self.ref_pair_aa[(i, j)]
                    if ref_dp is not None:
                        vocab.add(ref_dp)
                    self.pair_to_vocab[(i, j)] = sorted(vocab)
        else:
            self.pair_to_vocab = {}

        # 3-body vocab
        if self.triples:
            if self.triplet_vocab == 'full':
                self.tripeptides = [a+b+c for a in self.amino_acids for b in self.amino_acids for c in self.amino_acids]
                self.triple_to_vocab = {t: set(self.tripeptides) for t in self.triples}
            else:
                self.triple_to_vocab = {}
                for (i, j, k) in self.triples:
                    cnt = Counter()
                    for seq in sequences:
                        if i < len(seq) and j < len(seq) and k < len(seq):
                            ai, aj, ak = seq[i], seq[j], seq[k]
                            if ai != self.drop_aa and aj != self.drop_aa and ak != self.drop_aa:
                                cnt[ai+aj+ak] += 1
                    if self.triplet_vocab == 'observed':
                        vocab = set(cnt.keys())
                    elif self.triplet_vocab == 'topk':
                        vocab = set([t for t, _ in cnt.most_common(self.triplet_topk)])
                    else:
                        raise ValueError("triplet_vocab must be 'observed','full','topk'")
                    # include the reference tri if defined
                    ref_tri = self.ref_triplet_aa[(i, j, k)]
                    if ref_tri is not None:
                        vocab.add(ref_tri)
                    self.triple_to_vocab[(i, j, k)] = sorted(vocab)
        else:
            self.triple_to_vocab = {}

        # ---------- Feature names ----------
        feat_names = []
        # 1-body
        for pos in self.valid_positions:
            for aa in self.amino_acids:
                feat_names.append(f"pos{pos+1}_{aa}")
        # 2-body
        for (i, j), vocab in self.pair_to_vocab.items():
            for dp in vocab:
                feat_names.append(f"pos{i+1}pos{j+1}_{dp}")
        # 3-body
        for (i, j, k), vocab in self.triple_to_vocab.items():
            for tri in vocab:
                feat_names.append(f"pos{i+1}pos{j+1}pos{k+1}_{tri}")

        self.feature_names = feat_names

    # ---------------- Encoding ----------------
    def encode_features(self):
        X = [self._encode_one(seq) for seq in self.sequences]
        return np.array(X, dtype=float)

    def _encode_one(self, seq: str):
        row = []

        # 1-body
        for pos in self.valid_positions:
            seq_aa = seq[pos] if pos < len(seq) else self.drop_aa
            ref_aa = self.ref_pos_aa[pos]
            for aa in self.amino_acids:
                s = 1.0 if (seq_aa == aa) else 0.0
                r = 1.0 if (ref_aa == aa) else 0.0
                row.append(s - r)

        # 2-body
        for (i, j), vocab in self.pair_to_vocab.items():
            ai = seq[i] if i < len(seq) else self.drop_aa
            aj = seq[j] if j < len(seq) else self.drop_aa
            seq_dp = None if (ai == self.drop_aa or aj == self.drop_aa) else (ai+aj)
            ref_dp = self.ref_pair_aa[(i, j)]
            for dp in vocab:
                s = 1.0 if (seq_dp is not None and seq_dp == dp) else 0.0
                r = 1.0 if (ref_dp is not None and ref_dp == dp) else 0.0
                row.append(s - r)

        # 3-body
        for (i, j, k), vocab in self.triple_to_vocab.items():
            ai = seq[i] if i < len(seq) else self.drop_aa
            aj = seq[j] if j < len(seq) else self.drop_aa
            ak = seq[k] if k < len(seq) else self.drop_aa
            seq_tri = None if (ai == self.drop_aa or aj == self.drop_aa or ak == self.drop_aa) else (ai+aj+ak)
            ref_tri = self.ref_triplet_aa[(i, j, k)]
            for tri in vocab:
                s = 1.0 if (seq_tri is not None and seq_tri == tri) else 0.0
                r = 1.0 if (ref_tri is not None and ref_tri == tri) else 0.0
                row.append(s - r)

        return np.array(row, dtype=float)

    def encode_single(self, seq: str):
        return self._encode_one(seq).reshape(1, -1)



# =============================================================================
# MODEL TRAINING AND EVALUATION
# =============================================================================
import numpy as np

def make_alpha_grid(n_samples, k_features, base=None):
    """
    Build a Ridge alpha grid that scales with model size.
    Larger k → stronger prior (alphas scaled by k/n).
    """
    if base is None:
        base = np.logspace(-3, 4, 25)      # 1e-3 ... 1e4
    scale = max(k_features / max(1, n_samples), 1e-8)
    return np.maximum(1e-8, base * scale)

from sklearn.linear_model import LinearRegression, RidgeCV

class ModelTrainer:
    def __init__(self, X, y, feature_names, sample_weights=None,
                 use_ridge=False, ridge_alphas=None, ridge_cv_folds=5):
        self.X = X
        self.y = y
        self.feature_names = feature_names
        self.sample_weights = sample_weights

        self.use_ridge = use_ridge
        self.ridge_alphas = ridge_alphas
        self.ridge_cv_folds = ridge_cv_folds

        self.best_model = None
        self.best_name = ""
        self.model_results = {}
        self.feature_selector = None

    def train_validation_test_split(self, test_size=0.2, val_size=0.2, random_state=42):
        """Create train/validation/test split with stratification, and split weights if provided."""
        print(f"\n{'='*80}")
        print(" TRAIN-VALIDATION-TEST SPLIT ".center(80, "="))
        print(f"{'='*80}")

        plddt_quartiles = np.percentile(self.y, [25, 50, 75])
        stratify_labels = np.digitize(self.y, plddt_quartiles)

        if self.sample_weights is not None:
            X_temp, self.X_test, y_temp, self.y_test, w_temp, self.test_sample_weights = train_test_split(
                self.X, self.y, self.sample_weights,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_labels
            )

            temp_quartiles = np.percentile(y_temp, [25, 50, 75])
            temp_stratify = np.digitize(y_temp, temp_quartiles)
            adjusted_val_size = val_size / (1 - test_size)

            self.X_train, self.X_val, self.y_train, self.y_val, self.train_sample_weights, self.val_sample_weights = train_test_split(
                X_temp, y_temp, w_temp,
                test_size=adjusted_val_size,
                random_state=random_state,
                stratify=temp_stratify
            )
        else:
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(
                self.X, self.y,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_labels
            )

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

    def feature_selection(self, k=300):
        """Apply feature selection using SelectKBest and report 1/2/3-body counts."""
        print(f"\n{'='*80}")
        print(" FEATURE SELECTION ".center(80, "="))
        print(f"{'='*80}")

        original_features = self.X_train.shape[1]
        k = min(k, original_features)

        selector = SelectKBest(score_func=f_regression, k=k)
        self.X_train_selected = selector.fit_transform(self.X_train, self.y_train)
        self.X_val_selected   = selector.transform(self.X_val)
        self.X_test_selected  = selector.transform(self.X_test)

        selected_mask  = selector.get_support()
        selected_idx   = np.where(selected_mask)[0]
        selected_names = [self.feature_names[i] for i in selected_idx]

        print(f"SelectKBest feature selection:")
        print(f"  Original features: {original_features}")
        print(f"  Selected features: {k}")
        print(f"  Top 10 feature names: {selected_names[:10]}")

        # ----- Robust 1/2/3-body classification -----
        one_selected, two_selected, three_selected, other_selected = [], [], [], []
        for name in selected_names:
            b = classify_feature_name(name)
            if b == 1:
                one_selected.append(name)
            elif b == 2:
                two_selected.append(name)
            elif b == 3:
                three_selected.append(name)
            else:
                other_selected.append(name)

        print("\n=== FEATURE TYPE BREAKDOWN (selected set) ===")
        print(f"One-body:   {len(one_selected)}")
        print(f"Two-body:   {len(two_selected)}")
        print(f"Three-body: {len(three_selected)}")
        if other_selected:
            print(f"Other/Unknown: {len(other_selected)} (unexpected)")

        # store for downstream use
        self.feature_selector      = selector
        self.selected_feature_names = selected_names
        self.one_body_features      = one_selected
        self.two_body_features      = two_selected
        self.three_body_features    = three_selected

        # ----- EXTRA: Report counts for the TOP-1500 features by score -----
        # (independent of the current k, capped by available features)
        scores = getattr(selector, 'scores_', None)
        if scores is not None:
            topN = min(1500, original_features)
            # argsort descending scores
            order = np.argsort(scores)[::-1]
            top_idx = order[:topN]
            top_names = [self.feature_names[i] for i in top_idx]

            one_1500 = sum(1 for nm in top_names if classify_feature_name(nm) == 1)
            two_1500 = sum(1 for nm in top_names if classify_feature_name(nm) == 2)
            three_1500 = sum(1 for nm in top_names if classify_feature_name(nm) == 3)
            other_1500 = topN - (one_1500 + two_1500 + three_1500)

            print(f"\n=== BREAKDOWN FOR TOP {topN} FEATURES BY SCORE ===")
            print(f"One-body:   {one_1500}")
            print(f"Two-body:   {two_1500}")
            print(f"Three-body: {three_1500}")
            if other_1500:
                print(f"Other/Unknown: {other_1500} (unexpected)")

        return self.X_train_selected, self.X_val_selected, self.X_test_selected



    def train_model(self):
        print(f"\n{'='*80}")
        print(" MODEL TRAINING ".center(80, "="))
        print(f"{'='*80}")

        fit_kwargs = {}
        if USE_TM_SCORE_WEIGHTING and (self.train_sample_weights is not None):
            fit_kwargs["sample_weight"] = self.train_sample_weights

        if self.use_ridge:
            # If not provided, build a size-aware alpha grid
            ntr = self.X_train_selected.shape[0]
            ksel = self.X_train_selected.shape[1]
            alphas = self.ridge_alphas or make_alpha_grid(ntr, ksel)

            self.best_model = RidgeCV(
                alphas=alphas,
                cv=self.ridge_cv_folds,
                fit_intercept=True,
                scoring='r2'
            )
            self.best_name = "RidgeCV"
        else:
            self.best_model = LinearRegression(fit_intercept=True)
            self.best_name = "Linear Regression"

        self.best_model.fit(self.X_train_selected, self.y_train, **fit_kwargs)



        train_r2 = self.best_model.score(self.X_train_selected, self.y_train)
        val_r2 = self.best_model.score(self.X_val_selected, self.y_val)
        test_r2 = self.best_model.score(self.X_test_selected, self.y_test)

        y_train_pred = self.best_model.predict(self.X_train_selected)
        y_val_pred = self.best_model.predict(self.X_val_selected)
        y_test_pred = self.best_model.predict(self.X_test_selected)

        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        val_rmse = np.sqrt(mean_squared_error(self.y_val, y_val_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        test_mae = mean_absolute_error(self.y_test, y_test_pred)

        self.model_results[self.best_name] = {
            'model': self.best_model,
            'train_r2': train_r2,
            'val_r2': val_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'val_rmse': val_rmse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'train_predictions': y_train_pred,
            'val_predictions': y_val_pred,
            'test_predictions': y_test_pred
        }

        print(f"Linear Regression Performance:")
        print(f"  Training R²:   {train_r2:.4f}")
        print(f"  Validation R²: {val_r2:.4f}")
        print(f"  Test R²:       {test_r2:.4f}")
        print(f"  Test RMSE:     {test_rmse:.4f}")
        print(f"  Test MAE:      {test_mae:.4f}")

        train_val_gap = train_r2 - val_r2
        val_test_gap = val_r2 - test_r2

        print(f"\nGeneralization Analysis:")
        print(f"  Train-Val gap:  {train_val_gap:.4f}")
        print(f"  Val-Test gap:   {val_test_gap:.4f}")

        if train_val_gap < 0.05 and abs(val_test_gap) < 0.03:
            print("  Status: Excellent generalization")
        elif train_val_gap < 0.1 and abs(val_test_gap) < 0.05:
            print("  Status: Good generalization")
        elif train_val_gap < 0.15:
            print("  Status: Acceptable generalization")
        else:
            print("  Status: Potential overfitting concerns")

        if self.use_ridge and hasattr(self.best_model, "alpha_"):
            print(f"Selected Ridge alpha: {self.best_model.alpha_:.4g}")

        return self.best_model

    def evaluate_performance(self):
        """Final comprehensive performance evaluation"""
        print(f"\n{'='*80}")
        print(" FINAL PERFORMANCE EVALUATION ".center(80, "="))
        print(f"{'='*80}")

        results = self.model_results[self.best_name]

        print(f"Final Model Performance ({self.best_name}):")
        print(f"  Training R²:   {results['train_r2']:.4f}")
        print(f"  Validation R²: {results['val_r2']:.4f}")
        print(f"  Test R²:       {results['test_r2']:.4f}")
        print(f"  Test RMSE:     {results['test_rmse']:.4f}")
        print(f"  Test MAE:      {results['test_mae']:.4f}")

        train_val_gap = results['train_r2'] - results['val_r2']
        val_test_gap = results['val_r2'] - results['test_r2']

        print(f"\nGeneralization Analysis:")
        print(f"  Train-Val gap:  {train_val_gap:.4f}")
        print(f"  Val-Test gap:   {val_test_gap:.4f}")

        if train_val_gap < 0.05 and abs(val_test_gap) < 0.03:
            print("  Status: Excellent generalization")
        elif train_val_gap < 0.1 and abs(val_test_gap) < 0.05:
            print("  Status: Good generalization")
        elif train_val_gap < 0.15:
            print("  Status: Acceptable generalization")
        else:
            print("  Status: Potential overfitting concerns")

        return {
            'train_r2': results['train_r2'],
            'val_r2': results['val_r2'],
            'test_r2': results['test_r2'],
            'test_rmse': results['test_rmse'],
            'test_mae': results['test_mae'],
            'y_train_pred': results['train_predictions'],
            'y_val_pred': results['val_predictions'],
            'y_test_pred': results['test_predictions']
        }

# =============================================================================
# VISUALIZATION
# =============================================================================

class ResultsVisualizer:
    """Create visualizations for model results with validation set"""

    def __init__(self, trainer, output_dir):
        self.trainer = trainer
        self.output_dir = output_dir

    def plot_comprehensive_analysis(self, performance_metrics):
        fig, axes = plt.subplots(1, 3, figsize=(30, 8))
        y_train = self.trainer.y_train
        y_val = self.trainer.y_val
        y_test = self.trainer.y_test
        y_train_pred = performance_metrics['y_train_pred']
        y_val_pred = performance_metrics['y_val_pred']
        y_test_pred = performance_metrics['y_test_pred']

        # Training
        hexbin1 = axes[0].hexbin(y_train, y_train_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual pLDDT')
        axes[0].set_ylabel('Predicted pLDDT')
        axes[0].set_title(f'Training Set (R² = {self.trainer.best_model.score(self.trainer.X_train_selected, y_train):.3f})')
        axes[0].grid(True, alpha=0.3)

        # Validation
        hexbin2 = axes[1].hexbin(y_val, y_val_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[1].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
        axes[1].set_xlabel('Actual pLDDT')
        axes[1].set_ylabel('Predicted pLDDT')
        axes[1].set_title(f'Validation Set (R² = {self.trainer.best_model.score(self.trainer.X_val_selected, y_val):.3f})')
        axes[1].grid(True, alpha=0.3)

        # Test
        hexbin3 = axes[2].hexbin(y_test, y_test_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[2].set_xlabel('Actual pLDDT')
        axes[2].set_ylabel('Predicted pLDDT')
        axes[2].set_title(f'Test Set (R² = {self.trainer.best_model.score(self.trainer.X_test_selected, y_test):.3f})')
        axes[2].grid(True, alpha=0.3)

        cbar1 = plt.colorbar(hexbin1, ax=axes[0]); cbar1.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)
        cbar2 = plt.colorbar(hexbin2, ax=axes[1]); cbar2.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)
        cbar3 = plt.colorbar(hexbin3, ax=axes[2]); cbar3.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/enhanced_comprehensive_analysis.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()

    def create_position_effects_heatmap(self, analyzer):
        print(f"\n{'='*80}")
        print(" POSITION EFFECTS HEATMAP ".center(80, "="))
        print(f"{'='*80}")

        individual_features = [f for f in self.trainer.selected_feature_names
                               if '_' in f and len(f.split('_', 1)[1]) == 1]

        selected_coefs = self.trainer.best_model.coef_
        name_to_coef = dict(zip(self.trainer.selected_feature_names, selected_coefs))

        position_effects = {}
        for feature in individual_features:
            coef = name_to_coef.get(feature, None)
            if coef is None or abs(coef) <= 0.01:
                continue
            pos_part, aa = feature.split('_', 1)
            pos_num = int(pos_part.replace('pos', ''))
            position_effects.setdefault(pos_num, []).append((aa, coef))

        if not position_effects:
            print("No significant position effects found for heatmap")
            return None

        position_numbers = sorted(position_effects.keys())

        aa_property_order = [
            'A', 'V', 'L', 'I', 'M',
            'F', 'W', 'Y',
            'S', 'T', 'N', 'Q', 'C',
            'K', 'R', 'H',
            'D', 'E',
            'G', 'P'
        ]
        all_aas_in_effects = set(aa for effects in position_effects.values() for aa, _ in effects)
        all_aas = [aa for aa in aa_property_order if aa in all_aas_in_effects]

        if len(position_numbers) > 20 or len(all_aas) > 20:
            pos_effects_magnitude = {pos: sum(abs(c) for _, c in position_effects[pos]) for pos in position_numbers}
            position_numbers = sorted(pos_effects_magnitude.keys(), key=lambda x: pos_effects_magnitude[x], reverse=True)[:15]

        coef_matrix = np.zeros((len(all_aas), len(position_numbers)))
        for j, pos in enumerate(position_numbers):
            for aa, coef in position_effects.get(pos, []):
                if aa in all_aas:
                    i = all_aas.index(aa)
                    coef_matrix[i, j] = coef

        plt.figure(figsize=(max(12, len(position_numbers) * 0.8), max(10, len(all_aas) * 0.4)))
        max_abs_coef = np.max(np.abs(coef_matrix)) if coef_matrix.size else 1
        vmin, vmax = (-max_abs_coef, max_abs_coef) if max_abs_coef > 0 else (-1, 1)

        im = plt.imshow(coef_matrix, cmap='RdYlBu_r', aspect='auto', vmin=vmin, vmax=vmax)
        cbar = plt.colorbar(im); cbar.set_label('Effect on pLDDT (Coefficient Value)', rotation=270, labelpad=20)
        plt.yticks(range(len(all_aas)), all_aas)
        plt.xticks(range(len(position_numbers)), [str(num) for num in position_numbers])
        plt.xlabel('Position')
        plt.ylabel('Amino Acid')
        title = (f'Position-Specific Amino Acid Effects on pLDDT\n'
                 f'(Top {len(self.trainer.selected_feature_names)} features, |coef| > 0.01, '
                 f'{len(position_numbers)} positions shown)')
        plt.title(title)

        for i in range(len(all_aas)):
            for j in range(len(position_numbers)):
                coef_val = coef_matrix[i, j]
                if abs(coef_val) > 0.02:
                    normalized_val = abs(coef_val) / max_abs_coef if max_abs_coef > 0 else 0
                    text_color = 'white' if normalized_val > 0.6 else 'black'
                    plt.text(j, i, f'{coef_val:.2f}', ha='center', va='center', color=text_color, fontsize=8, weight='bold')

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
        print(f"\n{'='*80}")
        print(" LINEAR REGRESSION EQUATION ".center(80, "="))
        print(f"{'='*80}")

        intercept = self.model.intercept_
        coefficients = self.model.coef_
        feature_names = self.trainer.selected_feature_names

        print(f"\nIntercept (C0): {intercept:.4f}")
        print(f"\nFull equation form:")
        print(f"pLDDT = {intercept:.4f} + Σ(coefficient × feature)")

        coef_with_names = list(zip(feature_names, coefficients))
        coef_sorted = sorted(coef_with_names, key=lambda x: abs(x[1]), reverse=True)

        print(f"\n--- Top {n_terms} terms by absolute magnitude ---")
        print(f"{'Feature':<30} {'Coefficient':>12} {'Effect':>10}")
        print("-" * 55)
        for i, (feature, coef) in enumerate(coef_sorted[:n_terms]):
            effect = "Positive" if coef > 0 else "Negative"
            print(f"{feature:<30} {coef:>12.4f} {effect:>10}")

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
        intercept = self.model.intercept_
        coefficients = self.model.coef_
        feature_names = self.trainer.selected_feature_names

        coef_with_names = list(zip(feature_names, coefficients))
        coef_sorted = sorted(coef_with_names, key=lambda x: abs(x[1]), reverse=True)

        top_features = [x[0] for x in coef_sorted[:n_terms]]
        top_coefs = [x[1] for x in coef_sorted[:n_terms]]

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 1, height_ratios=[1, 0.5, 2])

        ax_text = fig.add_subplot(gs[0]); ax_text.axis('off')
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

        ax_intercept = fig.add_subplot(gs[1])
        ax_intercept.barh([0], [intercept], color='purple', alpha=0.7)
        ax_intercept.set_yticks([0])
        ax_intercept.set_yticklabels(['Intercept (C0)'])
        ax_intercept.set_xlabel('Value')
        ax_intercept.set_title(f'Intercept: {intercept:.4f}')
        ax_intercept.grid(True, alpha=0.3)

        ax_bars = fig.add_subplot(gs[2])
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
        print(f"\n{'='*80}")
        print(" INTERCEPT ANALYSIS ".center(80, "="))
        print(f"{'='*80}")

        intercept = self.model.intercept_
        mean_plddt = np.mean(self.trainer.y_train)

        print(f"Intercept (C0):     {intercept:.4f}")
        print(f"Mean training pLDDT: {mean_plddt:.4f}")
        print(f"Difference:         {intercept - mean_plddt:.4f}")

        X_zeros = np.zeros((1, self.trainer.X_train_selected.shape[1]))
        baseline_pred = self.model.predict(X_zeros)[0]
        print(f"\nBaseline prediction (all reference categories): {baseline_pred:.4f}")

class ReferenceAnalyzer:
    """Analyze and display reference categories used in one-hot encoding"""

    def __init__(self, encoder, trainer, output_dir):
        self.encoder = encoder
        self.trainer = trainer
        self.output_dir = output_dir
        self.reference_map = {}

    def identify_reference_categories(self):
        print(f"\n{'='*80}")
        print(" REFERENCE CATEGORIES ANALYSIS ".center(80, "="))
        print(f"{'='*80}")

        print("\nOne-hot encoding uses 'drop=first', meaning the first category")
        print("(alphabetically) at each position becomes the reference baseline.")
        print("All coefficients represent effects RELATIVE to these references.\n")

        reference_map = {}
        for i, pos in enumerate(self.encoder.valid_positions):
            encoder = self.encoder.position_encoders[i]
            if hasattr(encoder, 'categories_'):
                all_categories = encoder.categories_[0]
                reference = all_categories[0] if encoder.drop == 'first' else "Unknown"
                encoded_categories = all_categories[1:] if encoder.drop == 'first' else all_categories
                reference_map[pos] = {
                    'reference': reference,
                    'all_categories': list(all_categories),
                    'encoded_categories': list(encoded_categories)
                }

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
        print(f"\n{'='*80}")
        print(" COEFFICIENT INTERPRETATION ".center(80, "="))
        print(f"{'='*80}")

        print("\nInterpreting coefficients relative to references:\n")
        position_effects = {}

        for i, feature_name in enumerate(self.trainer.selected_feature_names):
            if feature_name in self.trainer.one_body_features:
                coef = self.trainer.best_model.coef_[i]
                if '_' in feature_name:
                    pos_part, aa = feature_name.split('_', 1)
                    if pos_part.startswith('pos'):
                        pos_num = int(pos_part[3:])
                        if (pos_num - 1) in self.reference_map:
                            pos_idx = pos_num - 1
                            position_effects.setdefault(pos_idx, []).append((aa, coef))

        displayed = 0
        for pos_idx in sorted(position_effects.keys()):
            if displayed >= 10:
                break
            aa_effects = sorted(position_effects[pos_idx], key=lambda x: x[1], reverse=True)
            if not aa_effects:
                continue
            reference_aa = self.reference_map[pos_idx]['reference']
            print(f"\n--- Position {pos_idx + 1} (Reference: {reference_aa}) ---")
            best = aa_effects[0]; worst = aa_effects[-1]
            print(f"  Best:  {best[0]} (coef={best[1]:+.4f}) → {best[1]:+.2f} pLDDT vs {reference_aa}")
            print(f"  Worst: {worst[0]} (coef={worst[1]:+.4f}) → {worst[1]:+.2f} pLDDT vs {reference_aa}")
            avg_coef = np.mean([c for _, c in aa_effects])
            if avg_coef > 0:
                print(f"  → Reference {reference_aa} appears to be below average at this position")
            elif avg_coef < 0:
                print(f"  → Reference {reference_aa} appears to be above average at this position")
            else:
                print(f"  → Reference {reference_aa} appears to be average at this position")
            displayed += 1

    def create_reference_visualization(self):
        print(f"\n{'='*80}")
        print(" CREATING REFERENCE VISUALIZATION ".center(80, "="))
        print(f"{'='*80}")

        positions = []
        references = []
        avg_coefs = []

        for pos_idx in sorted(self.reference_map.keys()):
            reference_aa = self.reference_map[pos_idx]['reference']
            pos_coefs = []
            for i, feature_name in enumerate(self.trainer.selected_feature_names):
                if feature_name in self.trainer.one_body_features and f"pos{pos_idx+1}_" in feature_name:
                    pos_coefs.append(self.trainer.best_model.coef_[i])
            if len(pos_coefs) > 0:
                positions.append(pos_idx + 1)
                references.append(reference_aa)
                avg_coefs.append(np.mean(pos_coefs))

        if len(positions) == 0:
            print("No position data available for visualization")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        colors_ref = ['green' if avg < 0 else 'orange' if avg > 0 else 'gray' for avg in avg_coefs]
        ax1.scatter(positions, [0]*len(positions), c=colors_ref, s=200, alpha=0.7)
        for i, (pos, ref) in enumerate(zip(positions, references)):
            ax1.text(pos, 0, ref, ha='center', va='center', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Position'); ax1.set_ylim(-0.5, 0.5); ax1.set_xlim(min(positions)-0.5, max(positions)+0.5)
        ax1.set_yticks([]); ax1.set_title('Reference Amino Acids by Position\n(Green=above avg, Orange=below avg)')
        ax1.grid(True, alpha=0.3, axis='x')

        colors_bar = ['green' if avg < 0 else 'orange' for avg in avg_coefs]
        ax2.bar(positions, avg_coefs, color=colors_bar, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Average Coefficient\n(of non-reference AAs)')
        ax2.set_title('Average Effect of Non-Reference AAs\n(Negative = Reference good, Positive = Reference poor)')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/reference_categories_analysis.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()

def save_top3_favorable_unfavorable_amino_acids(trainer, analyzer, output_dir):
    """Save top 3 favorable and unfavorable amino acids per position to CSV"""
    print(f"\n{'='*80}")
    print(" SAVING TOP 3 FAVORABLE & UNFAVORABLE AMINO ACIDS ".center(80, "="))
    print(f"{'='*80}")

    position_effects = {}
    for i, feature_name in enumerate(trainer.selected_feature_names):
        if feature_name in trainer.one_body_features:
            coef = trainer.best_model.coef_[i]
            if '_' in feature_name:
                pos_part, aa = feature_name.split('_', 1)
                if pos_part.startswith('pos'):
                    pos_num = int(pos_part[3:])
                    position_effects.setdefault(pos_num, []).append((aa, coef))

    results = []
    for pos_num in sorted(position_effects.keys()):
        aa_effects_desc = sorted(position_effects[pos_num], key=lambda x: x[1], reverse=True)
        aa_effects_asc  = sorted(position_effects[pos_num], key=lambda x: x[1])
        favorable   = [(aa, coef) for aa, coef in aa_effects_desc if coef > 0]
        unfavorable = [(aa, coef) for aa, coef in aa_effects_asc  if coef < 0]

        # aa_effects = sorted(position_effects[pos_num], key=lambda x: x[1], reverse=True)
        # favorable = [(aa, coef) for aa, coef in aa_effects if coef > 0]
        # unfavorable = [(aa, coef) for aa, coef in aa_effects if coef < 0]
        top3_favorable = favorable[:3]
        top3_unfavorable = unfavorable[:3]

        row_data = {'Position': pos_num}
        for i, (aa, coef) in enumerate(top3_favorable, 1):
            row_data[f'Fav_{i}_AA'] = aa
            row_data[f'Fav_{i}_Coeff'] = round(coef, 4)
        for i in range(len(top3_favorable) + 1, 4):
            row_data[f'Fav_{i}_AA'] = ''
            row_data[f'Fav_{i}_Coeff'] = ''

        for i, (aa, coef) in enumerate(top3_unfavorable, 1):
            row_data[f'Unfav_{i}_AA'] = aa
            row_data[f'Unfav_{i}_Coeff'] = round(coef, 4)
        for i in range(len(top3_unfavorable) + 1, 4):
            row_data[f'Unfav_{i}_AA'] = ''
            row_data[f'Unfav_{i}_Coeff'] = ''

        row_data['Total_Favorable'] = len(favorable)
        row_data['Total_Unfavorable'] = len(unfavorable)
        row_data['Max_Favorable_Coeff'] = round(max([coef for aa, coef in favorable], default=0), 4)
        row_data['Max_Unfavorable_Coeff'] = round(min([coef for aa, coef in unfavorable], default=0), 4)
        results.append(row_data)

    df = pd.DataFrame(results)
    columns = ['Position']
    for i in range(1, 4):
        columns.extend([f'Fav_{i}_AA', f'Fav_{i}_Coeff'])
    for i in range(1, 4):
        columns.extend([f'Unfav_{i}_AA', f'Unfav_{i}_Coeff'])
    columns.extend(['Total_Favorable', 'Total_Unfavorable', 'Max_Favorable_Coeff', 'Max_Unfavorable_Coeff'])
    df = df[columns]

    csv_filename = f'{output_dir}/top3_favorable_unfavorable_amino_acids.csv'
    df.to_csv(csv_filename, index=False)

    print(f"Saved amino acid effects to: {csv_filename}")
    print(f"Total positions analyzed: {len(results)}")
    total_favorable = sum(df['Total_Favorable'])
    total_unfavorable = sum(df['Total_Unfavorable'])
    print(f"\nSummary statistics:")
    print(f"  Total favorable effects across all positions: {total_favorable}")
    print(f"  Total unfavorable effects across all positions: {total_unfavorable}")
    print(f"  Average favorable effects per position: {total_favorable/len(results):.1f}")
    print(f"  Average unfavorable effects per position: {total_unfavorable/len(results):.1f}")

    print(f"\nSample results:")
    display_cols = ['Position', 'Fav_1_AA', 'Fav_1_Coeff', 'Unfav_1_AA', 'Unfav_1_Coeff']
    print(df[display_cols].head().to_string(index=False))

    return df


def diagnose_reference_encoding(encoder, trainer, sequences, plddt_values, reference_seq_padded):
    """Deviation-encoder diagnosis: find true reference in data and confirm baseline behavior."""
    print(f"\n{'='*80}")
    print(" DIAGNOSING REFERENCE (DEVIATION ENCODER) ".center(80, "="))
    print(f"{'='*80}")

    ref_clean = reference_seq_padded.replace('-', '')
    print(f"Looking for reference (clean): {ref_clean}")

    ref_indices = []
    for i, seq in enumerate(sequences):
        seq_clean = seq.replace('-', '')
        if seq_clean == ref_clean or seq_clean == ref_clean[::-1]:
            ref_indices.append(i)
            print(f"Found at index {i}: {seq} → pLDDT = {plddt_values[i]:.2f}")

    if not ref_indices:
        print("Reference sequence not present among examples (that's okay).")
    else:
        # Pick the first and verify its encoded vector equals the reference encoding
        idx = ref_indices[0]
        vec_from_reference = encoder.encode_single(reference_seq_padded)
        vec_from_example = encoder.encode_single(sequences[idx])
        diff = np.linalg.norm(vec_from_reference - vec_from_example)
        print(f"L2 distance between reference-encoded and example-encoded: {diff:.6f}")

        # Also verify the prediction equals intercept (after feature selection)
        vec_sel = trainer.feature_selector.transform(vec_from_reference)
        pred_ref = trainer.best_model.predict(vec_sel)[0]
        print(f"Prediction for reference vector: {pred_ref:.4f} (intercept={trainer.best_model.intercept_:.4f})")

        if abs(pred_ref - trainer.best_model.intercept_) < 1e-6:
            print("✓ Reference predicts the intercept (as expected).")
        else:
            print("✗ Reference does not predict the intercept—check valid_positions/reference mismatch.")

def test_zero_vector_prediction(trainer):
    """Test what the model predicts for a true zero vector"""
    print(f"\n{'='*80}")
    print(" ZERO VECTOR PREDICTION TEST ".center(80, "="))
    print(f"{'='*80}")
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

from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.feature_selection import SelectKBest, f_regression
import numpy as np

# def eval_k(trainer, k):
#     sel = SelectKBest(f_regression, k=min(k, trainer.X_train.shape[1]))
#     Xtr = sel.fit_transform(trainer.X_train, trainer.y_train)
#     Xva = sel.transform(trainer.X_val)
#     Xte = sel.transform(trainer.X_test)

#     # plain LR
#     lr = LinearRegression().fit(Xtr, trainer.y_train)
#     r2_tr = lr.score(Xtr, trainer.y_train)
#     r2_va = lr.score(Xva, trainer.y_val)
#     r2_te = lr.score(Xte, trainer.y_test)

#     # ridge (auto-alpha)
#     ridge = RidgeCV(alphas=np.logspace(-4, 3, 20), fit_intercept=True).fit(Xtr, trainer.y_train)
#     r2_va_ridge = ridge.score(Xva, trainer.y_val)
#     r2_te_ridge = ridge.score(Xte, trainer.y_test)

#     return dict(k=k, r2_tr=r2_tr, r2_va=r2_va, r2_te=r2_te,
#                 r2_va_ridge=r2_va_ridge, r2_te_ridge=r2_te_ridge,
#                 coef_norm=np.linalg.norm(lr.coef_))

def eval_k_ridge(X, y, feat_names, sample_weights, k):
    tr = ModelTrainer(
        X, y, feat_names, sample_weights=sample_weights,
        use_ridge=True,
        ridge_alphas=None,      # let it build from make_alpha_grid
        ridge_cv_folds=5
    )
    tr.train_validation_test_split(test_size=0.2, val_size=0.2, random_state=42)
    tr.feature_selection(k=k)
    tr.train_model()
    return {
        "k": k,
        "r2_train": tr.model_results[tr.best_name]['train_r2'],
        "r2_val":   tr.model_results[tr.best_name]['val_r2'],
        "r2_test":  tr.model_results[tr.best_name]['test_r2'],
        "alpha":    getattr(tr.best_model, "alpha_", None)
    }


import numpy as np
import matplotlib.pyplot as plt

def _pick(series, *keys):
    for k in keys:
        if k in series and series[k] is not None:
            return series[k]
    return None

def plot_k_sweep_elbow(grid, savepath=None):
    import numpy as np
    import matplotlib.pyplot as plt

    ks   = np.array([row["k"] for row in grid], dtype=float)
    r2v  = np.array([row["r2_val"] for row in grid], dtype=float)
    r2t  = np.array([row["r2_test"] for row in grid], dtype=float)
    alps = np.array([row.get("alpha", np.nan) for row in grid], dtype=float)

    # ---- Best-by-validation (tie-break on test), SAFE indexing ----
    max_val = r2v.max()
    cand = np.where(np.isclose(r2v, max_val, atol=1e-12))[0]
    best_idx = cand[np.argmax(r2t[cand])] if cand.size > 1 else int(np.argmax(r2v))
    best_k = int(ks[best_idx])

    # ---- Elbow via Kneedle-lite on normalized curve (y - x) ----
    x = (ks - ks.min()) / (ks.max() - ks.min() + 1e-12)
    y = (r2v - r2v.min()) / (r2v.max() - r2v.min() + 1e-12)
    delta = y - x
    elbow_idx = int(np.argmax(delta))
    elbow_k = int(ks[elbow_idx])

    # ---- Plateau: first k where consecutive gains stay small ----
    gains = np.diff(r2v)
    tol = max(5e-4, 0.02 * (r2v.max() - r2v.min()))  # 2% of range or 5e-4
    M = 2  # need two small steps in a row
    plateau_idx = None
    for i in range(len(gains) - M + 1):
        if np.all(gains[i:i+M] <= tol):
            plateau_idx = i + 1  # index in ks that comes AFTER those gains
            break
    plateau_k = int(ks[plateau_idx]) if plateau_idx is not None else None

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, r2v, marker='o', label='Validation $R^2$')
    ax.plot(ks, r2t, marker='s', alpha=0.75, label='Test $R^2$')
    ax.axvline(best_k,    ls='--', lw=1, color='gray',       label=f'Best val: k={best_k}')
    ax.axvline(elbow_k,   ls='--', lw=1, color='tab:orange', label=f'Elbow: k={elbow_k}')
    if plateau_k is not None:
        ax.axvline(plateau_k, ls='--', lw=1, color='tab:green',  label=f'Plateau: k={plateau_k}')
    ax.set_xlabel('k (selected features)')
    ax.set_ylabel('$R^2$')
    ax.grid(True, alpha=0.3)
    ax.legend()
    if savepath:
        plt.tight_layout()
        plt.savefig(savepath, dpi=200, bbox_inches='tight')
    plt.close(fig)

    last_delta = float(gains[-1]) if gains.size else np.nan
    return {"best_k": best_k, "elbow_k": elbow_k, "plateau_k": plateau_k, "last_delta": last_delta}

def pick_k_from_elbow(grid, summary, mode="elbow", margin=0.001):
    chosen_k = None
    reason = None
    if mode == "plateau" and summary.get("plateau_k") is not None:
        chosen_k = int(summary["plateau_k"]); reason = "plateau_k"
    elif summary.get("elbow_k") is not None:
        chosen_k = int(summary["elbow_k"]); reason = "elbow_k"
    elif summary.get("plateau_k") is not None:
        chosen_k = int(summary["plateau_k"]); reason = "plateau_k"

    if chosen_k is None:
        max_val = max(row["r2_val"] for row in grid)
        near_best = sorted([row for row in grid if (max_val - row["r2_val"]) <= margin], key=lambda r: r["k"])
        if near_best:
            chosen_k = int(near_best[0]["k"]); reason = f"within {margin} of max val R^2"
        else:
            chosen = max(grid, key=lambda r: (r["r2_val"], r["r2_test"]))
            chosen_k = int(chosen["k"]); reason = "max val R^2"
    return chosen_k, {"reason": reason, "summary": summary}


def classify_feature_name(fname: str):
    """
    Return 1, 2, or 3 for one-/two-/three-body feature names generated by DeviationFeatureEncoder.
    We primarily count how many 'pos' tokens appear before the underscore.
    Falls back to the length of the amino-acid token (after the underscore) if needed.
    """
    if '_' not in fname:
        return None
    left, right = fname.split('_', 1)
    npos = left.count('pos')
    if npos in (1, 2, 3):
        return npos
    # Fallback: length of AA token (1,2,3)
    L = len(right)
    if L in (1, 2, 3):
        return L
    return None


def build_reference_forms(ref_input: str, target_len: int):
    """
    Returns:
      ref_clean:          reference with all '-' removed (for lookup/comparison)
      reference_padded:   reference padded/truncated to target_len (for encoding)
    """
    ref_clean = ref_input.replace('-', '')
    # Keep user-intended leading '-'s for positional alignment, but ensure total length = target_len
    if len(ref_input) < target_len:
        reference_padded = ref_input + '-' * (target_len - len(ref_input))
    else:
        reference_padded = ref_input[:target_len]
    return ref_clean, reference_padded



AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
AA2I = {aa:i for i,aa in enumerate(AA_ORDER)}

def score_seq_npz(seq10: str, data_npz) -> float:
    U      = data_npz["U"]          # (L,20)
    edges  = data_npz["edges"]      # (E,2)
    P      = data_npz["P_dense"]    # (E,20,20)
    c0     = float(data_npz["intercept"])

    # seq10 must align to encoder.valid_positions; for a pure 10-mer search L=10
    L = U.shape[0]
    assert len(seq10) == L, "sequence length must equal L"
    idx = [AA2I[a] for a in seq10]  # will KeyError if any non-canonical AA

    s = c0
    for i in range(L):
        s += float(U[i, idx[i]])
    for k in range(edges.shape[0]):
        i, j = int(edges[k,0]), int(edges[k,1])
        s += float(P[k, idx[i], idx[j]])
    return s

def verify_export_equivalence(encoder, trainer, npz_path, n=100):
    rng = np.random.default_rng(0)
    data = np.load(npz_path, allow_pickle=False)

    # helper: original model prediction from sklearn using the same encoder+selector
    def predict_python(seq: str) -> float:
        x = encoder.encode_single(seq)                       # deviation features
        x_sel = trainer.feature_selector.transform(x)       # same SelectKBest
        return float(trainer.best_model.predict(x_sel)[0])

    letters = np.array(AA_ORDER)
    L = len(encoder.valid_positions)
    max_abs_err = 0.0
    for _ in range(n):
        seq = "".join(rng.choice(letters, size=L).tolist())
        y1 = predict_python(seq)
        y2 = score_seq_npz(seq, data)
        max_abs_err = max(max_abs_err, abs(y1 - y2))
    print(f"Export equivalence check on {n} random sequences → max |Δ| = {max_abs_err:.3e}")




def main():
    """Enhanced main analysis pipeline"""
    setup_plotting()

    print("Starting Protein pLDDT Analysis Pipeline...")
    print(f"{'='*80}")

    # 1. Load and preprocess data
    print("Step 1: Loading data...")
    if not CSV_FILES:
        raise ValueError("CSV_FILES is empty. Please add your CSV paths to CSV_FILES list.")
    loader = ProteinDataLoader(CSV_FILES)
    data = loader.load_data()
    sequences, plddt_values = loader.process_sequences()
    sample_weights = getattr(loader, "sample_weights", None)  # NEW

    # 2. Analyze sequences
    print("\nStep 2: Analyzing sequences...")
    analyzer = SequenceAnalyzer(sequences, plddt_values)
    sequences = analyzer.analyze_sequence_lengths()
    valid_positions = analyzer.analyze_position_content(n_top_positions=10)
    sequences, plddt_values = analyzer.validate_sequences()

    # 3. Feature engineering with custom reference
    print("\nStep 3: Feature engineering...")

    # Use analyzer’s padded length (max aligned length) instead of a hardcoded value
    sequence_length = analyzer.sequence_length

    # ---- Provide your reference here (with leading '-' if you want a positional offset) ----
    reference_seq_input = "DDFSKQLQQS"   # your intended reference (with leading gap)
    ref_clean, reference_seq_padded = build_reference_forms(reference_seq_input, sequence_length)

    print(f"Using reference sequence (input): {reference_seq_input}")
    print(f"Padded for encoding to length {sequence_length}: {reference_seq_padded}")
    print(f"Gapless reference for lookup: {ref_clean}")

    # Presence check: compare *gapless* strings so '-SLQEDLEALE' matches 'SLQEDLEALE'
    found_ref = False
    for i, seq in enumerate(sequences):
        seq_clean = seq.replace('-', '')
        if seq_clean == ref_clean or seq_clean == ref_clean[::-1]:
            found_ref = True
            print(f"✓ Reference (gapless) found at index {i}: seq_clean={seq_clean}")
            print(f"  pLDDT = {plddt_values[i]:.2f}")
            break
    if not found_ref:
        print(f"✗ WARNING: reference (gapless) '{ref_clean}' not found among examples (that’s OK).")

    # Build features with the padded reference (keeps your leading '-' for alignment-based mapping)
    encoder = DeviationFeatureEncoder(
        sequences=sequences,
        valid_positions=valid_positions,
        reference_sequence=reference_seq_padded,
        drop_aa='',  # drop gap '-' from features
        pair_mode='all',       # 'none' | 'adjacent' | 'all'
        pair_vocab='full',      # 'observed' | 'full' | 'topk'
        pair_topk=400,
        triplet_mode='none',    # 'none' | 'adjacent' | 'all'
        triplet_vocab='full',
        triplet_topk=200
    )
    X = encoder.encode_features()

    # After encoder = DeviationFeatureEncoder(...)
    body_counts = {1:0, 2:0, 3:0, 'other':0}
    for nm in encoder.feature_names:
        b = classify_feature_name(nm)
        if b in (1,2,3):
            body_counts[b] += 1
        else:
            body_counts['other'] += 1
    print("\n=== FULL FEATURE SPACE BREAKDOWN ===")
    print(f"One-body:   {body_counts[1]}")
    print(f"Two-body:   {body_counts[2]}")
    print(f"Three-body: {body_counts[3]}")
    if body_counts['other']:
        print(f"Other/Unknown: {body_counts['other']} (unexpected)")


    # 4. Model training with feature selection
    print("\nStep 4: Model training with feature selection...")
    trainer = ModelTrainer(X, plddt_values, encoder.feature_names, sample_weights=sample_weights)
    trainer.train_validation_test_split(test_size=0.2, val_size=0.2)

    # ks = [500, 800, 1000, 1200, 1500, 1800, 2000, 2200, 2400, 2600, 2800, 3000]
    ks = [1500]

    grid = [eval_k_ridge(X, plddt_values, encoder.feature_names, sample_weights, k) for k in ks]
    for row in grid:
        print(row)

    summary = plot_k_sweep_elbow(grid, savepath=f"{OUTPUT_DIR}/k_sweep_elbow.png")
    print(summary)   # shows best_k, elbow_k, plateau_k, last_delta

    # ---- NEW: choose k from the elbow/plateau with a conservative fallback ----
    chosen_k, info = pick_k_from_elbow(grid, summary, mode="elbow", margin=0.001)
    print(f"\nChosen k = {chosen_k}  (reason: {info['reason']})")

    # Refit final model at chosen k (Ridge)
    trainer = ModelTrainer(X, plddt_values, encoder.feature_names,
                        sample_weights=sample_weights, use_ridge=True)
    trainer.train_validation_test_split(test_size=0.2, val_size=0.2, random_state=42)
    trainer.feature_selection(k=chosen_k)
    best_model = trainer.train_model()
    
    # --- Export the EXACT refit (best-k, Ridge) and verify deterministically ---

    from datetime import datetime
    from hashlib import sha256
    from exporter_sparse_allpairs import export_sparse_allpairs_npz
    import numpy as np

    # npz_path = os.path.join(OUTPUT_DIR, "model_allpairs_v1.npz")
    npz_path = os.path.join(OUTPUT_DIR, "model_B_aligned.npz")

    # 1) Capture training-time facts
    train_intercept = float(trainer.best_model.intercept_)
    alpha = float(getattr(trainer.best_model, "alpha_", np.nan))
    meta = {
        "k": int(len(trainer.selected_feature_names)),
        "ridge_alpha": alpha,
        "random_state": 42,
        "pair_mode": "all",
        "triplet_mode": "none",
        "pair_vocab": "observed",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }

    # 2) Export *from this trainer*
    info = export_sparse_allpairs_npz(encoder, trainer, npz_path, extra_meta=meta)
    print("Exported:", info, "→", npz_path)


    # 3) Reload and verify intercept + prediction equivalence on random sequences
    m = np.load(npz_path, allow_pickle=True)
    U = m["U"]; edges = m["edges"]; P = m["P_dense"]
    b = float(m["intercept_rebased"])  # for production scoring
    b_raw = float(m["intercept_raw"])  # for verification vs sklearn
    alphabet = [a.decode() if isinstance(a,(bytes,bytearray)) else str(a) for a in m["alphabet"]]
    AA2I = {aa:i for i,aa in enumerate(alphabet)}

    # 3) Reload and verify intercept + prediction equivalence on random sequences
    from verify_npz import verify_npz_sklearn_equivalence

    passed, max_error = verify_npz_sklearn_equivalence(encoder, trainer, npz_path, n_test=100, seed=123)

    if not passed:
        print("\n⚠️  WARNING: NPZ and sklearn predictions don't match!")
        print(f"Max error: {max_error:.3e}")
        print("Continuing anyway, but you should investigate the discrepancy.")
    else:
        print(f"\n✓ Verification passed! Max error: {max_error:.3e}")




        print(f"\n{'='*80}")
        print(" VERIFYING REFERENCE (DEVIATION ENCODER) ".center(80, "="))
        print(f"{'='*80}")

        # Now that trainer & selector are fitted, we can verify properly
        ref_vec = encoder.encode_single(reference_seq_padded)
        ref_vec_selected = trainer.feature_selector.transform(ref_vec)
        ref_pred = trainer.best_model.predict(ref_vec_selected)[0]

        print(f"Encoded reference feature vector L2-norm: {np.linalg.norm(ref_vec):.6f} (expected 0.0)")
        print(f"Model intercept: {trainer.best_model.intercept_:.4f}")
        print(f"Prediction for encoded reference: {ref_pred:.4f}")
        if abs(ref_pred - trainer.best_model.intercept_) < 1e-6:
            print("✓ Reference encodes to zero: baseline prediction equals intercept.")
        else:
            print("✗ Unexpected: reference prediction differs from intercept.")
            
    # Quick diagnostic - add this right before export
    print("\nDiagnostic: Checking feature name format...")
    print(f"First 10 selected feature names:")
    for i, fname in enumerate(trainer.selected_feature_names[:10]):
        print(f"  {i}: {fname}")
    print(f"\nFirst 10 encoder feature names:")
    for i, fname in enumerate(encoder.feature_names[:10]):
        print(f"  {i}: {fname}")

    
    # Check the intercept!
    print(f"\n{'='*70}")
    print(f"INTERCEPT CHECK:")
    print(f"  Model intercept: {best_model.intercept_:.2f}")
    print(f"  Expected (reference pLDDT): ~74")
    print(f"  Previous intercept was: ~46")
    print(f"{'='*70}")
    performance_metrics = trainer.evaluate_performance()

    # Diagnostics
    test_zero_vector_prediction(trainer)
    diagnose_reference_encoding(encoder, trainer, sequences, plddt_values, reference_seq_padded)

    # 5. Visualization
    print("\nStep 5: Creating enhanced visualizations...")
    visualizer = ResultsVisualizer(trainer, OUTPUT_DIR)
    visualizer.plot_comprehensive_analysis(performance_metrics)
    position_effects = visualizer.create_position_effects_heatmap(analyzer)

    # 5.5. Equation & intercept
    print("\nStep 5.5: Displaying regression equation...")
    eq_visualizer = EquationVisualizer(trainer, OUTPUT_DIR)
    intercept, top_terms = eq_visualizer.print_equation(n_terms=10)
    eq_visualizer.plot_equation_terms(n_terms=15)
    eq_visualizer.analyze_intercept_impact()

    # # 5.6. Reference category analysis
    # print("\nStep 5.6: Analyzing reference categories...")
    # ref_analyzer = ReferenceAnalyzer(encoder, trainer, OUTPUT_DIR)
    # reference_map = ref_analyzer.identify_reference_categories()
    # ref_analyzer.analyze_coefficients_vs_reference()
    # ref_analyzer.create_reference_visualization()

    # 6. Example predictions
    print("\nStep 6: Example predictions...")
    if len(sequences) > 0:
        test_count = min(3, len(trainer.y_test))
        test_indices = np.random.choice(len(trainer.y_test), test_count, replace=False)
        print(f"\nPrediction Examples using Linear Regression:")
        print("-" * 70)
        for i, test_idx in enumerate(test_indices):
            actual = trainer.y_test[test_idx]
            predicted = trainer.model_results[trainer.best_name]['test_predictions'][test_idx]
            confidence = 1.96 * performance_metrics['test_rmse']  # 95% CI
            print(f"\nExample {i+1}:")
            print(f"Predicted: {predicted:.2f} ± {confidence:.2f}")
            print(f"Actual:    {actual:.2f}")
            print(f"Error:     {abs(predicted-actual):.2f}")

    # 7. Save top 3 favorable amino acids per position
    print("\nStep 7: Saving top 3 favorable amino acids per position...")
    top3_df = save_top3_favorable_unfavorable_amino_acids(trainer, analyzer, OUTPUT_DIR)

    # 8. Final summary
    print(f"\n{'='*80}")
    print(" LINEAR REGRESSION ANALYSIS COMPLETE ".center(80, "="))
    print(f"{'='*80}")
    print(f"Model: Linear Regression with Feature Selection")
    print(f"Training R²:   {performance_metrics['train_r2']:.4f}")
    print(f"Validation R²: {performance_metrics['val_r2']:.4f}")
    print(f"Test R²:       {performance_metrics['test_r2']:.4f}")
    print(f"Test RMSE:     {performance_metrics['test_rmse']:.4f}")
    print(f"Dataset: {len(sequences)} sequences, {len(valid_positions)} informative positions")
    print(f"Selected features: {len(trainer.selected_feature_names)} out of {len(encoder.feature_names)}")
    print(f"Results saved to: {OUTPUT_DIR}")

    return {
        'loader': loader,
        'analyzer': analyzer,
        'encoder': encoder,
        'trainer': trainer,
        'visualizer': visualizer,
        'performance': performance_metrics,
        'position_effects': position_effects
    }

if __name__ == "__main__":
    results = main()
# %%
