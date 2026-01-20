# %%
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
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
#     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
#     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
#     # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
    
#     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
#     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
#     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_27439.csv',
#     '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_3558.csv',
    
#     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
#     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files_Finenet/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
#     # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files_Finenet2/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_855.csv',
# ]

CSV_FILES = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv'
    ]

OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/'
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
                
                # # Apply the dG_separated filter if requested
                # filter_positive_dG = True
                # if filter_positive_dG:
                #     original_count = len(df)
                #     df = df[df['dG_separated'] <= 0].copy()
                #     filtered_count = len(df)
                #     print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
                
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

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

class FeatureEncoder:
    """Handle feature encoding for machine learning"""
    
    def __init__(self, sequences, valid_positions):
        self.sequences = sequences
        self.valid_positions = valid_positions
        self.position_encoders = []
        self.pair_encoders = []
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def encode_features(self):
        """Encode sequences into features for machine learning"""
        print("Encoding sequences with improved feature engineering...")
        
        # Individual position encoding
        encoded_positions = []
        feature_names_individual = []
        
        for pos in self.valid_positions:
            seq_chars = [seq[pos] for seq in self.sequences]
            pos_encoder = OneHotEncoder(sparse_output=False, drop='first')
            encoded = pos_encoder.fit_transform([[char] for char in seq_chars])
            encoded_positions.append(encoded)
            self.position_encoders.append(pos_encoder)
            
            # Create feature names
            if hasattr(pos_encoder, 'categories_'):
                categories = pos_encoder.categories_[0]
                used_categories = categories[1:] if pos_encoder.drop == 'first' else categories
                for aa in used_categories:
                    feature_names_individual.append(f'pos{pos+1}_{aa}')
        
        # Consecutive pair encoding
        encoded_pairs = []
        feature_names_pairs = []
        
        for i in range(len(self.valid_positions) - 1):
            pos1 = self.valid_positions[i]
            pos2 = self.valid_positions[i + 1]
            seq_pairs = [self.sequences[j][pos1:pos2+1] for j in range(len(self.sequences))]
            pair_encoder = OneHotEncoder(sparse_output=False, drop='first')
            encoded = pair_encoder.fit_transform([[pair] for pair in seq_pairs])
            encoded_pairs.append(encoded)
            self.pair_encoders.append(pair_encoder)
            
            # Create feature names
            if hasattr(pair_encoder, 'categories_'):
                categories = pair_encoder.categories_[0]
                used_categories = categories[1:] if pair_encoder.drop == 'first' else categories
                for pair in used_categories:
                    feature_names_pairs.append(f'pos{pos1+1}{pos2+1}_{pair}')
        
        # Combine features
        X_individual = np.hstack(encoded_positions) if encoded_positions else np.empty((len(self.sequences), 0))
        X_pairs = np.hstack(encoded_pairs) if encoded_pairs else np.empty((len(self.sequences), 0))
        X = np.hstack([X_individual, X_pairs]) if X_pairs.size > 0 else X_individual
        
        self.feature_names = feature_names_individual + feature_names_pairs
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"Feature encoding complete:")
        print(f"  Individual position features: {len(feature_names_individual)}")
        print(f"  Consecutive pair features: {len(feature_names_pairs)}")
        print(f"  Total features: {len(self.feature_names)}")
        print(f"  Feature matrix shape: {X_scaled.shape}")
        
        return X_scaled
    
    def predict_sequence(self, sequence, model):
        """Predict pLDDT for a new sequence"""
        if len(sequence) != len(self.sequences[0]):
            raise ValueError(f"Sequence must be exactly {len(self.sequences[0])} characters long")
        
        valid_aas = set(AA_LIST)
        if not all(aa in valid_aas for aa in sequence):
            raise ValueError(f"Sequence contains invalid characters. Valid characters are: {','.join(AA_LIST)}")
        
        # Encode individual positions
        encoded_positions = []
        for i, pos in enumerate(self.valid_positions):
            char = sequence[pos]
            pos_encoded = self.position_encoders[i].transform([[char]])
            encoded_positions.append(pos_encoded)
        
        # Encode pairs
        encoded_pairs = []
        for i in range(len(self.valid_positions) - 1):
            pos1 = self.valid_positions[i]
            pos2 = self.valid_positions[i + 1]
            pair = sequence[pos1:pos2+1]
            pair_encoded = self.pair_encoders[i].transform([[pair]])
            encoded_pairs.append(pair_encoded)
        
        # Combine and scale
        X_individual_new = np.hstack(encoded_positions) if encoded_positions else np.empty((1, 0))
        X_pairs_new = np.hstack(encoded_pairs) if encoded_pairs else np.empty((1, 0))
        X_new = np.hstack([X_individual_new, X_pairs_new]) if X_pairs_new.size > 0 else X_individual_new
        X_new_scaled = self.scaler.transform(X_new)
        
        return model.predict(X_new_scaled)[0]

# =============================================================================
# MODEL TRAINING AND EVALUATION
# =============================================================================

class ModelTrainer:
    """Handle model training and evaluation"""
    
    def __init__(self, X, y, feature_names):
        self.X = X
        self.y = y
        self.feature_names = feature_names
        self.best_model = None
        self.best_name = ""
        self.model_results = {}
        
    def train_test_split_data(self, test_size=0.2, random_state=42):
        """Split data with stratified sampling"""
        print(f"\n{'='*80}")
        print(" TRAIN-TEST SPLIT ".center(80, "="))
        print(f"{'='*80}")
        
        # Stratified sampling based on pLDDT quartiles
        plddt_quartiles = np.percentile(self.y, [25, 50, 75])
        stratify_labels = np.digitize(self.y, plddt_quartiles)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_labels
        )
        
        print(f"Dataset split:")
        print(f"  Total samples: {len(self.X)}")
        print(f"  Training samples: {len(self.X_train)} ({len(self.X_train)/len(self.X)*100:.1f}%)")
        print(f"  Testing samples: {len(self.X_test)} ({len(self.X_test)/len(self.X)*100:.1f}%)")
        
        print(f"\npLDDT distribution comparison:")
        print(f"  Training set: mean={np.mean(self.y_train):.2f}, std={np.std(self.y_train):.2f}")
        print(f"  Test set:     mean={np.mean(self.y_test):.2f}, std={np.std(self.y_test):.2f}")
        
    def compare_models(self):
        """Compare different regression models"""
        models = {
            # 'Ridge (α=1.0)': Ridge(alpha=1.0, fit_intercept=True),
            'Ridge (α=10.0)': Ridge(alpha=10.0, fit_intercept=True),
            # 'Lasso (α=0.1)': Lasso(alpha=0.1, fit_intercept=True, max_iter=2000),
            # 'Linear (regularized)': Ridge(alpha=0.01, fit_intercept=True)
        }
        
        print(f"\n{'='*80}")
        print(" MODEL COMPARISON ".center(80, "="))
        print(f"{'='*80}")
        
        print("Model".ljust(20), "Train R²".ljust(10), "CV Score".ljust(15), "Test R²")
        print("-" * 60)
        
        best_cv_score = -np.inf
        
        for name, model in models.items():
            # Fit model
            model.fit(self.X_train, self.y_train)
            
            # Calculate metrics
            train_r2 = model.score(self.X_train, self.y_train)
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='r2')
            cv_mean = np.mean(cv_scores)
            cv_std = np.std(cv_scores)
            test_r2 = model.score(self.X_test, self.y_test)
            
            y_test_pred = model.predict(self.X_test)
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            
            # Store results
            self.model_results[name] = {
                'model': model,
                'train_r2': train_r2,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'test_r2': test_r2,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_predictions': y_test_pred
            }
            
            print(f"{name.ljust(20)} {train_r2:.3f}     {cv_mean:.3f}±{cv_std:.3f}    {test_r2:.3f}")
            
            if cv_mean > best_cv_score:
                best_cv_score = cv_mean
                self.best_model = model
                self.best_name = name
        
        print(f"\nBest model: {self.best_name} (CV R² = {best_cv_score:.3f})")
        
        return self.best_model
    
    def evaluate_performance(self):
        """Detailed performance evaluation"""
        y_train_pred = self.best_model.predict(self.X_train)
        y_test_pred = self.model_results[self.best_name]['test_predictions']
        
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = self.model_results[self.best_name]['test_r2']
        test_rmse = self.model_results[self.best_name]['test_rmse']
        test_mae = self.model_results[self.best_name]['test_mae']
        
        print(f"\n{'='*80}")
        print(" PERFORMANCE SUMMARY ".center(80, "="))
        print(f"{'='*80}")
        
        print(f"Best Model: {self.best_name}")
        print(f"Training R²: {train_r2:.4f}")
        print(f"Test R²: {test_r2:.4f}")
        print(f"Test RMSE: {test_rmse:.4f}")
        print(f"Test MAE: {test_mae:.4f}")
        
        # Check for overfitting
        r2_diff = train_r2 - test_r2
        print(f"\nGeneralization:")
        print(f"R² difference (Train - Test): {r2_diff:.4f}")
        
        if r2_diff <= 0.05:
            print("Excellent generalization")
        elif r2_diff <= 0.1:
            print("Good generalization")
        else:
            print("Warning: Possible overfitting")
        
        return {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'y_train_pred': y_train_pred,
            'y_test_pred': y_test_pred
        }

# =============================================================================
# VISUALIZATION
# =============================================================================

class ResultsVisualizer:
    """Create visualizations for model results"""
    
    def __init__(self, trainer, output_dir):
        self.trainer = trainer
        self.output_dir = output_dir
        
    def plot_comprehensive_analysis(self, performance_metrics):
        # """Create comprehensive analysis plots"""
        # fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # y_train = self.trainer.y_train
        # y_test = self.trainer.y_test
        # y_train_pred = performance_metrics['y_train_pred']
        # y_test_pred = performance_metrics['y_test_pred']
        
        # # 1. Training set predictions
        # hexbin1 = axes[0, 0].hexbin(y_train, y_train_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        # axes[0, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
        # axes[0, 0].set_xlabel('Actual pLDDT')
        # axes[0, 0].set_ylabel('Predicted pLDDT')
        # axes[0, 0].set_title(f'Training Set (R² = {performance_metrics["train_r2"]:.3f})')
        # axes[0, 0].grid(True, alpha=0.3)
        
        # # 2. Test set predictions
        # hexbin2 = axes[0, 1].hexbin(y_test, y_test_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        # axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        # axes[0, 1].set_xlabel('Actual pLDDT')
        # axes[0, 1].set_ylabel('Predicted pLDDT')
        # axes[0, 1].set_title(f'Test Set (R² = {performance_metrics["test_r2"]:.3f})')
        # axes[0, 1].grid(True, alpha=0.3)
        
        # # 3. Residuals comparison
        # train_residuals = y_train - y_train_pred
        # test_residuals = y_test - y_test_pred
        
        # axes[0, 2].scatter(y_train_pred, train_residuals, alpha=0.6, s=20, label='Training', color='blue')
        # axes[0, 2].scatter(y_test_pred, test_residuals, alpha=0.6, s=20, label='Test', color='red')
        # axes[0, 2].axhline(y=0, color='black', linestyle='--')
        # axes[0, 2].set_xlabel('Predicted pLDDT')
        # axes[0, 2].set_ylabel('Residuals')
        # axes[0, 2].set_title('Residuals: Train vs Test')
        # axes[0, 2].legend()
        # axes[0, 2].grid(True, alpha=0.3)
        
        # # 4. Residuals distribution
        # axes[1, 0].hist(train_residuals, bins=30, alpha=0.7, label='Training', color='blue', density=True)
        # axes[1, 0].hist(test_residuals, bins=30, alpha=0.7, label='Test', color='red', density=True)
        # axes[1, 0].axvline(x=0, color='black', linestyle='--')
        # axes[1, 0].set_xlabel('Residuals')
        # axes[1, 0].set_ylabel('Density')
        # axes[1, 0].set_title('Residuals Distribution')
        # axes[1, 0].legend()
        # axes[1, 0].grid(True, alpha=0.3)
        
        # # 5. Model comparison
        # model_names = list(self.trainer.model_results.keys())
        # test_r2_scores = [self.trainer.model_results[name]['test_r2'] for name in model_names]
        # cv_scores = [self.trainer.model_results[name]['cv_mean'] for name in model_names]
        # cv_stds = [self.trainer.model_results[name]['cv_std'] for name in model_names]
        
        # x_pos = np.arange(len(model_names))
        # width = 0.35
        
        # bars1 = axes[1, 1].bar(x_pos - width/2, cv_scores, width, yerr=cv_stds, 
        #                        capsize=5, alpha=0.7, label='CV Score', color='skyblue')
        # bars2 = axes[1, 1].bar(x_pos + width/2, test_r2_scores, width, 
        #                        alpha=0.7, label='Test Score', color='lightcoral')
        
        # # Highlight best model
        # best_idx = model_names.index(self.trainer.best_name)
        # bars1[best_idx].set_color('blue')
        # bars2[best_idx].set_color('red')
        
        # axes[1, 1].set_xlabel('Model')
        # axes[1, 1].set_ylabel('R² Score')
        # axes[1, 1].set_title('Model Performance Comparison')
        # axes[1, 1].set_xticks(x_pos)
        # axes[1, 1].set_xticklabels([name.replace(' ', '\n') for name in model_names], 
        #                            rotation=45, ha='right', fontsize=12)
        # axes[1, 1].legend()
        # axes[1, 1].grid(True, alpha=0.3)
        
        # # 6. Feature importance
        # coef_abs = np.abs(self.trainer.best_model.coef_)
        # top_indices = np.argsort(coef_abs)[-15:]
        # top_coefs = self.trainer.best_model.coef_[top_indices]
        # top_features = [self.trainer.feature_names[i] for i in top_indices]
        
        # # Shorten feature names
        # top_features_short = []
        # for feat in top_features:
        #     if len(feat) > 15:
        #         parts = feat.split('_')
        #         if len(parts) >= 2:
        #             top_features_short.append(f"{parts[0]}_{parts[1]}")
        #         else:
        #             top_features_short.append(feat[:15])
        #     else:
        #         top_features_short.append(feat)
        
        # colors = ['red' if coef < 0 else 'blue' for coef in top_coefs]
        # axes[1, 2].barh(range(len(top_coefs)), top_coefs, color=colors, alpha=0.7)
        # axes[1, 2].set_yticks(range(len(top_coefs)))
        # axes[1, 2].set_yticklabels(top_features_short, fontsize=10)
        # axes[1, 2].set_xlabel('Coefficient Value')
        # axes[1, 2].set_title('Top 15 Feature Coefficients')
        # axes[1, 2].axvline(x=0, color='black', linestyle='-', linewidth=1)
        # axes[1, 2].grid(True, alpha=0.3)
        
        # plt.tight_layout()
        # plt.savefig(f'{self.output_dir}/comprehensive_analysis.svg', format='svg', dpi=300, bbox_inches='tight')
        # plt.show()
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        y_train = self.trainer.y_train
        y_test = self.trainer.y_test
        y_train_pred = performance_metrics['y_train_pred']
        y_test_pred = performance_metrics['y_test_pred']

        # 1. Training set predictions
        hexbin1 = axes[0].hexbin(y_train, y_train_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual pLDDT')
        axes[0].set_ylabel('Predicted pLDDT')
        axes[0].set_title(f'Training Set (R² = {performance_metrics["train_r2"]:.3f})')
        axes[0].grid(True, alpha=0.3)

        # 2. Test set predictions
        hexbin2 = axes[1].hexbin(y_test, y_test_pred, gridsize=25, cmap='viridis', mincnt=1, bins='log')
        axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[1].set_xlabel('Actual pLDDT')
        axes[1].set_ylabel('Predicted pLDDT')
        axes[1].set_title(f'Test Set (R² = {performance_metrics["test_r2"]:.3f})')
        axes[1].grid(True, alpha=0.3)

        # Add colorbar to the second plot
        cbar1 = plt.colorbar(hexbin1, ax=axes[0])
        cbar1.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)
        cbar2 = plt.colorbar(hexbin2, ax=axes[1])
        cbar2.set_label('$log_{10}N$ [count]', rotation=270, labelpad=15)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/comprehensive_analysis.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
    # def create_position_effects_heatmap(self, analyzer):
    #     """Create heatmap of position-specific amino acid effects"""
    #     print(f"\n{'='*80}")
    #     print(" POSITION EFFECTS HEATMAP ".center(80, "="))
    #     print(f"{'='*80}")
        
    #     # Extract position effects from individual coefficients
    #     individual_features = [f for f in self.trainer.feature_names if not any(f.startswith(f'pos{p1}{p2}') 
    #                           for p1 in range(1, 20) for p2 in range(p1+1, 20))]
    #     individual_coefs = self.trainer.best_model.coef_[:len(individual_features)]
        
    #     position_effects = {}
    #     for feature, coef in zip(individual_features, individual_coefs):
    #         if abs(coef) > 0.01:  # Only significant effects
    #             pos_aa = feature.split('_')
    #             if len(pos_aa) >= 2:
    #                 pos = pos_aa[0]
    #                 aa = pos_aa[1]
    #                 if pos not in position_effects:
    #                     position_effects[pos] = []
    #                 position_effects[pos].append((aa, coef))
        
    #     if not position_effects:
    #         print("No significant position effects found for heatmap")
    #         return
        
    #     # Extract position numbers and sort them
    #     position_numbers = []
    #     for pos_key in position_effects.keys():
    #         pos_num = int(pos_key.replace('pos', ''))
    #         position_numbers.append(pos_num)
        
    #     sorted_position_numbers = sorted(set(position_numbers))
    #     sorted_positions = [f'pos{num}' for num in sorted_position_numbers]
        
    #     # Get all amino acids that appear in effects
    #     all_aas = sorted(set(aa for effects in position_effects.values() for aa, _ in effects))
        
    #     if len(sorted_positions) > 20 or len(all_aas) > 20:
    #         print(f"Heatmap skipped: too many positions ({len(sorted_positions)}) or amino acids ({len(all_aas)})")
    #         return
        
    #     # Create coefficient matrix
    #     coef_matrix = np.zeros((len(all_aas), len(sorted_positions)))
        
    #     for j, pos in enumerate(sorted_positions):
    #         if pos in position_effects:
    #             for aa, coef in position_effects[pos]:
    #                 if aa in all_aas:
    #                     i = all_aas.index(aa)
    #                     coef_matrix[i, j] = coef
        
    #     # Create heatmap
    #     plt.figure(figsize=(max(10, len(sorted_positions) * 0.8), max(8, len(all_aas) * 0.4)))
        
    #     max_abs_coef = np.max(np.abs(coef_matrix))
    #     vmin, vmax = -max_abs_coef, max_abs_coef
        
    #     im = plt.imshow(coef_matrix, cmap='RdYlBu', aspect='auto', vmin=vmin, vmax=vmax)
        
    #     cbar = plt.colorbar(im, label='Coefficient Value (Effect on pLDDT)')
    #     cbar.set_label('Effects on pLDDT)', 
    #                    rotation=270, labelpad=20)
        
    #     plt.yticks(range(len(all_aas)), all_aas)
    #     position_labels = [str(num) for num in sorted_position_numbers]
    #     plt.xticks(range(len(sorted_positions)), position_labels)
    #     plt.xlabel('Position')
    #     plt.ylabel('Amino Acid')
    #     plt.title('Position-Specific Amino Acid Effects on pLDDT')
        
    #     # Add coefficient values as text
    #     for i in range(len(all_aas)):
    #         for j in range(len(sorted_positions)):
    #             coef_val = coef_matrix[i, j]
    #             if abs(coef_val) > 0.01:
    #                 normalized_val = abs(coef_val) / max_abs_coef
    #                 text_color = 'white' if normalized_val > 0.6 else 'black'
    #                 text_val = f'+{coef_val:.2f}' if coef_val > 0 else f'{coef_val:.2f}'
    #                 plt.text(j, i, text_val, ha='center', va='center', 
    #                         color=text_color, fontsize=8, weight='bold')
        
    #     plt.tight_layout()
    #     plt.savefig(f'{self.output_dir}/position_effects_heatmap.svg', format='svg', dpi=300, bbox_inches='tight')
    #     plt.show()
        
    #     # Print detailed position analysis
    #     self._print_position_analysis(position_effects, sorted_position_numbers)
        
    #     return position_effects
    
    def create_position_effects_heatmap(self, analyzer):
    # """Create heatmap of position-specific amino acid effects"""
        print(f"\n{'='*80}")
        print(" POSITION EFFECTS HEATMAP ".center(80, "="))
        print(f"{'='*80}")
        
        # Extract position effects from individual coefficients
        individual_features = [f for f in self.trainer.feature_names if not any(f.startswith(f'pos{p1}{p2}') 
                            for p1 in range(1, 20) for p2 in range(p1+1, 20))]
        individual_coefs = self.trainer.best_model.coef_[:len(individual_features)]
        
        position_effects = {}
        for feature, coef in zip(individual_features, individual_coefs):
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
            return
        
        # Extract position numbers and sort them
        position_numbers = []
        for pos_key in position_effects.keys():
            pos_num = int(pos_key.replace('pos', ''))
            position_numbers.append(pos_num)
        
        sorted_position_numbers = sorted(set(position_numbers))
        sorted_positions = [f'pos{num}' for num in sorted_position_numbers]
        
        # Get all amino acids that appear in effects
        all_aas = sorted(set(aa for effects in position_effects.values() for aa, _ in effects))
        
        if len(sorted_positions) > 20 or len(all_aas) > 20:
            print(f"Heatmap skipped: too many positions ({len(sorted_positions)}) or amino acids ({len(all_aas)})")
            return
        
        # Create coefficient matrix
        coef_matrix = np.zeros((len(all_aas), len(sorted_positions)))
        
        for j, pos in enumerate(sorted_positions):
            if pos in position_effects:
                for aa, coef in position_effects[pos]:
                    if aa in all_aas:
                        i = all_aas.index(aa)
                        coef_matrix[i, j] = coef
        
        # Create heatmap
        plt.figure(figsize=(max(10, len(sorted_positions) * 0.8), max(8, len(all_aas) * 0.4)))
        
        max_abs_coef = np.max(np.abs(coef_matrix))
        vmin, vmax = -max_abs_coef, max_abs_coef
        
        # Changed colormap from 'RdYlBu_r' to 'RdYlBu' to flip colors
        # Now: positive values (larger numbers) = blue, negative values = red
        im = plt.imshow(coef_matrix, cmap='RdYlBu', aspect='auto', vmin=vmin, vmax=vmax)
        
        cbar = plt.colorbar(im, label='Coefficient Value (Effect on pLDDT)')
        cbar.set_label('Effects on pLDDT)', 
                    rotation=270, labelpad=20)
        
        plt.yticks(range(len(all_aas)), all_aas)
        position_labels = [str(num) for num in sorted_position_numbers]
        plt.xticks(range(len(sorted_positions)), position_labels)
        plt.xlabel('Position')
        plt.ylabel('Amino Acid')
        plt.title('Position-Specific Amino Acid Effects on pLDDT')
        
        # Add coefficient values as text
        for i in range(len(all_aas)):
            for j in range(len(sorted_positions)):
                coef_val = coef_matrix[i, j]
                if abs(coef_val) > 0.01:
                    normalized_val = abs(coef_val) / max_abs_coef
                    text_color = 'white' if normalized_val > 0.6 else 'black'
                    text_val = f'+{coef_val:.2f}' if coef_val > 0 else f'{coef_val:.2f}'
                    plt.text(j, i, text_val, ha='center', va='center', 
                            color=text_color, fontsize=8, weight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/position_effects_heatmap.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print detailed position analysis
        self._print_position_analysis(position_effects, sorted_position_numbers)
        
        return position_effects

    def _create_top3_favorable_table(self, position_effects, sorted_position_numbers, max_abs_coef):
        """Create a table showing top 3 favorable amino acids at each position with color coding"""
        import pandas as pd
        from openpyxl import Workbook
        from openpyxl.styles import PatternFill
        import matplotlib.colors as mcolors
        
        # Initialize data structure
        table_data = {
            'Position': [],
            'WT': [],
            'Top1': [],
            'Top2': [],
            'Top3': []
        }
        
        # Wild-type sequence (you may need to adjust this based on your data)
        # This is a placeholder - you should replace with your actual WT sequence
        wt_sequence = {}  # Dictionary mapping position to WT amino acid
        
        # Process each position
        for pos_num in sorted_position_numbers:
            pos_key = f'pos{pos_num}'
            
            # Get amino acid effects for this position
            if pos_key in position_effects:
                aa_effects = position_effects[pos_key]
                # Sort by coefficient value (descending for most favorable)
                aa_effects_sorted = sorted(aa_effects, key=lambda x: x[1], reverse=True)
                
                # Get top 3 favorable amino acids
                top3 = aa_effects_sorted[:3]
                
                table_data['Position'].append(pos_num)
                table_data['WT'].append(wt_sequence.get(pos_num, '-'))
                table_data['Top1'].append(top3[0][0] if len(top3) > 0 else '-')
                table_data['Top2'].append(top3[1][0] if len(top3) > 1 else '-')
                table_data['Top3'].append(top3[2][0] if len(top3) > 2 else '-')
        
        # Create DataFrame
        df = pd.DataFrame(table_data)
        
        # Create Excel file with color formatting
        wb = Workbook()
        ws = wb.active
        ws.title = "Top3_Favorable_AA"
        
        # Write headers
        headers = ['Position', 'WT', 'Top1', 'Top2', 'Top3']
        for col, header in enumerate(headers, 1):
            ws.cell(row=1, column=col, value=header)
        
        # Color mapping function (matching RdYlBu colormap)
        def get_color_from_coefficient(coef, max_coef):
            """Convert coefficient to RGB color matching the heatmap"""
            # Normalize coefficient to [-1, 1]
            norm_coef = coef / max_coef
            
            # Use matplotlib's RdYlBu colormap
            cmap = plt.cm.RdYlBu
            rgba = cmap((norm_coef + 1) / 2)  # Convert from [-1,1] to [0,1]
            
            # Convert to hex color for Excel
            hex_color = mcolors.rgb2hex(rgba[:3])
            return hex_color.replace('#', '')
        
        # Fill data with color coding
        for row_idx, pos_num in enumerate(sorted_position_numbers, 2):
            pos_key = f'pos{pos_num}'
            
            # Position column
            ws.cell(row=row_idx, column=1, value=pos_num)
            
            # WT column
            ws.cell(row=row_idx, column=2, value=wt_sequence.get(pos_num, '-'))
            
            # Top 1, 2, 3 columns with color coding
            if pos_key in position_effects:
                aa_effects = position_effects[pos_key]
                aa_effects_sorted = sorted(aa_effects, key=lambda x: x[1], reverse=True)
                
                for col_idx, (aa, coef) in enumerate(aa_effects_sorted[:3], 3):
                    cell = ws.cell(row=row_idx, column=col_idx, value=aa)
                    
                    # Apply color based on coefficient
                    color = get_color_from_coefficient(coef, max_abs_coef)
                    cell.fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
        
        # Save Excel file
        excel_filename = f'{self.output_dir}/top3_favorable_amino_acids.xlsx'
        wb.save(excel_filename)
        
        # Also save as CSV for easy viewing
        csv_filename = f'{self.output_dir}/top3_favorable_amino_acids.csv'
        df.to_csv(csv_filename, index=False)
        
        print(f"\nTop 3 favorable amino acids table saved to:")
        print(f"  Excel (with colors): {excel_filename}")
        print(f"  CSV: {csv_filename}")
        
        # Display the table
        print("\nTop 3 Favorable Amino Acids by Position:")
        print(df.to_string(index=False))
        
        return df
    
    def _print_position_analysis(self, position_effects, sorted_position_numbers):
        """Print detailed position-by-position analysis"""
        print(f"\n{'='*80}")
        print(" TOP 3 AMINO ACIDS PER POSITION ".center(80, "="))
        print(f"{'='*80}")
        
        for pos_num in sorted_position_numbers:
            pos_key = f'pos{pos_num}'
            print(f"\nPosition {pos_num}:")
            
            if pos_key in position_effects and position_effects[pos_key]:
                pos_effects = sorted(position_effects[pos_key], key=lambda x: x[1], reverse=True)
                
                print("  Most Favorable (highest pLDDT):")
                top_positive = [effect for effect in pos_effects if effect[1] > 0][:3]
                if top_positive:
                    for rank, (aa, coef) in enumerate(top_positive, 1):
                        print(f"    {rank}. {aa}: +{coef:.3f} pLDDT")
                else:
                    print("    No positive effects above threshold")
                
                print("  Most Unfavorable (lowest pLDDT):")
                bottom_negative = [effect for effect in reversed(pos_effects) if effect[1] < 0][:3]
                if bottom_negative:
                    for rank, (aa, coef) in enumerate(bottom_negative, 1):
                        print(f"    {rank}. {aa}: {coef:.3f} pLDDT")
                else:
                    print("    No negative effects above threshold")
                
                print("  Strongest Effects (by magnitude):")
                top_magnitude = sorted(pos_effects, key=lambda x: abs(x[1]), reverse=True)[:3]
                for rank, (aa, coef) in enumerate(top_magnitude, 1):
                    effect_type = "favorable" if coef > 0 else "unfavorable"
                    sign = "+" if coef > 0 else ""
                    print(f"    {rank}. {aa}: {sign}{coef:.3f} pLDDT ({effect_type})")
            else:
                print("  No significant effects found")
        
        print(f"\n{'='*80}")
        print("SUMMARY: Look for consistent patterns across positions!")
        print("- Red amino acids (positive coefficients) tend to increase structural confidence")
        print("- Blue amino acids (negative coefficients) tend to decrease structural confidence")
        print("- Consider these effects when designing sequences for optimal pLDDT")
        print(f"{'='*80}")

def main():
    """Main analysis pipeline"""
    # Setup
    setup_plotting()
    
    print("Starting Protein pLDDT Analysis Pipeline...")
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
    
    # 3. Feature engineering
    print("\nStep 3: Feature engineering...")
    encoder = FeatureEncoder(sequences, valid_positions)
    X_scaled = encoder.encode_features()
    
    # 4. Model training and evaluation
    print("\nStep 4: Model training...")
    trainer = ModelTrainer(X_scaled, plddt_values, encoder.feature_names)
    trainer.train_test_split_data()
    best_model = trainer.compare_models()
    performance_metrics = trainer.evaluate_performance()
    
    # 5. Visualization and results
    print("\nStep 5: Creating visualizations...")
    visualizer = ResultsVisualizer(trainer, OUTPUT_DIR)
    visualizer.plot_comprehensive_analysis(performance_metrics)
    position_effects = visualizer.create_position_effects_heatmap(analyzer)
    
    # 6. Create top 3 favorable amino acids table
    print("\nStep 6: Creating top 3 favorable amino acids table...")
    if position_effects:
        # Calculate max_abs_coef for color coding
        max_abs_coef = 0
        for effects in position_effects.values():
            for _, coef in effects:
                max_abs_coef = max(max_abs_coef, abs(coef))
        
        sorted_position_numbers = []
        for pos_key in position_effects.keys():
            pos_num = int(pos_key.replace('pos', ''))
            sorted_position_numbers.append(pos_num)
        sorted_position_numbers = sorted(set(sorted_position_numbers))
        
        top3_table = visualizer._create_top3_favorable_table(
            position_effects, 
            sorted_position_numbers, 
            max_abs_coef
        )
    else:
        print("No position effects found - skipping top 3 favorable table creation")
    
    # 7. Example predictions
    print("\nStep 7: Example predictions...")
    if len(sequences) > 0:
        test_indices = np.random.choice(len(trainer.y_test), min(3, len(trainer.y_test)), replace=False)
        
        print(f"\nPrediction Examples:")
        print("-" * 60)
        
        for i, test_idx in enumerate(test_indices):
            # Find corresponding sequence
            test_seq_idx = np.where(np.arange(len(sequences)) >= len(trainer.X_train))[0][test_idx]
            if test_seq_idx < len(sequences):
                seq = sequences[test_seq_idx]
                actual = trainer.y_test[test_idx]
                predicted = encoder.predict_sequence(seq, best_model)
                confidence = 1.96 * performance_metrics['test_rmse']  # 95% CI
                
                print(f"\nExample {i+1}:")
                print(f"Sequence:  {seq}")
                print(f"Predicted: {predicted:.2f} ± {confidence:.2f}")
                print(f"Actual:    {actual:.2f}")
                print(f"Error:     {abs(predicted-actual):.2f}")
    
    # 8. Final summary
    print(f"\n{'='*80}")
    print(" ANALYSIS COMPLETE ".center(80, "="))
    print(f"{'='*80}")
    
    print(f"Best Model: {trainer.best_name}")
    print(f"Test R²: {performance_metrics['test_r2']:.4f}")
    print(f"Test RMSE: {performance_metrics['test_rmse']:.4f}")
    print(f"Dataset: {len(sequences)} sequences, {len(valid_positions)} informative positions")
    print(f"Features: {len(encoder.feature_names)} total features")
    print(f"Results saved to: {OUTPUT_DIR}")
    
    return {
        'loader': loader,
        'analyzer': analyzer,
        'encoder': encoder,
        'trainer': trainer,
        'visualizer': visualizer,
        'performance': performance_metrics,
        'position_effects': position_effects,
        'top3_table': top3_table if position_effects else None
    }

if __name__ == "__main__":
    results = main()

# %%