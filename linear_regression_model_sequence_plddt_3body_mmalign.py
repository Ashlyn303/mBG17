#%%
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt
import matplotlib as mpl
import glob
import os
import re
from collections import Counter

# Image settings
size = 25
plt.rc('axes', titlesize=size)
plt.rc('axes', labelsize=size-2)
plt.rc('xtick', labelsize=size-2)
plt.rc('ytick', labelsize=size-2)
plt.rc('legend', fontsize=size-2)
plt.rc('figure', titlesize=size-2)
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

def parse_alignment(alignment_str):
    """Parse alignment string in format ('seq1', 'match', 'seq2')"""
    # Extract the third item (seq2) using regex
    pattern = r"\('.*?', '.*?', '(.*?)'\)"
    match = re.search(pattern, alignment_str)
    if match:
        return match.group(1)
    return None

def process_aligned_sequence(sequence):
    """Process aligned sequence while preserving gaps for positional information"""
    if pd.isna(sequence):
        return None
    sequence = str(sequence).strip()
    # Keep gaps (dashes) as they indicate alignment positions
    return sequence if sequence else None

def parse_plddt_value(plddt_str):
    """Parse pLDDT value which might be a single number or a list of numbers"""
    if pd.isna(plddt_str):
        return None
    
    plddt_str = str(plddt_str).strip()
    
    try:
        # Try to convert directly to float first
        return float(plddt_str)
    except ValueError:
        pass
    
    # If it's a string representation of a list, parse it
    if plddt_str.startswith('[') and plddt_str.endswith(']'):
        try:
            # Remove brackets and split by comma
            values_str = plddt_str[1:-1]
            values = [float(x.strip()) for x in values_str.split(',') if x.strip()]
            if values:
                # Return the mean of the values
                return np.mean(values)
        except (ValueError, IndexError):
            pass
    
    # Try to extract numbers using regex as fallback
    import re
    numbers = re.findall(r'-?\d+\.?\d*', plddt_str)
    if numbers:
        try:
            values = [float(x) for x in numbers]
            return np.mean(values)
        except ValueError:
            pass
    
    return None

# Data paths - Updated CSV files
csv_files = [
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80.csv',
    # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_80_noDuplicate.csv'
]

# Output directory
output_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/'

# Load and combine data from multiple CSV files
combined_data = []
file_info = []

print("Loading CSV files with alignment data...")
for file_path in csv_files:
    try:
        df = pd.read_csv(file_path)
        print(f"Loaded {os.path.basename(file_path)}: {len(df)} rows")
        
        # Check required columns for alignment files
        required_columns = ['Final_Structural_Alignment', 'Original seq.']
        plddt_column = None
        
        # Find pLDDT column (could be 'pLDDT' or similar)
        for col in df.columns:
            if 'plddt' in col.lower() or 'pLDDT' in col:
                plddt_column = col
                break
        
        if plddt_column is None:
            print(f"Warning: pLDDT column not found in {os.path.basename(file_path)}")
            print(f"Available columns: {list(df.columns)}")
            continue
            
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"Warning: Missing columns {missing_columns} in {os.path.basename(file_path)}")
            print(f"Available columns: {list(df.columns)}")
            continue
        
        # Add source file information
        df['source_file'] = os.path.basename(file_path)
        df['pLDDT_column_name'] = plddt_column  # Store the actual column name
        combined_data.append(df)
        file_info.append((file_path, len(df)))
        
    except FileNotFoundError:
        print(f"File not found: {file_path}")
    except Exception as e:
        print(f"Error loading {os.path.basename(file_path)}: {e}")

if not combined_data:
    raise ValueError("No valid CSV files were loaded. Please check file paths and column names.")

# Combine all dataframes
data = pd.concat(combined_data, ignore_index=True)
print(f"\nCombined dataset: {len(data)} total rows from {len(combined_data)} files")

# Print file summary
print("\nFile summary:")
for file_path, row_count in file_info:
    print(f"  {os.path.basename(file_path)}: {row_count} rows")

# Process sequences using alignment approach from second script
sequences = []
plddt_values = []
alignment_examples = []  # Store some alignment examples

print("\nProcessing sequences with alignment data...")

for idx, row in data.iterrows():
    # Extract aligned sequence from Final_Structural_Alignment
    alignment_str = row['Final_Structural_Alignment']
    plddt_col = row['pLDDT_column_name']
    plddt_val = row[plddt_col]
    
    if pd.isna(alignment_str):
        continue
    
    # Parse pLDDT value (could be a single number or a list)
    parsed_plddt = parse_plddt_value(plddt_val)
    if parsed_plddt is None:
        continue
    
    # Parse alignment to get the sequence
    aligned_seq = parse_alignment(alignment_str)
    if aligned_seq is None:
        # Try to use original sequence as fallback
        orig_seq = row.get('Original seq.', None)
        if pd.notna(orig_seq):
            aligned_seq = str(orig_seq).strip()
    
    if aligned_seq:
        # Store some alignment examples for printing
        if len(alignment_examples) < 5:  # Store first 5 examples
            orig_seq = row.get('Original seq.', 'N/A')
            alignment_examples.append({
                'index': idx,
                'original': str(orig_seq) if pd.notna(orig_seq) else 'N/A',
                'alignment_full': alignment_str,
                'aligned_seq': aligned_seq,
                'plddt': parsed_plddt
            })
        
        # Process aligned sequence while preserving gaps
        processed_seq = process_aligned_sequence(aligned_seq)
        if processed_seq and len(processed_seq) > 0:
            sequences.append(processed_seq)
            plddt_values.append(parsed_plddt)

sequences = np.array(sequences)
plddt_values = np.array(plddt_values)

print(f"Processed sequences: {len(sequences)} valid sequence-pLDDT pairs")

if len(sequences) == 0:
    raise ValueError("No valid sequences found after processing alignment data")

# Print some alignment examples
print(f"\n{'='*80}")
print(" ALIGNMENT EXAMPLES ".center(80, "="))
print(f"{'='*80}")
for i, example in enumerate(alignment_examples):
    print(f"\nExample {i+1} (Row {example['index']}):")
    print(f"Original sequence:  {example['original']}")
    print(f"Full alignment:     {example['alignment_full']}")
    print(f"Aligned sequence:   {example['aligned_seq']}")
    print(f"Processed sequence: {process_aligned_sequence(example['aligned_seq'])}")
    print(f"pLDDT (avg):        {example['plddt']:.2f}")
    print("-" * 60)

# Calculate the mean length of all sequences combined
all_seq_lengths = [len(seq) for seq in sequences]
mean_length = np.mean(all_seq_lengths)
print(f"\nMean length of all sequences: {mean_length:.2f} amino acids")
print(f"Standard deviation: {np.std(all_seq_lengths):.2f}")
print(f"Range: {min(all_seq_lengths)} to {max(all_seq_lengths)} amino acids")

# Check sequence length consistency
seq_lengths = [len(seq) for seq in sequences]
length_counts = Counter(seq_lengths)
print(f"\n{'='*80}")
print(" SEQUENCE LENGTH ANALYSIS ".center(80, "="))
print(f"{'='*80}")
print(f"Sequence length distribution:")
for length, count in sorted(length_counts.items()):
    percentage = (count / len(sequences)) * 100
    print(f"  Length {length}: {count} sequences ({percentage:.1f}%)")

# Find the maximum length to determine alignment length
max_length = max(seq_lengths)
min_length = min(seq_lengths)
print(f"\nAlignment length analysis:")
print(f"Maximum sequence length: {max_length}")
print(f"Minimum sequence length: {min_length}")
print(f"Length range: {min_length} to {max_length}")

# Pad shorter sequences with gaps to match the maximum length
print(f"\nPadding sequences to uniform length of {max_length}...")
padded_sequences = []
for seq in sequences:
    if len(seq) < max_length:
        # Pad with gaps at the end
        padded_seq = seq + '-' * (max_length - len(seq))
        padded_sequences.append(padded_seq)
    else:
        padded_sequences.append(seq)

sequences = np.array(padded_sequences)
sequence_length = max_length

print(f"All sequences now have uniform length: {sequence_length}")

# Analyze amino acid data at each position
print(f"\n{'='*80}")
print(" POSITION-WISE AMINO ACID ANALYSIS ".center(80, "="))
print(f"{'='*80}")

# Count amino acids (excluding gaps) at each position
position_aa_counts = {}
position_gap_counts = {}
total_sequences = len(sequences)

for pos in range(sequence_length):
    aa_counter = Counter()
    gap_count = 0
    
    for seq in sequences:
        char = seq[pos]
        if char == '-':
            gap_count += 1
        else:
            aa_counter[char] += 1
    
    position_aa_counts[pos] = aa_counter
    position_gap_counts[pos] = gap_count

# Print detailed position analysis
print(f"Position analysis (Total sequences: {total_sequences}):")
print(f"{'Pos':>3} | {'Gap%':>5} | {'AA count':>8} | {'Most common AA':>15} | {'AA diversity':>12}")
print("-" * 65)

positions_to_exclude = []
min_aa_threshold = 50  # Minimum number of amino acid observations per position

for pos in range(sequence_length):
    gap_count = position_gap_counts[pos]
    aa_counts = position_aa_counts[pos]
    total_aa_count = sum(aa_counts.values())
    gap_percentage = (gap_count / total_sequences) * 100
    
    if aa_counts:
        most_common_aa, most_common_count = aa_counts.most_common(1)[0]
        aa_diversity = len(aa_counts)
        most_common_info = f"{most_common_aa}({most_common_count})"
    else:
        most_common_info = "None"
        aa_diversity = 0
    
    # Check if position should be excluded
    exclude_reason = ""
    if total_aa_count < min_aa_threshold:
        positions_to_exclude.append(pos)
        exclude_reason = " [EXCLUDE: low AA count]"
    elif gap_percentage > 90:
        positions_to_exclude.append(pos)
        exclude_reason = " [EXCLUDE: >90% gaps]"
    
    print(f"{pos+1:3d} | {gap_percentage:5.1f} | {total_aa_count:8d} | {most_common_info:>15} | {aa_diversity:12d}{exclude_reason}")

# Show top amino acids for each informative position
print(f"\nDetailed amino acid distribution for informative positions:")
print(f"(Showing positions with ≥{min_aa_threshold} amino acid observations)")

for pos in range(sequence_length):
    if pos not in positions_to_exclude:
        aa_counts = position_aa_counts[pos]
        total_aa_count = sum(aa_counts.values())
        gap_count = position_gap_counts[pos]
        
        print(f"\nPosition {pos+1} (Total AA: {total_aa_count}, Gaps: {gap_count}):")
        
        # Show top 5 amino acids
        top_aas = aa_counts.most_common(5)
        for aa, count in top_aas:
            percentage = (count / total_sequences) * 100
            aa_percentage = (count / total_aa_count) * 100 if total_aa_count > 0 else 0
            print(f"  {aa}: {count:4d} ({percentage:5.1f}% of all, {aa_percentage:5.1f}% of AAs)")

# Summary of positions to exclude
if positions_to_exclude:
    print(f"\n{'='*60}")
    print(" POSITIONS TO EXCLUDE FROM MODEL ".center(60, "="))
    print(f"{'='*60}")
    print(f"Positions with insufficient data (will be excluded from regression):")
    for pos in positions_to_exclude:
        aa_count = sum(position_aa_counts[pos].values())
        gap_count = position_gap_counts[pos]
        gap_pct = (gap_count / total_sequences) * 100
        print(f"  Position {pos+1}: {aa_count} AAs, {gap_count} gaps ({gap_pct:.1f}%)")
    
    print(f"\nTotal positions: {sequence_length}")
    print(f"Positions to exclude: {len(positions_to_exclude)}")
    print(f"Positions to include: {sequence_length - len(positions_to_exclude)}")
else:
    print(f"\nAll {sequence_length} positions have sufficient data for modeling.")

print(f"{'='*80}")

# Show examples of different alignment patterns
print(f"\nExamples of alignment patterns:")
shown_patterns = set()
for i, seq in enumerate(sequences[:20]):  # Check first 20 sequences
    # Identify pattern (leading gaps, trailing gaps, internal gaps)
    leading_gaps = len(seq) - len(seq.lstrip('-'))
    trailing_gaps = len(seq) - len(seq.rstrip('-'))
    internal_gaps = seq.count('-') - leading_gaps - trailing_gaps
    
    pattern = f"lead:{leading_gaps}, trail:{trailing_gaps}, internal:{internal_gaps}"
    if pattern not in shown_patterns and len(shown_patterns) < 5:
        print(f"  Pattern {pattern}: {seq}")
        shown_patterns.add(pattern)

# Calculate mean length and expected shift
print(f"\nAlignment shift analysis:")
print(f"Expected original design length: 10 amino acids")
print(f"Alignment length: {sequence_length} amino acids")
if sequence_length > 10:
    print(f"Alignment extended by {sequence_length - 10} positions")
    print(f"This allows for positional shifts in the structural alignment")
elif sequence_length < 10:
    print(f"Alignment shortened by {10 - sequence_length} positions")
else:
    print(f"Alignment length matches original design length")

print(f"{'='*60}")

# Validate amino acid content (including gaps)
aa_list = list('ACDEFGHIKLMNPQRSTVWY-')  # Include gap character
valid_aa_set = set(aa_list)

valid_seq_indices = []
for i, seq in enumerate(sequences):
    if all(aa in valid_aa_set for aa in seq):
        valid_seq_indices.append(i)
    else:
        invalid_aas = set(seq) - valid_aa_set
        print(f"Invalid characters found in sequence {i}: {invalid_aas}")

if len(valid_seq_indices) < len(sequences):
    print(f"Filtering out {len(sequences) - len(valid_seq_indices)} sequences with invalid characters")
    sequences = sequences[valid_seq_indices]
    plddt_values = plddt_values[valid_seq_indices]

print(f"Final dataset: {len(sequences)} sequences of length {sequence_length}")

# One-hot encode sequences (including gaps) with position filtering
print("Encoding sequences with gaps preserved...")

# Filter out positions with insufficient data
valid_positions = [pos for pos in range(sequence_length) if pos not in positions_to_exclude]
print(f"Using {len(valid_positions)} out of {sequence_length} positions for modeling")

if len(valid_positions) == 0:
    raise ValueError("No positions have sufficient data for modeling")

# Create and store encoders for valid positions only
position_encoders = []
triplet_encoders = []

# Convert sequences to numeric features for individual positions (valid positions only)
encoded_positions = []
for pos in valid_positions:
    seq_chars = [seq[pos] for seq in sequences]
    pos_encoder = OneHotEncoder(sparse_output=False)
    encoded = pos_encoder.fit_transform([[char] for char in seq_chars])
    encoded_positions.append(encoded)
    position_encoders.append(pos_encoder)

# Convert sequences to numeric features for three consecutive positions (triplets) - valid positions only
print("Creating three-body (triplet) features...")
encoded_triplets = []
for i in range(len(valid_positions) - 2):  # Need at least 3 positions for triplets
    pos1 = valid_positions[i]
    pos2 = valid_positions[i + 1]
    pos3 = valid_positions[i + 2]
    seq_triplets = [seq[pos1:pos3+1] for seq in sequences]  # Extract triplet substring
    triplet_encoder = OneHotEncoder(sparse_output=False)
    encoded = triplet_encoder.fit_transform([[triplet] for triplet in seq_triplets])
    encoded_triplets.append(encoded)
    triplet_encoders.append(triplet_encoder)

# Combine all features horizontally (individual positions and triplets)
X_individual = np.hstack(encoded_positions) if encoded_positions else np.empty((len(sequences), 0))
X_triplets = np.hstack(encoded_triplets) if encoded_triplets else np.empty((len(sequences), 0))
X = np.hstack([X_individual, X_triplets]) if X_triplets.size > 0 else X_individual

# Create feature names for both individual positions and triplets (valid positions only)
feature_names_individual = []
for i, pos in enumerate(valid_positions):
    for aa in aa_list:
        feature_names_individual.append(f'pos{pos+1}_{aa}')

feature_names_triplets = []
for i in range(len(valid_positions) - 2):
    pos1 = valid_positions[i]
    pos2 = valid_positions[i + 1]
    pos3 = valid_positions[i + 2]
    for aa1 in aa_list:
        for aa2 in aa_list:
            for aa3 in aa_list:
                feature_names_triplets.append(f'pos{pos1+1}{pos2+1}{pos3+1}_{aa1}{aa2}{aa3}')

feature_names = feature_names_individual + feature_names_triplets

print(f"Feature encoding complete:")
print(f"  Individual position features: {len(feature_names_individual)}")
print(f"  Three-body (triplet) features: {len(feature_names_triplets)}")
print(f"  Total features: {len(feature_names)}")
print(f"  Number of triplet positions: {len(valid_positions) - 2}")

# Calculate baseline (mean pLDDT)
baseline_plddt = np.mean(plddt_values)
print(f"Baseline pLDDT (mean): {baseline_plddt:.2f}")

y = plddt_values - baseline_plddt  # Subtract baseline from target values

# Fit linear regression with fixed intercept
print("Fitting linear regression model with three-body features...")
reg = LinearRegression(fit_intercept=False)
reg.fit(X, y)  # Fit on the centered data

# Calculate predictions and R2 score
y_pred = reg.predict(X) + baseline_plddt  # Add baseline back for predictions
r2 = 1 - np.sum((plddt_values - y_pred)**2) / np.sum((plddt_values - np.mean(plddt_values))**2)

# Print the linear regression equation
print("\nLinear Regression Equation (Three-body Model):")
print("pLDDT = ", end="")
significant_features = 0
for i, coef in enumerate(reg.coef_):
    if abs(coef) > 0.01:  # Only print significant coefficients
        print(f"{coef:+.3f}*{feature_names[i]} ", end="")
        significant_features += 1
        if significant_features > 10:  # Limit output for readability
            print("... ", end="")
            break
print(f"+ {baseline_plddt:.2f}")  # Print baseline term
print(f"Number of significant features: {sum(1 for coef in reg.coef_ if abs(coef) > 0.01)}")

# Create hexbin plot
plt.figure(figsize=(12, 8))

# Create hexbin plot with colormap showing density
hexbin = plt.hexbin(plddt_values, y_pred, gridsize=30, cmap='viridis',
                   mincnt=1, bins='log')  # Use log scale for better color distribution
plt.colorbar(hexbin, label='log$_{10}$N [Data points]')

# Add diagonal line
plt.plot([plddt_values.min(), plddt_values.max()], 
         [plddt_values.min(), plddt_values.max()], 'r--', lw=2,
         label='Perfect prediction')

plt.xlabel('Actual pLDDT')
plt.ylabel('Predicted pLDDT')
plt.title(f'Linear Regression Results (Three-body Features)\nOriginal design: 10aa → Aligned length: {sequence_length}aa | Combined data from {len(combined_data)} files', pad=15)

# Add text with R2 value and data info
info_text = f'R² = {r2:.3f}\nN = {len(sequences)}\nSeq length = {sequence_length}\nTriplet features: {len(feature_names_triplets)}'
plt.text(0.05, 0.95, info_text,
         transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'),
         verticalalignment='top',
         fontsize=size-4)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/linear_regression_results_three_body.png',
            dpi=300, bbox_inches='tight')
plt.show()

def predict_plddt(sequence):
    """
    Predict pLDDT for a given sequence using both individual and three-body features.
    
    Args:
        sequence (str): An amino acid sequence of the same length as training data
        
    Returns:
        float: Predicted pLDDT value
    """
    if len(sequence) != sequence_length:
        raise ValueError(f"Sequence must be exactly {sequence_length} characters long")
    
    # Check if all characters are valid amino acids (including gaps)
    valid_aas = set(aa_list)
    if not all(aa in valid_aas for aa in sequence):
        raise ValueError(f"Sequence contains invalid characters. Valid characters are: {','.join(aa_list)}")
    
    # Convert sequence to one-hot encoding for individual positions (valid positions only)
    encoded_positions = []
    for i, pos in enumerate(valid_positions):
        char = sequence[pos]
        pos_encoded = position_encoders[i].transform([[char]])
        encoded_positions.append(pos_encoded)
    
    # Convert sequence to one-hot encoding for triplets (valid positions only)
    encoded_triplets = []
    for i in range(len(valid_positions) - 2):
        pos1 = valid_positions[i]
        pos2 = valid_positions[i + 1]
        pos3 = valid_positions[i + 2]
        triplet = sequence[pos1:pos3+1]
        triplet_encoded = triplet_encoders[i].transform([[triplet]])
        encoded_triplets.append(triplet_encoded)
    
    # Combine all features
    X_individual_new = np.hstack(encoded_positions) if encoded_positions else np.empty((1, 0))
    X_triplets_new = np.hstack(encoded_triplets) if encoded_triplets else np.empty((1, 0))
    X_new = np.hstack([X_individual_new, X_triplets_new]) if X_triplets_new.size > 0 else X_individual_new
    
    # Make prediction
    prediction = reg.predict(X_new)[0] + baseline_plddt
    
    return prediction

# Example usage with sequences from the data
if len(sequences) > 0:
    # Use some actual sequences from the data as examples
    test_indices = np.random.choice(len(sequences), min(3, len(sequences)), replace=False)
    test_sequences = [sequences[i] for i in test_indices]
    
    print("\nPredictions for sample sequences from alignment data (Three-body model):")
    for i, seq in enumerate(test_sequences):
        pred = predict_plddt(seq)
        actual = plddt_values[test_indices[i]]
        print(f"Sequence: {seq} -> Predicted: {pred:.2f}, Actual: {actual:.2f}, Error: {abs(pred-actual):.2f}")

# Create a summary of position-specific and triplet-specific amino acid effects
print(f"\nPosition-specific and triplet-specific amino acid effects on pLDDT:")
print(f"(Analysis limited to {len(valid_positions)} informative positions)")
coefficients = reg.coef_

# Individual position effects (valid positions only)
position_effects = {}
for i, (feature, coef) in enumerate(zip(feature_names_individual, coefficients[:len(feature_names_individual)])):
    pos_aa = feature.split('_')
    pos = pos_aa[0]
    aa = pos_aa[1]
    if pos not in position_effects:
        position_effects[pos] = []
    position_effects[pos].append((aa, coef))

# Print individual position effects (top effects only)
print("\nTop Individual Position Effects (valid positions only):")
for pos in sorted(position_effects.keys()):
    effects = sorted(position_effects[pos], key=lambda x: abs(x[1]), reverse=True)
    print(f"\n{pos} (top 5 effects):")
    for aa, effect in effects[:5]:
        if abs(effect) > 0.01:
            print(f"  {aa}: {effect:+.3f} pLDDT")

# Print top triplet effects (valid positions only)
print("\nTop Three-body (Triplet) Effects (valid positions only):")
triplet_coefficients = coefficients[len(feature_names_individual):]
triplet_effects_list = [(feature, coef) for feature, coef in zip(feature_names_triplets, triplet_coefficients)]
triplet_effects_sorted = sorted(triplet_effects_list, key=lambda x: abs(x[1]), reverse=True)

print(f"Top 15 triplet effects:")
for feature, coef in triplet_effects_sorted[:15]:  # Top 15 triplet effects
    if abs(coef) > 0.01:
        print(f"  {feature}: {coef:+.3f} pLDDT")

# Calculate and print the range of possible pLDDT values
y_pred_all = reg.predict(X) + baseline_plddt
min_pred = np.min(y_pred_all)
max_pred = np.max(y_pred_all)
min_actual = np.min(plddt_values)
max_actual = np.max(plddt_values)

print(f"\npLDDT ranges:")
print(f"Model predictions: [{min_pred:.2f} to {max_pred:.2f}]")
print(f"Actual observed: [{min_actual:.2f} to {max_actual:.2f}]")
print(f"Baseline (mean): {baseline_plddt:.2f}")

print(f"\nEffects relative to baseline ({baseline_plddt:.2f}):")
print(f"Prediction range: [{min_pred-baseline_plddt:.2f} to {max_pred-baseline_plddt:.2f}]")
print(f"Observed range: [{min_actual-baseline_plddt:.2f} to {max_actual-baseline_plddt:.2f}]")

# Print data source summary
print(f"\nData source summary:")
if 'source_file' in data.columns:
    file_summary = data['source_file'].value_counts()
    for file_name, count in file_summary.items():
        print(f"  {file_name}: {count} sequences")

# Print alignment processing summary
print(f"\nStructural alignment processing summary (Three-body model):")
print(f"Total alignment entries processed: {len(data)}")
print(f"Valid sequences extracted: {len(sequences)}")
print(f"Original design length: 10 amino acids")
print(f"Alignment length: {sequence_length} amino acids")
if sequence_length != 10:
    print(f"Length change due to structural alignment: {sequence_length - 10:+d} positions")
print(f"All sequences padded to uniform length: {sequence_length}")
print(f"Valid positions for modeling: {len(valid_positions)}")
print(f"Number of triplet features: {len(valid_positions) - 2}")
print(f"Total triplet combinations possible: {21**3} (21 characters including gaps)")
print(f"Triplet features actually created: {len(feature_names_triplets)}")
print(f"Model R²: {r2:.3f}")

# Additional analysis of triplet patterns
print(f"\nTriplet pattern analysis:")
if len(valid_positions) >= 3:
    # Analyze some actual triplets from the data
    sample_triplets = []
    for i in range(min(100, len(sequences))):  # Sample first 100 sequences
        seq = sequences[i]
        for j in range(len(valid_positions) - 2):
            pos1 = valid_positions[j]
            pos2 = valid_positions[j + 1]
            pos3 = valid_positions[j + 2]
            triplet = seq[pos1:pos3+1]
            sample_triplets.append(triplet)
    
    triplet_counts = Counter(sample_triplets)
    print(f"Total unique triplets observed in sample: {len(triplet_counts)}")
    print(f"Most common triplets in sample:")
    for triplet, count in triplet_counts.most_common(10):
        print(f"  '{triplet}': {count} times")

# Additional analysis of alignment effects
print(f"\nAlignment pattern analysis:")
leading_gap_counts = [len(seq) - len(seq.lstrip('-')) for seq in sequences]
trailing_gap_counts = [len(seq) - len(seq.rstrip('-')) for seq in sequences]
internal_gap_counts = [seq.count('-') - leading - trailing for seq, leading, trailing in zip(sequences, leading_gap_counts, trailing_gap_counts)]

print(f"Leading gaps: min={min(leading_gap_counts)}, max={max(leading_gap_counts)}, mean={np.mean(leading_gap_counts):.1f}")
print(f"Trailing gaps: min={min(trailing_gap_counts)}, max={max(trailing_gap_counts)}, mean={np.mean(trailing_gap_counts):.1f}")
print(f"Internal gaps: min={min(internal_gap_counts)}, max={max(internal_gap_counts)}, mean={np.mean(internal_gap_counts):.1f}")

print(f"\nThree-body feature advantages:")
print(f"- Captures local structural motifs (3 consecutive residues)")
print(f"- Models amino acid interactions beyond simple pairs")
print(f"- Can detect turn/loop preferences and secondary structure patterns")
print(f"- Accounts for cooperative effects in protein folding")

print(f"\nModel complexity comparison:")
print(f"- Individual features: {len(feature_names_individual)} ({21} AA types × {len(valid_positions)} positions)")
print(f"- Three-body features: {len(feature_names_triplets)} ({21**3} possible × {len(valid_positions)-2} triplet positions)")
print(f"- Total model features: {len(feature_names)}")
print(f"- Feature-to-sample ratio: {len(feature_names)}/{len(sequences)} = {len(feature_names)/len(sequences):.2f}")

if len(feature_names)/len(sequences) > 0.1:
    print(f"Warning: High feature-to-sample ratio may lead to overfitting")
    print(f"Consider regularization or feature selection for better generalization")

#%%