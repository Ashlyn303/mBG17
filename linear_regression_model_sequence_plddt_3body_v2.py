#%%
# Add interactive prediction loop (optional - comment out if running as script)
# Uncomment the following section if you want interactive predictions:

# while True:
#     print(f"\nEnter a {sequence_length}-character amino acid sequence (or 'q' to quit):")
#     sequence = input().strip().upper()
    
#     if sequence.lower() == 'q':
#         break
        
#     try:
#         pred = predict_plddt(sequence)
#         print(f"Predicted pLDDT: {pred:.2f}")
#     except ValueError as e:
#         print(f"Error: {e}")
#         print(f"Please ensure your sequence is exactly {sequence_length} characters long and contains only valid amino acids")#%%
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt
import matplotlib as mpl
import glob
import os

# Image settings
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

# Data paths - your specific CSV files
csv_files = [
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0_SeqAlign/all_files/mBG17_BB1_LIB1_seqalign_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/all_files/mBG17_BB1_LIB1_mmalign_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
]

# Output directory
output_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/'

# Load and combine data from multiple CSV files
combined_data = []
file_info = []

print("Loading CSV files...")
for file_path in csv_files:
    try:
        df = pd.read_csv(file_path)
        print(f"Loaded {os.path.basename(file_path)}: {len(df)} rows")
        
        # Check if required columns exist
        if 'sequence' not in df.columns:
            print(f"Warning: 'sequence' column not found in {os.path.basename(file_path)}")
            print(f"Available columns: {list(df.columns)}")
            continue
        if 'pLDDT' not in df.columns:
            print(f"Warning: 'pLDDT' column not found in {os.path.basename(file_path)}")
            print(f"Available columns: {list(df.columns)}")
            continue
        
        # Add source file information
        df['source_file'] = os.path.basename(file_path)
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

# Extract sequences and pLDDT values
sequences = data['sequence'].values
plddt_values = data['pLDDT'].values

# Remove any rows with missing data
valid_indices = ~(pd.isna(sequences) | pd.isna(plddt_values))
sequences = sequences[valid_indices]
plddt_values = plddt_values[valid_indices]

print(f"\nAfter removing missing data: {len(sequences)} rows")

# Check sequence length consistency
seq_lengths = [len(seq) for seq in sequences if isinstance(seq, str)]
if not seq_lengths:
    raise ValueError("No valid sequences found")

sequence_length = seq_lengths[0]
if not all(len(seq) == sequence_length for seq in sequences if isinstance(seq, str)):
    print("Warning: Sequences have different lengths")
    # Filter to keep only sequences of the most common length
    from collections import Counter
    length_counts = Counter(seq_lengths)
    most_common_length = length_counts.most_common(1)[0][0]
    valid_seq_indices = [i for i, seq in enumerate(sequences) 
                        if isinstance(seq, str) and len(seq) == most_common_length]
    sequences = sequences[valid_seq_indices]
    plddt_values = plddt_values[valid_seq_indices]
    sequence_length = most_common_length
    print(f"Filtered to {len(sequences)} sequences of length {sequence_length}")

print(f"Working with sequences of length: {sequence_length}")

# One-hot encode sequences
aa_list = list('ACDEFGHIKLMNPQRSTVWY')
# Create and store encoders for each position, pair and triplet
position_encoders = []
pair_encoders = []
triplet_encoders = []

# Convert sequences to numeric features for individual positions
seq_chars = [[seq[i] for seq in sequences] for i in range(sequence_length)]
encoded_positions = []
for pos_chars in seq_chars:
    pos_encoder = OneHotEncoder(sparse_output=False)
    encoded = pos_encoder.fit_transform([[char] for char in pos_chars])
    encoded_positions.append(encoded)
    position_encoders.append(pos_encoder)

# Convert sequences to numeric features for consecutive position pairs
seq_pairs = [[seq[i:i+2] for seq in sequences] for i in range(sequence_length-1)]
encoded_pairs = []
for pair_chars in seq_pairs:
    pair_encoder = OneHotEncoder(sparse_output=False)
    encoded = pair_encoder.fit_transform([[chars] for chars in pair_chars])
    encoded_pairs.append(encoded)
    pair_encoders.append(pair_encoder)

# Convert sequences to numeric features for consecutive position triplets
seq_triplets = [[seq[i:i+3] for seq in sequences] for i in range(sequence_length-2)]
encoded_triplets = []
for triplet_chars in seq_triplets:
    triplet_encoder = OneHotEncoder(sparse_output=False)
    encoded = triplet_encoder.fit_transform([[chars] for chars in triplet_chars])
    encoded_triplets.append(encoded)
    triplet_encoders.append(triplet_encoder)

# Combine all features horizontally (individual positions, pairs and triplets)
X_individual = np.hstack(encoded_positions)
X_pairs = np.hstack(encoded_pairs)
X_triplets = np.hstack(encoded_triplets)
X = np.hstack([X_individual, X_pairs, X_triplets])

# Create feature names for individual positions, pairs and triplets
feature_names_individual = [f'pos{i+1}_{aa}' for i in range(sequence_length) for aa in aa_list]
feature_names_pairs = [f'pos{i+1}{i+2}_{aa1}{aa2}' for i in range(sequence_length-1) 
                      for aa1 in aa_list for aa2 in aa_list]
feature_names_triplets = [f'pos{i+1}{i+2}{i+3}_{aa1}{aa2}{aa3}' for i in range(sequence_length-2)
                         for aa1 in aa_list for aa2 in aa_list for aa3 in aa_list]
feature_names = feature_names_individual + feature_names_pairs + feature_names_triplets

# Calculate baseline (mean pLDDT)
baseline_plddt = np.mean(plddt_values)
print(f"Baseline pLDDT (mean): {baseline_plddt:.2f}")

y = plddt_values - baseline_plddt  # Subtract baseline from target values

# Fit linear regression with fixed intercept
reg = LinearRegression(fit_intercept=False)
reg.fit(X, y)  # Fit on the centered data

# Calculate predictions and R2 score
y_pred = reg.predict(X) + baseline_plddt  # Add baseline back for predictions
r2 = 1 - np.sum((plddt_values - y_pred)**2) / np.sum((plddt_values - np.mean(plddt_values))**2)

# Print the linear regression equation
print("\nLinear Regression Equation:")
print("pLDDT = ", end="")
significant_features = 0
for i, coef in enumerate(reg.coef_):
    if abs(coef) > 0.01:  # Only print significant coefficients
        print(f"{coef:+.3f}*{feature_names[i]} ", end="")
        significant_features += 1
print(f"+ {baseline_plddt:.2f}")  # Print baseline term
print(f"Number of significant features: {significant_features}")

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
plt.title(f'Linear Regression Results (Individual + Pair + Triplet Features)\nCombined data from {len(combined_data)} files', pad=15)

# Add text with R2 value and data info
info_text = f'R² = {r2:.3f}\nN = {len(sequences)}\nSeq length = {sequence_length}'
plt.text(0.05, 0.95, info_text,
         transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'),
         verticalalignment='top',
         fontsize=size-2)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/linear_regression_results_combined_data_with_triplets.png',
            dpi=300, bbox_inches='tight')
plt.show()

def predict_plddt(sequence):
    """
    Predict pLDDT for a given sequence using individual, pair and triplet features.
    
    Args:
        sequence (str): An amino acid sequence of the same length as training data
        
    Returns:
        float: Predicted pLDDT value
    """
    if len(sequence) != sequence_length:
        raise ValueError(f"Sequence must be exactly {sequence_length} characters long")
    
    # Check if all characters are valid amino acids
    valid_aas = set(aa_list)
    if not all(aa in valid_aas for aa in sequence):
        raise ValueError(f"Sequence contains invalid amino acids. Valid amino acids are: {','.join(aa_list)}")
    
    # Convert sequence to one-hot encoding for individual positions
    seq_chars = [[sequence[i]] for i in range(sequence_length)]
    encoded_positions = []
    for i, pos_chars in enumerate(seq_chars):
        pos_encoded = position_encoders[i].transform([[char] for char in pos_chars])
        encoded_positions.append(pos_encoded)
    
    # Convert sequence to one-hot encoding for consecutive pairs
    seq_pairs = [[sequence[i:i+2]] for i in range(sequence_length-1)]
    encoded_pairs = []
    for i, pair in enumerate(seq_pairs):
        pair_encoded = pair_encoders[i].transform([[pair[0]]])
        encoded_pairs.append(pair_encoded)
    
    # Convert sequence to one-hot encoding for consecutive triplets
    seq_triplets = [[sequence[i:i+3]] for i in range(sequence_length-2)]
    encoded_triplets = []
    for i, triplet in enumerate(seq_triplets):
        triplet_encoded = triplet_encoders[i].transform([[triplet[0]]])
        encoded_triplets.append(triplet_encoded)
    
    # Combine all features
    X_individual_new = np.hstack(encoded_positions)
    X_pairs_new = np.hstack(encoded_pairs)
    X_triplets_new = np.hstack(encoded_triplets)
    X_new = np.hstack([X_individual_new, X_pairs_new, X_triplets_new])
    
    # Make prediction
    prediction = reg.predict(X_new)[0] + baseline_plddt
    
    return prediction

# Example usage with sequences from the data
if len(sequences) > 0:
    # Use some actual sequences from the data as examples
    test_indices = np.random.choice(len(sequences), min(3, len(sequences)), replace=False)
    test_sequences = [sequences[i] for i in test_indices]
    
    print("\nPredictions for sample sequences from data:")
    for i, seq in enumerate(test_sequences):
        pred = predict_plddt(seq)
        actual = plddt_values[test_indices[i]]
        print(f"Sequence: {seq} -> Predicted: {pred:.2f}, Actual: {actual:.2f}, Error: {abs(pred-actual):.2f}")

# Create a summary of position-specific, pair-specific and triplet-specific amino acid effects
print(f"\nPosition-specific, pair-specific and triplet-specific amino acid effects on pLDDT:")
coefficients = reg.coef_

# Individual position effects
position_effects = {}
for i, (feature, coef) in enumerate(zip(feature_names_individual, coefficients[:len(feature_names_individual)])):
    pos, aa = feature.split('_')
    if pos not in position_effects:
        position_effects[pos] = []
    position_effects[pos].append((aa, coef))

# Print individual position effects (top effects only)
print("\nIndividual Position Effects:")
for pos in sorted(position_effects.keys()):
    effects = sorted(position_effects[pos], key=lambda x: abs(x[1]), reverse=True)
    mean_effect = np.mean([effect for _, effect in effects])
    print(f"\n{pos} (top 5 effects):")
    for aa, effect in effects[:5]:
        if abs(effect) > 0.01:
            relative_effect = effect - mean_effect
            print(f"  {aa}: {effect:+.3f} pLDDT (relative: {relative_effect:+.3f})")

# Pair effects
print("\nTop Consecutive Pair Effects:")
pair_coefficients = coefficients[len(feature_names_individual):len(feature_names_individual)+len(feature_names_pairs)]
pair_effects_list = [(feature, coef) for feature, coef in zip(feature_names_pairs, pair_coefficients)]
pair_effects_sorted = sorted(pair_effects_list, key=lambda x: abs(x[1]), reverse=True)

for feature, coef in pair_effects_sorted[:10]:  # Top 10 pair effects
    if abs(coef) > 0.01:
        print(f"  {feature}: {coef:+.3f} pLDDT")

# Triplet effects
print("\nTop Consecutive Triplet Effects:")
triplet_coefficients = coefficients[len(feature_names_individual)+len(feature_names_pairs):]
triplet_effects_list = [(feature, coef) for feature, coef in zip(feature_names_triplets, triplet_coefficients)]
triplet_effects_sorted = sorted(triplet_effects_list, key=lambda x: abs(x[1]), reverse=True)

for feature, coef in triplet_effects_sorted[:10]:  # Top 10 triplet effects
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

#%%