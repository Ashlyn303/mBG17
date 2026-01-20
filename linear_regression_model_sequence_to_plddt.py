#%%
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt
import matplotlib as mpl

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

# Load data from CSV
data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_old/out.mBG17_comb_library_LIB1_001_figure/LIB0_LIB1_LIB2_sequence_plddt_results.csv'
output_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/tem_folder_test_linear_regression'

data = pd.read_csv(data_path)
sequences = data['chain_b_sequence'].values
plddt_values = data['mean_plddt'].values

# One-hot encode sequences
aa_list = list('ACDEFGHIKLMNPQRSTVWY')
# Create and store encoders for each position, pair, triplet, quadruplet, quintuplet and sextuplet
position_encoders = []
pair_encoders = []
triplet_encoders = []
quadruplet_encoders = []
quintuplet_encoders = []
sextuplet_encoders = []

# Convert sequences to numeric features for individual positions
seq_chars = [[seq[i] for seq in sequences] for i in range(len(sequences[0]))]
encoded_positions = []
for pos_chars in seq_chars:
    pos_encoder = OneHotEncoder(sparse_output=False)
    encoded = pos_encoder.fit_transform([[char] for char in pos_chars])
    encoded_positions.append(encoded)
    position_encoders.append(pos_encoder)

# Convert sequences to numeric features for consecutive position pairs
seq_pairs = [[seq[i:i+2] for seq in sequences] for i in range(len(sequences[0])-1)]
encoded_pairs = []
for pair_chars in seq_pairs:
    pair_encoder = OneHotEncoder(sparse_output=False)
    encoded = pair_encoder.fit_transform([[chars] for chars in pair_chars])
    encoded_pairs.append(encoded)
    pair_encoders.append(pair_encoder)

# Convert sequences to numeric features for consecutive position triplets
seq_triplets = [[seq[i:i+3] for seq in sequences] for i in range(len(sequences[0])-2)]
encoded_triplets = []
for triplet_chars in seq_triplets:
    triplet_encoder = OneHotEncoder(sparse_output=False)
    encoded = triplet_encoder.fit_transform([[chars] for chars in triplet_chars])
    encoded_triplets.append(encoded)
    triplet_encoders.append(triplet_encoder)

# Convert sequences to numeric features for consecutive position quadruplets
seq_quadruplets = [[seq[i:i+4] for seq in sequences] for i in range(len(sequences[0])-3)]
encoded_quadruplets = []
for quadruplet_chars in seq_quadruplets:
    quadruplet_encoder = OneHotEncoder(sparse_output=False)
    encoded = quadruplet_encoder.fit_transform([[chars] for chars in quadruplet_chars])
    encoded_quadruplets.append(encoded)
    quadruplet_encoders.append(quadruplet_encoder)

# Convert sequences to numeric features for consecutive position quintuplets
seq_quintuplets = [[seq[i:i+5] for seq in sequences] for i in range(len(sequences[0])-4)]
encoded_quintuplets = []
for quintuplet_chars in seq_quintuplets:
    quintuplet_encoder = OneHotEncoder(sparse_output=False)
    encoded = quintuplet_encoder.fit_transform([[chars] for chars in quintuplet_chars])
    encoded_quintuplets.append(encoded)
    quintuplet_encoders.append(quintuplet_encoder)

# Convert sequences to numeric features for consecutive position sextuplets
seq_sextuplets = [[seq[i:i+6] for seq in sequences] for i in range(len(sequences[0])-5)]
encoded_sextuplets = []
for sextuplet_chars in seq_sextuplets:
    sextuplet_encoder = OneHotEncoder(sparse_output=False)
    encoded = sextuplet_encoder.fit_transform([[chars] for chars in sextuplet_chars])
    encoded_sextuplets.append(encoded)
    sextuplet_encoders.append(sextuplet_encoder)

# Combine all features horizontally
X_individual = np.hstack(encoded_positions)
X_pairs = np.hstack(encoded_pairs)
X_triplets = np.hstack(encoded_triplets)
X_quadruplets = np.hstack(encoded_quadruplets)
X_quintuplets = np.hstack(encoded_quintuplets)
X_sextuplets = np.hstack(encoded_sextuplets)
X = np.hstack([X_individual, X_pairs, X_triplets, X_quadruplets, X_quintuplets, X_sextuplets])

# Create feature names
feature_names_individual = [f'pos{i+1}_{aa}' for i in range(10) for aa in aa_list]
feature_names_pairs = [f'pos{i+1}{i+2}_{aa1}{aa2}' for i in range(9) 
                      for aa1 in aa_list for aa2 in aa_list]
feature_names_triplets = [f'pos{i+1}{i+2}{i+3}_{aa1}{aa2}{aa3}' for i in range(8)
                         for aa1 in aa_list for aa2 in aa_list for aa3 in aa_list]
feature_names_quadruplets = [f'pos{i+1}{i+2}{i+3}{i+4}_{aa1}{aa2}{aa3}{aa4}' for i in range(7)
                            for aa1 in aa_list for aa2 in aa_list for aa3 in aa_list for aa4 in aa_list]
feature_names_quintuplets = [f'pos{i+1}{i+2}{i+3}{i+4}{i+5}_{aa1}{aa2}{aa3}{aa4}{aa5}' for i in range(6)
                            for aa1 in aa_list for aa2 in aa_list for aa3 in aa_list for aa4 in aa_list for aa5 in aa_list]
feature_names_sextuplets = [f'pos{i+1}{i+2}{i+3}{i+4}{i+5}{i+6}_{aa1}{aa2}{aa3}{aa4}{aa5}{aa6}' for i in range(5)
                           for aa1 in aa_list for aa2 in aa_list for aa3 in aa_list for aa4 in aa_list for aa5 in aa_list for aa6 in aa_list]
feature_names = feature_names_individual + feature_names_pairs + feature_names_triplets + feature_names_quadruplets + feature_names_quintuplets + feature_names_sextuplets

y = plddt_values - 77.84  # Subtract baseline from target values

# Fit linear regression with fixed intercept
reg = LinearRegression(fit_intercept=False)
reg.fit(X, y)  # Fit on the centered data

# Calculate predictions and R2 score
y_pred = reg.predict(X) + 77.84  # Add baseline back for predictions
r2 = 1 - np.sum((plddt_values - y_pred)**2) / np.sum((plddt_values - np.mean(plddt_values))**2)

# Print the linear regression equation
print("\nLinear Regression Equation:")
print("pLDDT = ", end="")
for i, coef in enumerate(reg.coef_):
    if abs(coef) > 0.01:  # Only print significant coefficients
        print(f"{coef:+.3f}*{feature_names[i]} ", end="")
print(f"+ 77.84")  # Print baseline term

# Create hexbin plot
plt.figure(figsize=(10, 6))

# Create hexbin plot with colormap showing density
hexbin = plt.hexbin(y+77.84, y_pred, gridsize=30, cmap='viridis',
                   mincnt=1, bins='log')  # Use log scale for better color distribution
plt.colorbar(hexbin, label='log$_{10}$N [Data points]')

# Add diagonal line
plt.plot([y.min()+77.84, y.max()+77.84], [y.min()+77.84, y.max()+77.84], 'r--', lw=2,
         label='Perfect prediction')

plt.xlabel('Actual pLDDT')
plt.ylabel('Predicted pLDDT')
plt.title('Linear Regression Results (Individual + Pair + Triplet + Quadruplet + Quintuplet + Sextuplet Features)', pad=15)

# Add text with R2 value
plt.text(0.05, 0.95, f'R² = {r2:.3f}',
         transform=plt.gca().transAxes,
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'),
         verticalalignment='top',
         fontsize=size)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/linear_regression_results_with_pairs_triplets_quadruplets_quintuplets_sextuplets.png',
            dpi=300, bbox_inches='tight')

def predict_plddt(sequence):
    """
    Predict pLDDT for a given sequence using individual, pair, triplet, quadruplet, quintuplet and sextuplet features.
    
    Args:
        sequence (str): A 10-character amino acid sequence
        
    Returns:
        float: Predicted pLDDT value
    """
    if len(sequence) != 10:
        raise ValueError("Sequence must be exactly 10 characters long")
    
    # Check if all characters are valid amino acids
    valid_aas = set(aa_list)
    if not all(aa in valid_aas for aa in sequence):
        raise ValueError(f"Sequence contains invalid amino acids. Valid amino acids are: {','.join(aa_list)}")
    
    # Convert sequence to one-hot encoding for individual positions
    seq_chars = [[sequence[i]] for i in range(10)]
    encoded_positions = []
    for i, pos_chars in enumerate(seq_chars):
        pos_encoded = position_encoders[i].transform([[char] for char in pos_chars])
        encoded_positions.append(pos_encoded)
    
    # Convert sequence to one-hot encoding for consecutive pairs
    seq_pairs = [[sequence[i:i+2]] for i in range(9)]
    encoded_pairs = []
    for i, pair in enumerate(seq_pairs):
        pair_encoded = pair_encoders[i].transform([[pair[0]]])
        encoded_pairs.append(pair_encoded)
    
    # Convert sequence to one-hot encoding for consecutive triplets
    seq_triplets = [[sequence[i:i+3]] for i in range(8)]
    encoded_triplets = []
    for i, triplet in enumerate(seq_triplets):
        triplet_encoded = triplet_encoders[i].transform([[triplet[0]]])
        encoded_triplets.append(triplet_encoded)
    
    # Convert sequence to one-hot encoding for consecutive quadruplets
    seq_quadruplets = [[sequence[i:i+4]] for i in range(7)]
    encoded_quadruplets = []
    for i, quadruplet in enumerate(seq_quadruplets):
        quadruplet_encoded = quadruplet_encoders[i].transform([[quadruplet[0]]])
        encoded_quadruplets.append(quadruplet_encoded)

    # Convert sequence to one-hot encoding for consecutive quintuplets
    seq_quintuplets = [[sequence[i:i+5]] for i in range(6)]
    encoded_quintuplets = []
    for i, quintuplet in enumerate(seq_quintuplets):
        quintuplet_encoded = quintuplet_encoders[i].transform([[quintuplet[0]]])
        encoded_quintuplets.append(quintuplet_encoded)

    # Convert sequence to one-hot encoding for consecutive sextuplets
    seq_sextuplets = [[sequence[i:i+6]] for i in range(5)]
    encoded_sextuplets = []
    for i, sextuplet in enumerate(seq_sextuplets):
        sextuplet_encoded = sextuplet_encoders[i].transform([[sextuplet[0]]])
        encoded_sextuplets.append(sextuplet_encoded)
    
    # Combine all features
    X_individual_new = np.hstack(encoded_positions)
    X_pairs_new = np.hstack(encoded_pairs)
    X_triplets_new = np.hstack(encoded_triplets)
    X_quadruplets_new = np.hstack(encoded_quadruplets)
    X_quintuplets_new = np.hstack(encoded_quintuplets)
    X_sextuplets_new = np.hstack(encoded_sextuplets)
    X_new = np.hstack([X_individual_new, X_pairs_new, X_triplets_new, X_quadruplets_new, X_quintuplets_new, X_sextuplets_new])
    
    # Make prediction
    prediction = reg.predict(X_new)[0] + 77.84
    
    return prediction

# Example usage:
test_sequences = [
    "DDFSKQLQQS",  # Example sequence 1
    "MDVGKLYQEA",  # Example sequence 2
    "SDPGKQYQNS"   # Example sequence 3
]

print("\nPredictions for test sequences:")
for seq in test_sequences:
    pred = predict_plddt(seq)
    print(f"Sequence: {seq} -> Predicted pLDDT: {pred:.2f}")

# Interactive prediction
while True:
    print("\nEnter a 10-character amino acid sequence (or 'q' to quit):")
    sequence = input().strip().upper()
    
    if sequence.lower() == 'q':
        break
        
    try:
        pred = predict_plddt(sequence)
        print(f"Predicted pLDDT: {pred:.2f}")
    except ValueError as e:
        print(f"Error: {e}")
        print("Please ensure your sequence is exactly 10 characters long and contains only valid amino acids")

# Create a summary of position-specific and pair-specific amino acid effects
print("\nPosition-specific, pair-specific, triplet-specific, quadruplet-specific, quintuplet-specific and sextuplet-specific amino acid effects on pLDDT:")
coefficients = reg.coef_

# Individual position effects
position_effects = {}
for i, (feature, coef) in enumerate(zip(feature_names_individual, coefficients[:len(feature_names_individual)])):
    pos, aa = feature.split('_')
    if pos not in position_effects:
        position_effects[pos] = []
    position_effects[pos].append((aa, coef))

# Print individual position effects
print("\nIndividual Position Effects:")
for pos in sorted(position_effects.keys()):
    print(f"\n{pos} effects:")
    effects = sorted(position_effects[pos], key=lambda x: abs(x[1]), reverse=True)
    mean_effect = np.mean([effect for _, effect in effects])
    for aa, effect in effects:
        if abs(effect) > 0.01:
            relative_effect = effect - mean_effect
            print(f"  {aa}: {effect:+.3f} pLDDT (relative: {relative_effect:+.3f})")

# Pair effects
print("\nConsecutive Pair Effects:")
pair_effects = {}
pair_coefficients = coefficients[len(feature_names_individual):len(feature_names_individual)+len(feature_names_pairs)]
for i, (feature, coef) in enumerate(zip(feature_names_pairs, pair_coefficients)):
    if abs(coef) > 0.01:  # Only show significant effects
        print(f"{feature}: {coef:+.3f} pLDDT")

# Triplet effects
print("\nConsecutive Triplet Effects:")
triplet_effects = {}
triplet_coefficients = coefficients[len(feature_names_individual)+len(feature_names_pairs):len(feature_names_individual)+len(feature_names_pairs)+len(feature_names_triplets)]
for i, (feature, coef) in enumerate(zip(feature_names_triplets, triplet_coefficients)):
    if abs(coef) > 0.01:  # Only show significant effects
        print(f"{feature}: {coef:+.3f} pLDDT")

# Quadruplet effects
print("\nConsecutive Quadruplet Effects:")
quadruplet_effects = {}
quadruplet_coefficients = coefficients[len(feature_names_individual)+len(feature_names_pairs)+len(feature_names_triplets):len(feature_names_individual)+len(feature_names_pairs)+len(feature_names_triplets)+len(feature_names_quadruplets)]
for i, (feature, coef) in enumerate(zip(feature_names_quadruplets, quadruplet_coefficients)):
    if abs(coef) > 0.01:  # Only show significant effects
        print(f"{feature}: {coef:+.3f} pLDDT")

# Quintuplet effects
print("\nConsecutive Quintuplet Effects:")
quintuplet_effects = {}
quintuplet_coefficients = coefficients[len(feature_names_individual)+len(feature_names_pairs)+len(feature_names_triplets)+len(feature_names_quadruplets):len(feature_names_individual)+len(feature_names_pairs)+len(feature_names_triplets)+len(feature_names_quadruplets)+len(feature_names_quintuplets)]
for i, (feature, coef) in enumerate(zip(feature_names_quintuplets, quintuplet_coefficients)):
    if abs(coef) > 0.01:  # Only show significant effects
        print(f"{feature}: {coef:+.3f} pLDDT")

# Sextuplet effects
print("\nConsecutive Sextuplet Effects:")
sextuplet_effects = {}
sextuplet_coefficients = coefficients[len(feature_names_individual)+len(feature_names_pairs)+len(feature_names_triplets)+len(feature_names_quadruplets)+len(feature_names_quintuplets):]
for i, (feature, coef) in enumerate(zip(feature_names_sextuplets, sextuplet_coefficients)):
    if abs(coef) > 0.01:  # Only show significant effects
        print(f"{feature}: {coef:+.3f} pLDDT")

# Calculate and print the range of possible pLDDT values
y_pred_all = reg.predict(X) + 77.84
min_pred = np.min(y_pred_all)
max_pred = np.max(y_pred_all)
min_actual = np.min(plddt_values)
max_actual = np.max(plddt_values)

print(f"\npLDDT ranges:")
print(f"Model predictions: [{min_pred:.2f} to {max_pred:.2f}]")
print(f"Actual observed: [{min_actual:.2f} to {max_actual:.2f}]")

print(f"\nEffects relative to baseline (77.84):")
print(f"Prediction range: [{min_pred-77.84:.2f} to {max_pred-77.84:.2f}]")
print(f"Observed range: [{min_actual-77.84:.2f} to {max_actual-77.84:.2f}]")
#%%