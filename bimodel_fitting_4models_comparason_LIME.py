import os
from Bio import PDB
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.SeqUtils import seq1
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.inspection import permutation_importance
import xgboost as xgb
import matplotlib.pyplot as plt
from lime import lime_tabular
import re

def extract_sequence_and_plddt(pdb_file):
    """Extract sequence and pLDDT scores from a PDB file."""
    parser = PDB.PDBParser()
    structure = parser.get_structure('protein', pdb_file)
    chain = structure[0]['B']
    
    sequence = ""
    sequence = ''.join([protein_letters_3to1.get(residue.resname, 'X')
                            for residue in chain
                            if residue.id[0] == ' '])  # Only standard amino acids

    plddt_scores = []
    for residue in chain:
        if PDB.is_aa(residue):
            try:
                plddt = residue['CA'].bfactor
                plddt_scores.append(plddt)
            except KeyError:
                continue
    return sequence, plddt_scores

def encode_sequence(sequence):
    aa_dict = {aa: i for i, aa in enumerate('ACDEFGHIKLMNPQRSTVWY')}
    return [aa_dict.get(aa, -1) for aa in sequence]

def decode_feature(feature):
    """Decode the feature to amino acid and position, handling LIME's output format."""
    match = re.match(r'(\d+)([<>=]+)([-\d.]+)', feature)
    if match:
        position, operator, value = match.groups()
        position = int(position)
        aa_list = 'ACDEFGHIKLMNPQRSTVWY'
        return f"Position {position + 1}: {operator}{value}"
    else:
        feature = feature.replace('x', '')  # Remove 'x' prefix
        if '_' in feature:
            position, aa_index = map(int, feature.split('_'))
        else:
            position = int(feature[:-1])
            aa_index = int(feature[-1])
        aa_list = 'ACDEFGHIKLMNPQRSTVWY'
        return f"Position {position + 1}: {aa_list[aa_index]}"

def decode_lime_feature(feature):
    """Decode LIME feature to a readable format."""
    match = re.match(r'(\d+)\s*([<>=]+)\s*([-\d.]+)', feature)
    if match:
        position, operator, value = match.groups()
        return f"Position {int(position) + 1} {operator} {value}"
    else:
        return feature  # Return as is if it doesn't match the expected format

def train_random_forest(X_train, y_train):
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    return rf_model

def train_xgboost(X_train, y_train):
    xgb_model = xgb.XGBRegressor(random_state=42)
    xgb_model.fit(X_train, y_train)
    return xgb_model

def train_neural_network(X_train, y_train):
    nn_model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    nn_model.fit(X_train, y_train)
    return nn_model

def train_gaussian_process(X_train, y_train):
    kernel = C(1.0, (1e-3, 1e3)) * RBF(10, (1e-2, 1e2))
    gp_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
    gp_model.fit(X_train, y_train)
    return gp_model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mse, r2

def plot_plddt_comparison(y_true, y_pred, title, filename):
    r2 = r2_score(y_true, y_pred)
    
    plt.figure(figsize=(10, 10))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Actual pLDDT')
    plt.ylabel('Predicted pLDDT')
    plt.title(f'{title}\nR-squared: {r2:.4f}')
    
    plt.text(0.05, 0.95, f'R-squared: {r2:.4f}', 
             transform=plt.gca().transAxes, 
             verticalalignment='top', 
             fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(filename, format='svg')
    plt.close()

def get_feature_importance(model, X, y, feature_names, model_name):
    if model_name == 'Random Forest':
        importance = model.feature_importances_
    elif model_name == 'XGBoost':
        importance = model.feature_importances_
    elif model_name in ['Neural Network', 'Gaussian Process']:
        # For neural network and Gaussian Process, we'll use permutation importance
        result = permutation_importance(model, X, y, n_repeats=10, random_state=42)
        importance = result.importances_mean
    else:
        raise ValueError(f"Unknown model type: {model_name}")
    
    importance_df = pd.DataFrame({'feature': feature_names, 'importance': importance})
    importance_df['decoded_feature'] = importance_df['feature'].apply(decode_feature)
    importance_df = importance_df.sort_values('importance', ascending=False).head(10)
    
    print(f"\nTop 10 Most Important Features ({model_name}):")
    for index, row in importance_df.iterrows():
        print(f"{row['decoded_feature']:<20} Importance: {row['importance']:.6f}")

def get_lime_explanation(model, X_train, X_test, feature_names, instance):
    explainer = lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['pLDDT'],
        mode='regression'
    )
    exp = explainer.explain_instance(instance, model.predict, num_features=10)
    return exp

def predict_plddt_with_lime(sequences, models, onehot, X_train):
    if isinstance(sequences, str):
        sequences = [sequences]
    
    sequences = [seq1(seq) if any(len(aa) == 3 for aa in seq.split()) else seq for seq in sequences]
    
    encoded_sequences = np.array([encode_sequence(seq) for seq in sequences])
    encoded_sequences = onehot.transform(encoded_sequences)
    
    feature_names = onehot.get_feature_names_out()
    
    predictions = {}
    lime_explanations = {}
    for name, model in models.items():
        preds = model.predict(encoded_sequences)
        predictions[name] = preds
        lime_explanations[name] = [get_lime_explanation(model, X_train, encoded_sequences, feature_names, instance) 
                                   for instance in encoded_sequences]
    
    return predictions, lime_explanations

# Load data from PDB files
pdb_directory = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001'
sequences = []
plddt_scores = []

for filename in os.listdir(pdb_directory):
    if filename.endswith('.pdb'):
        pdb_file = os.path.join(pdb_directory, filename)
        seq, plddt = extract_sequence_and_plddt(pdb_file)
        sequences.append(seq)
        plddt_scores.append(np.mean(plddt))  # Using mean pLDDT for the entire protein

# Create a DataFrame
df = pd.DataFrame({'sequence': sequences, 'plddt': plddt_scores})

# Encode sequences
X = np.array([encode_sequence(seq) for seq in df['sequence']])
y = df['plddt'].values

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and fit the OneHotEncoder
onehot = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_train_encoded = onehot.fit_transform(X_train)
X_test_encoded = onehot.transform(X_test)

# Train models
models = {
    'Random Forest': train_random_forest(X_train_encoded, y_train),
    'XGBoost': train_xgboost(X_train_encoded, y_train),
    'Neural Network': train_neural_network(X_train_encoded, y_train),
    'Gaussian Process': train_gaussian_process(X_train_encoded, y_train)
}

# Evaluate models and get feature importance
print("\nModel Performance and Feature Importance:")
feature_names = onehot.get_feature_names_out()
for name, model in models.items():
    mse, r2 = evaluate_model(model, X_test_encoded, y_test)
    print(f"{name}:")
    print(f"  Mean Squared Error: {mse:.4f}")
    print(f"  R-squared Score: {r2:.4f}")
    
    # Plot and save the comparisons
    output_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure'
    os.makedirs(output_dir, exist_ok=True)
    y_pred = model.predict(X_test_encoded)
    plot_plddt_comparison(y_test, y_pred, f'{name}: Test Set Predicted vs Actual pLDDT', 
                          os.path.join(output_dir, f'{name.lower().replace(" ", "_")}_test_plddt_comparison.svg'))
    
    # Get and print feature importance
    get_feature_importance(model, X_test_encoded, y_test, feature_names, name)

# Example usage with new sequences
new_sequences = ['DDFSKQLQQS', 'MDVGKLYQEA', 'GDVSKQYQAA', 'DDDYSKDDDD', 'AAAAAAAAAA', 'DDFLDDFLDD']

try:
    predicted_plddts, lime_explanations = predict_plddt_with_lime(new_sequences, models, onehot, X_train_encoded)
    for i, seq in enumerate(new_sequences):
        print(f"\nSequence: {seq}")
        for model_name, preds in predicted_plddts.items():
            print(f"  {model_name} Predicted pLDDT: {preds[i]:.2f}")
            print("  LIME Explanation:")
            exp = lime_explanations[model_name][i]
            for feature, importance in exp.as_list():
                print(f"    {decode_lime_feature(feature)}: {importance:.4f}")
        print("\n" + "-"*50)
except ValueError as e:
    print(f"Error: {e}")
