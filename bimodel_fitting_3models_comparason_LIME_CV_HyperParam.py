import os
from Bio import PDB
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.SeqUtils import seq1
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.neural_network import MLPRegressor
from sklearn.inspection import permutation_importance
import xgboost as xgb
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
    """Decode LIME feature to a readable format with actual amino acid."""
    match = re.match(r'x(\d+)_(\d+)\s*([<>=]+)\s*([-\d.]+)', feature)
    if match:
        position, aa_index, operator, value = match.groups()
        position = int(position) + 1  # Adding 1 to make it 1-indexed
        aa_list = 'ACDEFGHIKLMNPQRSTVWY'
        aa = aa_list[int(aa_index)]
        return f"Position {position}: {aa} {operator} {value}"
    else:
        return feature  # Return as is if it doesn't match the expected format

def train_and_evaluate_with_cv(X, y, model_class, model_name, param_grid, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Perform GridSearchCV
    grid_search = GridSearchCV(model_class(), param_grid, cv=kf, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X, y)
    
    print(f"\n{model_name} Best Hyperparameters:")
    print(grid_search.best_params_)
    
    best_model = grid_search.best_estimator_
    
    # Cross-validation on training set with best model
    print(f"\n{model_name} Cross-Validation Results on Training Set:")
    cv_mse_scores = -cross_val_score(best_model, X, y, cv=kf, scoring='neg_mean_squared_error')
    cv_r2_scores = cross_val_score(best_model, X, y, cv=kf, scoring='r2')
    
    print(f"  Mean CV MSE: {np.mean(cv_mse_scores):.4f} (+/- {np.std(cv_mse_scores) * 2:.4f})")
    print(f"  Mean CV R-squared: {np.mean(cv_r2_scores):.4f} (+/- {np.std(cv_r2_scores) * 2:.4f})")
    
    # Train on full dataset and evaluate
    best_model.fit(X, y)
    y_pred = best_model.predict(X)
    train_mse = mean_squared_error(y, y_pred)
    train_r2 = r2_score(y, y_pred)
    
    print(f"\n{model_name} Full Training Set Performance:")
    print(f"  Training MSE: {train_mse:.4f}")
    print(f"  Training R-squared: {train_r2:.4f}")
    
    return best_model, cv_mse_scores, cv_r2_scores, train_mse, train_r2

def get_feature_importance(model, X, y, feature_names, model_name):
    if model_name in ['Random Forest', 'XGBoost']:
        importance = model.feature_importances_
    elif model_name == 'Neural Network':
        # For neural network, we'll use permutation importance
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

# Initialize and fit the OneHotEncoder
onehot = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_encoded = onehot.fit_transform(X)

# Define parameter grids for each model
param_grids = {
    'Random Forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    },
    'XGBoost': {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1, 0.3]
    },
    'Neural Network': {
        'hidden_layer_sizes': [(50,), (100,), (50, 50)],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate_init': [0.001, 0.01, 0.1]
    }
}

# Train models with cross-validation and hyperparameter tuning
models = {}
cv_results = {}
train_results = {}

for name, model_class in [('Random Forest', RandomForestRegressor), 
                          ('XGBoost', xgb.XGBRegressor), 
                          ('Neural Network', MLPRegressor)]:
    models[name], cv_mse_scores, cv_r2_scores, train_mse, train_r2 = train_and_evaluate_with_cv(
        X_encoded, y, model_class, name, param_grids[name]
    )
    cv_results[name] = {'MSE': cv_mse_scores, 'R2': cv_r2_scores}
    train_results[name] = {'MSE': train_mse, 'R2': train_r2}

# Get feature importance
feature_names = onehot.get_feature_names_out()
for name, model in models.items():
    print(f"\nFeature Importance for {name}:")
    get_feature_importance(model, X_encoded, y, feature_names, name)

# Example usage with new sequences
new_sequences = ['DDFSKQLQQS', 'MDVGKLYQEA', 'GDVSKQYQAA', 'DDDYSKDDDD', 'AAAAAAAAAA', 'DDFLDDFLDD']

try:
    predicted_plddts, lime_explanations = predict_plddt_with_lime(new_sequences, models, onehot, X_encoded)
    for i, seq in enumerate(new_sequences):
        print(f"\nSequence: {seq}")
        for model_name, preds in predicted_plddts.items():
            print(f"  {model_name} Predicted pLDDT: {preds[i]:.2f}")
            print(f"  LIME Explanation for {model_name}:")
            exp = lime_explanations[model_name][i]
            for feature, importance in sorted(exp.as_list(), key=lambda x: abs(x[1]), reverse=True):
                decoded_feature = decode_lime_feature(feature)
                print(f"    {decoded_feature:<20} Importance: {importance:.6f}")
        print("\n" + "-"*50)
except ValueError as e:
    print(f"Error: {e}")
