import os
from Bio import PDB
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.SeqUtils import seq1
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.neural_network import MLPRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from lime import lime_tabular
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
    """Encode amino acid sequence to numerical format."""
    # Removed 'C' from amino acid dictionary
    aa_dict = {aa: i for i, aa in enumerate('ADEFGHIKLMNPQRSTVWY')}
    return [aa_dict.get(aa, -1) for aa in sequence]

class BoundedRegressor:
    """Wrapper class for regressors to ensure predictions are bounded between 0 and 100."""
    def __init__(self, base_regressor):
        self.base_regressor = base_regressor
        self.is_fitted_ = False
    
    def fit(self, X, y):
        self.base_regressor.fit(X, y)
        self.is_fitted_ = True
        return self
    
    def predict(self, X):
        predictions = self.base_regressor.predict(X)
        return np.clip(predictions, 0, 100)

    def get_base_model(self):
        """Return the base model for feature importance and partial dependence plots."""
        return self.base_regressor
    
    def __getattr__(self, attr):
        if attr != 'is_fitted_':
            return getattr(self.base_regressor, attr)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'")

def create_density_plot(actual, predicted, title, ax):
    """Create a density scatter plot with hexbin."""
    # Create hexbin plot
    hexbin = ax.hexbin(actual, predicted, 
                      gridsize=30,  # Adjust this value to change the resolution
                      cmap='viridis',  # You can change the colormap as needed
                      mincnt=1,  # Minimum number of points in a hex
                      bins='log')  # Use log scale for better visualization
    
    # Add colorbar
    plt.colorbar(hexbin, ax=ax, label='log10(N)')
    
    # Add diagonal line for perfect predictions
    lims = [
        np.min([ax.get_xlim(), ax.get_ylim()]),
        np.max([ax.get_xlim(), ax.get_ylim()])
    ]
    ax.plot(lims, lims, 'r--', alpha=0.75, zorder=2)
    
    # Set equal aspect ratio and common limits
    ax.set_aspect('equal')
    ax.set_xlim(20, 100)  # Adjust these limits based on your pLDDT range
    ax.set_ylim(20, 100)  # Adjust these limits based on your pLDDT range
    
    # Customize plot
    ax.set_xlabel('Actual pLDDT')
    ax.set_ylabel('Predicted pLDDT')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    return hexbin

def optimize_hyperparameters(X_train, y_train, model_name, output_path):
    """
    Perform hyperparameter optimization using GridSearchCV and save results.
    """
    print(f"\nOptimizing hyperparameters for {model_name}...")
    
    # Define parameter grids for each model
    if model_name == 'Random Forest':
        model = RandomForestRegressor(random_state=42)
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['auto', 'sqrt']
        }
    
    elif model_name == 'XGBoost':
        model = xgb.XGBRegressor(random_state=42)
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'min_child_weight': [1, 3, 5]
        }
    
    elif model_name == 'Neural Network':
        model = MLPRegressor(random_state=42, max_iter=1000)
        param_grid = {
            'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate_init': [0.001, 0.01],
            'batch_size': ['auto', 32, 64]
        }
    
    # Perform grid search with cross-validation
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring=['neg_mean_squared_error', 'r2'],
        refit='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )
    
    # Fit the grid search
    grid_search.fit(X_train, y_train)
    
    # Get all results
    results_df = pd.DataFrame(grid_search.cv_results_)
    
    # Save complete results
    full_results_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_hyperparameter_all_results.csv')
    results_df.to_csv(full_results_path, index=False)
    
    # Create summary of top 10 results
    summary_cols = ['params', 'mean_test_neg_mean_squared_error', 'std_test_neg_mean_squared_error',
                   'mean_test_r2', 'std_test_r2', 'mean_train_neg_mean_squared_error', 
                   'mean_train_r2', 'rank_test_neg_mean_squared_error']
    
    top_results = results_df.sort_values('rank_test_neg_mean_squared_error').head(10)[summary_cols]
    summary_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_hyperparameter_top10_results.csv')
    top_results.to_csv(summary_path, index=False)
    
    # Save best parameters
    best_params_df = pd.DataFrame([grid_search.best_params_])
    best_params_df['best_score_mse'] = -grid_search.best_score_  # Convert back to MSE
    best_params_df['best_score_r2'] = grid_search.cv_results_['mean_test_r2'][grid_search.best_index_]
    
    best_params_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_best_parameters.csv')
    best_params_df.to_csv(best_params_path, index=False)
    
    # Print summary
    print(f"\nBest parameters for {model_name}:")
    for param, value in grid_search.best_params_.items():
        print(f"{param}: {value}")
    print(f"Best MSE: {-grid_search.best_score_:.4f}")
    print(f"Best R²: {grid_search.cv_results_['mean_test_r2'][grid_search.best_index_]:.4f}")
    
    return grid_search.best_estimator_

def get_global_explanations(models, X_encoded, feature_names):
    """Generate global explanations for all models."""
    for model_name, model in models.items():
        print(f"\n=== Global Explanations for {model_name} ===")
        base_model = model.get_base_model() if hasattr(model, 'get_base_model') else model
        
        # 1. SHAP Values
        print("Calculating SHAP values...")
        explainer = shap.KernelExplainer(model.predict, shap.sample(X_encoded, 100))
        shap_values = explainer.shap_values(X_encoded[:100])
        
        shap_importance = np.abs(shap_values).mean(0)
        shap_df = pd.DataFrame({
            'feature': feature_names,
            'importance': shap_importance
        })
        shap_df['decoded_feature'] = shap_df['feature'].apply(decode_feature)
        shap_df = shap_df.sort_values('importance', ascending=False).head(10)
        
        print("\nTop 10 Global Important Features (SHAP):")
        for _, row in shap_df.iterrows():
            print(f"{row['decoded_feature']:<30} Importance: {row['importance']:.6f}")
        
        # 2. Partial Dependence Plots
        top_features = shap_df['feature'].head(3).tolist()
        print("\nGenerating Partial Dependence Plots for top 3 features...")
        
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            for idx, feature in enumerate(top_features):
                feature_idx = list(feature_names).index(feature)
                display = PartialDependenceDisplay.from_estimator(
                    base_model,
                    X_encoded,
                    [feature_idx],
                    ax=axes[idx],
                    kind='average'
                )
                axes[idx].set_title(f"PDP: {decode_feature(feature)}")
            
            plt.tight_layout()
            plt.savefig(f"pdp_{model_name}.png")
            plt.close()
        except Exception as e:
            print(f"Warning: Could not generate partial dependence plots: {str(e)}")
        
        # 3. Feature Interactions
        if isinstance(shap_values, np.ndarray):
            try:
                print("\nCalculating feature interactions...")
                interaction_values = explainer.shap_interaction_values(X_encoded[:100])
                interaction_matrix = np.abs(interaction_values).mean(0)
                
                top_interactions = []
                for i in range(len(feature_names)):
                    for j in range(i+1, len(feature_names)):
                        if interaction_matrix[i][j] > 0:
                            top_interactions.append((
                                feature_names[i],
                                feature_names[j],
                                interaction_matrix[i][j]
                            ))
                
                top_interactions.sort(key=lambda x: x[2], reverse=True)
                
                print("\nTop 5 Feature Interactions:")
                for f1, f2, strength in top_interactions[:5]:
                    print(f"{decode_feature(f1)} × {decode_feature(f2)}: {strength:.6f}")
            except Exception as e:
                print(f"Warning: Could not calculate feature interactions: {str(e)}")


# Modify the get_lime_explanations function
def get_lime_explanations(model, X_train, sequence_data, encoder, model_name):
    """Generate LIME explanations including interaction effects."""
    feature_names = encoder.get_feature_names_out()
    sequence = sequence_data['sequence']
    encoded_sequence = encoder.transform([sequence])
    
    explainer = lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['pLDDT'],
        mode='regression'
    )
    
    exp = explainer.explain_instance(
        encoded_sequence[0],
        model.predict,
        num_features=len(feature_names)
    )
    
    print(f"\nLIME Explanation for {model_name}:")
    print(f"Sequence: {sequence}")
    print(f"True pLDDT: {sequence_data['true_plddt']:.2f}")
    pred = model.predict(encoded_sequence)[0]
    print(f"Predicted pLDDT: {pred:.2f}")
    
    # Separate single position and interaction effects
    single_effects = {}
    interaction_effects = {}
    
    for feature, importance in exp.as_list():
        if 'interaction_' in feature:
            # Parse interaction feature
            parts = feature.split('_')
            pos1, pos2 = int(parts[1]), int(parts[2])
            key = (pos1, pos2)
            if key not in interaction_effects:
                interaction_effects[key] = []
            interaction_effects[key].append((feature, importance))
        else:
            # Handle single position effects
            match = re.search(r'x(\d+)_(\d+)', feature)
            if match:
                position = int(match.group(1)) + 1
                if position not in single_effects:
                    single_effects[position] = []
                single_effects[position].append((feature, importance))
    
    # Print analysis
    print("\nSingle Position Effects:")
    for pos in sorted(single_effects.keys()):
        effects = single_effects[pos]
        total_effect = sum(imp for _, imp in effects)
        print(f"\nPosition {pos} (AA: {sequence[pos-1]}):")
        print(f"Net effect: {total_effect:.2f}")
    
    print("\nSignificant Interactions:")
    for (pos1, pos2), effects in sorted(interaction_effects.items()):
        total_effect = sum(imp for _, imp in effects)
        if abs(total_effect) > 0.1:  # Show only significant interactions
            print(f"\n{sequence[pos1]}{pos1+1}-{sequence[pos2]}{pos2+1}:")
            print(f"Net effect: {total_effect:.2f}")
    
    return exp

def interpret_lime_explanation(feature, importance, condition):
    """Interpret LIME feature in a more readable format."""
    # For interaction features
    int_match = re.search(r'int_(\d+)_(\d+)_(\w{2})', feature)
    if int_match:
        pos = int(int_match.group(1))
        dist = int(int_match.group(2))
        aas = int_match.group(3)
        if condition == "> 0.00":
            return f"Interaction between {aas[0]} and {aas[1]} at position {pos} (distance {dist}) is present"
        elif condition == "<= 0.00":
            return f"Interaction between {aas[0]} and {aas[1]} at position {pos} (distance {dist}) is absent"
        else:
            return f"Interaction between {aas[0]} and {aas[1]} at position {pos} (distance {dist})"

    # For position features
    pos_match = re.search(r'Position (\d+): (\w)', feature)
    if pos_match:
        pos = pos_match.group(1)
        aa = pos_match.group(2)
        if condition == "> 0.00":
            return f"{aa} is present at position {pos}"
        elif condition == "<= 0.00":
            return f"{aa} is absent at position {pos}"
        else:
            return f"{aa} at position {pos}"

    return feature

def print_lime_explanation(exp):
    """Print LIME explanation in a more readable format."""
    print("\nDetailed LIME Explanation:")
    print("-------------------------")
    for feature, importance in exp.as_list():
        condition = "> 0.00" if importance > 0 else "<= 0.00"
        readable_feature = interpret_lime_explanation(feature, importance, condition)
        effect = "increases" if importance > 0 else "decreases"
        print(f"• {readable_feature}")
        print(f"  Effect: {effect} pLDDT by {abs(importance):.2f}")
        print()

def save_shap_results(model, X_encoded, feature_names, model_name, output_path):
    """Save SHAP analysis results to CSV."""
    # Calculate SHAP values
    explainer = shap.KernelExplainer(model.predict, shap.sample(X_encoded, 100))
    shap_values = explainer.shap_values(X_encoded[:100])

    # Calculate mean absolute SHAP values
    shap_importance = np.abs(shap_values).mean(0)

    # Create DataFrame
    shap_df = pd.DataFrame({
        'feature': feature_names,
        'shap_importance': shap_importance,
        'decoded_feature': [decode_feature(f) for f in feature_names]
    })
    shap_df = shap_df.sort_values('shap_importance', ascending=False)

    # Save full results and top 10
    full_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_SHAP_all.csv')
    top_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_SHAP_top10.csv')

    shap_df.to_csv(full_path, index=False)
    shap_df.head(10).to_csv(top_path, index=False)

    return shap_df

def save_lime_results(model, X_train, sequence_data, encoder, model_name, output_path):
    """Save LIME analysis results to CSV."""
    feature_names = encoder.get_feature_names_out()
    sequence = sequence_data['sequence']  # Get the sequence string
    encoded_sequence = encoder.transform([sequence])  # Use the encoder directly

    # Create LIME explainer
    explainer = lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['pLDDT'],
        mode='regression'
    )

    # Get explanation
    exp = explainer.explain_instance(
        encoded_sequence[0],
        model.predict,
        num_features=len(feature_names)
    )

    # Process LIME results
    lime_results = []
    feature_importance = exp.as_list()

    for feature, importance in feature_importance:
        # For single position features
        pos_match = re.search(r'pos_(\d+)_(\w)', feature)
        if pos_match:
            position = int(pos_match.group(1))
            aa = pos_match.group(2)
            current_aa = sequence[position-1] if position <= len(sequence) else 'N/A'

            lime_results.append({
                'feature_type': 'position',
                'position': position,
                'current_aa': current_aa,
                'feature_aa': aa,
                'importance': importance,
                'effect': 'increase' if importance > 0 else 'decrease',
                'abs_importance': abs(importance)
            })
        
        # For interaction features
        int_match = re.search(r'int_(\d+)_(\d+)_(\w{2})', feature)
        if int_match:
            pos = int(int_match.group(1))
            dist = int(int_match.group(2))
            aas = int_match.group(3)
            
            lime_results.append({
                'feature_type': 'interaction',
                'position': pos,
                'distance': dist,
                'amino_acids': aas,
                'importance': importance,
                'effect': 'increase' if importance > 0 else 'decrease',
                'abs_importance': abs(importance)
            })

    # Create DataFrame
    lime_df = pd.DataFrame(lime_results)
    if not lime_df.empty:
        lime_df = lime_df.sort_values('abs_importance', ascending=False)

        # Save results
        output_file = os.path.join(output_path,
                                f'{model_name.replace(" ", "_")}_LIME_seq_{sequence}.csv')
        lime_df.to_csv(output_file, index=False)

    return lime_df
def encode_sequence_with_interactions(sequence, max_interaction_distance=5):
    """
    Encode amino acid sequence including pairwise interactions.

    Args:
        sequence: String of amino acids
        max_interaction_distance: Maximum sequence distance to consider for interactions

    Returns:
        List of features including single positions and pairwise interactions
    """
    aa_dict = {aa: i for i, aa in enumerate('ADEFGHIKLMNPQRSTVWY')}
    n_aas = len(aa_dict)

    # Single position encoding
    single_pos = [aa_dict.get(aa, -1) for aa in sequence]

    # Pairwise interactions
    interactions = []
    seq_length = len(sequence)

    for i in range(seq_length):
        for j in range(i + 1, min(i + max_interaction_distance + 1, seq_length)):
            # Get amino acids at positions i and j
            aa1 = sequence[i]
            aa2 = sequence[j]

            # Calculate interaction feature
            if aa1 in aa_dict and aa2 in aa_dict:
                # Create a unique index for each amino acid pair
                interaction_idx = aa_dict[aa1] * n_aas + aa_dict[aa2]
                distance = j - i
                interactions.append((i, j, distance, interaction_idx))

    return {
        'single_pos': single_pos,
        'interactions': interactions
    }

class OptimizedMultiBodyEncoder:
    """Optimized encoder for handling multi-body interactions in protein sequences."""
    
    def __init__(self, max_interaction_distance=5, interaction_binning='distance'):
        self.max_interaction_distance = max_interaction_distance
        # Modified to remove 'C'
        self.n_aas = 19  # Changed from 20 to 19 (removed C)
        self.aa_dict = {aa: i for i, aa in enumerate('ADEFGHIKLMNPQRSTVWY')}  # Removed C
        self.interaction_binning = interaction_binning
        self.feature_names_ = None
        
    def _encode_single_positions(self, sequence):
        """Encode single position features."""
        encoding = np.zeros(len(sequence) * self.n_aas)
        for i, aa in enumerate(sequence):
            if aa in self.aa_dict:
                encoding[i * self.n_aas + self.aa_dict[aa]] = 1
        return encoding
    
    def _encode_interactions(self, sequence):
        """Encode pairwise interactions with reduced dimensionality."""
        seq_length = len(sequence)
        if self.interaction_binning == 'distance':
            n_distance_bins = min(3, self.max_interaction_distance)
            interaction_dim = n_distance_bins * (self.n_aas * (self.n_aas + 1) // 2)
            encoding = np.zeros(seq_length * interaction_dim)
            
            for i in range(seq_length):
                for j in range(i + 1, min(i + self.max_interaction_distance + 1, seq_length)):
                    if sequence[i] in self.aa_dict and sequence[j] in self.aa_dict:
                        aa1_idx = self.aa_dict[sequence[i]]
                        aa2_idx = self.aa_dict[sequence[j]]
                        if aa2_idx < aa1_idx:
                            aa1_idx, aa2_idx = aa2_idx, aa1_idx
                        
                        distance = j - i
                        bin_idx = (distance - 1) * (self.n_aas * (self.n_aas + 1) // 2)
                        pair_idx = (aa1_idx * (self.n_aas - aa1_idx + 1) // 2) + (aa2_idx - aa1_idx)
                        
                        feature_idx = i * interaction_dim + bin_idx + pair_idx
                        encoding[feature_idx] = 1
            
            return encoding
        else:
            interaction_dim = self.n_aas * self.n_aas
            encoding = np.zeros(seq_length * interaction_dim)
            
            for i in range(seq_length):
                for j in range(i + 1, min(i + self.max_interaction_distance + 1, seq_length)):
                    if sequence[i] in self.aa_dict and sequence[j] in self.aa_dict:
                        aa1_idx = self.aa_dict[sequence[i]]
                        aa2_idx = self.aa_dict[sequence[j]]
                        feature_idx = i * interaction_dim + aa1_idx * self.n_aas + aa2_idx
                        encoding[feature_idx] = 1
            
            return encoding
    
    def fit(self, sequences):
        """Fit the encoder (generate feature names)."""
        if isinstance(sequences, pd.Series):
            sequences = sequences.tolist()
        
        # Generate feature names using modified amino acid list (without C)
        aa_list = 'ADEFGHIKLMNPQRSTVWY'  # Removed C
        feature_names = []
        
        # Single position features
        max_length = max(len(seq) for seq in sequences)
        for i in range(max_length):
            for aa in aa_list:
                feature_names.append(f"pos_{i+1}_{aa}")
        
        # Interaction features
        if self.interaction_binning == 'distance':
            n_distance_bins = min(3, self.max_interaction_distance)
            for i in range(max_length):
                for d in range(n_distance_bins):
                    for aa1_idx in range(self.n_aas):
                        for aa2_idx in range(aa1_idx, self.n_aas):
                            feature_names.append(
                                f"int_{i+1}_{d+1}_{aa_list[aa1_idx]}{aa_list[aa2_idx]}"
                            )
        
        self.feature_names_ = np.array(feature_names)
        return self
    
    def transform(self, sequences):
        """Transform sequences into feature matrix."""
        if isinstance(sequences, pd.Series):
            sequences = sequences.tolist()
        
        # Initialize output matrix
        n_samples = len(sequences)
        max_length = max(len(seq) for seq in sequences)
        
        # Calculate feature dimensions
        single_dim = max_length * self.n_aas
        if self.interaction_binning == 'distance':
            n_distance_bins = min(3, self.max_interaction_distance)
            interaction_dim = max_length * n_distance_bins * (self.n_aas * (self.n_aas + 1) // 2)
        else:
            interaction_dim = max_length * self.n_aas * self.n_aas
        
        X = np.zeros((n_samples, single_dim + interaction_dim))
        
        # Transform each sequence
        for i, seq in enumerate(sequences):
            # Pad sequence if necessary
            seq = seq.ljust(max_length, 'X')
            
            # Encode single positions
            X[i, :single_dim] = self._encode_single_positions(seq)
            
            # Encode interactions
            X[i, single_dim:] = self._encode_interactions(seq)
        
        return X
    
    def fit_transform(self, sequences):
        """Fit and transform in one step."""
        return self.fit(sequences).transform(sequences)
    
    def get_feature_names_out(self):
        """Get feature names."""
        if self.feature_names_ is None:
            raise ValueError("Encoder must be fitted before getting feature names")
        return self.feature_names_

def decode_feature(feature):
    """Decode feature name to human-readable format."""
    if feature.startswith('pos_'):
        # Handle position features (format: 'pos_1_A')
        parts = feature.split('_')
        position = int(parts[1])
        aa = parts[2]
        return f"Position {position}: {aa}"
    else:
        return feature  # Return as-is if format not recognized

def decode_interaction_feature(feature):
    """Decode interaction feature name to human-readable format."""
    if feature.startswith('int_'):
        # Parse interaction feature (format: 'int_1_2_AD')
        parts = feature.split('_')
        pos1 = int(parts[1])
        dist = int(parts[2])
        aas = parts[3]
        pos2 = pos1 + dist  # Calculate the second position
        return f"Interaction: {aas[0]}{pos1}-{aas[1]}{pos2} (dist={dist})"
    else:
        return decode_feature(feature)

def get_feature_importance(model, X, y, feature_names, model_name):
    """Get feature importance, handling both single positions and interactions."""
    if hasattr(model, 'get_base_model'):
        base_model = model.get_base_model()
    else:
        base_model = model

    if model_name in ['Random Forest', 'XGBoost']:
        importance = base_model.feature_importances_
    elif model_name == 'Neural Network':
        result = permutation_importance(base_model, X, y, n_repeats=10, random_state=42)
        importance = result.importances_mean
    else:
        raise ValueError(f"Unknown model type: {model_name}")

    # Create DataFrame with importance scores
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance,
        'feature_type': ['interaction' if 'int_' in f else 'position' for f in feature_names]
    })

    # Add decoded feature descriptions
    importance_df['decoded_feature'] = importance_df.apply(
        lambda row: decode_interaction_feature(row['feature'])
        if row['feature_type'] == 'interaction'
        else decode_feature(row['feature']),
        axis=1
    )

    # Sort by importance and get top features
    importance_df = importance_df.sort_values('importance', ascending=False)

    # Print summary for single position and interaction features separately
    print(f"\nTop Important Single Position Features ({model_name}):")
    single_pos = importance_df[importance_df['feature_type'] == 'position'].head(5)
    for _, row in single_pos.iterrows():
        print(f"{row['decoded_feature']:<30} Importance: {row['importance']:.6f}")

    print(f"\nTop Important Interactions ({model_name}):")
    interactions = importance_df[importance_df['feature_type'] == 'interaction'].head(5)
    for _, row in interactions.iterrows():
        print(f"{row['decoded_feature']:<50} Importance: {row['importance']:.6f}")

    return importance_df

def save_feature_importance_results(model, X, y, feature_names, model_name, output_path):
    """Save feature importance results to CSV."""
    if hasattr(model, 'get_base_model'):
        base_model = model.get_base_model()
    else:
        base_model = model

    # Get feature importance based on model type
    if model_name in ['Random Forest', 'XGBoost']:
        importance = base_model.feature_importances_
    elif model_name == 'Neural Network':
        result = permutation_importance(base_model, X, y, n_repeats=10, random_state=42)
        importance = result.importances_mean
    else:
        raise ValueError(f"Unknown model type: {model_name}")

    # Create DataFrame with feature importance information
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance,
        'feature_type': ['interaction' if 'int_' in f else 'position' for f in feature_names]
    })

    # Add decoded feature descriptions
    importance_df['decoded_feature'] = importance_df.apply(
        lambda row: decode_interaction_feature(row['feature'])
        if row['feature_type'] == 'interaction'
        else decode_feature(row['feature']),
        axis=1
    )

    importance_df = importance_df.sort_values('importance', ascending=False)

    # Save full results and top 10
    full_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_all_features.csv')
    top_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_top10_features.csv')

    importance_df.to_csv(full_path, index=False)
    importance_df.head(10).to_csv(top_path, index=False)

    return importance_df
if __name__ == '__main__':
    print("Starting model training and evaluation...")

    # Define input directories and single output directory
    pdb_directories = [
        '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001',
        '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_LIB2_finenet_001'
    ]
    
    figure_output_path = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure"

    # Create figure output directory if it doesn't exist
    os.makedirs(figure_output_path, exist_ok=True)

    # Initialize combined data lists
    all_sequences = []
    all_plddt_scores = []

    try:
        # Load and process sequences from both directories
        for directory_index, pdb_directory in enumerate(pdb_directories):
            print(f"\nLoading data from directory {directory_index + 1}: {pdb_directory}")
            
            for filename in os.listdir(pdb_directory):
                if filename.endswith('.pdb'):
                    pdb_file = os.path.join(pdb_directory, filename)
                    seq, plddt = extract_sequence_and_plddt(pdb_file)
                    if 'C' not in seq:  # Only include sequences without C
                        all_sequences.append(seq)
                        all_plddt_scores.append(np.mean(plddt))

        print(f"Total sequences loaded: {len(all_sequences)} (excluding sequences with Cysteine)")

        # Create a DataFrame with combined data
        df = pd.DataFrame({'sequence': all_sequences, 'plddt': all_plddt_scores})
        print("Created DataFrame with combined sequences and pLDDT scores")

        # Initialize the optimized encoder
        print("Encoding sequences...")
        encoder = OptimizedMultiBodyEncoder(
            max_interaction_distance=3,
            interaction_binning='distance'
        )
        X_encoded = encoder.fit_transform(df['sequence'])
        y = df['plddt'].values
        print("Sequences encoded successfully")

        # Split data
        print("Splitting data into training and test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=0.2, random_state=42
        )
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")

        # Train models with fixed parameters
        print("\nTraining models...")
        models = {}
        train_results = {}
        test_results = {}

        # Define fixed parameters for each model
        rf_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42
        }

        xgb_params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }

        for name, (model_class, params) in [
            ('Random Forest', (RandomForestRegressor, rf_params)),
            ('XGBoost', (xgb.XGBRegressor, xgb_params))]:
            
            print(f"\nTraining {name}...")
            base_model = model_class(**params)
            model = BoundedRegressor(base_model)
            model.fit(X_train, y_train)
            models[name] = model

            # Calculate scores
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)

            train_mse = mean_squared_error(y_train, train_pred)
            train_r2 = r2_score(y_train, train_pred)
            test_mse = mean_squared_error(y_test, test_pred)
            test_r2 = r2_score(y_test, test_pred)

            train_results[name] = {'MSE': train_mse, 'R2': train_r2}
            test_results[name] = {'MSE': test_mse, 'R2': test_r2}

            print(f"{name} Results:")
            print(f"Training - MSE: {train_mse:.4f}, R2: {train_r2:.4f}")
            print(f"Test     - MSE: {test_mse:.4f}, R2: {test_r2:.4f}")

            # Create and save plots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

            create_density_plot(
                y_train, train_pred,
                f'{name} - Training Set\nR² = {train_r2:.4f}',
                ax1
            )

            create_density_plot(
                y_test, test_pred,
                f'{name} - Test Set\nR² = {test_r2:.4f}',
                ax2
            )

            stats_text = (
                f'Training:\n'
                f'MSE: {train_mse:.2f}\n'
                f'R²: {train_r2:.4f}\n\n'
                f'Test:\n'
                f'MSE: {test_mse:.2f}\n'
                f'R²: {test_r2:.4f}\n'
            )

            plt.figtext(0.02, 0.02, stats_text, fontsize=8,
                       bbox=dict(facecolor='white', alpha=0.8))

            plt.suptitle(f'{name} - Actual vs Predicted pLDDT (Combined Data)', y=1.02)
            plt.tight_layout()

            plot_path = os.path.join(figure_output_path, 
                                   f'{name.replace(" ", "_")}_actual_vs_predicted_density.svg')
            plt.savefig(plot_path, dpi=300, format='svg', bbox_inches='tight')
            plt.close()

        # Test with specific sequences from both sets
        print("\nTesting with specific sequences...")
        test_sequences = [
            # Sequences from first set
            'DDFSKQLQQS', 'VDFSKELENS', 'FDFSPELQNS', 'SPPSKELQNA', 'MDFSKELHNS',
            # Sequences from second set
            'DDFSPELQNA', 'SPFSKELQNA', 'SDFSPELQNA', 'SPPSKELQNA', 'MDFSKELHNS'
        ]
        original_plddt = [
            # pLDDT values from first set
            74.8, 87.94, 36.34, 39.87, 53.35,
            # pLDDT values from second set
            85.6, 82.3, 79.4, 39.87, 53.35
        ]

        # Create test data
        test_data = [
            {'sequence': seq, 'true_plddt': plddt}
            for seq, plddt in zip(test_sequences, original_plddt)
        ]

        print("\n=== Predictions and Explanations ===")
        results = []

        for sequence_data in test_data:
            sequence_results = {
                'sequence': sequence_data['sequence'],
                'true_plddt': sequence_data['true_plddt']
            }

            print(f"\nAnalyzing sequence: {sequence_data['sequence']}")
            print(f"True pLDDT: {sequence_data['true_plddt']:.2f}")

            for name, model in models.items():
                try:
                    # Get prediction
                    encoded_sequence = encoder.transform([sequence_data['sequence']])
                    pred = model.predict(encoded_sequence)[0]
                    sequence_results[f'{name}_prediction'] = pred
                    sequence_results[f'{name}_error'] = abs(pred - sequence_data['true_plddt'])

                    print(f"{name} Predicted pLDDT: {pred:.2f}")

                    # Get LIME explanation
                    try:
                        print(f"\nLIME Explanation for {name}:")
                        explainer = lime_tabular.LimeTabularExplainer(
                            X_train,
                            feature_names=encoder.get_feature_names_out(),
                            class_names=['pLDDT'],
                            mode='regression'
                        )

                        exp = explainer.explain_instance(
                            encoded_sequence[0],
                            model.predict,
                            num_features=10
                        )

                        # Print LIME explanation
                        lime_list = exp.as_list()
                        print("\nTop contributing factors:")
                        for feature, importance in lime_list:
                            feature_name = decode_feature(feature)
                            effect = "increases" if importance > 0 else "decreases"
                            print(f"{feature_name} {effect} pLDDT by {abs(importance):.2f}")

                        # Save LIME results
                        lime_df = save_lime_results(
                            model,
                            X_train,
                            sequence_data,
                            encoder,
                            name,
                            figure_output_path
                        )

                    except Exception as e:
                        print(f"Error generating LIME explanation: {str(e)}")

                except Exception as e:
                    print(f"Error analyzing with {name}: {str(e)}")

            results.append(sequence_results)

        # Create summary DataFrame
        results_df = pd.DataFrame(results)

        # Calculate and display model performance
        print("\n=== Model Performance Summary ===")
        for name in models.keys():
            mean_error = results_df[f'{name}_error'].mean()
            print(f"{name} Average Absolute Error: {mean_error:.2f}")

        # Save results
        results_df.to_csv(os.path.join(figure_output_path, 'sequence_predictions_summary.csv'), 
                         index=False)

        # Save additional analysis results
        for name, model in models.items():
            try:
                # Save feature importance results
                importance_df = save_feature_importance_results(
                    model,
                    X_encoded,
                    y,
                    encoder.get_feature_names_out(),
                    name,
                    figure_output_path
                )

                # Save SHAP analysis results
                shap_df = save_shap_results(
                    model,
                    X_encoded,
                    encoder.get_feature_names_out(),
                    name,
                    figure_output_path
                )

            except Exception as e:
                print(f"Error saving analysis results for {name}: {str(e)}")

        print("\nAnalysis completed successfully!")

    except Exception as e:
        print(f"Error during execution: {str(e)}")
        raise
