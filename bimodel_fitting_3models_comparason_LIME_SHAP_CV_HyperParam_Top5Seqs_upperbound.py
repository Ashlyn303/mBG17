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
    aa_dict = {aa: i for i, aa in enumerate('ACDEFGHIKLMNPQRSTVWY')}
    return [aa_dict.get(aa, -1) for aa in sequence]

def decode_feature(feature):
    """Decode feature name to human-readable format."""
    match = re.match(r'(\d+)([<>=]+)([-\d.]+)', feature)
    if match:
        position, operator, value = match.groups()
        position = int(position)
        aa_list = 'ACDEFGHIKLMNPQRSTVWY'
        return f"Position {position + 1}: {operator}{value}"
    else:
        feature = feature.replace('x', '')
        if '_' in feature:
            position, aa_index = map(int, feature.split('_'))
        else:
            position = int(feature[:-1])
            aa_index = int(feature[-1])
        aa_list = 'ACDEFGHIKLMNPQRSTVWY'
        return f"Position {position + 1}: {aa_list[aa_index]}"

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


def get_feature_importance(model, X, y, feature_names, model_name):
    """Get feature importance, handling both wrapped and unwrapped models."""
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
    
    importance_df = pd.DataFrame({'feature': feature_names, 'importance': importance})
    importance_df['decoded_feature'] = importance_df['feature'].apply(decode_feature)
    importance_df = importance_df.sort_values('importance', ascending=False).head(10)
    
    print(f"\nTop 10 Most Important Features ({model_name}):")
    for index, row in importance_df.iterrows():
        print(f"{row['decoded_feature']:<20} Importance: {row['importance']:.6f}")
    
    return importance_df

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

def interpret_lime_feature(feature, importance):
    """Interpret LIME feature in a clear and consistent way."""
    aa_list = 'ACDEFGHIKLMNPQRSTVWY'
    
    # Try to extract position and amino acid index
    match = re.search(r'x(\d+)_(\d+)', feature)
    if match:
        position = int(match.group(1)) + 1  # Convert to 1-based indexing
        aa_idx = int(match.group(2))
        aa = aa_list[aa_idx]
        
        # Simplify interpretation to just state the amino acid effect at each position
        return f"{aa} at position {position}", importance
            
    return feature, importance

def get_lime_explanations(model, X_train, sequence_data, onehot, model_name):
    """Generate LIME explanations for a sequence."""
    feature_names = onehot.get_feature_names_out()
    sequence = sequence_data['sequence']
    encoded_sequence = onehot.transform([encode_sequence(sequence)])
    
    explainer = lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['pLDDT'],
        mode='regression'
    )
    
    # Request explanation for all features
    exp = explainer.explain_instance(
        encoded_sequence[0],
        model.predict,
        num_features=len(feature_names)  # Request all features
    )
    
    print(f"\nLIME Explanation for {model_name}:")
    print(f"\nSequence: {sequence}")
    print(f"True pLDDT: {sequence_data['true_plddt']:.2f}")
    pred = model.predict(encoded_sequence)[0]
    print(f"Predicted pLDDT: {pred:.2f}")
    
    # Group effects by position
    position_effects = {}
    feature_importance = exp.as_list()
    aa_list = 'ACDEFGHIKLMNPQRSTVWY'
    
    # Process all features
    for feature, importance in feature_importance:
        match = re.search(r'x(\d+)_(\d+)', feature)
        if match:
            position = int(match.group(1)) + 1  # 1-based position
            aa_idx = int(match.group(2))
            aa = aa_list[aa_idx]
            
            if position not in position_effects:
                position_effects[position] = []
            position_effects[position].append((aa, importance))
    
    print("\nPosition-by-Position Analysis:")
    for pos in sorted(position_effects.keys()):
        current_aa = sequence[pos-1]  # Get the actual amino acid at this position
        print(f"\nPosition {pos} (Current: {current_aa}):")
        
        effects = position_effects[pos]
        effects.sort(key=lambda x: abs(x[1]), reverse=True)  # Sort by absolute importance
        
        # Show effects of all possible changes
        print("  Effect of alternative amino acids:")
        
        # Split effects into increases and decreases
        increases = []
        decreases = []
        for aa, impact in effects:
            if aa != current_aa:  # Only show changes from current AA
                if impact < 0:
                    increases.append((aa, abs(impact)))
                else:
                    decreases.append((aa, impact))
        
        # Show increases (sorted by magnitude)
        if increases:
            print("    Would INCREASE pLDDT:")
            for aa, impact in sorted(increases, key=lambda x: x[1], reverse=True):
                print(f"      • {aa}: +{impact:.2f}")
        
        # Show decreases (sorted by magnitude)
        if decreases:
            print("    Would DECREASE pLDDT:")
            for aa, impact in sorted(decreases, key=lambda x: x[1], reverse=True):
                print(f"      • {aa}: -{impact:.2f}")
        
        # Show amino acids with no significant effect
        tested_aas = set(aa for aa, _ in effects)
        untested_aas = set(aa_list) - tested_aas - {current_aa}
        if untested_aas:
            print("    No significant effect:")
            print(f"      • {', '.join(sorted(untested_aas))}")
    
    # Overall summary
    total_positive = sum(imp for _, imp in feature_importance if imp < 0)
    total_negative = sum(imp for _, imp in feature_importance if imp > 0)
    
    print("\nSummary:")
    print(f"Total Positive Impact: +{abs(total_positive):.2f}")
    print(f"Total Negative Impact: -{abs(total_negative):.2f}")
    print(f"Net Effect: {total_positive + total_negative:.2f}")
    print(f"Prediction Error: {abs(pred - sequence_data['true_plddt']):.2f}")
    
    return exp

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

    # Create DataFrame and save
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance,
        'decoded_feature': [decode_feature(f) for f in feature_names]
    })
    importance_df = importance_df.sort_values('importance', ascending=False)

    # Save full results and top 10
    full_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_all_features.csv')
    top_path = os.path.join(output_path, f'{model_name.replace(" ", "_")}_top10_features.csv')

    importance_df.to_csv(full_path, index=False)
    importance_df.head(10).to_csv(top_path, index=False)

    return importance_df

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

def save_lime_results(model, X_train, sequence_data, onehot, model_name, output_path):
    """Save LIME analysis results to CSV."""
    feature_names = onehot.get_feature_names_out()
    sequence = sequence_data['sequence']
    encoded_sequence = onehot.transform([encode_sequence(sequence)])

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
        match = re.search(r'x(\d+)_(\d+)', feature)
        if match:
            position = int(match.group(1)) + 1  # 1-based position
            aa_idx = int(match.group(2))
            aa = 'ACDEFGHIKLMNPQRSTVWY'[aa_idx]
            current_aa = sequence[position-1]

            lime_results.append({
                'position': position,
                'current_aa': current_aa,
                'alternative_aa': aa,
                'importance': importance,
                'effect': 'increase' if importance < 0 else 'decrease',
                'abs_importance': abs(importance)
            })

    # Create DataFrame
    lime_df = pd.DataFrame(lime_results)
    lime_df = lime_df.sort_values('abs_importance', ascending=False)

    # Save results
    output_file = os.path.join(output_path,
                              f'{model_name.replace(" ", "_")}_LIME_seq_{sequence}.csv')
    lime_df.to_csv(output_file, index=False)

    return lime_df

if __name__ == '__main__':
    print("Starting model training and evaluation...")

    # Load data from PDB files
    pdb_directory = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001'
    figure_output_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_001_figure"
    
    #pdb_directory = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_LIB2_finenet_001'
    #figure_output_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_figure"
    
    print(f"Loading PDB files from: {pdb_directory}")

    # Create figure output directory if it doesn't exist
    os.makedirs(figure_output_path, exist_ok=True)

    sequences = []
    plddt_scores = []

    try:
        for filename in os.listdir(pdb_directory):
            if filename.endswith('.pdb'):
                pdb_file = os.path.join(pdb_directory, filename)
                seq, plddt = extract_sequence_and_plddt(pdb_file)
                sequences.append(seq)
                plddt_scores.append(np.mean(plddt))

        print(f"Loaded {len(sequences)} sequences")

        # Create a DataFrame
        df = pd.DataFrame({'sequence': sequences, 'plddt': plddt_scores})
        print("Created DataFrame with sequences and pLDDT scores")

        # Encode sequences
        print("Encoding sequences...")
        X = np.array([encode_sequence(seq) for seq in df['sequence']])
        y = df['plddt'].values

        # Initialize and fit the OneHotEncoder
        onehot = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        X_encoded = onehot.fit_transform(X)
        print("Sequences encoded successfully")

        # Split data into training and test sets
        print("Splitting data into training and test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=0.2, random_state=42
        )
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        
        # Create results directory for hyperparameter optimization
        hyperparam_dir = os.path.join(figure_output_path, 'hyperparameter_results')
        os.makedirs(hyperparam_dir, exist_ok=True)

        # Perform hyperparameter optimization for each model
        best_models = {}
        for name, _ in [('Random Forest', RandomForestRegressor),
                       ('XGBoost', xgb.XGBRegressor),
                       ('Neural Network', MLPRegressor)]:
            best_model = optimize_hyperparameters(X_train, y_train, name, hyperparam_dir)
            best_models[name] = BoundedRegressor(best_model)  # Wrap with BoundedRegressor

        # Use the optimized models for training and evaluation
        models = best_models
            
        # Train models
        print("\nTraining models...")
        models = {}
        train_results = {}
        test_results = {}

        for name, model_class in [('Random Forest', RandomForestRegressor),
                                ('XGBoost', xgb.XGBRegressor),
                                ('Neural Network', MLPRegressor)]:
            print(f"\nTraining {name}...")

            if name == 'Neural Network':
                # Fixed parameters for Neural Network
                base_model = MLPRegressor(
                    hidden_layer_sizes=(100, 50),
                    max_iter=1000,
                    random_state=42,
                    activation='relu',
                    solver='adam'
                )
            elif name == 'XGBoost':
                base_model = xgb.XGBRegressor(
                    random_state=42,
                    n_jobs=-1,
                    objective='reg:squarederror'
                )
            else:  # Random Forest
                base_model = RandomForestRegressor(
                    random_state=42,
                    n_estimators=100
                )

            # Wrap model with BoundedRegressor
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

        # Get feature importance and global explanations
        print("\nCalculating feature importance and global explanations...")
        feature_names = onehot.get_feature_names_out()
        for name, model in models.items():
            print(f"\nFeature Importance for {name}:")
            get_feature_importance(model, X_encoded, y, feature_names, name)

        get_global_explanations(models, X_encoded, feature_names)
        
        # Train models with cross-validation
        print("\nTraining models with cross-validation...")
        models = {}
        train_results = {}
        test_results = {}
        cv_results = {}

        # Set up cross-validation
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        for name, model_class in [('Random Forest', RandomForestRegressor),
                                ('XGBoost', xgb.XGBRegressor),
                                ('Neural Network', MLPRegressor)]:
            print(f"\nTraining {name}...")

            if name == 'Neural Network':
                base_model = MLPRegressor(
                    hidden_layer_sizes=(100, 50),
                    max_iter=1000,
                    random_state=42,
                    activation='relu',
                    solver='adam'
                )
            elif name == 'XGBoost':
                base_model = xgb.XGBRegressor(
                    random_state=42,
                    n_jobs=-1,
                    objective='reg:squarederror'
                )
            else:  # Random Forest
                base_model = RandomForestRegressor(
                    random_state=42,
                    n_estimators=100
                )

            # Perform cross-validation
            cv_scores_mse = cross_val_score(base_model, X_encoded, y,
                                          scoring='neg_mean_squared_error',
                                          cv=cv)
            cv_scores_r2 = cross_val_score(base_model, X_encoded, y,
                                         scoring='r2',
                                         cv=cv)

            # Store cross-validation results
            cv_results[name] = {
                'MSE': -cv_scores_mse.mean(),
                'MSE_std': cv_scores_mse.std(),
                'R2': cv_scores_r2.mean(),
                'R2_std': cv_scores_r2.std()
            }

            # Wrap model with BoundedRegressor and train on full training set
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
            print(f"CV       - MSE: {cv_results[name]['MSE']:.4f} (±{cv_results[name]['MSE_std']:.4f})")
            print(f"CV       - R2:  {cv_results[name]['R2']:.4f} (±{cv_results[name]['R2_std']:.4f})")

            # Create density plots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
            
            # Training set plot
            hex1 = create_density_plot(
                y_train, train_pred,
                f'{name} - Training Set\nR² = {train_r2:.4f}',
                ax1
            )

            # Test set plot
            hex2 = create_density_plot(
                y_test, test_pred,
                f'{name} - Test Set\nR² = {test_r2:.4f}',
                ax2
            )

            # Add statistics text box
            stats_text = (
                f'Training:\n'
                f'MSE: {train_mse:.2f}\n'
                f'R²: {train_r2:.4f}\n\n'
                f'Test:\n'
                f'MSE: {test_mse:.2f}\n'
                f'R²: {test_r2:.4f}\n\n'
                f'Cross-Validation:\n'
                f'MSE: {cv_results[name]["MSE"]:.2f} ±{cv_results[name]["MSE_std"]:.2f}\n'
                f'R²: {cv_results[name]["R2"]:.4f} ±{cv_results[name]["R2_std"]:.4f}'
            )
            
            # Add text box with statistics
            plt.figtext(0.02, 0.02, stats_text, fontsize=8, 
                       bbox=dict(facecolor='white', alpha=0.8))

            # Adjust layout
            plt.suptitle(f'{name} - Actual vs Predicted pLDDT', y=1.02)
            plt.tight_layout()
            
            # Save plot
            plot_path = os.path.join(figure_output_path, f'{name.replace(" ", "_")}_actual_vs_predicted_density.svg')
            plt.savefig(plot_path, dpi=300, format='svg', bbox_inches='tight')
            plt.close()

        # Test with specific sequences
        print("\nTesting with specific sequences...")
        test_sequences = ['DDFSKQLQQS', 'VDFSKELENS', 'FDFSPELQNS', 'SPPSKELQNA', 'MDFSKELHNS']
        original_plddt = [74.8, 87.94, 36.34, 39.87, 53.35]

        # Create test data
        test_data = [
            {'sequence': seq, 'true_plddt': plddt}
            for seq, plddt in zip(test_sequences, original_plddt)
        ]

        # Get predictions and explanations for each sequence
        print("\n=== Predictions and Explanations ===")
        results = []

        for sequence_data in test_data:
            print(f"\nAnalyzing Sequence: {sequence_data['sequence']}")
            print(f"True pLDDT: {sequence_data['true_plddt']}")
            print("=" * 80)

            sequence_results = {
                'sequence': sequence_data['sequence'],
                'true_plddt': sequence_data['true_plddt']
            }

            for name, model in models.items():
                try:
                    lime_exp = get_lime_explanations(
                        model, X_train, sequence_data, onehot, name
                    )
                    pred = model.predict(onehot.transform([encode_sequence(sequence_data['sequence'])]))[0]
                    sequence_results[f'{name}_prediction'] = pred
                    sequence_results[f'{name}_error'] = abs(pred - sequence_data['true_plddt'])
                except Exception as e:
                    print(f"Error analyzing with {name}: {str(e)}")

            results.append(sequence_results)
            print("\n" + "="*80)

        # Create summary DataFrame
        results_df = pd.DataFrame(results)

        # Calculate and display model performance
        print("\n=== Model Performance Summary ===")
        for name in models.keys():
            mean_error = results_df[f'{name}_error'].mean()
            print(f"{name} Average Absolute Error: {mean_error:.2f}")

        # Save results
        print("\nSaving results...")
        results_df.to_csv('sequence_predictions_summary.csv', index=False)

        # Create results directory
        results_dir = os.path.join(figure_output_path, 'feature_importance_results')
        os.makedirs(results_dir, exist_ok=True)

        # Save results for each model
        for name, model in models.items():
            print(f"\nSaving feature importance results for {name}...")

            # Save standard feature importance
            save_feature_importance_results(model, X_encoded, y, feature_names, name, results_dir)

            # Save SHAP results
            save_shap_results(model, X_encoded, feature_names, name, results_dir)

            # Save LIME results for each test sequence
            for sequence_data in test_data:
                save_lime_results(model, X_train, sequence_data, onehot, name, results_dir)

        print("\nAll results have been saved to:", results_dir)

        print("\nAnalysis completed successfully!")

    except Exception as e:
        print(f"Error during execution: {str(e)}")
        raise
