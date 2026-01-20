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

def train_and_evaluate_with_cv(X_train, X_test, y_train, y_test, model_class, model_name, param_grid, n_splits=5):
    kf_train = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    kf_test = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    print(f"Starting GridSearchCV for {model_name}...")
    grid_search = GridSearchCV(model_class(), param_grid, cv=kf_train, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"\n{model_name} Best Hyperparameters:")
    print(grid_search.best_params_)
    
    best_model = grid_search.best_estimator_

    # Cross-validation on training set
    print(f"\n{model_name} Cross-Validation Results on Training Set:")
    cv_train_mse_scores = -cross_val_score(best_model, X_train, y_train, cv=kf_train, scoring='neg_mean_squared_error')
    cv_train_r2_scores = cross_val_score(best_model, X_train, y_train, cv=kf_train, scoring='r2')
    
    print(f"  Mean Training CV MSE: {np.mean(cv_train_mse_scores):.4f} (+/- {np.std(cv_train_mse_scores) * 2:.4f})")
    print(f"  Mean Training CV R-squared: {np.mean(cv_train_r2_scores):.4f} (+/- {np.std(cv_train_r2_scores) * 2:.4f})")

    # Cross-validation on test set
    print(f"\n{model_name} Cross-Validation Results on Test Set:")
    cv_test_mse_scores = -cross_val_score(best_model, X_test, y_test, cv=kf_test, scoring='neg_mean_squared_error')
    cv_test_r2_scores = cross_val_score(best_model, X_test, y_test, cv=kf_test, scoring='r2')
    
    print(f"  Mean Test CV MSE: {np.mean(cv_test_mse_scores):.4f} (+/- {np.std(cv_test_mse_scores) * 2:.4f})")
    print(f"  Mean Test CV R-squared: {np.mean(cv_test_r2_scores):.4f} (+/- {np.std(cv_test_r2_scores) * 2:.4f})")
    
    # Train on full training set and evaluate on full test set
    best_model.fit(X_train, y_train)
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print(f"\n{model_name} Full Set Performance:")
    print(f"  Training MSE: {train_mse:.4f}")
    print(f"  Training R-squared: {train_r2:.4f}")
    print(f"  Test MSE: {test_mse:.4f}")
    print(f"  Test R-squared: {test_r2:.4f}")
    
    return best_model, (cv_train_mse_scores, cv_train_r2_scores), (cv_test_mse_scores, cv_test_r2_scores), (train_mse, train_r2), (test_mse, test_r2)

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
    
    return importance_df

def get_lime_explanation(model, X_train, X_test, feature_names, instance):
    explainer = lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['pLDDT'],
        mode='regression'
    )
    exp = explainer.explain_instance(instance, model.predict, num_features=10)
    return exp

def get_global_explanations(models, X_encoded, feature_names):
    """Generate global explanations for all models using multiple methods"""
    
    for model_name, model in models.items():
        print(f"\n=== Global Explanations for {model_name} ===")
        
        # 1. SHAP Values (Global)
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
        
        # 2. Partial Dependence Plots for top features
        top_features = shap_df['feature'].head(3).tolist()
        print("\nGenerating Partial Dependence Plots for top 3 features...")
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for idx, feature in enumerate(top_features):
            feature_idx = list(feature_names).index(feature)
            
            # Using PartialDependenceDisplay instead of partial_dependence
            display = PartialDependenceDisplay.from_estimator(
                model,
                X_encoded,
                [feature_idx],
                ax=axes[idx],
                kind='average'
            )
            axes[idx].set_title(f"PDP: {decode_feature(feature)}")
        
        plt.tight_layout()
        plt.savefig(f"pdp_{model_name}.png")
        plt.close()
        
        # 3. Global Feature Interactions (SHAP)
        print("\nCalculating feature interactions...")
        if isinstance(shap_values, np.ndarray):  # For non-tree models
            try:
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

def predict_plddt_with_lime_and_global(sequences, models, onehot, X_train):
    """Predict pLDDT scores with both local and global explanations"""
    if isinstance(sequences, str):
        sequences = [sequences]
    
    sequences = [seq1(seq) if any(len(aa) == 3 for aa in seq.split()) else seq for seq in sequences]
    
    print("Encoding test sequences...")
    encoded_sequences = np.array([encode_sequence(seq) for seq in sequences])
    encoded_sequences = onehot.transform(encoded_sequences)
    
    feature_names = onehot.get_feature_names_out()
    
    predictions = {}
    lime_explanations = {}
    
    for model_name, model in models.items():
        print(f"\nProcessing {model_name}...")
        predictions[model_name] = model.predict(encoded_sequences)
        lime_explanations[model_name] = []
        
        print(f"\n=== {model_name} Explanations with Global Context ===")
        for i, seq in enumerate(sequences):
            print(f"\nAnalyzing sequence {i+1}/{len(sequences)}: {seq}")
            
            # Get LIME explanation
            exp = get_lime_explanation(model, X_train, encoded_sequences, feature_names, encoded_sequences[i])
            lime_explanations[model_name].append(exp)
            
            print(f"Predicted pLDDT: {predictions[model_name][i]:.2f}")
            print("\nLocal importance (LIME) vs Global importance (SHAP):")
            
            # Get SHAP values for this instance
            try:
                explainer = shap.KernelExplainer(model.predict, shap.sample(X_train, 100))
                shap_values = explainer.shap_values(encoded_sequences[i:i+1])
                
                for feature, local_imp in exp.as_list():
                    feature_idx = list(feature_names).index(feature)
                    global_imp = np.abs(shap_values).mean(0)[feature_idx]
                    
                    decoded_feature = decode_lime_feature(feature)
                    print(f"{decoded_feature:<30} Local: {local_imp:>8.4f} Global: {global_imp:>8.4f}")
            except Exception as e:
                print(f"Warning: Could not calculate SHAP values for this instance: {str(e)}")
    
    return predictions, lime_explanations
if __name__ == '__main__':
    print("Starting model training and evaluation...")
    
    # Load data from PDB files
    pdb_directory = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001'
    print(f"Loading PDB files from: {pdb_directory}")
    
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
                'hidden_layer_sizes': [(100, 50), (50, 50)],
                'alpha': [0.03],
                'learning_rate_init': [0.01]
            }
        }

        # Train models with cross-validation and hyperparameter tuning
        print("\nTraining models with cross-validation...")
        models = {}
        cv_results = {}
        train_results = {}
        test_results = {}

        for name, model_class in [('Random Forest', RandomForestRegressor), 
                                ('XGBoost', xgb.XGBRegressor), 
                                ('Neural Network', MLPRegressor)]:
            print(f"\nTraining {name}...")
            models[name], train_cv_scores, test_cv_scores, train_metrics, test_metrics = train_and_evaluate_with_cv(
                X_train, X_test, y_train, y_test, model_class, name, param_grids[name]
            )
            cv_results[name] = {
                'train': {'MSE': train_cv_scores[0], 'R2': train_cv_scores[1]},
                'test': {'MSE': test_cv_scores[0], 'R2': test_cv_scores[1]}
            }
            train_results[name] = {'MSE': train_metrics[0], 'R2': train_metrics[1]}
            test_results[name] = {'MSE': test_metrics[0], 'R2': test_metrics[1]}

        # Print summary of results
        print("\n=== Summary of Results ===")
        for name in models.keys():
            print(f"\n{name}:")
            print("Cross-Validation Results:")
            print(f"  Training - Mean MSE: {np.mean(cv_results[name]['train']['MSE']):.4f}, "
                  f"Mean R2: {np.mean(cv_results[name]['train']['R2']):.4f}")
            print(f"  Test     - Mean MSE: {np.mean(cv_results[name]['test']['MSE']):.4f}, "
                  f"Mean R2: {np.mean(cv_results[name]['test']['R2']):.4f}")
            print("Full Set Results:")
            print(f"  Training - MSE: {train_results[name]['MSE']:.4f}, "
                  f"R2: {train_results[name]['R2']:.4f}")
            print(f"  Test     - MSE: {test_results[name]['MSE']:.4f}, "
                  f"R2: {test_results[name]['R2']:.4f}")

        # Get feature importance and global explanations using the full dataset
        print("\nCalculating feature importance and global explanations...")
        feature_names = onehot.get_feature_names_out()
        for name, model in models.items():
            print(f"\nFeature Importance for {name}:")
            get_feature_importance(model, X_encoded, y, feature_names, name)
        
        get_global_explanations(models, X_encoded, feature_names)

        print("\nFinding top 5 sequences with highest predicted pLDDT...")
        
        # Use existing sequences from the dataset
        all_sequences = sequences
        
        # Encode all sequences
        print("Encoding sequences for prediction...")
        encoded_all_sequences = np.array([encode_sequence(seq) for seq in all_sequences])
        encoded_all_sequences = onehot.transform(encoded_all_sequences)
        
        # Make predictions with each model
        predictions_df = pd.DataFrame({
            'sequence': all_sequences
        })
        
        for name, model in models.items():
            print(f"\nMaking predictions with {name}...")
            predictions = model.predict(encoded_all_sequences)
            predictions_df[f'{name}_predicted_plddt'] = predictions
        
        # Get top 5 sequences for each model
        print("\n=== Top 5 Sequences by Model ===")
        for name in models.keys():
            print(f"\n{name} Top 5 Sequences:")
            top_5 = predictions_df.nlargest(5, f'{name}_predicted_plddt')
            print(top_5[['sequence', f'{name}_predicted_plddt']].to_string())
            
            # Save the results to a CSV file
            top_5.to_csv(f'top_5_sequences_{name}.csv', index=False)
        
        # Find sequences that appear in top predictions across multiple models
        print("\n=== Consensus Top Sequences ===")
        consensus_df = pd.DataFrame()
        for name in models.keys():
            top_10 = predictions_df.nlargest(10, f'{name}_predicted_plddt')
            consensus_df = pd.concat([consensus_df, pd.DataFrame({'sequence': top_10['sequence']})], ignore_index=True)
        
        consensus_sequences = consensus_df['sequence'].value_counts().head()
        print("\nSequences appearing most frequently in top predictions across all models:")
        for seq in consensus_sequences.index:
            print(f"\nSequence: {seq}")
            print("Predicted pLDDT scores:")
            for name in models.keys():
                mask = predictions_df['sequence'] == seq
                if mask.any():
                    pred = predictions_df.loc[mask, f'{name}_predicted_plddt'].iloc[0]
                    print(f"  {name}: {pred:.2f}")
                else:
                    print(f"  {name}: Sequence not found in predictions")

        # Save all predictions to a CSV file
        print("\nSaving all predictions to 'all_predictions.csv'...")
        predictions_df.to_csv('all_predictions.csv', index=False)

        # Save consensus results to a CSV file
        consensus_results = pd.DataFrame({
            'sequence': consensus_sequences.index,
            'frequency': consensus_sequences.values
        })
        
        for name in models.keys():
            consensus_results[f'{name}_predicted_plddt'] = consensus_results['sequence'].apply(
                lambda seq: predictions_df.loc[predictions_df['sequence'] == seq, f'{name}_predicted_plddt'].iloc[0]
                if (predictions_df['sequence'] == seq).any() else None
            )
        consensus_results.to_csv('consensus_top_sequences.csv', index=False)

        print("\nResults have been saved to:")
        print("- 'all_predictions.csv' (all sequences and their predicted pLDDT scores)")
        print("- 'consensus_top_sequences.csv' (sequences appearing in top predictions across models)")
        for name in models.keys():
            print(f"- 'top_5_sequences_{name}.csv' (top 5 sequences for {name})")

        # Test with example sequences
        print("\nTesting with example sequences...")
        test_sequences = ['DDFSKQLQQS', 'MDVGKLYQEA', 'GDVSKQYQAA', 
                         'DDDYSKDDDD', 'AAAAAAAAAA', 'DDFLDDFLDD']
        
        try:
            predicted_plddts, lime_explanations = predict_plddt_with_lime_and_global(
                test_sequences, models, onehot, X_train
            )
            
            print("\nPrediction Results:")
            for i, seq in enumerate(test_sequences):
                print(f"\nSequence: {seq}")
                for model_name, preds in predicted_plddts.items():
                    print(f"  {model_name} Predicted pLDDT: {preds[i]:.2f}")
                    
        except Exception as e:
            print(f"Error during prediction: {str(e)}")

    except Exception as e:
        print(f"Error during execution: {str(e)}")
        raise

    print("\nScript completed successfully!")
