#%%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
from lime import lime_tabular
import itertools
import matplotlib.pyplot as plt
import seaborn as sns

class ProteinClusterExpansion:
    def __init__(self, max_interaction_order=2):
        """
        Initialize the cluster expansion model.
        
        Parameters:
        max_interaction_order (int): Maximum order of amino acid interactions to consider (1, 2, or 3)
        """
        if max_interaction_order not in [1, 2, 3]:
            raise ValueError("max_interaction_order must be 1, 2, or 3")
        self.max_interaction_order = max_interaction_order
        self.label_encoder = LabelEncoder()
        self.xgb_model = None
        self.feature_names = None
        self.lime_explainer = None
        self.unique_aas = None
        self.all_features = None
        # Store predictions and actual values for later plotting
        self.train_predictions = None
        self.train_actuals = None
        self.val_predictions = None
        self.val_actuals = None
        
    def _get_all_possible_features(self, sequences):
        """
        Generate a complete set of possible features based on sequences.
        """
        # Get all unique amino acids
        self.unique_aas = sorted(set(''.join(sequences)))
        
        # Get maximum sequence length
        max_length = max(len(seq) for seq in sequences)
        
        all_features = set()
        
        # Single positions
        for pos in range(max_length):
            for aa in self.unique_aas:
                all_features.add(f'pos{pos+1}_{aa}')
        
        # Pairs
        if self.max_interaction_order >= 2:
            for i in range(max_length):
                for j in range(i + 1, max_length):
                    for aa1 in self.unique_aas:
                        for aa2 in self.unique_aas:
                            all_features.add(f'pair_pos{i+1}_{aa1}_pos{j+1}_{aa2}')
        
        # Triplets
        if self.max_interaction_order == 3:
            for i in range(max_length):
                for j in range(i + 1, max_length):
                    for k in range(j + 1, max_length):
                        for aa1 in self.unique_aas:
                            for aa2 in self.unique_aas:
                                for aa3 in self.unique_aas:
                                    all_features.add(f'triplet_pos{i+1}_{aa1}_pos{j+1}_{aa2}_pos{k+1}_{aa3}')
        
        return sorted(list(all_features))
        
    def _generate_features(self, sequences):
        """
        Generate position-specific features for sequences.
        """
        if self.all_features is None:
            self.all_features = self._get_all_possible_features(sequences)
        
        features = []
        for sequence in sequences:
            seq_features = {feat: 0 for feat in self.all_features}
            
            # Single amino acid at specific positions
            for pos, aa in enumerate(sequence):
                feat_name = f'pos{pos+1}_{aa}'
                if feat_name in seq_features:
                    seq_features[feat_name] = 1
            
            # Pair-wise interactions
            if self.max_interaction_order >= 2:
                for i in range(len(sequence)):
                    for j in range(i + 1, len(sequence)):
                        feat_name = f'pair_pos{i+1}_{sequence[i]}_pos{j+1}_{sequence[j]}'
                        if feat_name in seq_features:
                            seq_features[feat_name] = 1
            
            # Three-body interactions
            if self.max_interaction_order == 3:
                for i in range(len(sequence)):
                    for j in range(i + 1, len(sequence)):
                        for k in range(j + 1, len(sequence)):
                            feat_name = f'triplet_pos{i+1}_{sequence[i]}_pos{j+1}_{sequence[j]}_pos{k+1}_{sequence[k]}'
                            if feat_name in seq_features:
                                seq_features[feat_name] = 1
            
            features.append(seq_features)
        
        # Convert to DataFrame
        feature_df = pd.DataFrame(features)
        return feature_df
    
    def plot_predictions(self, save_path=None):
        """
        Plot actual vs predicted pLDDT values for both training and validation sets.
        
        Parameters:
        save_path (str, optional): Path to save the plot. If None, the plot will be displayed.
        """
        if any(v is None for v in [self.train_predictions, self.train_actuals, 
                                 self.val_predictions, self.val_actuals]):
            raise ValueError("Model must be trained before plotting predictions.")
        
        # Create figure and axes
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot settings
        plot_settings = {
            'alpha': 0.5,
            's': 50
        }
        
        # Get overall min and max for consistent axes
        min_val = min(min(self.train_actuals), min(self.val_actuals))
        max_val = max(max(self.train_actuals), max(self.val_actuals))
        
        # Add some padding to the limits
        padding = (max_val - min_val) * 0.05
        min_val -= padding
        max_val += padding
        
        # Training set plot
        ax1.scatter(self.train_actuals, self.train_predictions, 
                   c='blue', label='Training data', **plot_settings)
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
        ax1.set_xlabel('Actual pLDDT')
        ax1.set_ylabel('Predicted pLDDT')
        ax1.set_title(f'Training Set\nR² = {r2_score(self.train_actuals, self.train_predictions):.3f}')
        ax1.legend()
        ax1.axis([min_val, max_val, min_val, max_val])
        ax1.grid(True, alpha=0.3)
        
        # Validation set plot
        ax2.scatter(self.val_actuals, self.val_predictions, 
                   c='green', label='Validation data', **plot_settings)
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
        ax2.set_xlabel('Actual pLDDT')
        ax2.set_ylabel('Predicted pLDDT')
        ax2.set_title(f'Validation Set\nR² = {r2_score(self.val_actuals, self.val_predictions):.3f}')
        ax2.legend()
        ax2.axis([min_val, max_val, min_val, max_val])
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        if save_path:
            plt.savefig(save_path, dpi=300, format='svg', bbox_inches='tight')
            plt.close()
            
    
    def fit(self, sequences, plddt_values):
        """
        Train the XGBoost model on the sequence features.
        """
        # Generate features
        X = self._generate_features(sequences)
        y = np.array(plddt_values)
        
        self.feature_names = X.columns.tolist()
        
        print(f"\nFeature Statistics:")
        print(f"Total number of features: {X.shape[1]}")
        
        # Count features by type
        pos_single = len([col for col in X.columns if col.startswith('pos') and '_pos' not in col])
        pos_pair = len([col for col in X.columns if 'pair_pos' in col])
        pos_triplet = len([col for col in X.columns if 'triplet_pos' in col])
        
        print("\nPosition-specific features:")
        print(f"Single AA positions: {pos_single}")
        if self.max_interaction_order >= 2:
            print(f"Pair positions: {pos_pair}")
        if self.max_interaction_order == 3:
            print(f"Triplet positions: {pos_triplet}")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Initialize and train XGBoost model
        self.xgb_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            early_stopping_rounds=10
        )
        
        # Train the model
        self.xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        # Initialize LIME explainer
        self.lime_explainer = lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=X_train.columns,
            mode='regression'
        )
        
        # Store predictions and actual values for plotting
        self.train_predictions = self.xgb_model.predict(X_train)
        self.train_actuals = y_train
        self.val_predictions = self.xgb_model.predict(X_val)
        self.val_actuals = y_val
        
        # Calculate metrics
        metrics = {
            'Train RMSE': np.sqrt(mean_squared_error(y_train, self.train_predictions)),
            'Validation RMSE': np.sqrt(mean_squared_error(y_val, self.val_predictions)),
            'Train R2': r2_score(y_train, self.train_predictions),
            'Validation R2': r2_score(y_val, self.val_predictions)
        }
        
        return metrics
    
    def predict_sequence(self, sequence, explain=False, num_features=10):
        """
        Predict pLDDT value for a new sequence and optionally explain the prediction.
        """
        if not self.xgb_model:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        # Generate features for the sequence
        X = self._generate_features([sequence])
        
        # Make prediction
        prediction = float(self.xgb_model.predict(X)[0])
        
        result = {
            'sequence': sequence,
            'predicted_pLDDT': prediction
        }
        
        if explain:
            if self.lime_explainer is None:
                raise ValueError("LIME explainer not initialized. Train the model first.")
            
            # Generate LIME explanation
            exp = self.lime_explainer.explain_instance(
                X.values[0], 
                self.xgb_model.predict,
                num_features=num_features
            )
            
            # Extract feature importances from LIME
            feature_weights = exp.as_list()
            
            # Organize explanations by feature type
            explanations = {
                'single_positions': [],
                'pairs': [],
                'triplets': []
            }
            
            for feature, weight in feature_weights:
                if feature.startswith('pos') and '_pos' not in feature:
                    explanations['single_positions'].append((feature, weight))
                elif 'pair_pos' in feature:
                    explanations['pairs'].append((feature, weight))
                elif 'triplet_pos' in feature:
                    explanations['triplets'].append((feature, weight))
            
            result['explanation'] = explanations
        
        return result

def main():
    # Read the CSV file
    #data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/combined_sequence_plddt_results.csv'
    data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB1_sequence_plddt_results.csv'
    #data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB2_sequence_plddt_results.csv'
    output_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure'
    
    df = pd.read_csv(data_path)
    
    # Initialize the model
    print("\nInitializing model with specified interaction order...")
    model = ProteinClusterExpansion(max_interaction_order=2)
    
    # Train the model
    print("Training model...")
    metrics = model.fit(
        sequences=df['chain_b_sequence'].values,
        plddt_values=df['mean_plddt'].values
    )
    
    # Print performance metrics
    print("\nModel Performance Metrics:")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")
    
    # Plot the predictions
    print("\nGenerating prediction plots...")
    model.plot_predictions(save_path=output_dir+"/plddt_predictions.svg")
    
    # Example of predicting a new sequence with explanation
    test_sequence = "DDFSKQLQQS"  # Example sequence
    result = model.predict_sequence(test_sequence, explain=True, num_features=10)
    
    print(f"\nPrediction for sequence: {result['sequence']}")
    print(f"Predicted pLDDT: {result['predicted_pLDDT']:.2f}")
    
    if 'explanation' in result:
        print("\nLocal Feature Importance (LIME explanation):")
        for feature_type, features in result['explanation'].items():
            if features:
                print(f"\n{feature_type.replace('_', ' ').title()}:")
                for feature, importance in features:
                    print(f"{feature}: {importance:.4f}")

if __name__ == "__main__":
    main()
# %%
