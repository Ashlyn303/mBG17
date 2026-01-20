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
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from abc import ABC, abstractmethod

class BaseProteinModel(ABC):
    """Base class for all protein prediction models"""
    def __init__(self):
        self.model = None
        self.train_predictions = None
        self.train_actuals = None
        self.val_predictions = None
        self.val_actuals = None

    @abstractmethod
    def train(self, X_train, X_val, y_train, y_val):
        pass

    def predict(self, X):
        return self.model.predict(X)

class XGBoostModel(BaseProteinModel):
    def train(self, X_train, X_val, y_train, y_val):
        self.model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            early_stopping_rounds=10
        )
        
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

class RandomForestModel(BaseProteinModel):
    def train(self, X_train, X_val, y_train, y_val):
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # Combine training and validation sets for RF
        X_combined = np.vstack((X_train, X_val))
        y_combined = np.concatenate((y_train, y_val))
        
        self.model.fit(X_combined, y_combined)

class NeuralNetworkModel(BaseProteinModel):
    def train(self, X_train, X_val, y_train, y_val):
        self.model = MLPRegressor(
            hidden_layer_sizes=(100, 50),  # Two hidden layers
            activation='relu',
            solver='adam',
            random_state=42,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        )
        
        # Combine training and validation sets for NN
        X_combined = np.vstack((X_train, X_val))
        y_combined = np.concatenate((y_train, y_val))
        
        self.model.fit(X_combined, y_combined)

class ProteinClusterExpansion:
    def __init__(self, max_interaction_order=2, model_type='xgboost'):
        """
        Initialize the cluster expansion model.
        
        Parameters:
        max_interaction_order (int): Maximum order of amino acid interactions to consider (1, 2, or 3)
        model_type (str): Type of model to use ('xgboost', 'randomforest', or 'neuralnetwork')
        """
        if max_interaction_order not in [1, 2, 3]:
            raise ValueError("max_interaction_order must be 1, 2, or 3")
            
        self.model_type = model_type.lower()
        if self.model_type not in ['xgboost', 'randomforest', 'neuralnetwork']:
            raise ValueError("model_type must be 'xgboost', 'randomforest', or 'neuralnetwork'")
            
        self.max_interaction_order = max_interaction_order
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.lime_explainer = None
        self.unique_aas = None
        self.all_features = None
        
        # Initialize the selected model
        if self.model_type == 'xgboost':
            self.model = XGBoostModel()
        elif self.model_type == 'randomforest':
            self.model = RandomForestModel()
        else:  # neuralnetwork
            self.model = NeuralNetworkModel()
        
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

    def plot_predictions(self, save_path=None, gridsize=30):
        """
        Plot actual vs predicted pLDDT values using hexbin plots to show data density.
        
        Parameters:
        save_path (str, optional): Path to save the plot. If None, the plot will be displayed.
        gridsize (int, optional): Number of hexagons in each dimension of the plot. Default is 30.
        """
        if not hasattr(self.model, 'train_predictions'):
            raise ValueError("Model must be trained before plotting predictions.")

        # Create figure and axes
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Get overall min and max for consistent axes
        min_val = min(min(self.model.train_actuals), min(self.model.val_actuals))
        max_val = max(max(self.model.train_actuals), max(self.model.val_actuals))

        # Add some padding to the limits
        padding = (max_val - min_val) * 0.05
        min_val -= padding
        max_val += padding

        # Common plotting parameters
        plot_params = {
            'gridsize': gridsize,
            'extent': [min_val, max_val, min_val, max_val],
            'bins': 'log',  # Use logarithmic binning for better visualization
            'cmap': 'viridis',  # You can change this to other colormaps like 'YlOrRd', 'plasma', etc.
            'mincnt': 1  # Minimum number of points required to draw a hexagon
        }

        # Training set plot
        hb1 = ax1.hexbin(self.model.train_actuals, self.model.train_predictions, **plot_params)
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
        ax1.set_xlabel('Actual pLDDT')
        ax1.set_ylabel('Predicted pLDDT')
        ax1.set_title(f'{self.model_type.capitalize()} Training Set\nR² = {r2_score(self.model.train_actuals, self.model.train_predictions):.3f}')
        ax1.axis([min_val, max_val, min_val, max_val])
        ax1.grid(True, alpha=0.3)
        
        # Add colorbar for training set
        cb1 = plt.colorbar(hb1, ax=ax1)
        cb1.set_label('Count (log scale)')

        # Validation set plot
        hb2 = ax2.hexbin(self.model.val_actuals, self.model.val_predictions, **plot_params)
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
        ax2.set_xlabel('Actual pLDDT')
        ax2.set_ylabel('Predicted pLDDT')
        ax2.set_title(f'{self.model_type.capitalize()} Validation Set\nR² = {r2_score(self.model.val_actuals, self.model.val_predictions):.3f}')
        ax2.axis([min_val, max_val, min_val, max_val])
        ax2.grid(True, alpha=0.3)
        
        # Add colorbar for validation set
        cb2 = plt.colorbar(hb2, ax=ax2)
        cb2.set_label('Count (log scale)')

        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, format='svg', bbox_inches='tight')
        plt.show()
        
    def fit(self, sequences, plddt_values):
        """Train the model on the sequence features."""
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
        # Train the model
        self.model.train(X_train, X_val, y_train, y_val)
        
        # Store predictions
        self.model.train_predictions = self.model.predict(X_train)
        self.model.train_actuals = y_train
        self.model.val_predictions = self.model.predict(X_val)
        self.model.val_actuals = y_val
        
        # Initialize LIME explainer (if using XGBoost)
        self.lime_explainer = lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=X_train.columns,
            mode='regression'
        )
        
        # Calculate metrics
        metrics = {
            'Train RMSE': np.sqrt(mean_squared_error(y_train, self.model.train_predictions)),
            'Validation RMSE': np.sqrt(mean_squared_error(y_val, self.model.val_predictions)),
            'Train R2': r2_score(y_train, self.model.train_predictions),
            'Validation R2': r2_score(y_val, self.model.val_predictions)
        }
        
        return metrics
    
    def predict_sequence(self, sequence, explain=False, num_features=10):
        """Predict pLDDT value for a new sequence and optionally explain the prediction."""
        if not self.model:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        # Generate features for the sequence
        X = self._generate_features([sequence])
        
        # Make prediction
        prediction = float(self.model.predict(X)[0])
        
        result = {
            'sequence': sequence,
            'predicted_plddt': prediction
        }
        
        if explain:
            if self.lime_explainer is None:
                raise ValueError("LIME explainer not initialized. Train the model first.")
            
            # Generate LIME explanation
            exp = self.lime_explainer.explain_instance(
                X.values[0], 
                self.model.predict,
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
        elif explain:
            print(f"Feature importance explanation is only available for XGBoost model, not {self.model_type}")
        
        return result

def main():
    # Read the CSV file
    df = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB1_sequence_plddt_results.csv')
    
    # List of models to try
    # models = ['xgboost', 'randomforest', 'neuralnetwork']
    models = ['randomforest']

    for model_type in models:
        print(f"\n{'-'*50}")
        print(f"Training {model_type.upper()} model")
        print(f"{'-'*50}")
        
        # Initialize the model
        model = ProteinClusterExpansion(max_interaction_order=2, model_type=model_type)
        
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
        model.plot_predictions(save_path=f"/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/plddt_predictions_{model_type}.svg")
        print(f"Plots saved as 'plddt_predictions_{model_type}.png'")
        
        # Example prediction
        test_sequence = "DDFSKQLQQS"
        result = model.predict_sequence(test_sequence, explain=True, num_features=10)
        
        print(f"\nPrediction for sequence: {result['sequence']}")
        print(f"Predicted pLDDT: {result['predicted_plddt']:.2f}")
        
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
