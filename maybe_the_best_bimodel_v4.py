#%%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
from lime import lime_tabular
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from abc import ABC, abstractmethod
from collections import defaultdict

'---Image settings-----'
size = 25
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
plt.rc('xtick.major', width=3)     # x axis tick width
plt.rc('ytick.major', width=3)     # y axis tick width
plt.rc('xtick.major', size=8)      # x axis tick length
plt.rc('ytick.major', size=8)      # y axis tick length
plt.rc('xtick.minor', width=1.5)   # minor tick width
plt.rc('ytick.minor', width=1.5)   # minor tick width
plt.rc('xtick.minor', size=4)      # minor tick length
plt.rc('ytick.minor', size=4)      # minor tick length
mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

class BaseProteinModel(ABC):
    """Base class for all protein prediction models"""
    def __init__(self):
        self.model = None
        self.train_predictions = None
        self.train_actuals = None
        self.val_predictions = None
        self.val_actuals = None
        self.cv_results = None

    @abstractmethod
    def train(self, X_train, X_val, y_train, y_val):
        pass

    def predict(self, X):
        return self.model.predict(X)

    def cross_validate(self, X, y, n_splits=5):
        """Perform k-fold cross-validation
        
        Parameters:
        -----------
        X : array-like
            Training data
        y : array-like
            Target values
        n_splits : int, default=5
            Number of folds for cross-validation
            
        Returns:
        --------
        dict
            Dictionary containing cross-validation metrics
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = {
            'rmse': [],
            'r2': [],
            'train_rmse': [],
            'train_r2': []
        }

        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train_fold = X.iloc[train_idx] if isinstance(X, pd.DataFrame) else X[train_idx]
            X_val_fold = X.iloc[val_idx] if isinstance(X, pd.DataFrame) else X[val_idx]
            y_train_fold = y[train_idx]
            y_val_fold = y[val_idx]

            # Train the model
            self.train(X_train_fold, X_val_fold, y_train_fold, y_val_fold)

            # Make predictions
            train_pred = self.predict(X_train_fold)
            val_pred = self.predict(X_val_fold)

            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(y_train_fold, train_pred))
            train_r2 = r2_score(y_train_fold, train_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val_fold, val_pred))
            val_r2 = r2_score(y_val_fold, val_pred)

            # Store scores
            cv_scores['train_rmse'].append(train_rmse)
            cv_scores['train_r2'].append(train_r2)
            cv_scores['rmse'].append(val_rmse)
            cv_scores['r2'].append(val_r2)

        # Calculate and store mean and std of CV scores
        self.cv_results = {
            'mean_train_rmse': np.mean(cv_scores['train_rmse']),
            'std_train_rmse': np.std(cv_scores['train_rmse']),
            'mean_train_r2': np.mean(cv_scores['train_r2']),
            'std_train_r2': np.std(cv_scores['train_r2']),
            'mean_val_rmse': np.mean(cv_scores['rmse']),
            'std_val_rmse': np.std(cv_scores['rmse']),
            'mean_val_r2': np.mean(cv_scores['r2']),
            'std_val_r2': np.std(cv_scores['r2'])
        }

        return self.cv_results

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
        X_combined = np.vstack((X_train, X_val)) if isinstance(X_train, np.ndarray) else pd.concat([X_train, X_val])
        y_combined = np.concatenate((y_train, y_val))
        
        self.model.fit(X_combined, y_combined)

class NeuralNetworkModel(BaseProteinModel):
    def train(self, X_train, X_val, y_train, y_val):
        self.model = MLPRegressor(
            hidden_layer_sizes=(100, 50),
            activation='relu',
            solver='adam',
            random_state=42,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        )
        
        # Combine training and validation sets for NN
        X_combined = np.vstack((X_train, X_val)) if isinstance(X_train, np.ndarray) else pd.concat([X_train, X_val])
        y_combined = np.concatenate((y_train, y_val))
        
        self.model.fit(X_combined, y_combined)

class ModelAnalyzer:
    def __init__(self, models_dict):
        """
        Initialize with a dictionary of trained models
        Args:
            models_dict: Dictionary with model names as keys and trained ProteinClusterExpansion instances as values
        """
        self.models = models_dict
        self.lime_results = {}
        self.combined_analysis = None
        
    def analyze_sequence(self, sequence, num_features=100):
        """
        Analyze a sequence using LIME across all models
        """
        all_explanations = {}
        
        for model_name, model in self.models.items():
            result = model.predict_sequence(sequence, explain=True, num_features=num_features)
            all_explanations[model_name] = result['explanation']
            
        self.lime_results = all_explanations
        return self._analyze_explanations()
    
    def _analyze_explanations(self):
        """
        Compare and analyze LIME explanations across models
        """
        # Create a dictionary to store feature importance across models
        feature_importance = defaultdict(lambda: defaultdict(float))
        feature_appearance = defaultdict(int)
        
        # Collect all features and their importances across models
        for model_name, explanations in self.lime_results.items():
            for feature_type, features in explanations.items():
                for feature, importance in features:
                    feature_importance[feature][model_name] = importance
                    feature_appearance[feature] += 1
        
        # Convert to DataFrame for easier analysis
        importance_df = pd.DataFrame.from_dict(feature_importance, orient='index')
        importance_df['appearances'] = importance_df.index.map(feature_appearance)
        importance_df['mean_abs_importance'] = importance_df.abs().mean(axis=1)
        importance_df['std_importance'] = importance_df.std(axis=1)
        importance_df['feature_type'] = importance_df.index.map(
            lambda x: 'single' if '_pos' not in x else 'pair' if 'pair_pos' in x else 'triplet'
        )
        
        # Sort by mean absolute importance
        importance_df = importance_df.sort_values('mean_abs_importance', ascending=False)
        
        self.combined_analysis = importance_df
        
        # Generate analysis summary
        analysis = {
            'consistent_features': self._get_consistent_features(importance_df),
            'model_specific_features': self._get_model_specific_features(importance_df),
            'position_analysis': self._analyze_positions(importance_df),
            'importance_correlation': self._calculate_correlations(),
            'feature_type_summary': self._summarize_feature_types(importance_df)
        }
        
        return analysis
    
    def _get_consistent_features(self, df, threshold=0.8):
        """Identify features that are consistently important across models"""
        consistent = df[df['appearances'] == len(self.models)].copy()
        consistent['agreement_score'] = 1 - (consistent['std_importance'] / consistent['mean_abs_importance'])
        return consistent[consistent['agreement_score'] > threshold].sort_values('mean_abs_importance', ascending=False)
    
    def _get_model_specific_features(self, df):
        """Identify features that are uniquely important in specific models"""
        return df[df['appearances'] == 1].sort_values('mean_abs_importance', ascending=False)
    
    def _analyze_positions(self, df):
        """Analyze which positions appear most frequently in important features"""
        position_importance = defaultdict(float)
        
        for feature in df.index:
            if 'pos' in feature:
                positions = [int(pos.split('_')[0][3:]) for pos in feature.split('_') if pos.startswith('pos')]
                importance = df.loc[feature, 'mean_abs_importance']
                for pos in positions:
                    position_importance[pos] += importance
        
        return dict(sorted(position_importance.items(), key=lambda x: x[1], reverse=True))
    
    def _calculate_correlations(self):
        """Calculate correlation between model predictions"""
        features = list(self.lime_results[list(self.models.keys())[0]].keys())
        correlations = {}
        
        for feature_type in features:
            feature_data = {}
            for model_name, explanations in self.lime_results.items():
                feature_values = dict(explanations[feature_type])
                feature_data[model_name] = feature_values
            
            corr_df = pd.DataFrame(feature_data).corr()
            correlations[feature_type] = corr_df
            
        return correlations
    
    def _summarize_feature_types(self, df):
        """Summarize importance by feature type"""
        return df.groupby('feature_type').agg({
            'mean_abs_importance': ['mean', 'std'],
            'appearances': 'mean'
        })

    def plot_importance_comparison(self, top_n=20):
        """Create visualization of feature importance comparison"""
        import matplotlib.pyplot as plt
        
        top_features = self.combined_analysis.head(top_n)
        model_names = list(self.models.keys())
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        # Plot 1: Feature importance comparison across models
        for model in model_names:
            axes[0].scatter(range(top_n), top_features[model], label=model, alpha=0.7)
        
        axes[0].set_xticks(range(top_n))
        axes[0].set_xticklabels(top_features.index, rotation=45, ha='right')
        axes[0].set_ylabel('Feature Importance')
        axes[0].set_title('Top Feature Importance Comparison Across Models')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Position importance
        position_importance = self._analyze_positions(self.combined_analysis)
        positions = list(position_importance.keys())
        importances = list(position_importance.values())
        
        axes[1].bar(positions, importances)
        axes[1].set_xlabel('Position')
        axes[1].set_ylabel('Cumulative Importance')
        axes[1].set_title('Position-wise Importance Analysis')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

# Example usage:
def analyze_models(sequence, models_dict):
    analyzer = ModelAnalyzer(models_dict)
    analysis = analyzer.analyze_sequence(sequence)
    
    print("\nConsistent Features Across Models:")
    print(analyzer.combined_analysis[['mean_abs_importance', 'std_importance', 'appearances']].head(10))
    
    print("\nPosition Analysis:")
    positions = analyzer._analyze_positions(analyzer.combined_analysis)
    for pos, importance in list(positions.items())[:5]:
        print(f"Position {pos}: {importance:.4f}")
    
    print("\nModel Correlations:")
    for feature_type, corr in analysis['importance_correlation'].items():
        print(f"\n{feature_type} correlations:")
        print(corr)
    
    # Create visualization
    fig = analyzer.plot_importance_comparison()
    return analyzer, analysis, fig

class ProteinClusterExpansion:
    def __init__(self, max_interaction_order=2, model_type='xgboost'):
        """
        Initialize the cluster expansion model.
        
        Parameters:
        -----------
        max_interaction_order : int
            Maximum order of amino acid interactions to consider (1, 2, or 3)
        model_type : str
            Type of model to use ('xgboost', 'randomforest', or 'neuralnetwork')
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
        self.cv_results = None
        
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
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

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
        ax1.plot([0, 100], [0, 100], 'r--', label='Perfect prediction')
        ax1.set_xlabel('Actual pLDDT')
        ax1.set_ylabel('Predicted pLDDT')
        ax1.set_title(f'{self.model_type.capitalize()} Training Set\nR² = {r2_score(self.model.train_actuals, self.model.train_predictions):.3f}')
        ax1.axis([0, 100, 0, 100])
        ax1.grid(True, alpha=0.3)
        
        # Add colorbar for training set
        cb1 = plt.colorbar(hb1, ax=ax1)
        cb1.set_label('$log_{10}$N [Count]')

        # Validation set plot
        hb2 = ax2.hexbin(self.model.val_actuals, self.model.val_predictions, **plot_params)
        ax2.plot([0, 100], [0, 100], 'r--', label='Perfect prediction')
        ax2.set_xlabel('Actual pLDDT')
        ax2.set_ylabel('Predicted pLDDT')
        ax2.set_title(f'{self.model_type.capitalize()} Validation Set\nR² = {r2_score(self.model.val_actuals, self.model.val_predictions):.3f}')
        ax2.axis([0, 100, 0, 100])
        ax2.grid(True, alpha=0.3)
        
        # Add colorbar for validation set
        cb2 = plt.colorbar(hb2, ax=ax2)
        cb2.set_label('$log_{10}$N [Count]')

        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, format='svg', bbox_inches='tight')
        plt.show()
            
    def predict_sequence(self, sequence, explain=False, num_features=100):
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
                # Initialize LIME explainer for any model type
                self.lime_explainer = lime_tabular.LimeTabularExplainer(
                    self.last_X_train.values,  # Store this during fit
                    feature_names=self.last_X_train.columns,
                    mode='regression'
                )
            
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
        
        return result
    
    def fit(self, sequences, plddt_values, perform_cv=True, n_splits=5):
        """
        Train the model on the sequence features with optional cross-validation.
        
        Parameters:
        -----------
        sequences : array-like
            Protein sequences
        plddt_values : array-like
            Target pLDDT values
        perform_cv : bool, default=True
            Whether to perform cross-validation
        n_splits : int, default=5
            Number of folds for cross-validation
            
        Returns:
        --------
        dict
            Dictionary containing model metrics
        """
        # Generate features
        X = self._generate_features(sequences)
        y = np.array(plddt_values)
        
        self.feature_names = X.columns.tolist()
        
        print(f"\nFeature Statistics:")
        print(f"Total number of features: {X.shape[1]}")
        
        # Print feature type counts
        pos_single = len([col for col in X.columns if col.startswith('pos') and '_pos' not in col])
        pos_pair = len([col for col in X.columns if 'pair_pos' in col])
        pos_triplet = len([col for col in X.columns if 'triplet_pos' in col])
        
        print("\nPosition-specific features:")
        print(f"Single AA positions: {pos_single}")
        if self.max_interaction_order >= 2:
            print(f"Pair positions: {pos_pair}")
        if self.max_interaction_order == 3:
            print(f"Triplet positions: {pos_triplet}")

        # Perform cross-validation if requested
        if perform_cv:
            print("\nPerforming cross-validation...")
            self.cv_results = self.model.cross_validate(X, y, n_splits=n_splits)
            
            print("\nCross-validation Results:")
            print(f"Mean Training RMSE: {self.cv_results['mean_train_rmse']:.4f} ± {self.cv_results['std_train_rmse']:.4f}")
            print(f"Mean Training R²: {self.cv_results['mean_train_r2']:.4f} ± {self.cv_results['std_train_r2']:.4f}")
            print(f"Mean Validation RMSE: {self.cv_results['mean_val_rmse']:.4f} ± {self.cv_results['std_val_rmse']:.4f}")
            print(f"Mean Validation R²: {self.cv_results['mean_val_r2']:.4f} ± {self.cv_results['std_val_r2']:.4f}")

        # Final train-test split for the best model
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Store last training data for LIME
        self.last_X_train = X_train
        
        # Train the final model
        print("\nTraining final model...")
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
        
        # Calculate final metrics
        final_metrics = {
            'Train RMSE': np.sqrt(mean_squared_error(y_train, self.model.train_predictions)),
            'Validation RMSE': np.sqrt(mean_squared_error(y_val, self.model.val_predictions)),
            'Train R2': r2_score(y_train, self.model.train_predictions),
            'Validation R2': r2_score(y_val, self.model.val_predictions)
        }
        
        if perform_cv:
            final_metrics['CV_Results'] = self.cv_results
        
        return final_metrics

def organize_lime_explanation(self, sequence, num_features=200):
    """
    Predict pLDDT value and organize LIME explanations by positive/negative importance
    
    Parameters:
    -----------
    sequence : str
        Input protein sequence
    num_features : int
        Number of features to include in LIME explanation
        
    Returns:
    --------
    dict
        Dictionary containing prediction and organized explanations
    """
    result = self.predict_sequence(sequence, explain=True, num_features=num_features)
    
    organized_explanation = {
        'positive': {
            'single_positions': [],
            'pairs': [],
            'triplets': []
        },
        'negative': {
            'single_positions': [],
            'pairs': [],
            'triplets': []
        }
    }
    
    if 'explanation' in result:
        for feature_type, features in result['explanation'].items():
            for feature, importance in features:
                target_dict = organized_explanation['positive' if importance > 0 else 'negative']
                if feature_type == 'single_positions':
                    target_dict['single_positions'].append((feature, importance))
                elif feature_type == 'pairs':
                    target_dict['pairs'].append((feature, importance))
                elif feature_type == 'triplets':
                    target_dict['triplets'].append((feature, importance))
    
    # Sort each category by absolute importance
    for sign in ['positive', 'negative']:
        for feature_type in organized_explanation[sign]:
            organized_explanation[sign][feature_type].sort(key=lambda x: abs(x[1]), reverse=True)
    
    return {
        'sequence': result['sequence'],
        'predicted_plddt': result['predicted_plddt'],
        'explanation': organized_explanation
    }

# Add to ProteinClusterExpansion class
ProteinClusterExpansion.organize_lime_explanation = organize_lime_explanation

# Example usage:
def print_organized_lime_results(model, sequence):
    result = model.organize_lime_explanation(sequence)
    
    print(f"\nSequence: {result['sequence']}")
    print(f"Predicted pLDDT: {result['predicted_plddt']:.2f}")
    
    for sign in ['positive', 'negative']:
        print(f"\n{sign.upper()} Contributions:")
        for feature_type in ['single_positions', 'pairs', 'triplets']:
            features = result['explanation'][sign][feature_type]
            if features:
                print(f"\n  {feature_type.replace('_', ' ').title()}:")
                for feature, importance in features:
                    print(f"  {feature}: {importance:.4f}")


def main():
    # Load your data
    data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB0_LIB1_LIB2_sequence_plddt_results.csv'
    # data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB1_LIB2_sequence_plddt_results.csv'
    # data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB1_sequence_plddt_results.csv'
    # data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB2_sequence_plddt_results.csv'
    # Read the CSV file
    df = pd.read_csv(data_path)
    
    # Dictionary to store models
    models_dict = {}
    
    # Train all three models
    for model_type in ['xgboost', 'randomforest', 'neuralnetwork']:
    # for model_type in ['xgboost', 'randomforest']:
        print(f"\n{'-'*50}")
        print(f"Training {model_type.upper()} model")
        print(f"{'-'*50}")
        
        # Initialize the model
        model = ProteinClusterExpansion(max_interaction_order=2, model_type=model_type)
        metrics = model.fit(
            sequences=df['chain_b_sequence'].values,
            plddt_values=df['mean_plddt'].values,
            perform_cv=True
        )
        
        models_dict[model_type] = model
        
        # Print performance metrics
        print("\nFinal Model Performance Metrics:")
        for metric_name, value in metrics.items():
            if metric_name != 'CV_Results':
                print(f"{metric_name}: {value:.4f}")
        
        # Plot the predictions
        print("\nGenerating prediction plots...")
        model.plot_predictions(save_path=f"/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/plddt_predictions_{model_type}.svg")
        
        # Example prediction
        test_sequence = "DDFSKQLQQS"
        result = model.predict_sequence(test_sequence, explain=True)
        
        print(f"\nPrediction for sequence: {result['sequence']}")
        print(f"Predicted pLDDT: {result['predicted_plddt']:.2f}")
        
        if 'explanation' in result:
            print("\nLocal Feature Importance (LIME explanation):")
            for feature_type, features in result['explanation'].items():
                if features:
                    print(f"\n{feature_type.replace('_', ' ').title()}:")
                    for feature, importance in features:
                        print(f"{feature}: {importance:.4f}")
                        
    # Analyze a test sequence using all models
    # test_sequence = "DDFSKQLQQS"  # Your test sequence
    # analyzer, analysis, fig = analyze_models(test_sequence, models_dict)
    
    test_sequence = "DDFSKQLQQS"
    for model_name, model in models_dict.items():
        print(f"\n{'-'*50}")
        print(f"{model_name.upper()} Model LIME Analysis")
        print(f"{'-'*50}")
        print_organized_lime_results(model, test_sequence)
        analyzer, analysis, fig = analyze_models(test_sequence, models_dict)

    
        # Print detailed analysis
        print("\nFeature Type Summary:")
        print(analysis['feature_type_summary'])
        
        print("\nTop Consistent Features:")
        consistent = analysis['consistent_features']
        print(consistent.head())
    
    # Save the comparison plot
    fig.savefig('/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/model_comparison.png', dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    main()
        
#%% 
