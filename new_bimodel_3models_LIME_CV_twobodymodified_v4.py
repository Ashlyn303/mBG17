import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from lime.lime_tabular import LimeTabularExplainer
import itertools
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

class BaseProteinModel:
    def __init__(self):
        self.amino_acids = list('ACDEFGHIKLMNPQRSTVWY')
        self.feature_names = None
        self.model = None
        self.cv_results = None        

    def _create_one_body_features(self, sequences):
        """Create one-body interaction features"""
        n_positions = len(sequences[0])
        features = []
        feature_names = []
        
        for seq in sequences:
            seq_features = []
            for pos in range(n_positions):
                for aa in self.amino_acids:
                    feature_val = 1 if seq[pos] == aa else 0
                    seq_features.append(feature_val)
                    if len(feature_names) < n_positions * len(self.amino_acids):
                        feature_names.append(f"pos{pos+1}_{aa}")
            features.append(seq_features)
            
        return np.array(features), feature_names

    def _create_two_body_features(self, sequences):
        """Create two-body interaction features considering all possible amino acid pairs at all position combinations"""
        n_positions = len(sequences[0])
        features = []
        feature_names = []
        
        # Generate all possible amino acid pairs
        aa_pairs = list(itertools.product(self.amino_acids, self.amino_acids))
        
        # Calculate expected number of features for verification
        n_position_pairs = (n_positions * (n_positions - 1)) // 2
        n_aa_pairs = len(aa_pairs)
        expected_features_per_seq = n_position_pairs * n_aa_pairs
        print(f"\nTwo-body feature generation details:")
        print(f"Number of position pairs: {n_position_pairs}")
        print(f"Number of amino acid pairs: {n_aa_pairs}")
        print(f"Expected features per sequence: {expected_features_per_seq}")
        
        for seq in sequences:
            seq_features = []
            current_feature = 0
            
            # Generate features for all position pairs
            for pos1 in range(n_positions):
                for pos2 in range(pos1 + 1, n_positions):
                    aa1, aa2 = seq[pos1], seq[pos2]
                    
                    # For each possible amino acid pair at these positions
                    for pair_aa1, pair_aa2 in aa_pairs:
                        # Feature is 1 if both positions match the amino acid pair
                        feature_val = 1 if (aa1 == pair_aa1 and aa2 == pair_aa2) else 0
                        seq_features.append(feature_val)
                        
                        # Generate feature name only once
                        if len(feature_names) < expected_features_per_seq:
                            feature_name = f"interaction_{pos1+1}_{pos2+1}_{pair_aa1}{pair_aa2}"
                            feature_names.append(feature_name)
                        
                        current_feature += 1
                        
                        # Debug output for first sequence
                        if len(features) == 0 and current_feature <= 5:
                            print(f"Sample feature: {feature_names[-1]} = {feature_val}")
            
            features.append(seq_features)
        
        # Verify feature count
        actual_features = len(feature_names)
        print(f"\nFeature verification:")
        print(f"Actual features generated: {actual_features}")
        print(f"Expected features: {expected_features_per_seq}")
        if actual_features != expected_features_per_seq:
            print("WARNING: Feature count mismatch!")
        
        # Verify shape of feature array
        features_array = np.array(features)
        print(f"Feature array shape: {features_array.shape}")
        
        # Sample some feature names for verification
        print("\nSample feature names:")
        for i in range(min(5, len(feature_names))):
            print(f"{i}: {feature_names[i]}")
            
        return features_array, feature_names

    def prepare_features(self, sequences):
        """Combine one-body and two-body features"""
        one_body_features, one_body_names = self._create_one_body_features(sequences)
        two_body_features, two_body_names = self._create_two_body_features(sequences)
        
        X = np.hstack([one_body_features, two_body_features])
        self.feature_names = one_body_names + two_body_names
        
        print(f"\nFeature shapes for {self.__class__.__name__}:")
        print(f"One-body: {one_body_features.shape}")
        print(f"Two-body: {two_body_features.shape}")
        print(f"Combined: {X.shape}")
        print(f"Total number of features: {len(self.feature_names)}")
        print(f"Number of amino acid pairs considered: {len(self.amino_acids) * len(self.amino_acids)}")
        
        return X
        
    def explain_prediction(self, sequence, num_features=10):
        """LIME explanation using sliding windows to ensure coverage of all positions"""
        X = self.prepare_features([sequence])
        
        # Scale features for neural network
        if isinstance(self, NeuralNetModel):
            X_for_pred = self.scaler.transform(X)
            prediction = self.model.predict(X_for_pred)[0]
        else:
            prediction = self.model.predict(X)[0]
        
        # Function to fix dimensions for prediction
        def predict_with_dims(x):
            if len(x.shape) == 1:
                x = x.reshape(1, -1)
            return self.model.predict(x)
        
        # Initialize containers for results
        all_exp_list = []
        seen_features = set()
        
        # Define overlapping windows of positions to analyze
        windows = [
            # Short-range windows (sliding window of size 4)
            (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (7, 10),
            
            # Medium-range windows (sliding window of size 6)
            (1, 6), (2, 7), (3, 8), (4, 9), (5, 10),
            
            # Long-range specific windows targeting missing pairs
            (1, 7), (1, 8), (1, 9), (1, 10),  # Position 1 to end
            (2, 8), (2, 9), (2, 10),          # Position 2 to end
            (3, 9), (3, 10),                  # Position 3 to end
            (4, 10),                          # Position 4 to end
            
            # Full sequence windows with different starting points
            (1, 10), (2, 10), (3, 10), (4, 10),
            
            # Overlapping large windows
            (1, 8), (2, 9), (3, 10),
            
            # Special windows for problematic regions
            (1, 6, 10),  # Three points: start, middle, end
            (2, 7, 10),  # Three points: early, middle, end
            
            # Additional windows for validation
            (5, 8), (6, 9), (7, 10)  # Short windows at the end
        ]

        # For each window, create a feature mask and run LIME
        for window in windows:
            # Print appropriate window description
            if len(window) == 2:
                print(f"\nAnalyzing window positions {window[0]}-{window[1]}...")
            else:
                print(f"\nAnalyzing multi-point window positions {window}...")
            
            # Create mask for features in this window
            feature_mask = []
            window_feature_names = []
            
            for i, feature_name in enumerate(self.feature_names):
                include_feature = False
                
                if feature_name.startswith('pos'):
                    pos = int(feature_name.split('_')[0][3:])
                    if len(window) == 2:
                        start_pos, end_pos = window
                        include_feature = start_pos <= pos <= end_pos
                    else:
                        # For 3-point windows, check if position falls between any two points
                        window_points = sorted(window)
                        include_feature = any(w1 <= pos <= w2 
                                            for w1, w2 in zip(window_points, window_points[1:]))
                        
                elif feature_name.startswith('interaction'):
                    parts = feature_name.split('_')
                    pos1, pos2 = int(parts[1]), int(parts[2])
                    
                    if len(window) == 2:
                        start_pos, end_pos = window
                        include_feature = (start_pos <= pos1 <= end_pos and 
                                         start_pos <= pos2 <= end_pos)
                    else:
                        # For 3-point windows, check if both positions fall between any two points
                        window_points = sorted(window)
                        include_feature = any(
                            w1 <= pos1 <= w2 and w1 <= pos2 <= w2
                            for w1, w2 in zip(window_points, window_points[1:])
                        )
                
                if include_feature:
                    feature_mask.append(i)
                    window_feature_names.append(feature_name)
                    
            # Skip if no features found for this window
            if not feature_mask:
                print(f"No features found for window {window}, skipping...")
                continue
                
            # Create window-specific explainer
            X_window = X[:, feature_mask]
            
            explainer = LimeTabularExplainer(
                X_window,
                feature_names=window_feature_names,
                mode='regression',
                discretize_continuous=False,
                random_state=42
            )
            
            # Create prediction function for this window
            other_indices = list(set(range(X.shape[1])) - set(feature_mask))
            
            def predict_window(x_window):
                if len(x_window.shape) == 1:
                    x_window = x_window.reshape(1, -1)
                x_full = np.zeros((x_window.shape[0], X.shape[1]))
                x_full[:, feature_mask] = x_window
                x_full[:, other_indices] = np.tile(X[0, other_indices], (x_window.shape[0], 1))
                return predict_with_dims(x_full)
            
            # Get explanation for this window
            try:
                explanation = explainer.explain_instance(
                    X_window[0],
                    predict_window,
                    num_features=min(2000, len(window_feature_names)),
                    num_samples=5000
                )
                
                # Add new features to global list
                for feature, importance in explanation.as_list():
                    if abs(importance) > 1e-6 and feature not in seen_features:
                        all_exp_list.append((feature, importance))
                        seen_features.add(feature)
                        
            except Exception as e:
                print(f"Error analyzing window {window}: {e}")
                continue
        # Process all explanations
        one_body_exp = []
        two_body_exp = []
        position_pairs_in_lime = set()
        pair_importances = {}
        
        for feature, importance in all_exp_list:
            if feature.startswith('pos'):
                try:
                    position = int(feature.split('_')[0][3:])
                    aa = feature.split('_')[1].split(' ')[0]
                    actual_aa = sequence[position-1]
                    
                    explanation_text = (
                        f"Position {position} ({actual_aa}): "
                        f"The presence of {aa} at this position contributes "
                        f"{'+' if importance > 0 else ''}{importance:.2f} to the score"
                    )
                    one_body_exp.append((explanation_text, abs(importance)))
                except Exception as e:
                    print(f"Error processing one-body feature {feature}: {e}")
                
            elif feature.startswith('interaction'):
                try:
                    parts = feature.split('_')
                    pos1 = int(parts[1])
                    pos2 = int(parts[2])
                    position_pairs_in_lime.add((pos1, pos2))
                    
                    pair_key = (pos1, pos2)
                    pair_importances[pair_key] = pair_importances.get(pair_key, 0) + abs(importance)
                    
                    aa_pair = parts[3].split(' ')[0]
                    pair_aa1, pair_aa2 = aa_pair[0], aa_pair[1]
                    actual_aa1, actual_aa2 = sequence[pos1-1], sequence[pos2-1]
                    
                    explanation_text = (
                        f"Interaction between positions {pos1} and {pos2} "
                        f"({actual_aa1}-{actual_aa2}): The amino acid pair {pair_aa1}-{pair_aa2} "
                        f"contributes {'+' if importance > 0 else ''}{importance:.2f} to the score"
                    )
                    two_body_exp.append((explanation_text, abs(importance)))
                except Exception as e:
                    print(f"Error processing two-body feature {feature}: {e}")
        
        # Calculate missing pairs
        all_possible_pairs = set((i, j) 
                               for i in range(1, len(sequence)) 
                               for j in range(i + 1, len(sequence) + 1))
        missing_pairs = all_possible_pairs - position_pairs_in_lime
        
        # Sort explanations
        one_body_exp.sort(key=lambda x: x[1], reverse=True)
        two_body_exp.sort(key=lambda x: x[1], reverse=True)
        
        # Print analysis
        print(f"\nAnalysis for sequence: {sequence}")
        print(f"Model type: {self.__class__.__name__}")
        print(f"Predicted pLDDT score: {prediction:.2f}")
        
        print("\nFeature Processing Results:")
        print(f"Total unique features found: {len(seen_features)}")
        print(f"One-body explanations found: {len(one_body_exp)}")
        print(f"Two-body explanations found: {len(two_body_exp)}")
        
        print("\nPosition pair coverage analysis:")
        print(f"Total possible pairs: {len(all_possible_pairs)}")
        print(f"Pairs found in LIME: {len(position_pairs_in_lime)}")
        print(f"Missing pairs: {len(missing_pairs)}")
        if missing_pairs:
            print("Missing position pairs:", sorted(list(missing_pairs)))
        
        print("\nTop position pairs by total importance:")
        sorted_pairs = sorted(pair_importances.items(), key=lambda x: x[1], reverse=True)
        for pair, importance in sorted_pairs[:10]:
            print(f"Positions {pair}: Total importance = {importance:.2f}")
        
        if one_body_exp:
            print(f"\nTop {min(num_features, len(one_body_exp))} most influential single position factors:")
            print("-" * 80)
            for explanation, _ in one_body_exp[:num_features]:
                print(f"• {explanation}")
        
        if two_body_exp:
            print(f"\nTop {min(num_features, len(two_body_exp))} most influential position pair interactions:")
            print("-" * 80)
            for explanation, _ in two_body_exp[:num_features]:
                print(f"• {explanation}")
        
        print("\nInterpretation guide:")
        print("- Features are sorted by absolute importance (most influential first)")
        print("- Positive values indicate favorable features")
        print("- Negative values indicate unfavorable features")
        print("- Larger absolute values indicate stronger effects")
            
        return explanation, one_body_exp, two_body_exp

    def plot_predictions(self, X_train, X_test, y_train, y_test):
        """Create scatter plots with density coloring"""
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        def density_scatter(x, y, ax, title):
            xy = np.vstack([x, y])
            density = gaussian_kde(xy)(xy)

            idx = density.argsort()
            x, y, density = x[idx], y[idx], density[idx]

            scatter = ax.scatter(x, y, c=density, s=50, alpha=0.5, cmap='viridis')
            plt.colorbar(scatter, ax=ax, label='Density')

            min_val = min(min(x), min(y))
            max_val = max(max(x), max(y))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--')

            r2 = r2_score(x, y)
            ax.set_xlabel('Actual pLDDT')
            ax.set_ylabel('Predicted pLDDT')
            ax.set_title(f'{title}\nR² = {r2:.3f}')

        density_scatter(y_train, y_train_pred, ax1, f'{self.__class__.__name__} - Training Set')
        density_scatter(y_test, y_test_pred, ax2, f'{self.__class__.__name__} - Test Set')

        plt.tight_layout()
        #plt.show()
        plt.savefig(f'/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/{self.__class__.__name__}.svg', dpi=300, format='svg', bbox_inches='tight')
        plt.close()

    def cross_validate(self, X, y, n_splits=5):
        """Perform k-fold cross-validation"""
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold_scores = {
            'r2': [],
            'mae': [],
            'rmse': []
        }

        print(f"\nPerforming {n_splits}-fold cross-validation for {self.__class__.__name__}...")

        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_fold_train, X_fold_val = X[train_idx], X[val_idx]
            y_fold_train, y_fold_val = y[train_idx], y[val_idx]

            # Scale features for neural network
            if isinstance(self, NeuralNetModel):
                scaler = StandardScaler()
                X_fold_train = scaler.fit_transform(X_fold_train)
                X_fold_val = scaler.transform(X_fold_val)

            # Train model on fold
            self.model.fit(X_fold_train, y_fold_train)

            # Make predictions
            y_pred = self.model.predict(X_fold_val)

            # Calculate metrics
            r2 = r2_score(y_fold_val, y_pred)
            mae = mean_absolute_error(y_fold_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_fold_val, y_pred))

            fold_scores['r2'].append(r2)
            fold_scores['mae'].append(mae)
            fold_scores['rmse'].append(rmse)

            print(f"Fold {fold}: R² = {r2:.3f}, MAE = {mae:.3f}, RMSE = {rmse:.3f}")

        # Calculate and store average metrics
        self.cv_results = {
            'r2_mean': np.mean(fold_scores['r2']),
            'r2_std': np.std(fold_scores['r2']),
            'mae_mean': np.mean(fold_scores['mae']),
            'mae_std': np.std(fold_scores['mae']),
            'rmse_mean': np.mean(fold_scores['rmse']),
            'rmse_std': np.std(fold_scores['rmse'])
        }

        print(f"\nCross-validation results for {self.__class__.__name__}:")
        print(f"R² = {self.cv_results['r2_mean']:.3f} ± {self.cv_results['r2_std']:.3f}")
        print(f"MAE = {self.cv_results['mae_mean']:.3f} ± {self.cv_results['mae_std']:.3f}")
        print(f"RMSE = {self.cv_results['rmse_mean']:.3f} ± {self.cv_results['rmse_std']:.3f}")

        return self.cv_results

class XGBoostModel(BaseProteinModel):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=5):
        super().__init__()
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42
        )
    def train(self, X_train, y_train, X_test, y_test):
        print("\nTraining XGBoost model...")
        # Perform cross-validation before final training
        self.cross_validate(X_train, y_train)
        
        # Train on full training set
        self.model.fit(X_train, y_train)
        self.plot_predictions(X_train, X_test, y_train, y_test)
        return self.model.predict(X_test) 
        
class RandomForestModel(BaseProteinModel):
    def __init__(self, n_estimators=200, max_depth=15):
        super().__init__()
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
    def train(self, X_train, y_train, X_test, y_test):
        print("\nTraining Random Forest model...")
        # Perform cross-validation before final training
        self.cross_validate(X_train, y_train)
        
        # Train on full training set
        self.model.fit(X_train, y_train)
        self.plot_predictions(X_train, X_test, y_train, y_test)
        return self.model.predict(X_test)

class NeuralNetModel(BaseProteinModel):
    def __init__(self, hidden_layer_sizes=(200, 100, 50)):
        super().__init__()
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=1000,
            learning_rate_init=0.01,
            activation='relu',
            random_state=42
        )
        self.scaler = StandardScaler()
        
    def train(self, X_train, y_train, X_test, y_test):
        print("\nTraining Neural Network model...")
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Perform cross-validation before final training
        self.cross_validate(X_train_scaled, y_train)
        
        # Train on full training set
        self.model.fit(X_train_scaled, y_train)
        self.plot_predictions(X_train_scaled, X_test_scaled, y_train, y_test)
        return self.model.predict(X_test_scaled)

def plot_cv_comparison(models, output_dir):
    """Plot cross-validation results comparison"""
    metrics = ['R²', 'MAE', 'RMSE']
    model_names = list(models.keys())
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, metric in enumerate(metrics):
        metric_key = metric.lower().replace('²', '2')
        means = [models[name].cv_results[f'{metric_key}_mean'] for name in model_names]
        stds = [models[name].cv_results[f'{metric_key}_std'] for name in model_names]
        
        axes[i].bar(model_names, means, yerr=stds, capsize=5)
        axes[i].set_title(f'{metric} Comparison')
        axes[i].set_ylabel(metric)
        axes[i].tick_params(axis='x', rotation=45)
        
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cv_comparison.svg', dpi=300, format='svg', bbox_inches='tight')
    plt.close()

def main():
    # Data path and output directory
    #data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/combined_sequence_plddt_results.csv'
    data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB1_sequence_plddt_results.csv'
    #data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB2_sequence_plddt_results.csv'
    output_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure'

    # New sequences to test (keeping the original test cases)
    test_sequences = {
        "DDFSKQLQQS": 77.84,
    }
    #test_sequences = {
    #    "DDFSKQLQQS": 77.84,
    #    "MDVGKLYQEA": 77.08,
    #    "SDPGKQYQNS": 43.01
    #}

    # Load data
    print("\nLoading and preparing data...")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    print(f"pLDDT range: [{df['mean_plddt'].min():.2f}, {df['mean_plddt'].max():.2f}]")

    # Initialize models with different parameters
    models = {
        'XGBoost': XGBoostModel(n_estimators=100, learning_rate=0.1, max_depth=5),
        'RandomForest': RandomForestModel(n_estimators=200, max_depth=15),
        'NeuralNet': NeuralNetModel(hidden_layer_sizes=(200, 100, 50))
    }

    # Prepare features once (same for all models)
    base_model = BaseProteinModel()
    X = base_model.prepare_features(df['chain_b_sequence'].values)
    y = df['mean_plddt'].values

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train each model and collect results
    results = {}
    for name, model in models.items():
        print(f"\n{'='*20} {name} Model {'='*20}")

        # Train model (includes cross-validation)
        test_predictions = model.train(X_train, y_train, X_test, y_test)

        # Store test set performance
        results[name] = {
            'test_r2': r2_score(y_test, test_predictions),
            'test_mae': mean_absolute_error(y_test, test_predictions),
            'test_rmse': np.sqrt(mean_squared_error(y_test, test_predictions)),
            'predictions': {}
        }

        # Prepare features for new sequences and make predictions
        X_new = model.prepare_features(list(test_sequences.keys()))

        if isinstance(model, NeuralNetModel):
            X_new_scaled = model.scaler.transform(X_new)
            predictions = model.model.predict(X_new_scaled)
        else:
            predictions = model.model.predict(X_new)

        # Store predictions and generate explanations for test sequences
        for seq, pred in zip(test_sequences.keys(), predictions):
            actual = test_sequences[seq]
            results[name]['predictions'][seq] = {
                'actual': actual,
                'predicted': pred,
                'difference': pred - actual
            }

            # Generate LIME explanation for each sequence
            print(f"\nGenerating explanation for sequence {seq} using {name}...")
            model.explain_prediction(seq)
            print("\n" + "="*60)

    # Plot cross-validation comparison
    plot_cv_comparison(models, output_dir)

    # Print cross-validation results
    print("\nCross-validation Results Summary:")
    print("=" * 80)
    print(f"{'Model':^15} {'CV R²':^20} {'CV MAE':^20} {'CV RMSE':^20}")
    print("-" * 80)

    for name, model in models.items():
        cv_r2 = f"{model.cv_results['r2_mean']:.3f}±{model.cv_results['r2_std']:.3f}"
        cv_mae = f"{model.cv_results['mae_mean']:.3f}±{model.cv_results['mae_std']:.3f}"
        cv_rmse = f"{model.cv_results['rmse_mean']:.3f}±{model.cv_results['rmse_std']:.3f}"
        print(f"{name:^15} {cv_r2:^20} {cv_mae:^20} {cv_rmse:^20}")

    # Print test sequence predictions comparison
    print("\nTest Sequence Predictions Comparison:")
    print("=" * 80)
    print(f"{'Sequence':<15} {'Model':^15} {'Actual':^10} {'Predicted':^10} {'Difference':^10} {'% Error':^10}")
    print("-" * 80)

    for sequence in test_sequences.keys():
        for model_name in results.keys():
            pred = results[model_name]['predictions'][sequence]
            percent_error = abs(pred['difference'] / pred['actual'] * 100)
            print(f"{sequence:<15} {model_name:^15} {pred['actual']:^10.2f} "
                  f"{pred['predicted']:^10.2f} {pred['difference']:^10.2f} {percent_error:^10.2f}%")
        print("-" * 80)

    # Print final test set performance comparison
    print("\nTest Set Performance Comparison:")
    print("=" * 80)
    print(f"{'Model':^15} {'Test R²':^15} {'Test MAE':^15} {'Test RMSE':^15}")
    print("-" * 80)

    for name, result in results.items():
        print(f"{name:^15} {result['test_r2']:^15.3f} {result['test_mae']:^15.3f} {result['test_rmse']:^15.3f}")

if __name__ == "__main__":
    main()
