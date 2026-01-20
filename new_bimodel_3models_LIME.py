import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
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
        """Create two-body interaction features"""
        n_positions = len(sequences[0])
        features = []
        feature_names = []
        
        for seq in sequences:
            seq_features = []
            for pos1, pos2 in itertools.combinations(range(n_positions), 2):
                aa1, aa2 = seq[pos1], seq[pos2]
                feature_val = 1 if (aa1 == aa2) else 0
                seq_features.append(feature_val)
                if len(feature_names) < (n_positions * (n_positions - 1)) // 2:
                    feature_names.append(f"interaction_{pos1+1}_{pos2+1}")
            features.append(seq_features)
            
        return np.array(features), feature_names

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
        
        return X

    def explain_prediction(self, sequence, num_features=10):
        """Explain prediction using LIME with human-readable output"""
        X = self.prepare_features([sequence])
        
        # Scale features for neural network
        if isinstance(self, NeuralNetModel):
            X_for_pred = self.scaler.transform(X)
            prediction = self.model.predict(X_for_pred)[0]
        else:
            prediction = self.model.predict(X)[0]
        
        # Initialize LIME explainer
        explainer = LimeTabularExplainer(
            X,
            feature_names=self.feature_names,
            mode='regression',
            discretize_continuous=False
        )
        
        # Generate LIME explanation with more features initially
        explanation = explainer.explain_instance(
            X[0],
            self.model.predict,
            num_features=100  # Request more features initially
        )
        
        # Get explanation list and filter out zero-importance features
        exp_list = [(feature, imp) for feature, imp in explanation.as_list() if abs(imp) > 1e-10]
        
        # Sort by absolute importance and take top 10
        sorted_exp = sorted(exp_list, key=lambda x: abs(x[1]), reverse=True)[:num_features]
        
        # Print human-readable explanation
        print(f"\nAnalysis for sequence: {sequence}")
        print(f"Model type: {self.__class__.__name__}")
        print(f"Predicted pLDDT score: {prediction:.2f}")
        print(f"\nTop {num_features} most influential factors:")
        print("-" * 60)
        
        for feature, importance in sorted_exp:
            # Parse the feature name
            if feature.startswith('pos'):
                # Handle one-body features
                position = int(feature.split('_')[0][3:])  # Extract position number
                aa = feature.split('_')[1].split(' ')[0]  # Get amino acid
                actual_aa = sequence[position-1]  # Get actual AA at this position
                
                if importance > 0:
                    explanation_text = (
                        f"Position {position} ({actual_aa}): "
                        f"The presence of {aa} at this position contributes +{abs(importance):.2f} to the score"
                    )
                else:
                    explanation_text = (
                        f"Position {position} ({actual_aa}): "
                        f"The presence of {aa} at this position contributes {importance:.2f} to the score"
                    )
            else:
                # Handle two-body interaction features
                try:
                    positions = feature.split('_')[1:]
                    pos1, pos2 = int(positions[0]), int(positions[1].split(' ')[0])
                    aa1, aa2 = sequence[pos1-1], sequence[pos2-1]
                    if importance > 0:
                        explanation_text = (
                            f"Interaction between positions {pos1} and {pos2} "
                            f"({aa1}-{aa2}): Contributes +{importance:.2f} to the score"
                        )
                    else:
                        explanation_text = (
                            f"Interaction between positions {pos1} and {pos2} "
                            f"({aa1}-{aa2}): Contributes {importance:.2f} to the score"
                        )
                except (IndexError, ValueError):
                    continue
            
            print(f"• {explanation_text}")
        
        print("\nInterpretation guide:")
        print("- Features are sorted by absolute importance (most influential first)")
        print("- Positive values indicate favorable features")
        print("- Negative values indicate unfavorable features")
        print("- Larger absolute values indicate stronger effects")
            
        return explanation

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
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        self.model.fit(X_train_scaled, y_train)
        self.plot_predictions(X_train_scaled, X_test_scaled, y_train, y_test)
        return self.model.predict(X_test_scaled)

def main():
    # Data path
    data_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/combined_sequence_plddt_results.csv'
    
    # Load data
    print("\nLoading and preparing data...")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    print(f"pLDDT range: [{df['mean_plddt'].min():.2f}, {df['mean_plddt'].max():.2f}]")
    
    # New sequences to test
    test_sequences = {
        "DDFSKQLQQS": 77.84,
        "MDVGKLYQEA": 77.08,
        "SDPGKQYQNS": 43.01
    }
    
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
    
    # Train each model and collect predictions
    results = {}
    for name, model in models.items():
        print(f"\n{'='*20} {name} Model {'='*20}")
        
        # Train model
        test_predictions = model.train(X_train, y_train, X_test, y_test)
        
        # Prepare features for new sequences
        X_new = model.prepare_features(list(test_sequences.keys()))
        
        # Make predictions
        if isinstance(model, NeuralNetModel):
            X_new = model.scaler.transform(X_new)
        predictions = model.model.predict(X_new)
        
        # Store results
        results[name] = {'predictions': {}}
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
    
    # Print comparison
    print("\nModel Comparison Summary:")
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

if __name__ == "__main__":
    main()
