import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer
import itertools
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

class ProteinSequenceModel:
    def __init__(self):
        self.label_encoders = {}
        self.amino_acids = list('ACDEFGHIKLMNPQRSTVWY')  # 20 standard amino acids
        self.model = None
        self.feature_names = None
        
    def _create_one_body_features(self, sequences):
        """Create one-body interaction features (individual amino acid positions)"""
        n_positions = len(sequences[0])  # Assuming all sequences are same length (10 a.a.)
        features = []
        feature_names = []
        
        for seq in sequences:
            seq_features = []
            for pos in range(n_positions):
                # One-hot encode each position
                for aa in self.amino_acids:
                    feature_val = 1 if seq[pos] == aa else 0
                    seq_features.append(feature_val)
                    if len(feature_names) < n_positions * len(self.amino_acids):
                        feature_names.append(f"pos{pos+1}_{aa}")
            features.append(seq_features)
            
        return np.array(features), feature_names

    def _create_two_body_features(self, sequences):
        """Create two-body interaction features (pairwise interactions)"""
        n_positions = len(sequences[0])
        features = []
        feature_names = []
        
        for seq in sequences:
            seq_features = []
            # Consider all pairs of positions
            for pos1, pos2 in itertools.combinations(range(n_positions), 2):
                aa1, aa2 = seq[pos1], seq[pos2]
                # Create feature name for this interaction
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
        
        # Combine features
        X = np.hstack([one_body_features, two_body_features])
        self.feature_names = one_body_names + two_body_names
        
        return X

    def plot_predictions(self, X_train, X_test, y_train, y_test):
        """Create scatter plots of actual vs predicted pLDDT scores with density coloring"""
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde
        
        # Make predictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Function to create density scatter plot
        def density_scatter(x, y, ax, title):
            # Calculate point density
            xy = np.vstack([x, y])
            density = gaussian_kde(xy)(xy)
            
            # Sort points by density
            idx = density.argsort()
            x, y, density = x[idx], y[idx], density[idx]
            
            # Create scatter plot
            scatter = ax.scatter(x, y, c=density, s=50, alpha=0.5, cmap='viridis')
            
            # Add colorbar
            plt.colorbar(scatter, ax=ax, label='Density')
            
            # Add diagonal line
            min_val = min(min(x), min(y))
            max_val = max(max(x), max(y))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
            
            # Calculate R² score
            r2 = r2_score(x, y)
            
            # Add labels and title
            ax.set_xlabel('Actual pLDDT')
            ax.set_ylabel('Predicted pLDDT')
            ax.set_title(f'{title}\nR² = {r2:.3f}')
            ax.legend()
        
        # Create training set plot
        density_scatter(y_train, y_train_pred, ax1, 'Training Set')
        
        # Create test set plot
        density_scatter(y_test, y_test_pred, ax2, 'Test Set')
        
        # Adjust layout and display
        plt.tight_layout()
        plt.show()
        
        # Print statistical summary
        print("\nStatistical Summary:")
        print("-" * 40)
        print("Training Set:")
        print(f"R² Score: {r2_score(y_train, y_train_pred):.3f}")
        print(f"Mean Absolute Error: {mean_absolute_error(y_train, y_train_pred):.3f}")
        print(f"Root Mean Squared Error: {np.sqrt(mean_squared_error(y_train, y_train_pred)):.3f}")
        print("\nTest Set:")
        print(f"R² Score: {r2_score(y_test, y_test_pred):.3f}")
        print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_test_pred):.3f}")
        print(f"Root Mean Squared Error: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.3f}")

    def train(self, data_path):
        """Train the XGBoost model"""
        # Load data
        df = pd.read_csv(data_path)
        sequences = df['chain_b_sequence'].values
        y = df['mean_plddt'].values
        
        # Prepare features
        X = self.prepare_features(sequences)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Initialize and train XGBoost model
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # Plot predictions
        self.plot_predictions(X_train, X_test, y_train, y_test)
        
        # Initialize LIME explainer
        self.explainer = LimeTabularExplainer(
            X_train,
            feature_names=self.feature_names,
            mode='regression'
        )
        
        return X_test, y_test
    
    def predict(self, sequence):
        """Predict pLDDT for a new sequence"""
        X = self.prepare_features([sequence])
        prediction = self.model.predict(X)[0]
        return prediction
    
    def explain_prediction(self, sequence, num_features=10):
        """Explain a prediction using LIME with human-readable output"""
        X = self.prepare_features([sequence])
        prediction = self.model.predict(X)[0]
        
        # Generate LIME explanation
        explanation = self.explainer.explain_instance(
            X[0], 
            self.model.predict, 
            num_features=num_features
        )
        
        # Print human-readable explanation
        print(f"\nAnalysis for sequence: {sequence}")
        print(f"Predicted pLDDT score: {prediction:.2f}")
        print("\nKey factors influencing the prediction:")
        print("-" * 60)
        
        for feature, importance in explanation.as_list():
            # Parse the feature name, handling the LIME output format
            feature_parts = feature.split('_')
            if feature_parts[0].startswith('pos'):
                # Handle one-body features
                position = int(feature_parts[0][3:])  # Extract position number
                aa = feature_parts[1].split(' ')[0]  # Get amino acid, removing the '<= 0.00' part
                actual_aa = sequence[position-1]  # Get actual AA at this position
                
                if importance > 0:
                    explanation_text = (
                        f"Position {position} ({actual_aa}): "
                        f"The absence of {aa} at this position contributes +{abs(importance):.2f} to the score"
                    )
                else:
                    explanation_text = (
                        f"Position {position} ({actual_aa}): "
                        f"The absence of {aa} at this position contributes {importance:.2f} to the score"
                    )
            else:
                # Handle two-body interaction features
                # Extract positions from interaction feature name
                try:
                    positions = feature_parts[1:]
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
                    # If we can't parse the interaction feature, skip it
                    continue
            
            print(f"• {explanation_text}")
        
        print("\nInterpretation guide:")
        print("- Positive values indicate favorable features")
        print("- Negative values indicate unfavorable features")
        print("- Larger absolute values indicate stronger effects")
        print("- The explanation shows how the absence/presence of specific amino acids")
        print("  at each position influences the predicted pLDDT score")
            
        return explanation

# Usage example:
def main():
    # Initialize model
    model = ProteinSequenceModel()
    
    # Train model
    X_test, y_test = model.train('/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/combined_sequence_plddt_results.csv')    

    # Example prediction for a new sequence
    new_sequence = "ABCDEFGHIJ"  # Replace with actual 10 a.a. sequence
    prediction = model.predict(new_sequence)
    print(f"\nPredicted pLDDT for sequence {new_sequence}: {prediction:.2f}")
    
    # Generate explanation
    explanation = model.explain_prediction(new_sequence)

if __name__ == "__main__":
    main()
