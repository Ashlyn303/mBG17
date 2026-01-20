import pandas as pd
import numpy as np
from Bio.SeqUtils import ProtParamData
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import itertools

class ProteinFeatureExtractor:
    def __init__(self):
        """Initialize the feature extractor with amino acid properties."""
        # Common amino acid physical properties
        self.aa_properties = {
            'hydrophobicity': ProtParamData.kd,
            # Volume values in Å³ (from Handbook of Chemistry and Physics)
            'volume': {
                'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
                'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
                'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
                'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
            },
            'charge': {
                'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0,
                'Q': 0, 'E': -1, 'G': 0, 'H': 0.1, 'I': 0,
                'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0,
                'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0
            }
        }

    def _get_aa_property(self, aa, property_dict):
        """Get property value for an amino acid."""
        return property_dict.get(aa, 0)

    def extract_single_features(self, sequence):
        """Extract single amino acid features."""
        features = []
        for aa in sequence:
            features.extend([
                self._get_aa_property(aa, self.aa_properties['hydrophobicity']),
                self._get_aa_property(aa, self.aa_properties['volume']),
                self._get_aa_property(aa, self.aa_properties['charge'])
            ])
        return features

    def extract_pair_features(self, sequence, max_distance=3):
        """Extract pairwise interaction features within a given distance."""
        pair_features = []
        seq_length = len(sequence)  # Should be 10 for all sequences
        
        for i in range(seq_length):
            for d in range(1, min(max_distance + 1, seq_length - i)):
                aa1, aa2 = sequence[i], sequence[i + d]
                # Calculate pair interaction features
                hydrophobic_interaction = (
                    self._get_aa_property(aa1, self.aa_properties['hydrophobicity']) *
                    self._get_aa_property(aa2, self.aa_properties['hydrophobicity'])
                )
                charge_interaction = (
                    self._get_aa_property(aa1, self.aa_properties['charge']) *
                    self._get_aa_property(aa2, self.aa_properties['charge'])
                )
                volume_interaction = (
                    self._get_aa_property(aa1, self.aa_properties['volume']) *
                    self._get_aa_property(aa2, self.aa_properties['volume'])
                )
                pair_features.extend([
                    hydrophobic_interaction,
                    charge_interaction,
                    volume_interaction
                ])
        
        return pair_features

    def extract_features(self, sequence, max_distance=3):
        """Extract all features for a sequence."""
        if len(sequence) != 10:
            raise ValueError(f"Expected sequence length of 10, got {len(sequence)}")
            
        try:
            # Basic sequence properties
            prot = ProteinAnalysis(sequence)
            basic_features = [
                prot.molecular_weight(),
                prot.aromaticity(),
                prot.instability_index(),
                prot.isoelectric_point()
            ]
        except Exception as e:
            print(f"Warning: Could not calculate some basic properties for sequence: {sequence}")
            print(f"Error: {str(e)}")
            basic_features = [0, 0, 0, 0]  # Use defaults if calculation fails
        
        # Single amino acid features
        single_features = self.extract_single_features(sequence)
        
        # Pair interaction features
        pair_features = self.extract_pair_features(sequence, max_distance)
        
        return basic_features + single_features + pair_features

class ProteinPLDDTPredictor:
    def __init__(self, max_distance=3):
        """Initialize the predictor."""
        self.feature_extractor = ProteinFeatureExtractor()
        self.max_distance = max_distance
        self.scaler = StandardScaler()
        self.model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=200,  # Increased number of estimators
            max_depth=6,
            learning_rate=0.05,  # Reduced learning rate for better generalization
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )

    def prepare_features(self, sequences):
        """Convert sequences to feature matrices."""
        features = []
        for seq in sequences:
            seq_features = self.feature_extractor.extract_features(
                seq, self.max_distance
            )
            features.append(seq_features)
        return np.array(features)

    def fit(self, sequences, plddt_values):
        """Train the model."""
        # Prepare features
        X = self.prepare_features(sequences)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train XGBoost model
        self.model.fit(X_scaled, plddt_values)
        
        # Print feature importances
        feature_importance = self.model.feature_importances_
        print("\nTop 10 most important features:")
        for i in np.argsort(feature_importance)[-10:]:
            print(f"Feature {i}: {feature_importance[i]:.4f}")

    def predict(self, sequences):
        """Predict pLDDT values for new sequences."""
        X = self.prepare_features(sequences)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

def train_and_evaluate(csv_path, test_size=0.2):
    """Train and evaluate the model using data from a CSV file."""
    # Load data
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} sequences")
    
    # Verify sequence lengths
    seq_lengths = df['chain_b_sequence'].str.len()
    if not all(seq_lengths == 10):
        print("Warning: Not all sequences are 10 amino acids long!")
        print(f"Length distribution: \n{seq_lengths.value_counts()}")
    
    # Print some basic statistics
    print(f"\npLDDT statistics:")
    print(df['mean_plddt'].describe())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['chain_b_sequence'].values,
        df['mean_plddt'].values,
        test_size=test_size,
        random_state=42
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Initialize and train predictor
    predictor = ProteinPLDDTPredictor()
    predictor.fit(X_train, y_train)
    
    # Make predictions
    train_predictions = predictor.predict(X_train)
    test_predictions = predictor.predict(X_test)
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    train_r2 = r2_score(y_train, train_predictions)
    test_r2 = r2_score(y_test, test_predictions)
    
    return {
        'predictor': predictor,
        'metrics': {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_r2': train_r2,
            'test_r2': test_r2
        },
        'test_data': {
            'actual': y_test,
            'predicted': test_predictions
        }
    }

if __name__ == "__main__":
    # Set the correct file path
    csv_path = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB1_sequence_plddt_results.csv'
    
    # Train and evaluate the model
    results = train_and_evaluate(csv_path)
    
    # Print metrics
    print("\nModel Performance Metrics:")
    print(f"Training RMSE: {results['metrics']['train_rmse']:.4f}")
    print(f"Test RMSE: {results['metrics']['test_rmse']:.4f}")
    print(f"Training R²: {results['metrics']['train_r2']:.4f}")
    print(f"Test R²: {results['metrics']['test_r2']:.4f}")
    
    # Print some example predictions from the test set
    test_actual = results['test_data']['actual']
    test_predicted = results['test_data']['predicted']
    
    print("\nExample Predictions from Test Set:")
    print("Actual pLDDT\tPredicted pLDDT\tDifference")
    for actual, predicted in zip(test_actual[:5], test_predicted[:5]):
        print(f"{actual:.2f}\t\t{predicted:.2f}\t\t{(predicted-actual):.2f}")
