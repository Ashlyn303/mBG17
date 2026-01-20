import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import itertools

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
        
    def _generate_features(self, sequences):
        """
        Generate position-specific features for sequences.
        Only includes single positions, pairs, and triplets at specific positions.
        """
        features = []
        max_length = max(len(seq) for seq in sequences)
        
        for sequence in sequences:
            seq_features = {}
            
            # 1. Single amino acid at specific positions
            for pos, aa in enumerate(sequence):
                feat_name = f'pos{pos+1}_{aa}'
                seq_features[feat_name] = 1
            
            # 2. Pair-wise interactions at specific positions
            if self.max_interaction_order >= 2:
                for i in range(len(sequence)):
                    for j in range(i + 1, len(sequence)):
                        feat_name = f'pair_pos{i+1}_{sequence[i]}_pos{j+1}_{sequence[j]}'
                        seq_features[feat_name] = 1
            
            # 3. Three-body interactions at specific positions
            if self.max_interaction_order == 3:
                for i in range(len(sequence)):
                    for j in range(i + 1, len(sequence)):
                        for k in range(j + 1, len(sequence)):
                            feat_name = f'triplet_pos{i+1}_{sequence[i]}_pos{j+1}_{sequence[j]}_pos{k+1}_{sequence[k]}'
                            seq_features[feat_name] = 1
            
            features.append(seq_features)
            
            # Store feature names only once
            if not self.feature_names:
                self.feature_names = list(seq_features.keys())
        
        # Convert to DataFrame and fill missing values with 0
        feature_df = pd.DataFrame(features)
        feature_df = feature_df.fillna(0)
        
        return feature_df
    
    def fit(self, sequences, plddt_values):
        """
        Train the XGBoost model on the sequence features.
        """
        # Generate features
        X = self._generate_features(sequences)
        y = np.array(plddt_values)
        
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
        
        # Calculate metrics
        train_pred = self.xgb_model.predict(X_train)
        val_pred = self.xgb_model.predict(X_val)
        
        metrics = {
            'Train RMSE': np.sqrt(mean_squared_error(y_train, train_pred)),
            'Validation RMSE': np.sqrt(mean_squared_error(y_val, val_pred)),
            'Train R2': r2_score(y_train, train_pred),
            'Validation R2': r2_score(y_val, val_pred)
        }
        
        return metrics
    
    def predict(self, sequences):
        """
        Predict pLDDT values for new sequences.
        """
        if not self.xgb_model:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        X = self._generate_features(sequences)
        return self.xgb_model.predict(X)
    
    def get_feature_importance(self):
        """
        Get feature importance scores from the trained model.
        """
        if not self.xgb_model or not self.feature_names:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        importance_scores = self.xgb_model.feature_importances_
        feature_importance = dict(zip(self.feature_names, importance_scores))
        
        # Group importance by feature type
        importance_by_type = {
            'Single AA positions': sum(score for feat, score in feature_importance.items() 
                                    if feat.startswith('pos') and '_pos' not in feat)
        }
        
        if self.max_interaction_order >= 2:
            importance_by_type['Pair positions'] = sum(score for feat, score in feature_importance.items() 
                                                     if 'pair_pos' in feat)
        
        if self.max_interaction_order == 3:
            importance_by_type['Triplet positions'] = sum(score for feat, score in feature_importance.items() 
                                                        if 'triplet_pos' in feat)
        
        return {
            'feature_importance': feature_importance,
            'importance_by_type': importance_by_type
        }

def main():
    # Read the CSV file
    #df = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB1_sequence_plddt_results.csv')
    df = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_figure/LIB2_sequence_plddt_results.csv')
    # Initialize the model
    print("\nInitializing model with specified interaction order...")
    model = ProteinClusterExpansion(max_interaction_order=2)  # Change this value to 1, 2, or 3
    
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
    
    # Get feature importance
    importance_data = model.get_feature_importance()
    
    # Print importance by feature type
    print("\nFeature Importance by Type:")
    for feat_type, importance in importance_data['importance_by_type'].items():
        print(f"{feat_type}: {importance:.4f}")
    
    # Print top 10 most important individual features
    print("\nTop 10 Most Important Features:")
    sorted_features = sorted(
        importance_data['feature_importance'].items(), 
        key=lambda x: x[1], 
        reverse=True
    )[:10]
    for feature, importance_score in sorted_features:
        print(f"{feature}: {importance_score:.4f}")

if __name__ == "__main__":
    main()
