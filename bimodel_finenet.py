import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

def sequence_to_features(sequence):
    """Convert amino acid sequence to numerical features."""
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    features = {}
    
    # Count amino acids
    for aa in amino_acids:
        features[f'count_{aa}'] = sequence.count(aa)
    
    # Add positional information
    for i, aa in enumerate(sequence):
        features[f'pos_{i+1}'] = amino_acids.index(aa) / len(amino_acids)
    
    # Add physicochemical properties
    hydrophobic = 'AVILMFYW'
    charged = 'DEKR'
    polar = 'STNQ'
    
    features['hydrophobic_count'] = sum(1 for aa in sequence if aa in hydrophobic)
    features['charged_count'] = sum(1 for aa in sequence if aa in charged)
    features['polar_count'] = sum(1 for aa in sequence if aa in polar)
    
    return features

# Load data
data = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_figure/plddt_data.csv')

# Process sequences and create features
X_data = []
y_data = data['Average pLDDT'].values

for sequence in data['Sequence']:
    features = sequence_to_features(sequence)
    X_data.append(list(features.values()))

X_data = np.array(X_data)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.2, random_state=42
)

# Train Random Forest
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Train XGBoost
xgb_model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
xgb_model.fit(X_train, y_train)

# Get predictions
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)
xgb_train_pred = xgb_model.predict(X_train)
xgb_test_pred = xgb_model.predict(X_test)

# Print metrics
print("\nRandom Forest Results:")
print(f"Training R²: {r2_score(y_train, rf_train_pred):.4f}")
print(f"Test R²: {r2_score(y_test, rf_test_pred):.4f}")
print(f"Training RMSE: {np.sqrt(mean_squared_error(y_train, rf_train_pred)):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, rf_test_pred)):.4f}")

print("\nXGBoost Results:")
print(f"Training R²: {r2_score(y_train, xgb_train_pred):.4f}")
print(f"Test R²: {r2_score(y_test, xgb_test_pred):.4f}")
print(f"Training RMSE: {np.sqrt(mean_squared_error(y_train, xgb_train_pred)):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, xgb_test_pred)):.4f}")

# Feature importance analysis
feature_names = (
    [f"count_{aa}" for aa in 'ACDEFGHIKLMNPQRSTVWY'] +
    [f"pos_{i+1}" for i in range(10)] +
    ['hydrophobic_count', 'charged_count', 'polar_count']
)

# Plot feature importance
plt.figure(figsize=(15, 6))

# Random Forest feature importance
plt.subplot(1, 2, 1)
rf_importance = pd.Series(rf_model.feature_importances_, index=feature_names)
rf_importance.sort_values(ascending=True).tail(10).plot(kind='barh')
plt.title('Random Forest - Top 10 Important Features')
plt.xlabel('Importance')

# XGBoost feature importance
plt.subplot(1, 2, 2)
xgb_importance = pd.Series(xgb_model.feature_importances_, index=feature_names)
xgb_importance.sort_values(ascending=True).tail(10).plot(kind='barh')
plt.title('XGBoost - Top 10 Important Features')
plt.xlabel('Importance')

plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()

# Plot predictions vs actual
plt.figure(figsize=(15, 6))

# Random Forest predictions
plt.subplot(1, 2, 1)
plt.scatter(y_test, rf_test_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual pLDDT')
plt.ylabel('Predicted pLDDT')
plt.title('Random Forest Predictions')

# XGBoost predictions
plt.subplot(1, 2, 2)
plt.scatter(y_test, xgb_test_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual pLDDT')
plt.ylabel('Predicted pLDDT')
plt.title('XGBoost Predictions')

plt.tight_layout()
plt.savefig('predictions.png')
plt.close()

# Save the models
import pickle

with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

with open('xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

# Example function for making predictions on new sequences
def predict_plddt(sequence, rf_model, xgb_model):
    """Predict pLDDT score for a new sequence using both models."""
    features = sequence_to_features(sequence)
    X = np.array(list(features.values())).reshape(1, -1)
    
    rf_pred = rf_model.predict(X)[0]
    xgb_pred = xgb_model.predict(X)[0]
    
    return {
        'random_forest': rf_pred,
        'xgboost': xgb_pred,
        'ensemble': (rf_pred + xgb_pred) / 2
    }

# Example usage for new sequence prediction
example_sequence = "VDFSKELQNS"
predictions = predict_plddt(example_sequence, rf_model, xgb_model)
print(f"\nPredictions for sequence {example_sequence}:")
print(f"Random Forest: {predictions['random_forest']:.2f}")
print(f"XGBoost: {predictions['xgboost']:.2f}")
print(f"Ensemble Average: {predictions['ensemble']:.2f}")
