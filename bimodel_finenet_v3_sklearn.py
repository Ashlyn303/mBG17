import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.model_selection import learning_curve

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

def plot_predictions(y_true, y_pred, title, ax):
    """Plot predicted vs actual values."""
    ax.scatter(y_true, y_pred, alpha=0.5)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    ax.set_xlabel('Actual pLDDT')
    ax.set_ylabel('Predicted pLDDT')
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    ax.set_title(f'{title}\nR² = {r2:.4f}, RMSE = {rmse:.2f}')

# Load data
print("Loading and processing data...")
data = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_figure/plddt_data.csv')

# Process sequences and create features
X_data = []
y_data = data['Average pLDDT'].values

for sequence in data['Sequence']:
    features = sequence_to_features(sequence)
    X_data.append(list(features.values()))

X_data = np.array(X_data)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_data)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_data, test_size=0.2, random_state=42
)

# Define models
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    min_child_weight=3,
    random_state=42
)

mlp_model = MLPRegressor(
    hidden_layer_sizes=(64, 32, 16),
    activation='relu',
    solver='adam',
    alpha=0.0001,
    batch_size='auto',
    learning_rate='adaptive',
    max_iter=1000,
    early_stopping=True,
    validation_fraction=0.2,
    random_state=42
)

# Perform k-fold cross-validation
print("\nPerforming 5-fold cross-validation...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model, X, y, model_name):
    cv_scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
    print(f"\n{model_name} Cross-validation R² scores:")
    print(f"Mean R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    return cv_scores

rf_cv_scores = evaluate_model(rf_model, X_scaled, y_data, "Random Forest")
xgb_cv_scores = evaluate_model(xgb_model, X_scaled, y_data, "XGBoost")
mlp_cv_scores = evaluate_model(mlp_model, X_scaled, y_data, "Neural Network")

# Train final models and evaluate
print("\nTraining final models...")
rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)
mlp_model.fit(X_train, y_train)

# Get predictions
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)
xgb_train_pred = xgb_model.predict(X_train)
xgb_test_pred = xgb_model.predict(X_test)
mlp_train_pred = mlp_model.predict(X_train)
mlp_test_pred = mlp_model.predict(X_test)

# Print results
print("\nModel Performance:")
print("\nRandom Forest:")
print(f"Training R²: {r2_score(y_train, rf_train_pred):.4f}")
print(f"Test R²: {r2_score(y_test, rf_test_pred):.4f}")
print(f"Training RMSE: {np.sqrt(mean_squared_error(y_train, rf_train_pred)):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, rf_test_pred)):.4f}")

print("\nXGBoost:")
print(f"Training R²: {r2_score(y_train, xgb_train_pred):.4f}")
print(f"Test R²: {r2_score(y_test, xgb_test_pred):.4f}")
print(f"Training RMSE: {np.sqrt(mean_squared_error(y_train, xgb_train_pred)):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, xgb_test_pred)):.4f}")

print("\nNeural Network:")
print(f"Training R²: {r2_score(y_train, mlp_train_pred):.4f}")
print(f"Test R²: {r2_score(y_test, mlp_test_pred):.4f}")
print(f"Training RMSE: {np.sqrt(mean_squared_error(y_train, mlp_train_pred)):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, mlp_test_pred)):.4f}")

# Plot training and test predictions for all models
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Model Predictions vs Actual pLDDT Values', fontsize=16)

# Training set predictions
plot_predictions(y_train, rf_train_pred, 'Random Forest (Training)', axes[0, 0])
plot_predictions(y_train, xgb_train_pred, 'XGBoost (Training)', axes[0, 1])
plot_predictions(y_train, mlp_train_pred, 'Neural Network (Training)', axes[0, 2])

# Test set predictions
plot_predictions(y_test, rf_test_pred, 'Random Forest (Test)', axes[1, 0])
plot_predictions(y_test, xgb_test_pred, 'XGBoost (Test)', axes[1, 1])
plot_predictions(y_test, mlp_test_pred, 'Neural Network (Test)', axes[1, 2])

plt.tight_layout()
plt.savefig('model_predictions.png')
plt.close()

# Plot feature importance for RF and XGBoost
feature_names = (
    [f"count_{aa}" for aa in 'ACDEFGHIKLMNPQRSTVWY'] +
    [f"pos_{i+1}" for i in range(10)] +
    ['hydrophobic_count', 'charged_count', 'polar_count']
)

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

# Example prediction
example_sequence = "VDFSKELQNS"
features = sequence_to_features(example_sequence)
X_example = np.array(list(features.values())).reshape(1, -1)
X_example_scaled = scaler.transform(X_example)

rf_pred = rf_model.predict(X_example_scaled)[0]
xgb_pred = xgb_model.predict(X_example_scaled)[0]
mlp_pred = mlp_model.predict(X_example_scaled)[0]

print(f"\nPredictions for sequence {example_sequence}:")
print(f"Random Forest: {rf_pred:.2f}")
print(f"XGBoost: {xgb_pred:.2f}")
print(f"Neural Network: {mlp_pred:.2f}")
print(f"Ensemble Average: {(rf_pred + xgb_pred + mlp_pred) / 3:.2f}")
