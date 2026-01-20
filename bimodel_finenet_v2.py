import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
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

def plot_learning_curve(estimator, X, y, title):
    """Plot learning curve to analyze bias-variance tradeoff."""
    train_sizes = np.linspace(0.1, 1.0, 10)
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=5, n_jobs=-1, train_sizes=train_sizes,
        scoring='r2'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, label='Training score')
    plt.plot(train_sizes, test_mean, label='Cross-validation score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1)
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1)
    plt.xlabel('Training Examples')
    plt.ylabel('R² Score')
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True)
    return plt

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

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.2, random_state=42
)

# Define models with reduced complexity
rf_model = RandomForestRegressor(
    n_estimators=100,  # Reduced from 200
    max_depth=8,      # Reduced from 15
    min_samples_leaf=3,  # Added to prevent overfitting
    random_state=42,
    n_jobs=-1
)

xgb_model = xgb.XGBRegressor(
    n_estimators=100,  # Reduced from 200
    max_depth=4,      # Reduced from 6
    learning_rate=0.05,  # Reduced from 0.1
    min_child_weight=3,  # Added to prevent overfitting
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

rf_cv_scores = evaluate_model(rf_model, X_data, y_data, "Random Forest")
xgb_cv_scores = evaluate_model(xgb_model, X_data, y_data, "XGBoost")

# Train final models and evaluate
print("\nTraining final models...")
rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)
xgb_train_pred = xgb_model.predict(X_train)
xgb_test_pred = xgb_model.predict(X_test)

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

# Plot learning curves
print("\nGenerating learning curves...")
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plot_learning_curve(rf_model, X_data, y_data, 'Random Forest Learning Curve')
plt.subplot(1, 2, 2)
plot_learning_curve(xgb_model, X_data, y_data, 'XGBoost Learning Curve')

plt.tight_layout()
plt.savefig('learning_curves.png')
plt.close()

# Feature importance analysis
feature_names = (
    [f"count_{aa}" for aa in 'ACDEFGHIKLMNPQRSTVWY'] +
    [f"pos_{i+1}" for i in range(10)] +
    ['hydrophobic_count', 'charged_count', 'polar_count']
)

# Plot feature importance
print("\nAnalyzing feature importance...")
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

# Print feature importance correlation between models
importance_correlation = np.corrcoef(rf_model.feature_importances_, xgb_model.feature_importances_)[0,1]
print(f"\nFeature importance correlation between models: {importance_correlation:.4f}")

# Example prediction
example_sequence = "VDFSKELQNS"
features = sequence_to_features(example_sequence)
X_example = np.array(list(features.values())).reshape(1, -1)

rf_pred = rf_model.predict(X_example)[0]
xgb_pred = xgb_model.predict(X_example)[0]

print(f"\nPredictions for sequence {example_sequence}:")
print(f"Random Forest: {rf_pred:.2f}")
print(f"XGBoost: {xgb_pred:.2f}")
print(f"Ensemble Average: {(rf_pred + xgb_pred) / 2:.2f}")
