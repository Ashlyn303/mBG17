import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from collections import defaultdict
from itertools import product
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

def get_n_body_features(sequence, n_body):
    """
    Generate n-body interaction features from a protein sequence
    focusing only on sequence patterns
    
    Args:
        sequence (str): Protein sequence
        n_body (int): Number of bodies for interaction (1, 2, or 3)
    
    Returns:
        tuple: (features dict, feature names list)
    """
    features = defaultdict(float)
    amino_acids = list('ACDEFGHIKLMNPQRSTVWY')
    
    # 1-body features (amino acid composition)
    seq_length = len(sequence)
    for aa in amino_acids:
        count = sequence.count(aa)
        features[f'freq_{aa}'] = count / seq_length
    
    features['sequence_length'] = seq_length
    
    if n_body >= 2:
        # 2-body features (adjacent amino acid pairs only)
        for aa1, aa2 in product(amino_acids, repeat=2):
            pair = f'{aa1}{aa2}'
            # Count adjacent pairs
            count = sum(1 for i in range(len(sequence)-1) if sequence[i:i+2] == pair)
            features[f'pair_{pair}'] = count / (seq_length - 1)  # Normalize by possible pairs
    
    if n_body >= 3:
        # 3-body features (adjacent triplets only)
        for aa1, aa2, aa3 in product(amino_acids, repeat=3):
            triplet = f'{aa1}{aa2}{aa3}'
            # Count adjacent triplets
            count = sum(1 for i in range(len(sequence)-2) if sequence[i:i+3] == triplet)
            features[f'triplet_{triplet}'] = count / (seq_length - 2)  # Normalize by possible triplets
    
    feature_names = sorted(features.keys())
    return features, feature_names

def main():
    # Set parameters directly in the script
    n_body = 2  # You can change this to 2 or 3 as needed
    input_path = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_figure/plddt_data.csv'
    
    # Load and process data
    print(f"Loading data and generating {n_body}-body interaction features...")
    data = pd.read_csv(input_path)
    
    # Process sequences and create features
    X_data = []
    y_data = data['Average pLDDT'].values
    feature_names = None

    # Process first sequence to get feature names
    first_features, feature_names = get_n_body_features(data['Sequence'].iloc[0], n_body)
    print(f"\nNumber of features: {len(feature_names)}")
    print("Feature types:", sorted(set(name.split('_')[0] for name in feature_names)))

    # Process all sequences
    for sequence in data['Sequence']:
        features, _ = get_n_body_features(sequence, n_body)
        X_data.append([features[name] for name in feature_names])

    X_data = np.array(X_data)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_data)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_data, test_size=0.2, random_state=42
    )
    
    # Define models with parameters adjusted for feature size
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
    
    # Custom Dataset class for PyTorch
    class ProteinDataset(Dataset):
        def __init__(self, X, y):
            self.X = torch.FloatTensor(X)
            self.y = torch.FloatTensor(y)
            
        def __len__(self):
            return len(self.X)
            
        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]

    # Neural Network Model
    class PLDDTNet(nn.Module):
        def __init__(self, input_dim):
            super(PLDDTNet, self).__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),
                
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.1),
                
                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                
                nn.Linear(32, 1)
            )
            
        def forward(self, x):
            return self.network(x)

    # Create data loaders
    train_dataset = ProteinDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Initialize model, optimizer, and loss function
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nn_model = PLDDTNet(X_train.shape[1]).to(device)
    optimizer = optim.Adam(nn_model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Training loop
    print("\nTraining models...")
    
    # Train Random Forest
    rf_model.fit(X_train, y_train)
    
    # Train XGBoost
    xgb_model.fit(X_train, y_train)
    
    # Train Neural Network
    nn_model.train()
    epochs = 200
    best_loss = float('inf')
    patience = 20
    patience_counter = 0
    
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = nn_model(batch_X)
            loss = criterion(outputs.squeeze(), batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        epoch_loss /= len(train_loader)
        
        # Early stopping
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            best_state = nn_model.state_dict()
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}")
    
    # Load best model
    nn_model.load_state_dict(best_state)
    
    # Get predictions from all models
    rf_train_pred = rf_model.predict(X_train)
    rf_test_pred = rf_model.predict(X_test)
    xgb_train_pred = xgb_model.predict(X_train)
    xgb_test_pred = xgb_model.predict(X_test)
    
    # Neural Network predictions
    nn_model.eval()
    with torch.no_grad():
        nn_train_pred = nn_model(torch.FloatTensor(X_train).to(device)).cpu().numpy().flatten()
        nn_test_pred = nn_model(torch.FloatTensor(X_test).to(device)).cpu().numpy().flatten()
    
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
    print(f"Training R²: {r2_score(y_train, nn_train_pred):.4f}")
    print(f"Test R²: {r2_score(y_test, nn_test_pred):.4f}")
    print(f"Training RMSE: {np.sqrt(mean_squared_error(y_train, nn_train_pred)):.4f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, nn_test_pred)):.4f}")
    
    # Plot predictions
    fig, axes = plt.subplots(3, 2, figsize=(15, 20))
    fig.suptitle(f'Model Predictions with {n_body}-body Interactions', fontsize=16)
    
    # Training set predictions
    axes[0, 0].scatter(y_train, rf_train_pred, alpha=0.5)
    axes[0, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
    axes[0, 0].set_xlabel('Actual pLDDT')
    axes[0, 0].set_ylabel('Predicted pLDDT')
    axes[0, 0].set_title('Random Forest (Training)')
    
    axes[0, 1].scatter(y_test, rf_test_pred, alpha=0.5)
    axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    axes[0, 1].set_xlabel('Actual pLDDT')
    axes[0, 1].set_ylabel('Predicted pLDDT')
    axes[0, 1].set_title('Random Forest (Test)')
    
    axes[1, 0].scatter(y_train, xgb_train_pred, alpha=0.5)
    axes[1, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
    axes[1, 0].set_xlabel('Actual pLDDT')
    axes[1, 0].set_ylabel('Predicted pLDDT')
    axes[1, 0].set_title('XGBoost (Training)')
    
    axes[1, 1].scatter(y_test, xgb_test_pred, alpha=0.5)
    axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    axes[1, 1].set_xlabel('Actual pLDDT')
    axes[1, 1].set_ylabel('Predicted pLDDT')
    axes[1, 1].set_title('XGBoost (Test)')
    
    axes[2, 0].scatter(y_train, nn_train_pred, alpha=0.5)
    axes[2, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
    axes[2, 0].set_xlabel('Actual pLDDT')
    axes[2, 0].set_ylabel('Predicted pLDDT')
    axes[2, 0].set_title('Neural Network (Training)')
    
    axes[2, 1].scatter(y_test, nn_test_pred, alpha=0.5)
    axes[2, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    axes[2, 1].set_xlabel('Actual pLDDT')
    axes[2, 1].set_ylabel('Predicted pLDDT')
    axes[2, 1].set_title('Neural Network (Test)')
    
    plt.tight_layout()
    plt.savefig(f'predictions_{n_body}body.png')
    plt.close()
    
    # Plot feature importance
    n_important = min(20, len(feature_names))  # Show top 20 features or all if less
    
    plt.figure(figsize=(15, 10))
    
    # Random Forest feature importance
    plt.subplot(2, 1, 1)
    rf_importance = pd.Series(rf_model.feature_importances_, index=feature_names)
    rf_importance.sort_values(ascending=True).tail(n_important).plot(kind='barh')
    plt.title(f'Random Forest - Top {n_important} Important Features')
    plt.xlabel('Importance')
    
    # XGBoost feature importance
    plt.subplot(2, 1, 2)
    xgb_importance = pd.Series(xgb_model.feature_importances_, index=feature_names)
    xgb_importance.sort_values(ascending=True).tail(n_important).plot(kind='barh')
    plt.title(f'XGBoost - Top {n_important} Important Features')
    plt.xlabel('Importance')
    
    plt.tight_layout()
    plt.savefig(f'feature_importance_{n_body}body.png')
    plt.close()

if __name__ == "__main__":
    main()
