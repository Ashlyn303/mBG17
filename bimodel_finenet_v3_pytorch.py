import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.model_selection import learning_curve
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

class SimpleNN(nn.Module):
    def __init__(self, input_dim):
        super(SimpleNN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    
    def forward(self, x):
        return self.model(x)

class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def train_nn_model(model, train_loader, val_loader, epochs=100, device='cpu'):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model = None
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch.reshape(-1, 1))
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                y_pred = model(X_batch)
                val_loss += criterion(y_pred, y_batch.reshape(-1, 1)).item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                model.load_state_dict(best_model)
                break
    
    return train_losses, val_losses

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

# Set up PyTorch device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create neural network
nn_model = SimpleNN(X_train.shape[1]).to(device)

# Create data loaders
batch_size = 32
train_dataset = SequenceDataset(X_train, y_train)
test_dataset = SequenceDataset(X_test, y_test)
val_size = int(0.2 * len(train_dataset))
train_size = len(train_dataset) - val_size
train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# Train models
print("\nTraining models...")
rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

print("Training neural network...")
train_losses, val_losses = train_nn_model(nn_model, train_loader, val_loader, epochs=100, device=device)

# Get predictions
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)
xgb_train_pred = xgb_model.predict(X_train)
xgb_test_pred = xgb_model.predict(X_test)

# Get neural network predictions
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

# Plot training and test predictions for all models
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Model Predictions vs Actual pLDDT Values', fontsize=16)

# Training set predictions
plot_predictions(y_train, rf_train_pred, 'Random Forest (Training)', axes[0, 0])
plot_predictions(y_train, xgb_train_pred, 'XGBoost (Training)', axes[0, 1])
plot_predictions(y_train, nn_train_pred, 'Neural Network (Training)', axes[0, 2])

# Test set predictions
plot_predictions(y_test, rf_test_pred, 'Random Forest (Test)', axes[1, 0])
plot_predictions(y_test, xgb_test_pred, 'XGBoost (Test)', axes[1, 1])
plot_predictions(y_test, nn_test_pred, 'Neural Network (Test)', axes[1, 2])

plt.tight_layout()
plt.savefig('model_predictions.png')
plt.close()

# Plot neural network training history
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error')
plt.title('Neural Network Training History')
plt.legend()
plt.grid(True)
plt.savefig('nn_training_history.png')
plt.close()

# Example prediction
example_sequence = "VDFSKELQNS"
features = sequence_to_features(example_sequence)
X_example = np.array(list(features.values())).reshape(1, -1)
X_example_scaled = scaler.transform(X_example)

rf_pred = rf_model.predict(X_example_scaled)[0]
xgb_pred = xgb_model.predict(X_example_scaled)[0]
with torch.no_grad():
    nn_pred = nn_model(torch.FloatTensor(X_example_scaled).to(device)).cpu().numpy()[0][0]

print(f"\nPredictions for sequence {example_sequence}:")
print(f"Random Forest: {rf_pred:.2f}")
print(f"XGBoost: {xgb_pred:.2f}")
print(f"Neural Network: {nn_pred:.2f}")
print(f"Ensemble Average: {(rf_pred + xgb_pred + nn_pred) / 3:.2f}")
