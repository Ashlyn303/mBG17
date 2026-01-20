#%%
"""
Comprehensive Feature Interaction Analysis - All Pairs

This script creates heatmaps for ALL 10 possible feature pairs
to fully explore the non-linear relationships in your data.
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from itertools import combinations
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Configuration
DATA_PATHS = [
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-1/all_files/rosetta.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-2/all_files/rosetta.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-3/all_files/rosetta.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-4/all_files/rosetta.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-5/all_files/rosetta.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/rosetta.csv",
    "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/rosetta.csv",
]
OUTPUT_DIR = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/03_rosetta_interface_analysis"
PLDDT_COLUMN = 'pLDDT'

def set_plot_style(small_size=18, medium_size=22, large_size=26, 
                   figsize=(12, 8), linewidth=3, tick_width=2, tick_length=8,
                   labelpad=10):
    """
    Set comprehensive matplotlib styling. Call this function at the start 
    of any script to apply consistent styling.
    
    Parameters:
    -----------
    small_size : int
        Size for tick labels, legend, general text
    medium_size : int  
        Size for axis labels
    large_size : int
        Size for titles
    figsize : tuple
        Default figure size (width, height)
    linewidth : int
        Default line width
    tick_width : float
        Width/thickness of tick marks
    tick_length : float
        Length of tick marks
    labelpad : float
        Padding between axis labels and axes (in points)
    """
    plt.rc('font', size=small_size)
    plt.rc('axes', titlesize=medium_size)
    plt.rc('axes', labelsize=large_size)
    plt.rc('xtick', labelsize=large_size)
    plt.rc('ytick', labelsize=large_size)
    plt.rc('legend', fontsize=medium_size)
    plt.rc('figure', titlesize=small_size)
    plt.rc('lines', linewidth=linewidth)
    plt.rc('lines', markersize=10)
    plt.rc('axes', linewidth=2)
    
    # Figure settings
    mpl.rcParams['figure.figsize'] = figsize
    mpl.rcParams['figure.dpi'] = 100
    mpl.rcParams['savefig.dpi'] = 300
    
    # Grid settings
    mpl.rcParams['axes.grid'] = True
    mpl.rcParams['grid.alpha'] = 0.3
    
    # Tick settings - thickness, length, and direction
    mpl.rcParams['xtick.major.width'] = tick_width
    mpl.rcParams['ytick.major.width'] = tick_width
    mpl.rcParams['xtick.minor.width'] = tick_width * 0.6
    mpl.rcParams['ytick.minor.width'] = tick_width * 0.6
    mpl.rcParams['xtick.major.size'] = tick_length
    mpl.rcParams['ytick.major.size'] = tick_length
    mpl.rcParams['xtick.minor.size'] = tick_length * 0.6
    mpl.rcParams['ytick.minor.size'] = tick_length * 0.6
    
    # Tick direction: 'in', 'out', or 'inout'
    mpl.rcParams['xtick.direction'] = 'in'
    mpl.rcParams['ytick.direction'] = 'in'
    
    # Only show ticks on left and bottom (standard positioning)
    mpl.rcParams['xtick.top'] = False
    mpl.rcParams['ytick.right'] = False
    
    # Axis label padding - creates space between labels and axes
    mpl.rcParams['axes.labelpad'] = labelpad

def grey_cmap():
    """Create a very light grey to black colormap"""
    colors = ['#F8F8F8', '#F0F0F0', '#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#404040', '#000000']
    custom_cmap = LinearSegmentedColormap.from_list("very_light_grey_to_black", colors, N=1000)
    return custom_cmap

def load_and_train_rf(filter_positive_dG=True):
    """Load data from multiple paths and train RF"""
    all_dfs = []
    for path in DATA_PATHS:
        if not os.path.exists(path):
            print(f"Warning: File not found, skipping: {path}")
            continue
        print(f"Loading {os.path.basename(path)}...")
        temp_df = pd.read_csv(path)
        # Add source file information
        temp_df['source_file'] = os.path.basename(path)
        all_dfs.append(temp_df)
    
    if not all_dfs:
        raise ValueError("No data files were loaded successfully!")
        
    df = pd.concat(all_dfs, ignore_index=True)
    print(f"Total rows loaded: {len(df)}")
    
    if filter_positive_dG and 'dG_separated' in df.columns:
        df = df[df['dG_separated'] <= 0].copy()
    
    features = ['dG_separated', 'sc_value', 'hbonds_int', 'dSASA_int', 'hbond_E_fraction']
    
    # Check if all features exist
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        print(f"Warning: The following features are missing: {missing_features}")
        # Try to use alternative column names if common
        if 'sc_value' in missing_features and 'sc' in df.columns:
            df = df.rename(columns={'sc': 'sc_value'})
    
    data_clean = df[features + [PLDDT_COLUMN]].dropna()
    
    X = data_clean[features].values
    y = data_clean[PLDDT_COLUMN].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    
    rf.fit(X_scaled, y)
    
    return rf, scaler, features, X_scaled, y, data_clean


def create_prediction_plot(rf, X_scaled, y, output_dir):
    """
    Create predicted vs actual pLDDT plot with cross-validation
    """
    print(f"\n{'='*70}")
    print("CREATING PREDICTED VS ACTUAL pLDDT PLOT")
    print(f"{'='*70}\n")
    
    # Get cross-validated predictions
    y_pred_cv = cross_val_predict(rf, X_scaled, y, cv=5, n_jobs=-1)
    
    # Calculate metrics
    r_value, _ = pearsonr(y, y_pred_cv)
    r2 = r2_score(y, y_pred_cv)
    rmse = np.sqrt(np.mean((y - y_pred_cv)**2))
    mae = np.mean(np.abs(y - y_pred_cv))
    
    print(f"Cross-Validation Performance:")
    print(f"  Pearson r: {r_value:.4f}")
    print(f"  R² score: {r2:.4f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE: {mae:.2f}")
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 10))
    cmap = grey_cmap()
    
    # Density plot using hexbin
    hexbin = ax.hexbin(y, y_pred_cv, gridsize=30, cmap=cmap, bins='log', mincnt=1, alpha=0.8)
    
    # Perfect prediction line
    # min_val = min(y.min(), y_pred_cv.min())
    # max_val = max(y.max(), y_pred_cv.max())
    # ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, alpha=0.5, label='Perfect prediction')
    
    # Calculate correlation line (best-fit line)
    z = np.polyfit(y, y_pred_cv, 1)
    p = np.poly1d(z)
    x_line = np.array([y.min(), y.max()])
    y_line = p(x_line)
    ax.plot(x_line, y_line, 'w-', linewidth=5)
    
    # Add statistics text box
    textstr = '\n'.join([
        f'$r$ = {r_value:.3f}',
        f'$R^2$ = {r2:.3f}',
    ])
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            verticalalignment='top', bbox=props)
    
    ax.set_xlabel('AF2 pLDDT (Actual)')
    ax.set_ylabel('Predicted pLDDT')
    ax.set_title('Random Forest Model\n(5-Fold Cross-Validation)', 
                 pad=15, fontweight='bold')
    
    # Colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.3)
    cbar = plt.colorbar(hexbin, cax=cax)
    cbar.set_label(r"$\log_{10} N$ [count]")
    
    
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    save_path = f"{output_dir}/rf_predicted_vs_actual_pLDDT.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved prediction plot: {save_path}")
    plt.show()
    plt.close()
    
    return r_value, r2, rmse, mae


def extract_rf_equation_approximation(rf, scaler, features, X_scaled, y, output_dir):
    """
    Extract an approximate equation from Random Forest by analyzing feature contributions
    at multiple points and creating a linear approximation in the operating range
    """
    print(f"\n{'='*70}")
    print("EXTRACTING RANDOM FOREST EQUATION APPROXIMATION")
    print(f"{'='*70}\n")
    
    # Get feature importances
    importances = rf.feature_importances_
    
    print("Feature Importances:")
    for feat, imp in zip(features, importances):
        print(f"  {feat:<25} {imp:.4f}")
    
    # Fit multilinear regression to actual data
    from sklearn.linear_model import LinearRegression
    
    X_original = scaler.inverse_transform(X_scaled)
    
    # Fit to actual y values (not RF predictions)
    lr = LinearRegression()
    lr.fit(X_original, y)
    
    linear_pred = lr.predict(X_original)
    
    # Calculate metrics for linear model
    r_linear, _ = pearsonr(y, linear_pred)
    r2_linear = r2_score(y, linear_pred)
    rmse_linear = np.sqrt(np.mean((y - linear_pred)**2))
    mae_linear = np.mean(np.abs(y - linear_pred))
    
    print(f"\nLinear Model Performance:")
    print(f"  r = {r_linear:.4f}")
    print(f"  R² = {r2_linear:.4f}")
    print(f"  RMSE = {rmse_linear:.2f}")
    print(f"  MAE = {mae_linear:.2f}")
    
    # Get RF predictions (on training data, not CV)
    rf_predictions = rf.predict(X_scaled)
    r_rf_train, _ = pearsonr(y, rf_predictions)
    r2_rf_train = r2_score(y, rf_predictions)
    
    print(f"\nRandom Forest (Training Set) Performance:")
    print(f"  r = {r_rf_train:.4f}")
    print(f"  R² = {r2_rf_train:.4f}")
    
    # Linear approximation to RF
    linear_approx_to_rf = LinearRegression().fit(X_original, rf_predictions).predict(X_original)
    r_approx, _ = pearsonr(rf_predictions, linear_approx_to_rf)
    r2_approx = r2_score(rf_predictions, linear_approx_to_rf)
    
    print(f"\nLinear approximation to RF predictions:")
    print(f"  r = {r_approx:.4f}")
    print(f"  R² = {r2_approx:.4f}")
    
    print("\n" + "="*70)
    print("LINEAR MODEL EQUATION (Raw Rosetta Metric Values):")
    print("="*70)
    print(f"\npLDDT ≈ {lr.intercept_:.2f}", end="")
    for feat, coef in zip(features, lr.coef_):
        if coef >= 0:
            print(f" + {coef:.4f}×{feat}", end="")
        else:
            print(f" - {abs(coef):.4f}×{feat}", end="")
    print("\n")
    
    # Show example value ranges
    print("\nFeature value ranges in dataset:")
    for i, feat in enumerate(features):
        print(f"  {feat:<25} [{X_original[:, i].min():.2f}, {X_original[:, i].max():.2f}]")
    
    cmap = grey_cmap()
    
    # ====================================================================
    # PLOT 1: Linear Model predictions vs Actual AF2 pLDDT
    # ====================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    hexbin1 = ax.hexbin(y, linear_pred, gridsize=30, cmap=cmap, bins='log', mincnt=1, alpha=0.8)
    # ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', linewidth=2, alpha=0.5, label='Perfect prediction')
    
    # Calculate correlation line (best-fit line)
    z = np.polyfit(y, linear_pred, 1)
    p = np.poly1d(z)
    x_line = np.array([y.min(), y.max()])
    y_line = p(x_line)
    ax.plot(x_line, y_line, 'w-', linewidth=5)
    
    textstr = '\n'.join([
        f'$r$ = {r_linear:.3f}',
        f'$R^2$ = {r2_linear:.3f}'
    ])
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            verticalalignment='top', bbox=props)
    
    ax.set_xlabel('AF2 pLDDT (Actual)')
    ax.set_ylabel('Predicted pLDDT')
    ax.set_title('RF Approx. Linear Model\n(Training Set)', 
                  pad=15, fontweight='bold')
    
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.3)
    cbar = plt.colorbar(hexbin1, cax=cax)
    cbar.set_label(r"$\log_{10} N$ [count]")
    
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    save_path = f"{output_dir}/linear_model_predicted_vs_actual.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved linear model plot: {save_path}")
    plt.show()
    plt.close()
    
    # ====================================================================
    # PLOT 2: Equation display
    # ====================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.axis('off')
    
    equation_text = "Linear Model Equation:\n"
    equation_text += "(Raw Rosetta Metric Values)\n\n"
    equation_text += f"pLDDT = {lr.intercept_:.2f}\n"
    for feat, coef in zip(features, lr.coef_):
        if coef >= 0:
            equation_text += f"        + {coef:.4f} × {feat}\n"
        else:
            equation_text += f"        - {abs(coef):.4f} × {feat}\n"
    
    equation_text += f"\n\nPerformance:\n"
    equation_text += f"  r = {r_linear:.3f}\n"
    equation_text += f"  R² = {r2_linear:.3f}\n"
    equation_text += f"  RMSE = {rmse_linear:.2f}\n"
    equation_text += f"  MAE = {mae_linear:.2f}\n\n"
    
    equation_text += "Feature Value Ranges:\n"
    for i, feat in enumerate(features):
        equation_text += f"  {feat}: [{X_original[:, i].min():.1f}, {X_original[:, i].max():.1f}]\n"
    
    ax.text(0.1, 0.95, equation_text, transform=ax.transAxes, 
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3, edgecolor='black'))
    ax.set_title('Linear Model Equation\n(Uses Raw Rosetta Values)', pad=20, fontweight='bold')
    
    plt.tight_layout()
    save_path = f"{output_dir}/linear_model_equation_display.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved equation display: {save_path}")
    plt.show()
    plt.close()
    
    # ====================================================================
    # PLOT 3: RF predictions vs Actual (TRAINING SET)
    # ====================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    hexbin3 = ax.hexbin(y, rf_predictions, gridsize=30, cmap=cmap, bins='log', mincnt=1, alpha=0.8)
    # ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', linewidth=2, alpha=0.5, label='Perfect prediction')
    
    # Calculate correlation line (best-fit line)
    z = np.polyfit(y, rf_predictions, 1)
    p = np.poly1d(z)
    x_line = np.array([y.min(), y.max()])
    y_line = p(x_line)
    ax.plot(x_line, y_line, 'w-', linewidth=5)
    
    textstr_rf = '\n'.join([
        f'$r$ = {r_rf_train:.3f}',
        f'$R^2$ = {r2_rf_train:.3f}',
    ])
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black')
    ax.text(0.05, 0.95, textstr_rf, transform=ax.transAxes,
            verticalalignment='top', bbox=props)
    
    ax.set_xlabel('AF2 pLDDT (Actual)')
    ax.set_ylabel('RF Predicted pLDDT')
    ax.set_title('Random Forest Model')
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.3)
    cbar = plt.colorbar(hexbin3, cax=cax)
    cbar.set_label(r"$\log_{10} N$ [count]")
    
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    save_path = f"{output_dir}/rf_training_predicted_vs_actual.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved RF training plot: {save_path}")
    plt.show()
    plt.close()
    
    # ====================================================================
    # PLOT 4: Linear vs RF error comparison
    # ====================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Calculate residuals
    linear_residuals = np.abs(y - linear_pred)
    rf_residuals = np.abs(y - rf_predictions)
    
    ax.scatter(linear_residuals, rf_residuals, alpha=0.3, s=10, c='steelblue')
    max_res = max(linear_residuals.max(), rf_residuals.max())
    ax.plot([0, max_res], [0, max_res], 'k--', linewidth=2, alpha=0.5, label='Equal error')
    
    # Add diagonal line showing RF improvement
    ax.fill_between([0, max_res], [0, max_res], [0, 0], alpha=0.2, color='green', 
                      label='RF improves (lower error)')
    
    # Calculate percentage of points where RF is better
    rf_better = (rf_residuals < linear_residuals).sum()
    pct_better = 100 * rf_better / len(linear_residuals)
    
    ax.text(0.95, 0.05, f'RF better on\n{pct_better:.1f}% of designs', 
             transform=ax.transAxes, 
             verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    ax.set_xlabel('Linear Model |Error|')
    ax.set_ylabel('Random Forest |Error|')
    ax.set_title('Error Comparison: Linear vs RF\n(Training Set)', pad=15, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    save_path = f"{output_dir}/error_comparison_linear_vs_rf.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved error comparison: {save_path}")
    plt.show()
    plt.close()
    
    # ====================================================================
    # PLOT 5: Feature importance bar chart
    # ====================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    importance_order = np.argsort(importances)[::-1]
    colors_importance = plt.cm.Blues(np.linspace(0.4, 0.8, len(features)))
    
    ax.barh(range(len(features)), importances[importance_order], color=colors_importance, alpha=0.8)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([features[i] for i in importance_order])
    ax.set_xlabel('Feature Importance')
    ax.set_title('RF Feature Importances\n(Relative Contribution)', pad=15, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add importance values on bars
    for i, (idx, imp) in enumerate(zip(importance_order, importances[importance_order])):
        ax.text(imp + 0.01, i, f'{imp:.3f}', va='center')
    
    plt.tight_layout()
    save_path = f"{output_dir}/rf_feature_importances.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved feature importances: {save_path}")
    plt.show()
    plt.close()
    
    # Save equation to text file
    equation_file = f"{output_dir}/linear_model_equation.txt"
    with open(equation_file, 'w') as f:
        f.write("LINEAR MODEL EQUATION\n")
        f.write("="*70 + "\n\n")
        f.write("EQUATION (Raw Rosetta Metric Values):\n")
        f.write("-"*70 + "\n")
        f.write(f"pLDDT = {lr.intercept_:.4f}")
        for feat, coef in zip(features, lr.coef_):
            if coef >= 0:
                f.write(f" + {coef:.4f}×{feat}")
            else:
                f.write(f" - {abs(coef):.4f}×{feat}")
        f.write("\n\n")
        
        f.write("FEATURE VALUE RANGES:\n")
        f.write("-"*70 + "\n")
        for i, feat in enumerate(features):
            f.write(f"  {feat:<25} [{X_original[:, i].min():>8.2f}, {X_original[:, i].max():>8.2f}]\n")
        f.write("\n")
        
        f.write("LINEAR MODEL PERFORMANCE (Training Set):\n")
        f.write("-"*70 + "\n")
        f.write(f"  Pearson r = {r_linear:.4f}\n")
        f.write(f"  R² = {r2_linear:.4f}\n")
        f.write(f"  RMSE = {rmse_linear:.2f}\n")
        f.write(f"  MAE = {mae_linear:.2f}\n\n")
        
        f.write("RANDOM FOREST PERFORMANCE:\n")
        f.write("-"*70 + "\n")
        f.write(f"  Training Set:  r = {r_rf_train:.4f}, R² = {r2_rf_train:.4f}\n")
        f.write(f"  (This is overfitted - see cross-validation results for true performance)\n\n")
        
        f.write("FEATURE IMPORTANCES (Random Forest):\n")
        f.write("-"*70 + "\n")
        for feat, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True):
            f.write(f"  {feat:<25} {imp:.4f}\n")
        f.write("\n")
        
        f.write("COEFFICIENTS (Linear Model - Raw Rosetta Values):\n")
        f.write("-"*70 + "\n")
        f.write(f"  {'Intercept':<25} {lr.intercept_:>10.4f}\n")
        for feat, coef in zip(features, lr.coef_):
            f.write(f"  {feat:<25} {coef:>10.4f}\n")
        f.write("\n")
        
        f.write("IMPORTANT NOTES:\n")
        f.write("-"*70 + "\n")
        f.write("1. This equation uses RAW Rosetta metric values (not standardized)\n")
        f.write("2. Input your actual dG_separated, sc_value, hbonds_int, etc. values\n")
        f.write("3. Training set r=0.983 for RF is overfitted\n")
        f.write("4. True RF generalization performance from CV is r≈0.83\n")
        f.write("5. Linear model provides interpretable baseline (r=0.76)\n")
    
    print(f"✓ Saved equation to: {equation_file}")
    
    return lr, importances, r_linear, r2_linear, r_rf_train, r2_rf_train


def calculate_interaction_strength(rf, scaler, features, X_scaled, feat1, feat2, n_grid=20):
    """
    Calculate interaction strength between two features
    
    Returns interaction strength (how much the effect of feat1 depends on feat2)
    """
    idx1 = features.index(feat1)
    idx2 = features.index(feat2)
    
    f1_values = np.linspace(X_scaled[:, idx1].min(), X_scaled[:, idx1].max(), n_grid)
    f2_values = np.linspace(X_scaled[:, idx2].min(), X_scaled[:, idx2].max(), n_grid)
    
    predictions = np.zeros((n_grid, n_grid))
    
    for i, f1_val in enumerate(f1_values):
        for j, f2_val in enumerate(f2_values):
            X_test = X_scaled.mean(axis=0).copy()
            X_test[idx1] = f1_val
            X_test[idx2] = f2_val
            predictions[i, j] = rf.predict(X_test.reshape(1, -1))[0]
    
    # Calculate interaction strength
    effect_f1_when_f2_low = predictions[-1, 0] - predictions[0, 0]
    effect_f1_when_f2_high = predictions[-1, -1] - predictions[0, -1]
    interaction_strength = abs(effect_f1_when_f2_high - effect_f1_when_f2_low)
    
    return interaction_strength, predictions, f1_values, f2_values


def create_all_interaction_heatmaps(rf, scaler, features, X_scaled, output_dir):
    """
    Create heatmaps for ALL 10 possible feature pairs
    Arranged in a 4x3 grid (with 2 empty spaces)
    """
    print(f"\n{'='*70}")
    print("CREATING ALL FEATURE PAIR INTERACTION HEATMAPS")
    print(f"{'='*70}\n")
    
    # Generate all possible pairs
    all_pairs = list(combinations(features, 2))
    print(f"Total feature pairs: {len(all_pairs)}")
    
    # Calculate interaction strengths for sorting
    pair_strengths = []
    for feat1, feat2 in all_pairs:
        strength, _, _, _ = calculate_interaction_strength(
            rf, scaler, features, X_scaled, feat1, feat2, n_grid=20
        )
        pair_strengths.append((feat1, feat2, strength))
    
    # Sort by interaction strength (strongest first)
    pair_strengths.sort(key=lambda x: x[2], reverse=True)
    
    print("\nInteraction Strengths (sorted):")
    print(f"{'Pair':<50} {'Strength':>10}")
    print("-" * 62)
    for feat1, feat2, strength in pair_strengths:
        marker = "⭐⭐⭐" if strength > 10 else "⭐⭐" if strength > 5 else "⭐" if strength > 2 else ""
        print(f"{feat1:<25} × {feat2:<23} {strength:>8.2f}  {marker}")
    
    # Create figure with all pairs
    fig, axes = plt.subplots(4, 3, figsize=(20, 24))
    axes = axes.flatten()
    
    # Plot each pair
    for idx, (feat1, feat2, strength) in enumerate(pair_strengths):
        ax = axes[idx]
        
        idx1 = features.index(feat1)
        idx2 = features.index(feat2)
        
        # Create fine grid for smooth contours
        n_grid = 50
        f1_values = np.linspace(X_scaled[:, idx1].min(), X_scaled[:, idx1].max(), n_grid)
        f2_values = np.linspace(X_scaled[:, idx2].min(), X_scaled[:, idx2].max(), n_grid)
        
        predictions = np.zeros((n_grid, n_grid))
        
        for i, f1_val in enumerate(f1_values):
            for j, f2_val in enumerate(f2_values):
                X_test = X_scaled.mean(axis=0).copy()
                X_test[idx1] = f1_val
                X_test[idx2] = f2_val
                predictions[i, j] = rf.predict(X_test.reshape(1, -1))[0]
        
        # Convert to original scale for axes
        f1_orig = scaler.mean_[idx1] + f1_values * scaler.scale_[idx1]
        f2_orig = scaler.mean_[idx2] + f2_values * scaler.scale_[idx2]
        
        # Plot
        im = ax.contourf(f2_orig, f1_orig, predictions, levels=20, cmap='RdYlGn', vmin=40, vmax=75)
        ax.contour(f2_orig, f1_orig, predictions, levels=8, colors='black', 
                   linewidths=0.5, alpha=0.3)
        
        # Labels and title
        ax.set_xlabel(feat2, )
        ax.set_ylabel(feat1, )
        
        # Add interaction strength to title
        if strength > 10:
            strength_label = "Very Strong"
        elif strength > 5:
            strength_label = "Strong"
        elif strength > 2:
            strength_label = "Moderate"
        else:
            strength_label = "Weak"
        
        ax.set_title(f'{feat1} × {feat2}\nInteraction: {strength_label} ({strength:.1f})', 
                      pad=8)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('pLDDT')
        cbar.ax.tick_params(labelsize=8)
        
        ax.tick_params(labelsize=9)
    
    # Remove empty subplots
    for idx in range(len(all_pairs), len(axes)):
        axes[idx].remove()
    
    plt.tight_layout()
    save_path = f"{output_dir}/rf_all_feature_interactions.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved comprehensive interaction heatmaps: {save_path}")
    plt.show()
    plt.close()
    
    return pair_strengths


def create_top_interactions_figure(rf, scaler, features, X_scaled, output_dir, pair_strengths, top_n=6):
    """
    Create a cleaner figure with just the top N strongest interactions
    """
    print(f"\n{'='*70}")
    print(f"CREATING TOP {top_n} INTERACTIONS FIGURE")
    print(f"{'='*70}\n")
    
    # Get top N pairs
    top_pairs = pair_strengths[:top_n]
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()
    
    for idx, (feat1, feat2, strength) in enumerate(top_pairs):
        ax = axes[idx]
        
        idx1 = features.index(feat1)
        idx2 = features.index(feat2)
        
        # Create fine grid
        n_grid = 60
        f1_values = np.linspace(X_scaled[:, idx1].min(), X_scaled[:, idx1].max(), n_grid)
        f2_values = np.linspace(X_scaled[:, idx2].min(), X_scaled[:, idx2].max(), n_grid)
        
        predictions = np.zeros((n_grid, n_grid))
        
        for i, f1_val in enumerate(f1_values):
            for j, f2_val in enumerate(f2_values):
                X_test = X_scaled.mean(axis=0).copy()
                X_test[idx1] = f1_val
                X_test[idx2] = f2_val
                predictions[i, j] = rf.predict(X_test.reshape(1, -1))[0]
        
        # Convert to original scale
        f1_orig = scaler.mean_[idx1] + f1_values * scaler.scale_[idx1]
        f2_orig = scaler.mean_[idx2] + f2_values * scaler.scale_[idx2]
        
        # Plot with consistent color scale
        im = ax.contourf(f2_orig, f1_orig, predictions, levels=20, cmap='RdYlGn', vmin=40, vmax=75)
        ax.contour(f2_orig, f1_orig, predictions, levels=10, colors='black', 
                   linewidths=0.5, alpha=0.3)
        
        ax.set_xlabel(feat2)
        ax.set_ylabel(feat1)
        
        # Rank indicator
        rank_labels = ['①', '②', '③', '④', '⑤', '⑥']
        ax.set_title(f'{rank_labels[idx]} {feat1} × {feat2}\nInteraction strength: {strength:.1f}', 
                      pad=10)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Predicted pLDDT', )
        cbar.ax.tick_params(labelsize=10)
        
        ax.tick_params(labelsize=11)
    
    plt.tight_layout()
    save_path = f"{output_dir}/rf_top{top_n}_interactions.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved top {top_n} interactions figure: {save_path}")
    plt.show()
    plt.close()


def create_interaction_strength_matrix(pair_strengths, features, output_dir):
    """
    Create a matrix visualization of interaction strengths
    """
    print(f"\n{'='*70}")
    print("CREATING INTERACTION STRENGTH MATRIX")
    print(f"{'='*70}\n")
    
    n_features = len(features)
    interaction_matrix = np.zeros((n_features, n_features))
    
    # Fill matrix
    for feat1, feat2, strength in pair_strengths:
        idx1 = features.index(feat1)
        idx2 = features.index(feat2)
        interaction_matrix[idx1, idx2] = strength
        interaction_matrix[idx2, idx1] = strength  # Symmetric
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 9))
    
    im = ax.imshow(interaction_matrix, cmap='YlOrRd', vmin=0, vmax=interaction_matrix.max())
    
    # Set ticks
    ax.set_xticks(np.arange(n_features))
    ax.set_yticks(np.arange(n_features))
    ax.set_xticklabels(features)
    ax.set_yticklabels(features)
    
    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add values to cells
    for i in range(n_features):
        for j in range(n_features):
            if i != j:
                text = ax.text(j, i, f'{interaction_matrix[i, j]:.1f}',
                              ha="center", va="center", color="black", )
    
    ax.set_title('Feature Interaction Strength Matrix\n(Higher = Stronger Non-Linear Interaction)', 
                  pad=15)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Interaction Strength')
    
    plt.tight_layout()
    save_path = f"{output_dir}/interaction_strength_matrix.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved interaction strength matrix: {save_path}")
    plt.show()
    plt.close()


def create_rosetta_density_plots(df, output_dir):
    """
    Create a 2x3 grid of density plots for Rosetta metrics vs AF2 pLDDT.
    Includes outlier exclusion and correlation coefficients.
    """
    print(f"\n{'='*70}")
    print("CREATING ROSETTA METRICS VS pLDDT DENSITY PLOTS")
    print(f"{'='*70}\n")
    
    # Define the pairs to plot
    # Format: (y_column, y_label, title)
    plot_pairs = [
        ('dG_separated', 'dG_separated', 'dG_separated'),
        ('dSASA_int', 'dSASA_int', 'dSASA'),
        ('sc_value', 'sc_value', 'sc_value'),
        ('hbonds_int', 'hbonds_int', 'hbonds_int'),
        ('hbond_E_fraction', 'hbond_E_fraction', 'hbond_E_fraction'),
        ('dG_dSASA_ratio', 'dG_separatedx100\ndSASA', 'dG_separatedx100\ndSASA')
    ]
    
    # Calculate the ratio if it doesn't exist
    if 'dG_dSASA_ratio' not in df.columns:
        df['dG_dSASA_ratio'] = (df['dG_separated'] * 100) / df['dSASA_int'].replace(0, np.nan)
        
    # Global outlier exclusion (keeping 1% to 99% range for ALL metrics)
    metrics_to_filter = [PLDDT_COLUMN, 'dG_separated', 'dSASA_int', 'sc_value', 
                         'hbonds_int', 'hbond_E_fraction', 'dG_dSASA_ratio']
    
    global_mask = pd.Series(True, index=df.index)
    for metric in metrics_to_filter:
        data_metric = df[metric].dropna()
        low = data_metric.quantile(0.01)
        high = data_metric.quantile(0.99)
        global_mask &= (df[metric] >= low) & (df[metric] <= high)
    
    df_clean = df[global_mask].copy()
    print(f"Global outlier removal: {len(df) - len(df_clean)} rows removed. Remaining: {len(df_clean)}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    cmap = grey_cmap()
    
    for i, (y_col, y_label, title) in enumerate(plot_pairs):
        ax = axes[i]
        
        # Use globally cleaned data
        x = df_clean[PLDDT_COLUMN].values
        y = df_clean[y_col].values
        
        # Density plot using hexbin
        hexbin = ax.hexbin(x, y, gridsize=12, cmap=cmap, bins='log', mincnt=1, alpha=0.9)
        
        # Linear regression line
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_range = np.array([x.min(), x.max()])
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
        
        # Pearson correlation
        r_val, _ = pearsonr(x, y)
        
        # Add correlation text box
        textstr = f'$r$ = {r_val:.2f}'
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black')
        ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=24,
                verticalalignment='top', horizontalalignment='right', bbox=props)
        
        ax.set_xlabel('AF2 pLDDT', fontsize=18)
        ax.set_ylabel(y_label, fontsize=18)
        ax.set_title(title, fontsize=22, pad=10)
        
        # Style adjustments
        ax.tick_params(labelsize=14)
        ax.grid(True, alpha=0.3)
        
    # Single colorbar for all plots (matching the uploaded image's style)
    # The uploaded image has a tall colorbar on the right.
    plt.tight_layout()
    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(hexbin, cax=cbar_ax)
    cbar.set_label(r"$\log_{10} N$ [count]", fontsize=14)
    
    save_path = f"{output_dir}/rosetta_metrics_vs_plddt_density.svg"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved Rosetta metrics density plots: {save_path}")
    plt.show()
    plt.close()


def main():
    """Main execution"""
    set_plot_style()
    
    print("\n" + "="*80)
    print("COMPREHENSIVE FEATURE INTERACTION ANALYSIS - ALL PAIRS")
    print("="*80)
    
    # Train RF
    print("\n🌲 Training Random Forest...")
    rf, scaler, features, X_scaled, y, data_clean = load_and_train_rf()
    print("✓ Model trained")
    
    # Create Rosetta metrics vs pLDDT density plots
    create_rosetta_density_plots(data_clean, OUTPUT_DIR)

    # Create predicted vs actual plot (RF with cross-validation)
    r_value, r2, rmse, mae = create_prediction_plot(rf, X_scaled, y, OUTPUT_DIR)
    
    # Extract and visualize equation with comprehensive analysis
    lr_model, importances, r_linear, r2_linear, r_rf, r2_rf = extract_rf_equation_approximation(
        rf, scaler, features, X_scaled, y, OUTPUT_DIR
    )
    
    # Create all interaction heatmaps
    pair_strengths = create_all_interaction_heatmaps(rf, scaler, features, X_scaled, OUTPUT_DIR)
    
    # Create top 6 interactions figure (cleaner for publication)
    create_top_interactions_figure(rf, scaler, features, X_scaled, OUTPUT_DIR, pair_strengths, top_n=6)
    
    # Create interaction strength matrix
    create_interaction_strength_matrix(pair_strengths, features, OUTPUT_DIR)
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY OF ANALYSIS")
    print(f"{'='*80}\n")
    
    print("📊 MODEL PERFORMANCE COMPARISON:")
    print(f"\n  Linear Model:")
    print(f"    Pearson r: {r_linear:.4f}")
    print(f"    R² score: {r2_linear:.4f}")
    
    print(f"\n  Random Forest (CV):")
    print(f"    Pearson r: {r_value:.4f}")
    print(f"    R² score: {r2:.4f}")
    print(f"    RMSE: {rmse:.2f}")
    print(f"    MAE: {mae:.2f}")
    
    print(f"\n  Improvement by RF:")
    print(f"    Δr = {r_value - r_linear:.4f} ({100*(r_value - r_linear)/r_linear:.1f}% better)")
    print(f"    ΔR² = {r2 - r2_linear:.4f}")
    
    print("\n📊 STRONGEST INTERACTIONS (Top 5):\n")
    for i, (feat1, feat2, strength) in enumerate(pair_strengths[:5], 1):
        print(f"{i}. {feat1:<25} × {feat2:<23} = {strength:>6.2f}")
    
    print("\n📝 FILES CREATED:")
    print("\n1. linear_model_comprehensive_analysis.svg")
    print("   - Linear model predictions vs actual AF2 pLDDT")
    print("   - Model equation displayed")
    print("   - Comparison with RF performance")
    print(f"   - Linear: r={r_linear:.3f}, R²={r2_linear:.3f}")
    
    print("\n2. linear_model_equation.txt")
    print("   - Full equation and coefficients")
    
    print("\n3. rf_predicted_vs_actual_pLDDT.svg")
    print("   - RF cross-validated predictions vs actual pLDDT")
    print(f"   - RF: r={r_value:.3f}, R²={r2:.3f}")
    
    print("\n4. rf_top6_interactions.svg")
    print("   - Top 6 non-linear feature interactions")
    
    print("\n5. interaction_strength_matrix.svg")
    print("   - Matrix of all interaction strengths")
    
    print("\n6. rf_all_feature_interactions.svg")
    print("   - All 10 feature pair interactions")
    
    print("\n7. rosetta_metrics_vs_plddt_density.svg")
    print("   - Density plots of key Rosetta metrics vs AF2 pLDDT")
    
    print("\n💡 KEY INSIGHTS:")
    print(f"\n• Random Forest (r={r_value:.3f}) outperforms Linear Model (r={r_linear:.3f})")
    print(f"  by {100*(r_value - r_linear)/r_linear:.1f}% due to capturing non-linear interactions")
    
    print("\n• Top feature importances (RF):")
    for feat, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True)[:3]:
        print(f"    {feat}: {imp:.3f}")
    
    print("\n• Top non-linear interactions explain why RF excels")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

# %%
