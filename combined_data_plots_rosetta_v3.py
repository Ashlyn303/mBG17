#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from matplotlib.colors import LinearSegmentedColormap

from sklearn.linear_model import Lasso, LassoCV, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold, cross_val_predict, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings('ignore')

# Set up plotting parameters
size = 25
plt.rc('axes', titlesize=size)
plt.rc('axes', labelsize=size)
plt.rc('xtick', labelsize=size)
plt.rc('ytick', labelsize=size)
plt.rc('legend', fontsize=size)
plt.rc('figure', titlesize=5)
mpl.rcParams['figure.figsize'] = 12, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

# ======= USER CONFIGURATION SECTION =======
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/rosetta_interface_analysis'
PLDDT_COLUMN = 'pLDDT'
PLOT_WIDTH = 20
PLOT_HEIGHT = 12
PLOT_DPI = 300
DISPLAY_PLOT = True

# Outlier filtering settings
ENABLE_OUTLIER_FILTERING = True
OUTLIER_METHOD = 'iqr'
IQR_FACTOR = 1.5
Z_THRESHOLD = 3.0
SHOW_OUTLIER_STATS = True
CONSISTENT_OUTLIER_FILTERING = True
OUTLIER_DETECTION_METRICS = ['dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']

# Robust modeling settings
N_OUTER_FOLDS = 5  # Outer CV for unbiased performance estimate
N_INNER_FOLDS = 3  # Inner CV for hyperparameter tuning
N_RANDOM_SEEDS = 5  # Multiple seeds for stability assessment
ENABLE_FEATURE_ENGINEERING = True  # Add interaction terms
ENSEMBLE_METHODS = True  # Combine predictions from all three methods

# ======= END OF USER CONFIGURATION =======

def grey_cmap():
    """Create a very light grey to black colormap"""
    colors = ['#F8F8F8', '#F0F0F0', '#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#404040', '#000000']
    custom_cmap = LinearSegmentedColormap.from_list("very_light_grey_to_black", colors, N=1000)
    return custom_cmap

def detect_outliers(data, method='iqr', z_threshold=3, iqr_factor=1.5):
    """Detect outliers using different methods"""
    if method == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - iqr_factor * IQR
        upper_bound = Q3 + iqr_factor * IQR
        mask = (data >= lower_bound) & (data <= upper_bound)
    elif method == 'z_score':
        z_scores = np.abs((data - data.mean()) / data.std())
        mask = z_scores <= z_threshold
    elif method == 'percentile':
        lower_percentile = data.quantile(0.01)
        upper_percentile = data.quantile(0.99)
        mask = (data >= lower_percentile) & (data <= upper_percentile)
    return mask

def detect_consistent_outliers(df, metrics, plddt_column='pLDDT', method='iqr', z_threshold=3, iqr_factor=1.5):
    """Detect outliers consistently across all specified metrics and pLDDT"""
    print(f"Detecting consistent outliers across {len(metrics)} metrics + pLDDT using {method.upper()} method...")
    
    consistent_mask = pd.Series(True, index=df.index)
    outlier_info = {}
    all_metrics = [plddt_column] + metrics
    
    for metric in all_metrics:
        if metric not in df.columns:
            print(f"Warning: Column '{metric}' not found in dataframe")
            continue
        
        clean_data = df[metric].dropna()
        if len(clean_data) == 0:
            print(f"Warning: No valid data for metric '{metric}'")
            continue
        
        metric_mask = detect_outliers(clean_data, method=method, z_threshold=z_threshold, iqr_factor=iqr_factor)
        metric_outlier_mask = pd.Series(False, index=df.index)
        metric_outlier_mask[clean_data.index] = ~metric_mask
        
        outliers_count = metric_outlier_mask.sum()
        outlier_info[metric] = {
            'outliers_count': outliers_count,
            'total_valid': len(clean_data),
            'outlier_percentage': (outliers_count / len(clean_data)) * 100 if len(clean_data) > 0 else 0
        }
        
        consistent_mask = consistent_mask & ~metric_outlier_mask
        print(f"  {metric}: {outliers_count} outliers ({outlier_info[metric]['outlier_percentage']:.1f}%) from {len(clean_data)} valid points")
    
    total_outliers = (~consistent_mask).sum()
    total_points = len(df)
    final_inliers = consistent_mask.sum()
    
    print(f"\nConsistent outlier filtering results:")
    print(f"  Total data points: {total_points}")
    print(f"  Total outliers (any metric): {total_outliers} ({(total_outliers/total_points)*100:.1f}%)")
    print(f"  Final inliers: {final_inliers} ({(final_inliers/total_points)*100:.1f}%)")
    
    return consistent_mask, outlier_info

def combine_csv_files(csv_files):
    """Combine multiple CSV files into one dataframe"""
    print(f"\n{'='*60}")
    print(f"COMBINING {len(csv_files)} CSV FILES")
    print(f"{'='*60}")
    
    combined_data = []
    file_info = []
    
    for csv_file in csv_files:
        if not os.path.exists(csv_file):
            print(f"⚠️  File not found: {csv_file}")
            continue
            
        try:
            df = pd.read_csv(csv_file)
            file_name = os.path.basename(csv_file)
            df['source_file'] = file_name
            
            print(f"✅ Loaded {file_name}: {len(df):,} rows")
            combined_data.append(df)
            file_info.append({'name': file_name, 'rows': len(df)})
            
        except Exception as e:
            print(f"❌ Error reading {csv_file}: {e}")
    
    if not combined_data:
        print("❌ No valid data files found!")
        return None
    
    print(f"\n📊 Combining {len(combined_data)} datasets...")
    try:
        combined_df = pd.concat(combined_data, ignore_index=True, sort=False)
        total_rows = len(combined_df)
        print(f"✅ Combined dataset: {total_rows:,} total rows")
        
        print(f"\nFile breakdown:")
        for info in file_info:
            percentage = (info['rows'] / total_rows) * 100
            print(f"  {info['name']:<50}: {info['rows']:>7,} rows ({percentage:>5.1f}%)")
        
        return combined_df
        
    except Exception as e:
        print(f"❌ Error combining datasets: {e}")
        return None

def engineer_features(df, base_metrics):
    """Create interaction and ratio features"""
    df_eng = df.copy()
    
    if 'dG_separated' in df.columns and 'dSASA_int' in df.columns:
        df_eng['dG_per_dSASA'] = df['dG_separated'] / (df['dSASA_int'] + 1e-10)
    
    if 'hbonds_int' in df.columns and 'dSASA_int' in df.columns:
        df_eng['hbonds_per_dSASA'] = df['hbonds_int'] / (df['dSASA_int'] + 1e-10)
    
    if 'dG_separated' in df.columns and 'sc_value' in df.columns:
        df_eng['dG_x_sc'] = df['dG_separated'] * df['sc_value']
    
    if 'hbond_E_fraction' in df.columns and 'hbonds_int' in df.columns:
        df_eng['hbond_quality'] = df['hbond_E_fraction'] * df['hbonds_int']
    
    return df_eng

def corr_greedy_select_robust(df, feature_cols, y_col, max_features=5, 
                               corr_prune=0.90, min_delta_r=0.003, verbose=True):
    """
    Robust forward feature selection using cross-validation
    """
    data = df[feature_cols + [y_col]].dropna().copy()
    if len(data) < 100:
        return [], pd.Series(dtype=float), 0.0, 0.0, None
    
    X = data[feature_cols].values
    y = data[y_col].values
    
    scaler = StandardScaler().fit(X)
    Xz = scaler.transform(X)
    
    from sklearn.linear_model import LinearRegression
    
    selected, remaining = [], feature_cols.copy()
    prev_r_cv = -1.0
    
    cv_splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    
    while remaining and len(selected) < max_features:
        # Prune highly correlated candidates
        pruned = []
        for f in remaining:
            keep = True
            for s in selected:
                rfs = abs(data[f].corr(data[s]))
                if rfs >= corr_prune:
                    keep = False
                    break
            if keep:
                pruned.append(f)
        
        if not pruned:
            break
        
        best_f, best_r_cv = None, prev_r_cv
        
        for f in pruned:
            trial = selected + [f]
            idx = [feature_cols.index(t) for t in trial]
            Xsub = Xz[:, idx]
            
            # Use CV score instead of training score
            model = LinearRegression()
            cv_scores = cross_val_score(model, Xsub, y, cv=cv_splitter, 
                                       scoring='r2', n_jobs=-1)
            r_cv = np.mean(cv_scores)
            
            if r_cv > best_r_cv + 1e-12:
                best_r_cv, best_f = r_cv, f
        
        if best_f is None or (best_r_cv - prev_r_cv) < min_delta_r:
            break
        
        selected.append(best_f)
        remaining.remove(best_f)
        prev_r_cv = best_r_cv
        
        if verbose:
            print(f"  + {best_f}  -> CV r² = {best_r_cv:.3f}")
    
    # Final model and coefficients
    if selected:
        idx = [feature_cols.index(t) for t in selected]
        model = LinearRegression().fit(Xz[:, idx], y)
        coefs = pd.Series(model.coef_, index=selected)
        
        # Get CV predictions
        yhat_cv = cross_val_predict(model, Xz[:, idx], y, cv=cv_splitter)
        final_r = np.corrcoef(yhat_cv, y)[0, 1]
        final_r2 = r2_score(y, yhat_cv)
        
        return selected, coefs, final_r, final_r2, scaler
    else:
        return [], pd.Series(dtype=float), 0.0, 0.0, None

def train_lasso_robust(X, y, n_outer_folds=5, n_inner_folds=3, random_state=42):
    """
    Train LASSO with nested cross-validation for unbiased performance estimation
    """
    from sklearn.linear_model import LassoCV, Lasso
    from sklearn.model_selection import KFold
    
    print("\n" + "="*60)
    print("TRAINING LASSO WITH NESTED CROSS-VALIDATION")
    print("="*60)
    
    outer_cv = KFold(n_splits=n_outer_folds, shuffle=True, random_state=random_state)
    
    # Storage for results
    outer_scores = []
    optimal_alphas = []
    feature_importances = []
    all_coefs = []
    
    fold_predictions = np.zeros(len(y))
    fold_counts = np.zeros(len(y))
    
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X)):
        print(f"\nOuter Fold {fold_idx + 1}/{n_outer_folds}")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Inner CV for hyperparameter tuning
        lasso_cv = LassoCV(cv=n_inner_folds, random_state=random_state, 
                          max_iter=5000, n_jobs=-1)
        lasso_cv.fit(X_train, y_train)
        
        optimal_alpha = lasso_cv.alpha_
        optimal_alphas.append(optimal_alpha)
        
        # Evaluate on test fold
        y_pred = lasso_cv.predict(X_test)
        fold_score = r2_score(y_test, y_pred)
        outer_scores.append(fold_score)
        
        # Store predictions
        fold_predictions[test_idx] = y_pred
        fold_counts[test_idx] += 1
        
        # Store coefficients
        all_coefs.append(lasso_cv.coef_)
        
        print(f"  Optimal alpha: {optimal_alpha:.6f}")
        print(f"  Test R²: {fold_score:.4f}")
        print(f"  Non-zero features: {np.sum(np.abs(lasso_cv.coef_) > 1e-6)}")
    
    # Average coefficients across folds
    avg_coefs = np.mean(all_coefs, axis=0)
    std_coefs = np.std(all_coefs, axis=0)
    
    # Overall performance
    overall_r2 = r2_score(y, fold_predictions)
    overall_r = np.corrcoef(y, fold_predictions)[0, 1]
    
    print(f"\n{'='*60}")
    print(f"NESTED CV RESULTS:")
    print(f"  Mean R² (outer CV): {np.mean(outer_scores):.4f} ± {np.std(outer_scores):.4f}")
    print(f"  Overall R²: {overall_r2:.4f}")
    print(f"  Overall r: {overall_r:.4f}")
    print(f"  Mean optimal alpha: {np.mean(optimal_alphas):.6f} ± {np.std(optimal_alphas):.6f}")
    print(f"{'='*60}")
    
    # Train final model on all data
    final_lasso = LassoCV(cv=n_inner_folds, random_state=random_state, 
                         max_iter=5000, n_jobs=-1)
    final_lasso.fit(X, y)
    
    results = {
        'model': final_lasso,
        'coefs': final_lasso.coef_,
        'avg_coefs': avg_coefs,
        'std_coefs': std_coefs,
        'cv_scores': outer_scores,
        'mean_cv_r2': np.mean(outer_scores),
        'std_cv_r2': np.std(outer_scores),
        'overall_r2': overall_r2,
        'overall_r': overall_r,
        'optimal_alphas': optimal_alphas,
        'y_pred_cv': fold_predictions,
        'y_true': y
    }
    
    return results

def train_rf_robust(X, y, n_outer_folds=5, n_inner_folds=3, random_state=42):
    """
    Train Random Forest with nested cross-validation and hyperparameter tuning
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold, GridSearchCV
    
    print("\n" + "="*60)
    print("TRAINING RANDOM FOREST WITH NESTED CROSS-VALIDATION")
    print("="*60)
    
    # Parameter grid for tuning
    param_grid = {
        'n_estimators': [100, 300, 500],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }
    
    outer_cv = KFold(n_splits=n_outer_folds, shuffle=True, random_state=random_state)
    
    outer_scores = []
    best_params_list = []
    feature_importances = []
    
    fold_predictions = np.zeros(len(y))
    fold_counts = np.zeros(len(y))
    
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X)):
        print(f"\nOuter Fold {fold_idx + 1}/{n_outer_folds}")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Inner CV for hyperparameter tuning
        rf_base = RandomForestRegressor(random_state=random_state, n_jobs=-1)
        
        grid_search = GridSearchCV(
            rf_base, param_grid, cv=n_inner_folds, 
            scoring='r2', n_jobs=-1, verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        best_params = grid_search.best_params_
        best_params_list.append(best_params)
        
        # Evaluate on test fold
        y_pred = grid_search.predict(X_test)
        fold_score = r2_score(y_test, y_pred)
        outer_scores.append(fold_score)
        
        # Store predictions
        fold_predictions[test_idx] = y_pred
        fold_counts[test_idx] += 1
        
        # Store feature importances
        feature_importances.append(grid_search.best_estimator_.feature_importances_)
        
        print(f"  Best params: {best_params}")
        print(f"  Test R²: {fold_score:.4f}")
    
    # Average feature importances
    avg_importances = np.mean(feature_importances, axis=0)
    std_importances = np.std(feature_importances, axis=0)
    
    # Overall performance
    overall_r2 = r2_score(y, fold_predictions)
    overall_r = np.corrcoef(y, fold_predictions)[0, 1]
    
    print(f"\n{'='*60}")
    print(f"NESTED CV RESULTS:")
    print(f"  Mean R² (outer CV): {np.mean(outer_scores):.4f} ± {np.std(outer_scores):.4f}")
    print(f"  Overall R²: {overall_r2:.4f}")
    print(f"  Overall r: {overall_r:.4f}")
    print(f"{'='*60}")
    
    # Train final model on all data with most common best parameters
    from collections import Counter
    
    # Find most common parameter choices
    param_counts = {param: Counter() for param in param_grid.keys()}
    for params in best_params_list:
        for param, value in params.items():
            param_counts[param][value] += 1
    
    final_params = {param: counter.most_common(1)[0][0] 
                   for param, counter in param_counts.items()}
    
    print(f"\nFinal model parameters: {final_params}")
    
    final_rf = RandomForestRegressor(**final_params, random_state=random_state, n_jobs=-1)
    final_rf.fit(X, y)
    
    results = {
        'model': final_rf,
        'feature_importances': final_rf.feature_importances_,
        'avg_importances': avg_importances,
        'std_importances': std_importances,
        'cv_scores': outer_scores,
        'mean_cv_r2': np.mean(outer_scores),
        'std_cv_r2': np.std(outer_scores),
        'overall_r2': overall_r2,
        'overall_r': overall_r,
        'best_params_list': best_params_list,
        'final_params': final_params,
        'y_pred_cv': fold_predictions,
        'y_true': y
    }
    
    return results

def train_corr_greedy_robust(df, feature_cols, y_col, n_seeds=5):
    """
    Train correlation greedy with multiple random seeds for stability
    """
    print("\n" + "="*60)
    print("TRAINING CORRELATION GREEDY WITH MULTIPLE SEEDS")
    print("="*60)
    
    all_selected = []
    all_coefs = []
    all_scores = []
    all_predictions = []
    
    data = df[feature_cols + [y_col]].dropna().copy()
    y = data[y_col].values
    
    for seed in range(n_seeds):
        print(f"\n--- Seed {seed + 1}/{n_seeds} ---")
        
        selected, coefs, r_cv, r2_cv, scaler = corr_greedy_select_robust(
            data, feature_cols, y_col,
            max_features=5, corr_prune=0.90, min_delta_r=0.003, verbose=True
        )
        
        if selected:
            all_selected.append(selected)
            all_coefs.append(coefs)
            all_scores.append(r2_cv)
            
            # Get CV predictions
            X = data[feature_cols].values
            idx = [feature_cols.index(f) for f in selected]
            X_scaled = scaler.transform(X)
            
            from sklearn.linear_model import LinearRegression
            from sklearn.model_selection import cross_val_predict, KFold
            
            cv = KFold(n_splits=5, shuffle=True, random_state=seed)
            model = LinearRegression()
            y_pred = cross_val_predict(model, X_scaled[:, idx], y, cv=cv)
            all_predictions.append(y_pred)
    
    # Find most commonly selected features
    from collections import Counter
    feature_counter = Counter()
    for selected in all_selected:
        feature_counter.update(selected)
    
    print(f"\n{'='*60}")
    print("FEATURE SELECTION STABILITY:")
    print(f"{'='*60}")
    for feature, count in feature_counter.most_common():
        print(f"  {feature}: selected {count}/{n_seeds} times ({count/n_seeds*100:.0f}%)")
    
    # Use features selected in majority of runs
    stable_features = [f for f, c in feature_counter.items() if c >= n_seeds/2]
    
    print(f"\nStable features (selected in ≥50% of runs): {stable_features}")
    print(f"Mean CV R²: {np.mean(all_scores):.4f} ± {np.std(all_scores):.4f}")
    
    # Train final model with stable features
    if stable_features:
        X = data[feature_cols].values
        scaler = StandardScaler().fit(X)
        X_scaled = scaler.transform(X)
        idx = [feature_cols.index(f) for f in stable_features]
        
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_scaled[:, idx], y)
        
        # Get overall CV predictions (average across all seeds)
        avg_predictions = np.mean(all_predictions, axis=0)
        overall_r2 = r2_score(y, avg_predictions)
        overall_r = np.corrcoef(y, avg_predictions)[0, 1]
        
        coefs = pd.Series(model.coef_, index=stable_features)
    else:
        model = None
        coefs = pd.Series(dtype=float)
        avg_predictions = np.zeros(len(y))
        overall_r2 = 0.0
        overall_r = 0.0
    
    results = {
        'model': model,
        'scaler': scaler,
        'selected_features': stable_features,
        'coefs': coefs,
        'feature_counter': feature_counter,
        'cv_scores': all_scores,
        'mean_cv_r2': np.mean(all_scores),
        'std_cv_r2': np.std(all_scores),
        'overall_r2': overall_r2,
        'overall_r': overall_r,
        'y_pred_cv': avg_predictions,
        'y_true': y,
        'all_selected': all_selected
    }
    
    return results

def create_ensemble_predictions(lasso_results, rf_results, greedy_results):
    """
    Create ensemble predictions by averaging the three methods
    """
    print("\n" + "="*60)
    print("CREATING ENSEMBLE PREDICTIONS")
    print("="*60)
    
    # Get predictions from each method
    pred_lasso = lasso_results['y_pred_cv']
    pred_rf = rf_results['y_pred_cv']
    pred_greedy = greedy_results['y_pred_cv']
    y_true = lasso_results['y_true']
    
    # Simple average ensemble
    pred_ensemble = (pred_lasso + pred_rf + pred_greedy) / 3
    
    # Calculate performance
    r_ensemble = np.corrcoef(y_true, pred_ensemble)[0, 1]
    r2_ensemble = r2_score(y_true, pred_ensemble)
    mae_ensemble = mean_absolute_error(y_true, pred_ensemble)
    rmse_ensemble = np.sqrt(mean_squared_error(y_true, pred_ensemble))
    
    print(f"\nEnsemble Performance:")
    print(f"  r: {r_ensemble:.4f}")
    print(f"  R²: {r2_ensemble:.4f}")
    print(f"  MAE: {mae_ensemble:.4f}")
    print(f"  RMSE: {rmse_ensemble:.4f}")
    
    # Compare with individual methods
    print(f"\nComparison:")
    print(f"  LASSO   - r: {lasso_results['overall_r']:.4f}, R²: {lasso_results['overall_r2']:.4f}")
    print(f"  RF      - r: {rf_results['overall_r']:.4f}, R²: {rf_results['overall_r2']:.4f}")
    print(f"  Greedy  - r: {greedy_results['overall_r']:.4f}, R²: {greedy_results['overall_r2']:.4f}")
    print(f"  Ensemble- r: {r_ensemble:.4f}, R²: {r2_ensemble:.4f}")
    
    results = {
        'y_pred': pred_ensemble,
        'y_true': y_true,
        'r': r_ensemble,
        'r2': r2_ensemble,
        'mae': mae_ensemble,
        'rmse': rmse_ensemble,
        'individual_predictions': {
            'lasso': pred_lasso,
            'rf': pred_rf,
            'greedy': pred_greedy
        }
    }
    
    return results

def plot_robust_comparison(lasso_results, rf_results, greedy_results, 
                          ensemble_results, output_dir, feature_names):
    """
    Create comprehensive comparison plots
    """
    print("\nCreating comparison plots...")
    
    cmap = grey_cmap()
    
    # Figure 1: CV predictions for all methods + ensemble
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    methods_data = [
        ('LASSO', lasso_results),
        ('Random Forest', rf_results),
        ('Corr. Greedy', greedy_results),
        ('Ensemble', ensemble_results)
    ]
    
    for idx, (method_name, results) in enumerate(methods_data):
        ax = axes[idx // 2, idx % 2]
        
        if method_name == 'Ensemble':
            y_true = results['y_true']
            y_pred = results['y_pred']
            r = results['r']
            r2 = results['r2']
        else:
            y_true = results['y_true']
            y_pred = results['y_pred_cv']
            r = results['overall_r']
            r2 = results['overall_r2']
        
        # Hexbin plot
        hb = ax.hexbin(y_true, y_pred, gridsize=30, cmap=cmap, bins='log', mincnt=1)
        
        # Perfect prediction line
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, 'k--', alpha=0.6, linewidth=2)
        
        # Best fit line
        z = np.polyfit(y_true, y_pred, 1)
        p = np.poly1d(z)
        ax.plot(lims, p(lims), 'r-', linewidth=2, alpha=0.8)
        
        # Stats box
        if method_name != 'Ensemble':
            stats_text = f"r = {r:.3f}\nR² = {r2:.3f}\nCV R² = {results['mean_cv_r2']:.3f} ± {results['std_cv_r2']:.3f}"
        else:
            stats_text = f"r = {r:.3f}\nR² = {r2:.3f}"
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
                va='top', ha='left', fontsize=14,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('True pLDDT', fontsize=14)
        ax.set_ylabel('Predicted pLDDT', fontsize=14)
        ax.set_title(f'{method_name}', fontsize=16, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'robust_comparison_predictions.png'), 
                dpi=300, bbox_inches='tight')
    print("✓ Saved predictions comparison plot")
    
    # Figure 2: Feature importance comparison
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # LASSO coefficients
    ax = axes[0]
    lasso_coefs = pd.Series(lasso_results['avg_coefs'], index=feature_names)
    lasso_std = pd.Series(lasso_results['std_coefs'], index=feature_names)
    
    # Filter non-zero coefficients
    mask = np.abs(lasso_coefs) > 1e-6
    lasso_coefs_nz = lasso_coefs[mask].sort_values(key=abs)
    lasso_std_nz = lasso_std[mask].loc[lasso_coefs_nz.index]
    
    y_pos = np.arange(len(lasso_coefs_nz))
    ax.barh(y_pos, lasso_coefs_nz.values, xerr=lasso_std_nz.values, 
            capsize=5, color='steelblue', alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lasso_coefs_nz.index, fontsize=11)
    ax.set_xlabel('Coefficient (standardized)', fontsize=12)
    ax.set_title('LASSO Feature Importance\n(avg ± std across CV folds)', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='k', linestyle='--', linewidth=1)
    ax.grid(alpha=0.3, axis='x')
    
    # RF feature importances
    ax = axes[1]
    rf_imp = pd.Series(rf_results['avg_importances'], index=feature_names)
    rf_std = pd.Series(rf_results['std_importances'], index=feature_names)
    rf_imp_sorted = rf_imp.sort_values()[-10:]  # Top 10
    rf_std_sorted = rf_std.loc[rf_imp_sorted.index]
    
    y_pos = np.arange(len(rf_imp_sorted))
    ax.barh(y_pos, rf_imp_sorted.values, xerr=rf_std_sorted.values,
            capsize=5, color='forestgreen', alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rf_imp_sorted.index, fontsize=11)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title('Random Forest Feature Importance\n(avg ± std across CV folds)', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, axis='x')
    
    # Greedy selection frequency
    ax = axes[2]
    if greedy_results['selected_features']:
        feature_freq = pd.Series(greedy_results['feature_counter'])
        feature_freq = feature_freq.sort_values()
        
        y_pos = np.arange(len(feature_freq))
        bars = ax.barh(y_pos, feature_freq.values, color='coral', alpha=0.7)
        
        # Color bars by frequency
        for i, (bar, freq) in enumerate(zip(bars, feature_freq.values)):
            if freq >= N_RANDOM_SEEDS * 0.8:
                bar.set_color('darkgreen')
            elif freq >= N_RANDOM_SEEDS * 0.5:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_freq.index, fontsize=11)
        ax.set_xlabel('Selection Frequency', fontsize=12)
        ax.set_title(f'Greedy Selection Stability\n(frequency across {N_RANDOM_SEEDS} random seeds)', 
                    fontsize=14, fontweight='bold')
        ax.set_xlim(0, N_RANDOM_SEEDS)
        ax.grid(alpha=0.3, axis='x')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='darkgreen', alpha=0.7, label=f'≥80% ({N_RANDOM_SEEDS * 0.8:.0f}+)'),
            Patch(facecolor='orange', alpha=0.7, label=f'50-80% ({N_RANDOM_SEEDS * 0.5:.0f}-{N_RANDOM_SEEDS * 0.8:.0f})'),
            Patch(facecolor='red', alpha=0.7, label=f'<50% (<{N_RANDOM_SEEDS * 0.5:.0f})')
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'robust_feature_importance.png'), 
                dpi=300, bbox_inches='tight')
    print("✓ Saved feature importance plot")
    
    # Figure 3: Performance summary
    fig, ax = plt.subplots(figsize=(12, 6))
    
    methods = ['LASSO', 'Random Forest', 'Corr. Greedy', 'Ensemble']
    cv_r2_means = [
        lasso_results['mean_cv_r2'],
        rf_results['mean_cv_r2'],
        greedy_results['mean_cv_r2'],
        np.nan  # Ensemble doesn't have nested CV
    ]
    cv_r2_stds = [
        lasso_results['std_cv_r2'],
        rf_results['std_cv_r2'],
        greedy_results['std_cv_r2'],
        0
    ]
    overall_r2s = [
        lasso_results['overall_r2'],
        rf_results['overall_r2'],
        greedy_results['overall_r2'],
        ensemble_results['r2']
    ]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, cv_r2_means, width, yerr=cv_r2_stds,
                   label='Nested CV R²', alpha=0.8, capsize=5, color='steelblue')
    bars2 = ax.bar(x + width/2, overall_r2s, width,
                   label='Overall R²', alpha=0.8, color='coral')
    
    ax.set_ylabel('R² Score', fontsize=14)
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3, axis='y')
    ax.set_ylim(0, max(overall_r2s) * 1.15)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'robust_performance_summary.png'), 
                dpi=300, bbox_inches='tight')
    print("✓ Saved performance summary plot")
    
    plt.close('all')

def create_robust_combined_metric(df, plddt_column='pLDDT', filter_positive_dG=False):
    """
    Main function to create robust combined metrics using LASSO, RF, and Greedy
    """
    print("\n" + "="*80)
    print("CREATING ROBUST COMBINED METRICS")
    print("="*80)
    
    # Base metrics
    base_metrics = ['dG_separated', 'sc_value', 'hbonds_int', 'dSASA_int', 'hbond_E_fraction']
    available_metrics = [m for m in base_metrics if m in df.columns]
    
    if len(available_metrics) < 2:
        print(f"Error: Need at least 2 metrics, found {len(available_metrics)}")
        return None, None
    
    # Feature engineering
    if ENABLE_FEATURE_ENGINEERING:
        print("\nEngineering additional features...")
        df_eng = engineer_features(df, base_metrics)
        
        # Add engineered features to available metrics
        if 'dG_per_dSASA' in df_eng.columns:
            available_metrics.append('dG_per_dSASA')
        if 'hbonds_per_dSASA' in df_eng.columns:
            available_metrics.append('hbonds_per_dSASA')
        if 'dG_x_sc' in df_eng.columns:
            available_metrics.append('dG_x_sc')
        if 'hbond_quality' in df_eng.columns:
            available_metrics.append('hbond_quality')
    else:
        df_eng = df.copy()
    
    print(f"\nFeatures for modeling: {available_metrics}")
    
    # Filter data
    if filter_positive_dG and 'dG_separated' in df_eng.columns:
        original_count = len(df_eng)
        df_eng = df_eng[df_eng['dG_separated'] < 0].copy()
        print(f"\n🔄 Filtered out {original_count - len(df_eng)} points with dG_separated ≥ 0")
    
    # Prepare data
    data_clean = df_eng[available_metrics + [plddt_column]].dropna()
    print(f"\nClean data points: {len(data_clean):,}")
    
    if len(data_clean) < 100:
        print("Error: Insufficient data points")
        return None, None
    
    X = data_clean[available_metrics].values
    y = data_clean[plddt_column].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train all three methods
    lasso_results = train_lasso_robust(X_scaled, y, N_OUTER_FOLDS, N_INNER_FOLDS)
    rf_results = train_rf_robust(X_scaled, y, N_OUTER_FOLDS, N_INNER_FOLDS)
    greedy_results = train_corr_greedy_robust(data_clean, available_metrics, plddt_column, N_RANDOM_SEEDS)
    
    # Create ensemble
    if ENSEMBLE_METHODS:
        ensemble_results = create_ensemble_predictions(lasso_results, rf_results, greedy_results)
    else:
        ensemble_results = None
    
    # Create plots
    plot_robust_comparison(lasso_results, rf_results, greedy_results, 
                          ensemble_results, OUTPUT_DIR, available_metrics)
    
    # Add predictions to dataframe
    df_output = df.copy()
    df_output['lasso_pred'] = np.nan
    df_output['rf_pred'] = np.nan
    df_output['greedy_pred'] = np.nan
    
    df_output.loc[data_clean.index, 'lasso_pred'] = lasso_results['y_pred_cv']
    df_output.loc[data_clean.index, 'rf_pred'] = rf_results['y_pred_cv']
    df_output.loc[data_clean.index, 'greedy_pred'] = greedy_results['y_pred_cv']
    
    if ensemble_results:
        df_output['ensemble_pred'] = np.nan
        df_output.loc[data_clean.index, 'ensemble_pred'] = ensemble_results['y_pred']
    
    results_summary = {
        'lasso': lasso_results,
        'rf': rf_results,
        'greedy': greedy_results,
        'ensemble': ensemble_results,
        'feature_names': available_metrics,
        'scaler': scaler
    }
    
    return df_output, results_summary

def save_results_summary(results_summary, output_dir):
    """
    Save detailed results summary to text file
    """
    output_file = os.path.join(output_dir, 'robust_analysis_summary.txt')
    
    with open(output_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("ROBUST ANALYSIS RESULTS SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Configuration:\n")
        f.write(f"  Outer CV folds: {N_OUTER_FOLDS}\n")
        f.write(f"  Inner CV folds: {N_INNER_FOLDS}\n")
        f.write(f"  Random seeds (Greedy): {N_RANDOM_SEEDS}\n")
        f.write(f"  Feature engineering: {ENABLE_FEATURE_ENGINEERING}\n")
        f.write(f"  Ensemble methods: {ENSEMBLE_METHODS}\n\n")
        
        # LASSO results
        f.write("-"*80 + "\n")
        f.write("LASSO RESULTS\n")
        f.write("-"*80 + "\n")
        lasso = results_summary['lasso']
        f.write(f"Overall R²: {lasso['overall_r2']:.4f}\n")
        f.write(f"Overall r: {lasso['overall_r']:.4f}\n")
        f.write(f"Nested CV R²: {lasso['mean_cv_r2']:.4f} ± {lasso['std_cv_r2']:.4f}\n")
        f.write(f"Optimal alpha: {np.mean(lasso['optimal_alphas']):.6f} ± {np.std(lasso['optimal_alphas']):.6f}\n\n")
        
        f.write("Average coefficients across folds:\n")
        for feat, coef, std in zip(results_summary['feature_names'], 
                                  lasso['avg_coefs'], 
                                  lasso['std_coefs']):
            if abs(coef) > 1e-6:
                f.write(f"  {feat}: {coef:.4f} ± {std:.4f}\n")
        f.write("\n")
        
        # RF results
        f.write("-"*80 + "\n")
        f.write("RANDOM FOREST RESULTS\n")
        f.write("-"*80 + "\n")
        rf = results_summary['rf']
        f.write(f"Overall R²: {rf['overall_r2']:.4f}\n")
        f.write(f"Overall r: {rf['overall_r']:.4f}\n")
        f.write(f"Nested CV R²: {rf['mean_cv_r2']:.4f} ± {rf['std_cv_r2']:.4f}\n")
        f.write(f"Final parameters: {rf['final_params']}\n\n")
        
        f.write("Average feature importances:\n")
        imp_sorted = sorted(zip(results_summary['feature_names'], 
                               rf['avg_importances'], 
                               rf['std_importances']),
                          key=lambda x: x[1], reverse=True)
        for feat, imp, std in imp_sorted[:10]:
            f.write(f"  {feat}: {imp:.4f} ± {std:.4f}\n")
        f.write("\n")
        
        # Greedy results
        f.write("-"*80 + "\n")
        f.write("CORRELATION GREEDY RESULTS\n")
        f.write("-"*80 + "\n")
        greedy = results_summary['greedy']
        f.write(f"Overall R²: {greedy['overall_r2']:.4f}\n")
        f.write(f"Overall r: {greedy['overall_r']:.4f}\n")
        f.write(f"Mean CV R² across seeds: {greedy['mean_cv_r2']:.4f} ± {greedy['std_cv_r2']:.4f}\n\n")
        
        f.write("Feature selection stability:\n")
        for feat, count in greedy['feature_counter'].most_common():
            f.write(f"  {feat}: {count}/{N_RANDOM_SEEDS} ({count/N_RANDOM_SEEDS*100:.0f}%)\n")
        
        f.write(f"\nStable features (≥50%): {greedy['selected_features']}\n\n")
        
        if greedy['selected_features']:
            f.write("Final coefficients (stable features):\n")
            for feat, coef in greedy['coefs'].items():
                f.write(f"  {feat}: {coef:.4f}\n")
        f.write("\n")
        
        # Ensemble results
        if results_summary['ensemble']:
            f.write("-"*80 + "\n")
            f.write("ENSEMBLE RESULTS\n")
            f.write("-"*80 + "\n")
            ens = results_summary['ensemble']
            f.write(f"R²: {ens['r2']:.4f}\n")
            f.write(f"r: {ens['r']:.4f}\n")
            f.write(f"MAE: {ens['mae']:.4f}\n")
            f.write(f"RMSE: {ens['rmse']:.4f}\n\n")
        
        f.write("="*80 + "\n")
    
    print(f"\n✓ Results summary saved to: {output_file}")

if __name__ == "__main__":
    print("="*80)
    print("ROBUST ROSETTA METRICS ANALYSIS")
    print("Focus: LASSO, Correlation Greedy, Random Forest")
    print("="*80)
    
    csv_files = [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
    ]
    
    # Combine datasets
    combined_df = combine_csv_files(csv_files)
    
    if combined_df is not None:
        # Save combined dataset
        combined_csv_path = os.path.join(OUTPUT_DIR, "all_combined_dataset_robust.csv")
        combined_df.to_csv(combined_csv_path, index=False)
        print(f"\n💾 Combined dataset saved: {combined_csv_path}")
        
        # Apply outlier filtering if enabled
        if ENABLE_OUTLIER_FILTERING and CONSISTENT_OUTLIER_FILTERING:
            print(f"\nApplying consistent outlier filtering...")
            mask, outlier_info = detect_consistent_outliers(
                combined_df, OUTLIER_DETECTION_METRICS, PLDDT_COLUMN,
                method=OUTLIER_METHOD, z_threshold=Z_THRESHOLD, iqr_factor=IQR_FACTOR
            )
            combined_df_clean = combined_df[mask].copy()
            print(f"Filtered dataset size: {len(combined_df_clean):,} points")
        else:
            combined_df_clean = combined_df.copy()
        
        # Run robust analysis
        print(f"\n🚀 Running robust analysis with nested CV...")
        df_with_predictions, results_summary = create_robust_combined_metric(
            combined_df_clean,
            plddt_column=PLDDT_COLUMN,
            filter_positive_dG=True
        )
        
        if df_with_predictions is not None:
            # Save results
            output_csv = os.path.join(OUTPUT_DIR, "robust_analysis_predictions.csv")
            df_with_predictions.to_csv(output_csv, index=False)
            print(f"\n💾 Predictions saved: {output_csv}")
            
            # Save detailed summary
            save_results_summary(results_summary, OUTPUT_DIR)
            
            print(f"\n🎉 SUCCESS! Robust analysis completed.")
            print(f"📁 All output files are in: {OUTPUT_DIR}")
            print(f"\nKey outputs:")
            print(f"  - robust_comparison_predictions.png")
            print(f"  - robust_feature_importance.png")
            print(f"  - robust_performance_summary.png")
            print(f"  - robust_analysis_summary.txt")
        else:
            print(f"\n⚠️  Analysis failed.")
    else:
        print(f"\n❌ Failed to combine CSV files.")
    
    print("\n" + "="*80)
    print("ANALYSIS CONFIGURATION")
    print("="*80)
    print(f"Methods: LASSO, Random Forest, Correlation Greedy")
    print(f"Nested CV: {N_OUTER_FOLDS} outer folds, {N_INNER_FOLDS} inner folds")
    print(f"Stability assessment: {N_RANDOM_SEEDS} random seeds (Greedy)")
    print(f"Feature engineering: {ENABLE_FEATURE_ENGINEERING}")
    print(f"Ensemble predictions: {ENSEMBLE_METHODS}")
    print(f"Outlier filtering: {ENABLE_OUTLIER_FILTERING}")
    print("="*80)
#%%