#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from matplotlib.colors import LinearSegmentedColormap

from sklearn.linear_model import Lasso, ElasticNet, LassoCV, ElasticNetCV
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
import warnings

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance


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
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet'
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/rosetta_interface_analysis'
PLDDT_COLUMN = 'pLDDT'
PLOT_WIDTH = 20
PLOT_HEIGHT = 12
PLOT_DPI = 300
DISPLAY_PLOT = True

# Outlier filtering settings
ENABLE_OUTLIER_FILTERING = True  # Set to False to disable outlier filtering
OUTLIER_METHOD = 'iqr'  # 'iqr', 'z_score', or 'percentile'
IQR_FACTOR = 1.5  # For IQR method (1.5 = standard, 2.0 = conservative)
Z_THRESHOLD = 3.0  # For Z-score method (3.0 = standard, 2.5 = aggressive)
SHOW_OUTLIER_STATS = True  # Whether to print outlier statistics

# NEW: Consistent outlier filtering method
CONSISTENT_OUTLIER_FILTERING = True  # Set to True to use consistent filtering across all metrics
OUTLIER_DETECTION_METRICS = ['dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']  # Base metrics for outlier detection

# ======= END OF USER CONFIGURATION =======
# ===================== PUBLISH-READY TRAIN vs CV PLOTS =====================

from mpl_toolkits.axes_grid1.inset_locator import inset_axes

def set_pub_style(base=22, lw=2.5, ms=8):
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.titlesize": base*1.0,
        "axes.labelsize": base*0.95,
        "xtick.labelsize": base*0.85,
        "ytick.labelsize": base*0.85,
        "legend.fontsize": base*0.80,
        "axes.linewidth": lw*0.7,
        "lines.linewidth": lw,
        "lines.markersize": ms,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 1.2,
        "grid.linestyle": "-"
    })

def nice_greys():
    return LinearSegmentedColormap.from_list(
        "very_light_grey_to_black",
        ['#FAFAFA','#EFEFEF','#DCDCDC','#BFBFBF','#9E9E9E','#6F6F6F','#404040','#0E0E0E'],
        N=1024
    )

def _format_equation_box(method_name, feat_importance, feature_order=None, note_suffix=""):
    """Build a multi-line 'equation' text from feature_importance dict (coeffs on standardized features)."""
    if feat_importance is None:
        return f"{method_name.upper()}: no coefficients to display."

    if not feature_order:
        nz = sorted([(k,v) for k,v in feat_importance.items() if abs(v)>1e-9],
                    key=lambda kv: abs(kv[1]), reverse=True)
        z  = [(k,v) for k,v in feat_importance.items() if abs(v)<=1e-9]
        ordered = [k for k,_ in nz] + [k for k,_ in z]
    else:
        ordered = feature_order

    lines = [f"{method_name.upper()} equation (std. features):",
             "Optimized Combined ="]
    if len(ordered) == 0:
        lines.append("  <no non-zero coefficients>")
    else:
        for i, f in enumerate(ordered):
            c = feat_importance.get(f, 0.0)
            sign = "+" if (c>=0 and i>0) else ""
            lines.append(f"  {sign}{c:.3f}×{f}")
    lines.append("\nNote: coefficients on standardized features.")
    if note_suffix:
        lines.append(note_suffix)
    return "\n".join(lines)

def plot_train_vs_cv_for_method(method_name, results, output_dir, output_prefix):
    """
    Expects 'results' to contain:
      - y_true (np.array), yhat_train (np.array), yhat_cv (np.array)
      - r_train, r2_train, r_cv, r2_cv (floats)  # if missing, computed on the fly
      - feature_importance (dict)                # for the equation box
    Saves one SVG per method with consistent styling.
    """
    # Validate presence of predictions
    y_true    = results.get("y_true")
    yhat_tr   = results.get("yhat_train")
    yhat_cv   = results.get("yhat_cv")
    if y_true is None or yhat_tr is None or yhat_cv is None:
        print(f"⚠️ {method_name}: missing y_true/yhat_train/yhat_cv; skipping Train-vs-CV plot.")
        return

    set_pub_style()
    cmap = nice_greys()

    # Axes ranges with padding
    ymin = float(min(yhat_tr.min(), yhat_cv.min(), y_true.min()))
    ymax = float(max(yhat_tr.max(), yhat_cv.max(), y_true.max()))
    pad  = 0.02*(ymax - ymin + 1e-9)
    lo, hi = ymin - pad, ymax + pad

    fig = plt.figure(figsize=(16, 6))
    gs  = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[1,1,0.035], wspace=0.18)
    axL = fig.add_subplot(gs[0,0])
    axR = fig.add_subplot(gs[0,1])
    cax = fig.add_subplot(gs[0,2])

    hb_kwargs = dict(gridsize=35, cmap=cmap, bins='log', mincnt=1)

    # Left: Train
    hbL = axL.hexbin(y_true, yhat_tr, **hb_kwargs)
    axL.plot([lo,hi],[lo,hi], linestyle="--", linewidth=2, color="k", alpha=0.6)
    axL.set_title("Train (in-sample)")
    axL.set_xlabel("True pLDDT"); axL.set_ylabel("Predicted")
    axL.set_xlim(lo,hi); axL.set_ylim(lo,hi)
    for s in ("top","right"): axL.spines[s].set_visible(False)

    r_tr  = results.get("r_train", np.corrcoef(yhat_tr, y_true)[0,1])
    r2_tr = results.get("r2_train", r_tr**2)
    axL.text(0.98, 0.04, f"r = {r_tr:.2f}\n$R^2$ = {r2_tr:.2f}",
             transform=axL.transAxes, ha="right", va="bottom",
             bbox=dict(facecolor="white", alpha=0.9, boxstyle="round,pad=0.4"))

    # Right: Cross-val
    hbR = axR.hexbin(y_true, yhat_cv, **hb_kwargs)
    axR.plot([lo,hi],[lo,hi], linestyle="--", linewidth=2, color="k", alpha=0.6)
    axR.set_title("Cross-validation (out-of-sample)")
    axR.set_xlabel("True pLDDT"); axR.set_ylabel("Predicted")
    axR.set_xlim(lo,hi); axR.set_ylim(lo,hi)
    for s in ("top","right"): axR.spines[s].set_visible(False)

    r_cv  = results.get("r_cv",  np.corrcoef(yhat_cv, y_true)[0,1])
    r2_cv = results.get("r2_cv", r_cv**2)
    axR.text(0.98, 0.04, f"r = {r_cv:.2f}\n$R^2$ = {r2_cv:.2f}",
             transform=axR.transAxes, ha="right", va="bottom",
             bbox=dict(facecolor="white", alpha=0.9, boxstyle="round,pad=0.4"))

    # Shared colorbar
    cb = fig.colorbar(hbR, cax=cax); cb.set_label(r"$\log_{10} N$ [count]")

    # Equation / coefficients callout on the right panel
    eq_text = _format_equation_box(method_name, results.get("feature_importance", {}))
    ax_in = inset_axes(axR, width="58%", height="55%", loc="lower left",
                       bbox_to_anchor=(0.02, 0.02, 0.96, 0.96), bbox_transform=axR.transAxes, borderpad=0)
    ax_in.axis("off")
    ax_in.text(0, 0, eq_text, fontsize=12,
               bbox=dict(facecolor="#d7ecff", alpha=0.9, boxstyle="round,pad=0.6"))

    fig.suptitle(f"{method_name.upper()}: Train vs Cross-Val", y=0.99)
    plt.tight_layout(rect=[0,0,0.98,0.97])

    out = os.path.join(output_dir, f"{output_prefix}_{method_name.lower()}_train_vs_cv.svg")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {method_name} Train vs CV -> {out}")

def plot_all_methods_train_vs_cv(comparison_results, output_dir, output_prefix):
    """
    Saves one figure per method (Train vs CV), then a compact dashboard of CV panels.
    Relies on the fields stored in comparison_results[method] by your model builders.
    """
    methods_in_order = [m for m in ["lasso","corr_greedy","gbr","rf","svr_rbf","poly2","hgb"]
                        if m in comparison_results]

    # Per-method figures
    for m in methods_in_order:
        res = comparison_results[m]
        if isinstance(res, dict) and ("error" in res):
            print(f"Skipping {m}: {res['error']}")
            continue
        plot_train_vs_cv_for_method(m, res, output_dir, output_prefix)

    # ---- Optional: CV-only dashboard (2x4 grid) ----
    set_pub_style()
    cmap = nice_greys()
    keep = [m for m in methods_in_order if ("error" not in comparison_results[m])]
    if not keep:
        return

    n = len(keep); ncols = 4; nrows = int(np.ceil(n/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3*ncols, 3.9*nrows), squeeze=False)
    hb_last = None

    # global limits across methods
    ymins, ymaxs = [], []
    for m in keep:
        res = comparison_results[m]
        y_true  = res.get("y_true"); yhat_cv = res.get("yhat_cv")
        if y_true is None or yhat_cv is None: continue
        ymins.append(min(y_true.min(), yhat_cv.min()))
        ymaxs.append(max(y_true.max(), yhat_cv.max()))
    if not ymins:
        plt.close(fig); return
    lo, hi = min(ymins), max(ymaxs); pad = 0.02*(hi-lo); lo -= pad; hi += pad

    idx = 0
    for r in range(nrows):
        for c in range(ncols):
            ax = axes[r,c]
            if idx >= n:
                ax.axis("off"); continue
            m = keep[idx]; res = comparison_results[m]
            y_true  = res.get("y_true"); yhat_cv = res.get("yhat_cv")
            if y_true is None or yhat_cv is None:
                ax.axis("off"); idx += 1; continue

            hb_last = ax.hexbin(y_true, yhat_cv, gridsize=28, cmap=cmap, bins='log', mincnt=1)
            ax.plot([lo,hi],[lo,hi], "--", color="k", linewidth=1.8, alpha=0.65)
            ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)
            ax.set_title(m.upper(), pad=6)
            ax.set_xlabel("True"); ax.set_ylabel("Pred.")
            for s in ("top","right"): ax.spines[s].set_visible(False)

            rcv  = res.get("r_cv",  np.corrcoef(yhat_cv, y_true)[0,1])
            r2cv = res.get("r2_cv", rcv**2)
            ax.text(0.97, 0.04, f"r = {rcv:.2f}\n$R^2$ = {r2cv:.2f}",
                    transform=ax.transAxes, ha="right", va="bottom",
                    bbox=dict(facecolor="white", alpha=0.9, boxstyle="round,pad=0.35"))
            idx += 1

    cax = fig.add_axes([0.93, 0.12, 0.016, 0.77])
    if hb_last is not None:
        cb = fig.colorbar(hb_last, cax=cax)
        cb.set_label(r"$\log_{10} N$ [count]")

    plt.tight_layout(rect=[0,0,0.92,0.98])
    out_dash = os.path.join(output_dir, f"{output_prefix}_all_methods_cv_dashboard.svg")
    plt.savefig(out_dash, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved all-methods CV dashboard -> {out_dash}")
# ===================== END PUBLISH-READY TRAIN vs CV PLOTS =====================

def grey_cmap():
    """Create a very light grey to black colormap"""
    from matplotlib.colors import LinearSegmentedColormap
    
    # Much lighter starting point
    colors = ['#F8F8F8', '#F0F0F0', '#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#404040', '#000000']
    
    custom_cmap = LinearSegmentedColormap.from_list("very_light_grey_to_black", colors, N=1000)
    return custom_cmap

def detect_outliers(data, method='iqr', z_threshold=3, iqr_factor=1.5):
    """
    Detect outliers using different methods
    
    Parameters:
    data (Series): Data to analyze for outliers
    method (str): 'iqr', 'z_score', or 'percentile'
    z_threshold (float): Z-score threshold for outlier detection
    iqr_factor (float): IQR multiplier for outlier detection
    
    Returns:
    mask (Series): Boolean mask where True indicates non-outliers
    """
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
        lower_percentile = data.quantile(0.01)  # 1st percentile
        upper_percentile = data.quantile(0.99)  # 99th percentile
        mask = (data >= lower_percentile) & (data <= upper_percentile)
    
    return mask

def detect_consistent_outliers(df, metrics, plddt_column='pLDDT', method='iqr', z_threshold=3, iqr_factor=1.5):
    """
    Detect outliers consistently across all specified metrics and pLDDT
    
    Parameters:
    df (DataFrame): Data to analyze
    metrics (list): List of metric columns to consider for outlier detection
    plddt_column (str): Name of the pLDDT column
    method (str): 'iqr', 'z_score', or 'percentile'
    z_threshold (float): Z-score threshold for outlier detection
    iqr_factor (float): IQR multiplier for outlier detection
    
    Returns:
    mask (Series): Boolean mask where True indicates non-outliers across ALL metrics
    outlier_info (dict): Information about outliers detected in each metric
    """
    print(f"Detecting consistent outliers across {len(metrics)} metrics + pLDDT using {method.upper()} method...")
    
    # Start with all data points as potential inliers
    consistent_mask = pd.Series(True, index=df.index)
    outlier_info = {}
    
    # Check all metrics including pLDDT
    all_metrics = [plddt_column] + metrics
    
    for metric in all_metrics:
        if metric not in df.columns:
            print(f"Warning: Column '{metric}' not found in dataframe")
            continue
        
        # Get clean data for this metric
        clean_data = df[metric].dropna()
        
        if len(clean_data) == 0:
            print(f"Warning: No valid data for metric '{metric}'")
            continue
        
        # Detect outliers for this metric
        metric_mask = detect_outliers(clean_data, method=method, z_threshold=z_threshold, iqr_factor=iqr_factor)
        
        # Update consistent mask - a point is an outlier if it's an outlier in ANY metric
        metric_outlier_mask = pd.Series(False, index=df.index)
        metric_outlier_mask[clean_data.index] = ~metric_mask
        
        # Store outlier information
        outliers_count = metric_outlier_mask.sum()
        outlier_info[metric] = {
            'outliers_count': outliers_count,
            'total_valid': len(clean_data),
            'outlier_percentage': (outliers_count / len(clean_data)) * 100 if len(clean_data) > 0 else 0
        }
        
        # Update consistent mask
        consistent_mask = consistent_mask & ~metric_outlier_mask
        
        print(f"  {metric}: {outliers_count} outliers ({outlier_info[metric]['outlier_percentage']:.1f}%) from {len(clean_data)} valid points")
    
    # Calculate final statistics
    total_outliers = (~consistent_mask).sum()
    total_points = len(df)
    final_inliers = consistent_mask.sum()
    
    print(f"\nConsistent outlier filtering results:")
    print(f"  Total data points: {total_points}")
    print(f"  Total outliers (any metric): {total_outliers} ({(total_outliers/total_points)*100:.1f}%)")
    print(f"  Final inliers: {final_inliers} ({(final_inliers/total_points)*100:.1f}%)")
    
    return consistent_mask, outlier_info

def combine_csv_files(csv_files):
    """
    Combine multiple CSV files into one dataframe
    
    Parameters:
    csv_files (list): List of CSV file paths
    
    Returns:
    combined_df (DataFrame): Combined dataframe with source_file column
    """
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
            
            # Add source file column
            df['source_file'] = file_name
            
            print(f"✅ Loaded {file_name}: {len(df):,} rows")
            combined_data.append(df)
            file_info.append({'name': file_name, 'rows': len(df)})
            
        except Exception as e:
            print(f"❌ Error reading {csv_file}: {e}")
    
    if not combined_data:
        print("❌ No valid data files found!")
        return None
    
    # Combine all dataframes
    print(f"\n📊 Combining {len(combined_data)} datasets...")
    try:
        combined_df = pd.concat(combined_data, ignore_index=True, sort=False)
        total_rows = len(combined_df)
        print(f"✅ Combined dataset: {total_rows:,} total rows")
        
        # Print summary by file
        print(f"\nFile breakdown:")
        for info in file_info:
            percentage = (info['rows'] / total_rows) * 100
            print(f"  {info['name']:<50}: {info['rows']:>7,} rows ({percentage:>5.1f}%)")
        
        return combined_df
        
    except Exception as e:
        print(f"❌ Error combining datasets: {e}")
        return None




from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

def _format_equation(coefs, feature_names, title="Equation (std. features)", max_terms=12):
    """Pretty multiline equation string from coefficients."""
    # sort by absolute weight, descending
    items = sorted(zip(feature_names, coefs), key=lambda x: abs(x[1]), reverse=True)
    if max_terms is not None:
        items = items[:max_terms]
    if not items:
        return f"{title}:\n<no nonzero terms>"

    lines = [f"{title}:\nOptimized Combined ="]
    first = True
    for f, w in items:
        sign = "+" if w >= 0 and not first else ""
        lines.append(f"  {sign}{w:.3f}×{f}")
        first = False
    lines.append("\nNote: coefficients on standardized features.")
    return "\n".join(lines)

def _linear_surrogate_equation(X, yhat, feature_names, title="Linear surrogate (std. features)"):
    """
    Fit a linear model to approximate yhat from standardized X, return (equation_text, coefs).
    """
    scaler = StandardScaler().fit(X)
    Xz = scaler.transform(X)
    lr = LinearRegression().fit(Xz, yhat)
    eq = _format_equation(lr.coef_, feature_names, title=title)
    return eq, lr.coef_

def _train_vs_cv_scatter(y, y_pred_train, y_pred_cv, method_name, eq_text, out_path):
    import matplotlib.pyplot as plt
    import numpy as np

    def _panel(ax, yt, yp, label):
        hb = ax.hexbin(yt, yp, gridsize=30, bins='log', mincnt=1, cmap="Greys")
        ax.plot([yt.min(), yt.max()], [yt.min(), yt.max()], 'k--', lw=1)
        r = np.corrcoef(yt, yp)[0,1]
        ss_res = np.sum((yt - yp)**2)
        ss_tot = np.sum((yt - yt.mean())**2)
        r2 = 1.0 - ss_res/ss_tot
        ax.text(0.98, 0.02, f"r = {r:.2f}\n$R^2$ = {r2:.2f}", ha='right', va='bottom',
                transform=ax.transAxes, bbox=dict(fc='white', alpha=0.8, boxstyle='round'))
        ax.set_xlabel("True pLDDT")
        ax.set_ylabel("Predicted")
        ax.set_title(label)
        ax.grid(alpha=0.3)
        return hb

    plt.close('all')
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    hb = _panel(axes[0], y, y_pred_train, "Train (in-sample)")
    _panel(axes[1], y, y_pred_cv, "Cross-validation (out-of-sample)")

    # big textbox with the equation on the figure
    fig.text(0.5, 0.02, eq_text, ha='center', va='bottom',
             bbox=dict(fc='#dfefff', ec='#88a', alpha=0.9, boxstyle='round,pad=0.6'),
             fontsize=12)

    cbar = fig.colorbar(hb, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label('$log_{10} N$ [count]')
    fig.suptitle(f"{method_name}: Train vs Cross-Val", fontsize=18)
    plt.tight_layout(rect=[0.03, 0.08, 0.97, 0.92])
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)




# ===== NEW: correlation utilities & greedy selector =====
from sklearn.linear_model import LinearRegression

def plot_corr_heatmap(df, cols, out_path, title="Pairwise correlations"):
    C = df[cols].dropna().corr()
    plt.figure(figsize=(0.9*len(cols)+4, 0.9*len(cols)+4))
    ax = plt.gca()
    im = ax.imshow(C.values, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right"); ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{C.values[i,j]:.2f}", ha="center", va="center", fontsize=12)
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04); cbar.set_label("Pearson r")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_small_pairplot(df, cols, out_path):
    # Compact scatter-matrix for the selected few features + pLDDT
    sns.set_context("notebook")
    g = sns.pairplot(df[cols].dropna(), corner=True, plot_kws=dict(s=8, alpha=0.5, linewidth=0))
    g.fig.suptitle("Selected features: pairwise scatter", y=1.02)
    plt.tight_layout()
    g.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(g.fig)

def corr_greedy_select(df, feature_cols, y_col,
                       max_features=5, corr_prune=0.90, min_delta_r=0.003,
                       verbose=True):
    """
    Forward-select features that maximize corr(y, y_hat) with OLS on standardized X,
    while pruning highly redundant candidates (|r| >= corr_prune) vs the already picked set.
    Stops when marginal improvement < min_delta_r or max_features reached.
    Returns: selected list, coefficients (series), final_r, final_r2, scaler (for reuse)
    """
    data = df[feature_cols + [y_col]].dropna().copy()
    if len(data) < 50:
        return [], pd.Series(dtype=float), 0.0, 0.0, None

    X = data[feature_cols].values
    y = data[y_col].values

    scaler = StandardScaler().fit(X)
    Xz = scaler.transform(X)

    selected, remaining = [], feature_cols.copy()
    prev_r = -1.0

    while remaining and len(selected) < max_features:
        # prune highly correlated candidates vs selected
        pruned = []
        for f in remaining:
            keep = True
            for s in selected:
                rfs = abs(data[f].corr(data[s]))
                if rfs >= corr_prune:
                    keep = False; break
            if keep: pruned.append(f)
        if not pruned: break

        best_f, best_r = None, prev_r
        for f in pruned:
            trial = selected + [f]
            idx = [feature_cols.index(t) for t in trial]
            Xsub = Xz[:, idx]
            # OLS
            model = LinearRegression().fit(Xsub, y)
            yhat = model.predict(Xsub)
            r = np.corrcoef(yhat, y)[0,1]
            if r > best_r + 1e-12:
                best_r, best_f = r, f

        if best_f is None or (best_r - prev_r) < min_delta_r:
            break

        selected.append(best_f)
        remaining.remove(best_f)
        prev_r = best_r
        if verbose:
            print(f"  + {best_f}  -> combined r = {best_r:.3f}")

    # final model & coefs
    if selected:
        idx = [feature_cols.index(t) for t in selected]
        model = LinearRegression().fit(Xz[:, idx], y)
        coefs = pd.Series(model.coef_, index=selected)
        yhat = model.predict(Xz[:, idx])
        final_r = np.corrcoef(yhat, y)[0,1]
        final_r2 = r2_score(y, yhat)
        return selected, coefs, final_r, final_r2, scaler
    else:
        return [], pd.Series(dtype=float), 0.0, 0.0, None

def create_optimized_combined_rosetta_metric(df, plddt_column='pLDDT', method='lasso'):
    """
    Create an optimized combined Rosetta metric using various ML approaches
    to maximize correlation with AF2 pLDDT.

    Returns
    -------
    df_with_combined : DataFrame  (original df + column 'optimized_combined' with TRAIN predictions)
    results_summary  : dict       (metadata incl. y_pred_train, y_pred_cv, r/r2, equation_text, feature_importance)
    """
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.linear_model import LassoCV, Lasso, ElasticNetCV, ElasticNet, LinearRegression, Ridge
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
    from sklearn.svm import SVR
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.metrics import r2_score

    print(f"Creating optimized combined Rosetta metric using {method.upper()} method...")

    # -----------------------
    # 1) available + derived
    # -----------------------
    base_metrics = ['dG_separated', 'sc_value', 'hbonds_int', 'dSASA_int', 'hbond_E_fraction']
    available_metrics = [m for m in base_metrics if m in df.columns]

    derived_metrics = []
    if 'dG_separated' in df.columns and 'dSASA_int' in df.columns:
        df['dG_per_dSASA'] = df['dG_separated'] / (df['dSASA_int'] + 1e-10)
        available_metrics.append('dG_per_dSASA')
        derived_metrics.append('dG_per_dSASA')

    if 'hbonds_int' in df.columns and 'dSASA_int' in df.columns:
        df['hbonds_per_dSASA'] = df['hbonds_int'] / (df['dSASA_int'] + 1e-10)
        available_metrics.append('hbonds_per_dSASA')
        derived_metrics.append('hbonds_per_dSASA')

        # quick context
        dsasa_correlation = df[plddt_column].corr(df['dSASA_int'])
        hbonds_correlation = df[plddt_column].corr(df['hbonds_int'])
        hbonds_per_dsasa_correlation = df[plddt_column].corr(df['hbonds_per_dSASA'])
        print("Correlations with", plddt_column, ":")
        print(f"  dSASA_int: {dsasa_correlation:.3f}")
        print(f"  hbonds_int: {hbonds_correlation:.3f}")
        print(f"  hbonds_per_dSASA: {hbonds_per_dsasa_correlation:.3f}")
        print("Including hbonds_per_dSASA - method will decide if useful")

    if len(available_metrics) < 2:
        print(f"Error: Need at least 2 metrics, found {len(available_metrics)}: {available_metrics}")
        return df, {}

    print(f"Available metrics: {available_metrics}")
    print(f"Derived metrics: {derived_metrics}")

    feature_columns = available_metrics
    data_clean = df[feature_columns + [plddt_column]].dropna()
    if len(data_clean) < 100:
        print(f"Warning: Only {len(data_clean)} complete data points available")
        return df, {}

    X = data_clean[feature_columns].values
    y = data_clean[plddt_column].values

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    # Common CV splitter
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    results_summary = {
        'method': method,
        'n_samples': len(data_clean),
        'features_used': feature_columns,
        'feature_importance': {},
        'cv_score': 0.0,
        'final_correlation': 0.0,   # train corr between combined_score and y
        'y_pred_train': None,
        'y_pred_cv': None,
        'equation_text': "",
        'y_true': y
    }

    # small util to finalize stats
    def _finalize_and_return(df_original, train_pred, cv_pred, feature_importance_dict, equation_text):
        # store preds
        results_summary['y_pred_train'] = train_pred
        results_summary['y_pred_cv'] = cv_pred
        results_summary['equation_text'] = equation_text

        # correlations & R^2
        r_train = float(np.corrcoef(y, train_pred)[0, 1])
        r2_train = float(r2_score(y, train_pred))
        r_cv    = float(np.corrcoef(y, cv_pred)[0, 1])
        r2_cv   = float(r2_score(y, cv_pred))

        results_summary['r_train'] = r_train
        results_summary['r2_train'] = r2_train
        results_summary['r_cv'] = r_cv
        results_summary['r2_cv'] = r2_cv

        # keep prior 'cv_score' semantics as r_cv for comparability
        results_summary['cv_score'] = r_cv
        results_summary['final_correlation'] = r_train

        # feature importances
        results_summary['feature_importance'] = feature_importance_dict

        # attach to DF as 'optimized_combined' (TRAIN predictions)
        df_out = df.copy()
        df_out['optimized_combined'] = np.nan
        df_out.loc[data_clean.index, 'optimized_combined'] = train_pred

        # print a compact importance table
        print("\nFeature importance:")
        for f, w in sorted(feature_importance_dict.items(), key=lambda x: abs(x[1]), reverse=True):
            if abs(w) > 1e-9:
                print(f"  {f}: {w:.4f}")

        print(f"\nFinal correlation with {plddt_column} (TRAIN): {r_train:.4f}")
        print(f"Cross-validation score (r): {r_cv:.4f}  |  R² (CV): {r2_cv:.4f}")
        return df_out, results_summary

    # -----------------------
    # 2) method branches
    # -----------------------
    try:
        if method == 'lasso':
            lcv = LassoCV(cv=5, random_state=42, max_iter=2000)
            lcv.fit(X_scaled, y)
            coefs = lcv.coef_.copy()
            selected = list(np.array(feature_columns)[coefs != 0])
            print(f"LASSO selected {len(selected)} features: {selected}")
            print(f"Optimal alpha: {lcv.alpha_:.4f}")

            # train preds
            y_pred_train = X_scaled @ coefs
            # cv preds with fixed alpha model
            lasso_est = Lasso(alpha=float(lcv.alpha_), max_iter=2000, random_state=42)
            y_pred_cv = cross_val_predict(lasso_est, X_scaled, y, cv=cv)

            # equation (true linear on std. features)
            eq_text = _format_equation(coefs, feature_columns, title="LASSO equation (std. features)")

            # importance dict = coefficients
            imp = {f: float(w) for f, w in zip(feature_columns, coefs)}

            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        elif method == 'elastic_net':
            encv = ElasticNetCV(cv=5, random_state=42, max_iter=2000)
            encv.fit(X_scaled, y)
            coefs = encv.coef_.copy()
            print(f"Elastic Net selected {(np.abs(coefs) > 0).sum()} features")
            print(f"Optimal alpha: {encv.alpha_:.4f}, l1_ratio: {encv.l1_ratio_:.4f}")

            y_pred_train = X_scaled @ coefs
            en_est = ElasticNet(alpha=float(encv.alpha_), l1_ratio=float(encv.l1_ratio_),
                                max_iter=2000, random_state=42)
            y_pred_cv = cross_val_predict(en_est, X_scaled, y, cv=cv)

            eq_text = _format_equation(coefs, feature_columns, title="ElasticNet equation (std. features)")
            imp = {f: float(w) for f, w in zip(feature_columns, coefs)}
            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        elif method == 'corr_greedy':
            # select subset greedily to maximize corr while avoiding redundancy
            selected, coefs_sel, final_r, final_r2, _ = corr_greedy_select(
                data_clean, feature_columns, plddt_column,
                max_features=5, corr_prune=0.90, min_delta_r=0.003, verbose=True
            )

            if not selected:
                # fallback no-feature case
                y_pred_train = np.zeros_like(y)
                y_pred_cv = np.zeros_like(y)
                eq_text = "CORR_GREEDY: <no features selected>"
                imp = {f: 0.0 for f in feature_columns}
                return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

            # Fit OLS on the selected (standardized) subset
            idx = [feature_columns.index(t) for t in selected]
            Xsub = X_scaled[:, idx]
            lr = LinearRegression().fit(Xsub, y)
            y_pred_train = lr.predict(Xsub)

            # CV predictions on the subset
            # Use a small wrapper to feed only selected columns
            def _cv_pred_subset(X_full):
                return cross_val_predict(LinearRegression(), X_full[:, idx], y, cv=cv)

            y_pred_cv = _cv_pred_subset(X_scaled)

            # Build full-length importance vector with zeros for non-selected
            imp = {f: (float(lr.coef_[selected.index(f)]) if f in selected else 0.0)
                   for f in feature_columns}

            eq_text = _format_equation(
                np.array([imp[f] for f in feature_columns]), feature_columns,
                title="CORR_GREEDY equation (std. features)"
            )

            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        elif method == 'gbr':
            gbr = GradientBoostingRegressor(random_state=42)
            gbr.fit(X_scaled, y)
            y_pred_train = gbr.predict(X_scaled)
            y_pred_cv = cross_val_predict(gbr, X_scaled, y, cv=cv)

            # linear surrogate for interpretability
            eq_text, sur_coefs = _linear_surrogate_equation(
                X_scaled, y_pred_train, feature_columns,
                title="GBR linear surrogate (std. features)"
            )
            imp = {f: float(w) for f, w in zip(feature_columns, sur_coefs)}

            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        elif method == 'rf':
            rf = RandomForestRegressor(
                n_estimators=500, max_depth=None, min_samples_leaf=1,
                max_features='sqrt', random_state=42, n_jobs=-1
            )
            rf.fit(X_scaled, y)
            y_pred_train = rf.predict(X_scaled)
            y_pred_cv = cross_val_predict(rf, X_scaled, y, cv=cv, n_jobs=-1)

            eq_text, sur_coefs = _linear_surrogate_equation(
                X_scaled, y_pred_train, feature_columns,
                title="RF linear surrogate (std. features)"
            )
            imp = {f: float(w) for f, w in zip(feature_columns, sur_coefs)}

            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        elif method == 'svr_rbf':
            svr = SVR(kernel='rbf', C=10.0, gamma='scale')  # simple, sensible defaults
            svr.fit(X_scaled, y)
            y_pred_train = svr.predict(X_scaled)
            y_pred_cv = cross_val_predict(svr, X_scaled, y, cv=cv)

            eq_text, sur_coefs = _linear_surrogate_equation(
                X_scaled, y_pred_train, feature_columns,
                title="SVR(RBF) linear surrogate (std. features)"
            )
            imp = {f: float(w) for f, w in zip(feature_columns, sur_coefs)}

            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        elif method == 'poly2':
            # polynomial (degree 2) over standardized features, then ridge to be stable
            poly = PolynomialFeatures(degree=2, include_bias=False)
            X_poly = poly.fit_transform(X_scaled)
            ridge = Ridge(alpha=1.0, random_state=42)
            ridge.fit(X_poly, y)
            y_pred_train = ridge.predict(X_poly)

            # CV on the pipeline
            from sklearn.pipeline import make_pipeline
            pipe = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=1.0, random_state=42))
            y_pred_cv = cross_val_predict(pipe, X_scaled, y, cv=cv)

            # For readability, provide a linear surrogate on original std features
            eq_text, sur_coefs = _linear_surrogate_equation(
                X_scaled, y_pred_train, feature_columns,
                title="POLY2 linear surrogate (std. features)"
            )
            imp = {f: float(w) for f, w in zip(feature_columns, sur_coefs)}

            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        elif method == 'hgb':
            hgb = HistGradientBoostingRegressor(random_state=42)
            hgb.fit(X_scaled, y)
            y_pred_train = hgb.predict(X_scaled)
            y_pred_cv = cross_val_predict(hgb, X_scaled, y, cv=cv)

            eq_text, sur_coefs = _linear_surrogate_equation(
                X_scaled, y_pred_train, feature_columns,
                title="HGB linear surrogate (std. features)"
            )
            imp = {f: float(w) for f, w in zip(feature_columns, sur_coefs)}

            return _finalize_and_return(df, y_pred_train, y_pred_cv, imp, eq_text)

        else:
            raise ValueError(f"Unknown method: {method}")

    except Exception as e:
        print(f"Error in {method}: {e}")
        return df, {'error': str(e)}


def compare_combination_methods(df, plddt_column='pLDDT'):
    """
    Compare different combination methods and return the best one.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with Rosetta metrics and pLDDT column.
    plddt_column : str
        Name of the pLDDT column.
    
    Returns
    -------
    best_df : pd.DataFrame
        Dataframe with the best combined metric.
    comparison_results : dict
        Results (metrics, predictions, equations) for all methods.
    best_method : str
        Name of the best-performing method (highest correlation).
    """
    # methods = ['lasso', 'corr_greedy', 'gbr', 'rf', 'svr_rbf', 'poly2', 'hgb']
    methods = ['lasso', 'corr_greedy', 'rf']

    comparison_results = {}
    best_correlation = -1.0
    best_method = None
    best_df = None

    print("=" * 60)
    print("COMPARING COMBINATION METHODS")
    print("=" * 60)

    for method in methods:
        print(f"\n--- Testing {method.upper()} method ---")
        try:
            df_combined, results = create_optimized_combined_rosetta_metric(df, plddt_column, method)
            
            # make sure y_true is stored for later plotting
            if 'y_true' not in results:
                if plddt_column in df_combined.columns:
                    results['y_true'] = df_combined[plddt_column].dropna().values

            comparison_results[method] = results

            corr = results.get('final_correlation', np.nan)
            if corr > best_correlation:
                best_correlation = corr
                best_method = method
                best_df = df_combined

        except Exception as e:
            print(f"Error with {method}: {e}")
            comparison_results[method] = {'error': str(e), 'final_correlation': 0.0}

    # ===============================
    # Print comparison summary
    # ===============================
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Method':<15} {'r_train':<10} {'R2_train':<10} {'r_cv':<10} {'R2_cv':<10} {'N_feat':<8}")
    print("-" * 60)

    for method, res in comparison_results.items():
        if 'error' in res:
            print(f"{method:<15} {'ERROR':<10} {'ERROR':<10} {'ERROR':<10} {'ERROR':<10} {res['error']}")
            continue

        r_train = res.get('r_train', np.nan)
        r2_train = res.get('r2_train', np.nan)
        r_cv = res.get('r_cv', np.nan)
        r2_cv = res.get('r2_cv', np.nan)
        n_features = sum(1 for v in res.get('feature_importance', {}).values() if abs(v) > 1e-6)
        print(f"{method:<15} {r_train:<10.3f} {r2_train:<10.3f} {r_cv:<10.3f} {r2_cv:<10.3f} {n_features:<8}")

    print("-" * 60)
    print(f"BEST METHOD: {best_method.upper()}  (r_train = {best_correlation:.4f})")
    print("=" * 60)

    # optional: visualize Train vs CV results for each method
    try:
        plot_all_methods_train_vs_cv(comparison_results,
                                     output_dir=OUTPUT_DIR,
                                     output_prefix="enhanced_combined")
        
    except Exception as e:
        print(f"⚠️ Could not create Train vs CV plots: {e}")

    return best_df, comparison_results, best_method

def create_enhanced_rosetta_plots(df, output_dir=OUTPUT_DIR, output_prefix="enhanced_analysis", 
                                plddt_column=PLDDT_COLUMN, plot_width=PLOT_WIDTH, 
                                plot_height=16, dpi=PLOT_DPI, filter_positive_dG=False):
    """
    Create a 3x3 plot with 6 original metrics plus the optimized combined metric as the 7th plot,
    an info panel as the 8th, and a new pairwise plot (dG_separated vs sc_value) as the 9th.
    If filter_positive_dG is True, retrain the model on filtered data for optimal performance.
    """
    filter_method = "consistent" if CONSISTENT_OUTLIER_FILTERING else "individual"
    
    if ENABLE_OUTLIER_FILTERING:
        print(f"\nCreating enhanced metrics plot with {filter_method} outlier filtering ({OUTLIER_METHOD.upper()})")
    else:
        print(f"\nCreating enhanced metrics plot (no outlier filtering)")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Check if required columns exist
    required_columns = [plddt_column, 'dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        return

    # === NEW: full correlation heatmap ===
    corr_cols = [plddt_column, 'dG_separated', 'dSASA_int', 'sc_value',
                 'hbonds_int', 'hbond_E_fraction']
    heatmap_path = os.path.join(output_dir, f"{output_prefix}_corr_heatmap.png")
    try:
        plot_corr_heatmap(df[corr_cols].dropna(), corr_cols, heatmap_path,
                          title="Pairwise correlations (metrics + pLDDT)")
        print(f"✓ Saved correlation heatmap -> {heatmap_path}")
    except Exception as e:
        print(f"⚠️ Heatmap failed: {e}")


    # Apply the dG_separated filter FIRST if requested
    if filter_positive_dG:
        original_count = len(df)
        df_filtered = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df_filtered)
        print(f"\n🔄 Applying dG filter first...")
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
        
        # Train the model on filtered data for optimal performance
        print("\n🎯 Training optimized combination model on filtered data...")
        df_enhanced, method_comparison, best_method = compare_combination_methods(df_filtered, plddt_column)
        
    else:
        # Train on full dataset
        print("\n🔍 Comparing different combination methods on full dataset...")
        df_enhanced, method_comparison, best_method = compare_combination_methods(df, plddt_column)
    
    print(f"\n🏆 Using best method: {best_method.upper()}")
    


    
    # === NEW: compact pairplot for selected sparse set ===
    try:
        best_feats = [f for f, w in method_comparison[best_method]['feature_importance'].items() if abs(w) > 1e-6]
        if best_feats:
            pairplot_cols = [plddt_column] + best_feats
            pairplot_path = os.path.join(output_dir, f"{output_prefix}_selected_pairplot.png")
            plot_small_pairplot(df_enhanced[pairplot_cols].dropna(), pairplot_cols, pairplot_path)
            print(f"✓ Saved selected-features pairplot -> {pairplot_path}")
    except Exception as e:
        print(f"⚠️ Selected pairplot failed: {e}")

    
    # Set up output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Apply consistent outlier filtering if enabled
    consistent_mask = pd.Series(True, index=df_enhanced.index)
    
    if ENABLE_OUTLIER_FILTERING and CONSISTENT_OUTLIER_FILTERING:
        # Include the optimized combined score in detection metrics
        extended_detection_metrics = OUTLIER_DETECTION_METRICS.copy()
        if 'optimized_combined' in df_enhanced.columns:
            extended_detection_metrics.append('optimized_combined')
        
        consistent_mask, outlier_info = detect_consistent_outliers(
            df_enhanced, extended_detection_metrics, plddt_column, 
            method=OUTLIER_METHOD, z_threshold=Z_THRESHOLD, iqr_factor=IQR_FACTOR
        )
        
    
    # Which methods to show
    method_list = ['lasso', 'corr_greedy', 'gbr', 'rf', 'svr_rbf', 'poly2', 'hgb']

    # Use consistent outlier mask if enabled
    mask_to_use = consistent_mask if (ENABLE_OUTLIER_FILTERING and CONSISTENT_OUTLIER_FILTERING) else None

    plot_combined_panels_for_all_methods(
        df_enhanced,
        methods=method_list,
        plddt_column=plddt_column,
        mask=mask_to_use,
        output_dir=output_dir,
        output_prefix=output_prefix,
        grids_across=3,          # 3 columns; change to 4 if you want tighter rows
        save_individual=True     # also writes one big panel per method
    )
    
    # Define metrics to plot (6 original + 1 optimized)
    plot_metrics = [
        ('dG_separated', 'dG_separated'),
        ('dSASA_int', 'dSASA'),
        ('sc_value', 'sc_value'),
        ('hbonds_int', 'hbonds_int'),
        ('hbond_E_fraction', 'hbond_E_fraction'),
        ('dG_separated/dSASAx100', 'dG_separatedx100\n  dSASA'),
        ('optimized_combined', f'Optimized\nCombined\n({best_method.upper()})'),
    ]
    
    # Create a 3x3 grid for 9 plots
    fig, axes = plt.subplots(3, 3, figsize=(plot_width, plot_height))
    fig.subplots_adjust(right=0.9)  # Make room for colorbar
    
    # Flatten the axes for easier iteration
    axes_flat = axes.flatten()
    
    # Create colormap
    custom_cmap = grey_cmap()
    
    # Store correlations and data info for summary
    correlations = {}
    plot_data_info = {}
    
    # Create the 7 main plots
    for i, (metric_col, metric_title) in enumerate(plot_metrics):
        ax = axes_flat[i]
        
        # Calculate derived metrics if needed
        if metric_col == 'dG_separated/dSASAx100':
            df_enhanced['dG_separated/dSASAx100'] = (df_enhanced['dG_separated'] / df_enhanced['dSASA_int']) * 100
        
        # Get data for this metric
        metric_data = df_enhanced[[plddt_column, metric_col]].dropna()
        
        if len(metric_data) == 0:
            print(f"Warning: No valid data for {metric_col}")
            continue
        
        # VERIFICATION: Check if dG filter was applied correctly
        if filter_positive_dG and metric_col == 'dG_separated':
            positive_dG_count = (metric_data['dG_separated'] > 0).sum()
            if positive_dG_count > 0:
                print(f"WARNING: Still have {positive_dG_count} positive dG_separated values!")
            else:
                print(f"✓ dG filter applied correctly: no positive dG_separated values")
        
        original_count = len(metric_data)
        
        # Apply outlier filtering
        if ENABLE_OUTLIER_FILTERING:
            if CONSISTENT_OUTLIER_FILTERING:
                plot_data = metric_data[consistent_mask[metric_data.index]].copy()
            else:
                # Individual filtering
                plddt_mask = detect_outliers(metric_data[plddt_column], 
                                           method=OUTLIER_METHOD, 
                                           z_threshold=Z_THRESHOLD, 
                                           iqr_factor=IQR_FACTOR)
                metric_mask = detect_outliers(metric_data[metric_col], 
                                            method=OUTLIER_METHOD, 
                                            z_threshold=Z_THRESHOLD, 
                                            iqr_factor=IQR_FACTOR)
                plot_data = metric_data[plddt_mask & metric_mask].copy()
        else:
            plot_data = metric_data.copy()
        
        if len(plot_data) == 0:
            continue
        
        # Store data info for summary
        outliers_removed = original_count - len(plot_data)
        plot_data_info[metric_title] = {
            'n_points': len(plot_data),
            'outliers_removed': outliers_removed
        }
        
        # Calculate correlation
        r = plot_data[plddt_column].corr(plot_data[metric_col])
        correlations[metric_title] = r
        
        # Create hexbin plot
        hexbin = ax.hexbin(
            plot_data[plddt_column], 
            plot_data[metric_col],
            gridsize=12, 
            cmap=custom_cmap,
            bins='log',
            mincnt=1
        )
        
        # Styling
        ax.set_title(metric_title, fontsize=16)
        
        # Stats text - only r-value in the box
        stats_text = f"r = {r:.2f}"
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                ha='right', va='top',
                bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'),
                fontsize=20)
        
        # Best fit line
        if len(plot_data) > 1:
            z = np.polyfit(plot_data[plddt_column], plot_data[metric_col], 1)
            p = np.poly1d(z)
            x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
            ax.plot(x_range, p(x_range), 'w-', linewidth=3)
        
        # Labels and formatting
        ax.set_xlabel("AF2 pLDDT")
        if i % 3 == 0:
            ax.set_ylabel(metric_title)
        
        ax.set_xlim(25, 100)
        ax.grid(alpha=0.3)
        ax.tick_params(direction='in', width=1.5, length=4)
        
        # Highlight the optimized combined metric
        if metric_col == 'optimized_combined':
            for spine in ax.spines.values():
                spine.set_linewidth(3)
                spine.set_color('red')
            ax.set_facecolor('#fff5f5')
    
    # 8th subplot (index 7): data summary & equation
    info_ax = axes_flat[7]
    info_ax.set_xlim(0, 1)
    info_ax.set_ylim(0, 1)
    info_ax.axis('off')
    
    if plot_data_info:
        # Get representative values
        first_metric = list(plot_data_info.keys())[0]
        n_points = plot_data_info[first_metric]['n_points']
        outliers_removed = plot_data_info[first_metric]['outliers_removed']
        
        # Create data summary text
        data_summary = f"Sample Size: n = {n_points:,}"
        if ENABLE_OUTLIER_FILTERING and outliers_removed > 0:
            data_summary += f"\n\nOutliers Removed: {outliers_removed:,} points"
        
        # Add dG filter info if applied
        if filter_positive_dG:
            data_summary += f"\n\ndG Filter: Only dG_separated ≤ 0"
            data_summary += f"\n(Model trained on filtered data)"
        
        # Get LASSO/EN/FS equation from method comparison
        lasso_equation = f"{best_method.upper()} Equation:\nOptimized Combined = "
        if best_method in method_comparison and 'feature_importance' in method_comparison[best_method]:
            feature_importance = method_comparison[best_method]['feature_importance']
            equation_parts = []
            
            # Show raw correlations for comparison
            raw_correlations = {}
            for feature in feature_importance.keys():
                if feature in df_enhanced.columns:
                    raw_corr = df_enhanced[plddt_column].corr(df_enhanced[feature])
                    raw_correlations[feature] = raw_corr
            
            for feature, coef in feature_importance.items():
                if abs(coef) > 1e-6:
                    raw_corr_text = ""
                    if feature in raw_correlations:
                        raw_corr_text = f" (r={raw_correlations[feature]:.2f})"
                    
                    if coef >= 0 and equation_parts:
                        equation_parts.append(f"+ {coef:.3f}×{feature}{raw_corr_text}")
                    else:
                        equation_parts.append(f"{coef:.3f}×{feature}{raw_corr_text}")
            
            if equation_parts:
                equation_text = equation_parts[0]
                for part in equation_parts[1:]:
                    equation_text += f"\n  {part}"
                lasso_equation += f"\n{equation_text}"
                lasso_equation += f"\n\nNote: Coefficients on standardized features"
            else:
                lasso_equation += "\nNo features selected"
        else:
            lasso_equation += f"\n({best_method.upper()} method used)"
        
        # Combine all info
        full_info = f"{data_summary}\n\n{lasso_equation}"
        
        # Add text to the subplot
        info_ax.text(0.7, 0.5, full_info, ha='center', va='center', fontsize=20,
                    bbox=dict(facecolor='lightblue', alpha=0.8, boxstyle='round,pad=0.5'),
                    transform=info_ax.transAxes, wrap=True)
    
    # 9th subplot (index 8): NEW pairwise plot dG_separated (x) vs sc_value (y)
    ax_pair = axes_flat[8]
    ax_pair.set_title("sc_value vs dG_separated", fontsize=16)
    
    # Prepare data
    pair_cols = ['dG_separated', 'sc_value']
    pair_df = df_enhanced[pair_cols].dropna()
    if ENABLE_OUTLIER_FILTERING:
        if CONSISTENT_OUTLIER_FILTERING:
            pair_df = pair_df[consistent_mask[pair_df.index]]
        else:
            # individual filtering on both axes
            mask_x = detect_outliers(pair_df['dG_separated'], method=OUTLIER_METHOD,
                                     z_threshold=Z_THRESHOLD, iqr_factor=IQR_FACTOR)
            mask_y = detect_outliers(pair_df['sc_value'], method=OUTLIER_METHOD,
                                     z_threshold=Z_THRESHOLD, iqr_factor=IQR_FACTOR)
            pair_df = pair_df[mask_x & mask_y]
    
    if len(pair_df) > 0:
        # Hexbin for density consistency
        hexbin = ax_pair.hexbin(
            pair_df['dG_separated'],
            pair_df['sc_value'],
            gridsize=12,
            cmap=custom_cmap,
            bins='log',
            mincnt=1
        )
        
        # Fit line and compute R^2
        if len(pair_df) > 1:
            z = np.polyfit(pair_df['dG_separated'], pair_df['sc_value'], 1)
            p = np.poly1d(z)
            x_range = np.linspace(pair_df['dG_separated'].min(), pair_df['dG_separated'].max(), 100)
            y_pred = p(pair_df['dG_separated'])
            r2 = r2_score(pair_df['sc_value'], y_pred)
            r = np.corrcoef(pair_df['dG_separated'], pair_df['sc_value'])[0, 1]
            ax_pair.plot(x_range, p(x_range), 'w-', linewidth=3)
            
            # Annotation box with R^2 (and r)
            ax_pair.text(
                0.95, 0.95, f"$R^2$ = {r2:.2f}\nr = {r:.2f}",
                transform=ax_pair.transAxes, ha='right', va='top',
                bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'),
                fontsize=20
            )
        
        # Labels / style
        ax_pair.set_xlabel("dG_separated")
        ax_pair.set_ylabel("sc_value")
        ax_pair.grid(alpha=0.3)
        ax_pair.tick_params(direction='in', width=1.5, length=4)
    else:
        ax_pair.text(0.5, 0.5, "No valid data", ha='center', va='center', fontsize=16)
    
    # Add colorbar (uses the LAST hexbin created — the pair plot)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    if 'hexbin' in locals():
        cbar = fig.colorbar(hexbin, cax=cbar_ax)
        cbar.set_label('$log_{10}N$ [count]')
    
    # Add method information at the bottom
    method_info = f"Best combination method: {best_method.upper()} (compared {len(method_comparison)} methods)"
    
    if ENABLE_OUTLIER_FILTERING:
        filter_info = f"Outlier filtering: {OUTLIER_METHOD.upper()}"
        combined_info = f"{method_info}\n{filter_info}"
    else:
        combined_info = method_info
    
    # Add dG filter info to bottom text
    if filter_positive_dG:
        combined_info += f"\ndG Filter: Only dG_separated ≤ 0 (Model retrained on filtered data)"
    
    fig.text(0.5, 0.02, combined_info, ha='center', fontsize=12,
             bbox=dict(facecolor='lightgreen', alpha=0.7, boxstyle='round'))
    
    plt.tight_layout(rect=[0, 0.05, 0.9, 0.98])
    
    # Save plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_enhanced_metrics.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"✅ Enhanced plot saved as {plot_file}")
    
    if DISPLAY_PLOT:
        plt.show()
    
    plt.close(fig)
    
    # Print correlation summary (unchanged)
    print(f"\n📊 CORRELATION SUMMARY:")
    print(f"{'Metric':<25} {'Correlation':<12}")
    print("-" * 40)
    for metric, corr in sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True):
        print(f"{metric:<25} {corr:<12.2f}")
    
    return correlations

import math

def plot_combined_panels_for_all_methods(
    df,
    methods,
    plddt_column='pLDDT',
    mask=None,                 # boolean Series of inliers (e.g., your consistent_mask)
    output_dir=OUTPUT_DIR,
    output_prefix="enhanced_combined",
    grids_across=3,            # how many panels per row
    save_individual=False      # also save one big panel per method
):
    """
    For each method, fit an optimized combined metric, then plot a big hexbin
    of (pLDDT vs optimized_combined) with r and R^2. Saves:
      - <prefix>_combined_per_method.svg  (grid of all methods)
      - <prefix>_combined_<METHOD>.svg    (optional, one per method)
    """
    plt.close('all')

    # Build one large grid
    n = len(methods)
    cols = grids_across
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5.5*rows))
    axes = np.array(axes).reshape(rows, cols)
    cmap = grey_cmap()

    for idx, method in enumerate(methods):
        r_i, c_i = divmod(idx, cols)
        ax = axes[r_i, c_i]

        # Fit method and get combined
        df_m, res = create_optimized_combined_rosetta_metric(df, plddt_column, method)
        if not res or 'final_correlation' not in res:
            ax.axis('off'); ax.set_title(f"{method.upper()} (failed)")
            continue

        data = df_m[[plddt_column, 'optimized_combined']].dropna()
        if len(data) == 0:
            ax.axis('off'); ax.set_title(f"{method.upper()} (no data)")
            continue

        # apply mask if provided (e.g., consistent outlier filter)
        if mask is not None:
            data = data.loc[mask[data.index]]

        if len(data) == 0:
            ax.axis('off'); ax.set_title(f"{method.upper()} (no inliers)")
            continue

        x = data[plddt_column].values
        y = data['optimized_combined'].values

        hb = ax.hexbin(x, y, gridsize=18, cmap=cmap, bins='log', mincnt=1)
        # regression line for visual trend
        if len(data) > 1:
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            xr = np.linspace(x.min(), x.max(), 200)
            ax.plot(xr, p(xr), 'w-', linewidth=3)

        # metrics
        r_val = np.corrcoef(x, y)[0, 1]
        r2_val = r2_score(y, p(x)) if len(data) > 1 else np.nan

        ax.text(
            0.98, 0.98, f"r = {r_val:.2f}\n$R^2$ = {r2_val:.2f}",
            transform=ax.transAxes, ha='right', va='top',
            bbox=dict(facecolor='white', alpha=0.85, boxstyle='round'), fontsize=18
        )
        ax.set_title(f"Optimized Combined ({method.upper()})", fontsize=18)
        ax.set_xlabel("AF2 pLDDT")
        ax.set_ylabel("Optimized Combined")
        ax.set_xlim(25, 100)
        ax.grid(alpha=0.3)
        ax.tick_params(direction='in', width=1.5, length=4)

        # optionally save one big panel per method
        if save_individual:
            f_ind, ax_ind = plt.subplots(figsize=(7.5, 6))
            hb2 = ax_ind.hexbin(x, y, gridsize=24, cmap=cmap, bins='log', mincnt=1)
            if len(data) > 1:
                ax_ind.plot(xr, p(xr), 'w-', linewidth=3)
            ax_ind.text(
                0.98, 0.98, f"r = {r_val:.2f}\n$R^2$ = {r2_val:.2f}",
                transform=ax_ind.transAxes, ha='right', va='top',
                bbox=dict(facecolor='white', alpha=0.85, boxstyle='round'), fontsize=20
            )
            ax_ind.set_title(f"Optimized Combined ({method.upper()})", fontsize=20)
            ax_ind.set_xlabel("AF2 pLDDT"); ax_ind.set_ylabel("Optimized Combined")
            ax_ind.set_xlim(25, 100); ax_ind.grid(alpha=0.3); ax_ind.tick_params(direction='in', width=1.8, length=5)
            cbar = f_ind.colorbar(hb2); cbar.set_label('$log_{10}N$ [count]')
            out_single = os.path.join(output_dir, f"{output_prefix}_combined_{method}.svg")
            f_ind.savefig(out_single, dpi=300, bbox_inches='tight'); plt.close(f_ind)

    # remove empty axes if any
    for j in range(n, rows*cols):
        r_i, c_i = divmod(j, cols)
        axes[r_i, c_i].axis('off')

    # one shared colorbar (for the last hexbin) – optional; simple without is fine
    plt.tight_layout()
    out_grid = os.path.join(output_dir, f"{output_prefix}_combined_per_method.svg")
    fig.savefig(out_grid, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ Saved combined-per-method grid: {out_grid}")


def analyze_enhanced_dataset(df, output_prefix="enhanced_analysis", filter_positive_dG=True):
    """
    Run enhanced analysis with optimized combined metrics
    """
    print(f"\n{'='*60}")
    print(f"ENHANCED DATASET ANALYSIS WITH OPTIMIZED COMBINATIONS")
    print(f"{'='*60}")
    
    success = True
    
    # Create enhanced plot with optimized combinations
    try:
        print("\nCreating enhanced plot with optimized combinations...")
        correlations = create_enhanced_rosetta_plots(df, output_prefix=output_prefix,
                                                   filter_positive_dG=filter_positive_dG)
        print("✓ Enhanced plot completed")
    except Exception as e:
        print(f"✗ Error creating enhanced plot: {e}")
        success = False
    
    if success:
        print(f"\n✓ ENHANCED ANALYSIS COMPLETED SUCCESSFULLY")
        print(f"📁 Check output directory: {OUTPUT_DIR}")
    else:
        print(f"\n✗ ANALYSIS COMPLETED WITH SOME ERRORS")
    
    return success


if __name__ == "__main__":
    
    print("="*80)
    print("ENHANCED ROSETTA METRICS ANALYSIS WITH OPTIMIZED COMBINATIONS")
    print("="*80)
    print("This script uses machine learning to find optimal metric combinations")
    print("and compares multiple feature selection methods.")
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
    
    # STEP 1: Combine all CSV files
    combined_df = combine_csv_files(csv_files)
    
    if combined_df is not None:
        # Save combined dataset
        combined_csv_path = os.path.join(OUTPUT_DIR, "all_combined_dataset.csv")
        try:
            combined_df.to_csv(combined_csv_path, index=False)
            print(f"\n💾 Combined dataset saved: {combined_csv_path}")
        except Exception as e:
            print(f"⚠️  Could not save combined dataset: {e}")
        
        # STEP 2: Run enhanced analysis with optimized combinations
        print(f"\n🚀 Running enhanced analysis with optimized combinations...")
        enhanced_success = analyze_enhanced_dataset(
            combined_df,
            output_prefix="enhanced_combined", 
            filter_positive_dG=True
        )
        
        if enhanced_success:
            print(f"\n🎉 SUCCESS! Enhanced analysis completed.")
            print(f"📁 All output files are in: {OUTPUT_DIR}")
            print(f"📊 Look for files: enhanced_combined_enhanced_metrics.svg")
        else:
            print(f"\n⚠️  Analysis completed with some errors.")
    
    else:
        print(f"\n❌ Failed to combine CSV files. Please check file paths and try again.")
    
    print("\n" + "="*80)
    print("CONFIGURATION SUMMARY")
    print("="*80)
    print(f"Enhanced optimization: ENABLED")
    print(f"Methods compared: LASSO, Elastic Net, Forward Selection")
    print(f"Consistent outlier filtering: {'ENABLED' if CONSISTENT_OUTLIER_FILTERING else 'DISABLED'}")
    print(f"Outlier method: {OUTLIER_METHOD.upper()}")
    print(f"Number of CSV files: {len(csv_files)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*80)



#%%