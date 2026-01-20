#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from matplotlib.colors import LinearSegmentedColormap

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
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet'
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

# ======= END OF USER CONFIGURATION =======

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

def create_combined_rosetta_metric(df, plddt_column='pLDDT'):
    """
    Create a combined Rosetta metric that combines dG_separated, sc_value, hbonds_int, and dSASA
    to maximize correlation with AF2 pLDDT while maintaining physical interpretability.
    """
    print("Creating combined Rosetta metric with physical interpretability...")
    
    # Check if required columns exist
    required_columns = ['dG_separated', 'sc_value', 'hbonds_int', 'dSASA_int']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Missing required columns for combined metric: {', '.join(missing_columns)}")
        return df
    
    # Create a copy of the dataframe
    df_with_combined = df.copy()
    
    # Normalize each metric to 0-1 range for equal weighting in combined score
    metrics_to_normalize = {
        'dG_separated': {'better': 'lower', 'weight': 0.4, 'description': 'Binding energy between chains'},
        'sc_value': {'better': 'higher', 'weight': 0.25, 'description': 'Quality of side-chain packing'},
        'hbonds_int': {'better': 'higher', 'weight': 0.2, 'description': 'Number of internal hydrogen bonds'},
        'dSASA_int': {'better': 'higher', 'weight': 0.15, 'description': 'Buried surface area'}
    }

    # Perform normalization
    for metric, info in metrics_to_normalize.items():
        norm_col = f"{metric}_norm"
        df_with_combined[norm_col] = df_with_combined[metric]
        
        # Skip normalization if all values are the same
        if df_with_combined[metric].max() == df_with_combined[metric].min():
            continue
            
        if info['better'] == 'lower':
            # For metrics where lower values are better, negate the normalized value
            df_with_combined[norm_col] = -(df_with_combined[metric] - df_with_combined[metric].min()) / (df_with_combined[metric].max() - df_with_combined[metric].min())
        else:
            # For metrics where higher values are better
            df_with_combined[norm_col] = (df_with_combined[metric] - df_with_combined[metric].min()) / (df_with_combined[metric].max() - df_with_combined[metric].min())
    
    # Create physically interpretable combined score
    df_with_combined['combined_score'] = (
        metrics_to_normalize['dG_separated']['weight'] * df_with_combined['dG_separated_norm'] + 
        metrics_to_normalize['sc_value']['weight'] * df_with_combined['sc_value_norm'] + 
        metrics_to_normalize['hbonds_int']['weight'] * df_with_combined['hbonds_int_norm'] + 
        metrics_to_normalize['dSASA_int']['weight'] * df_with_combined['dSASA_int_norm']
    )
    
    # Calculate correlation with pLDDT
    corr = df_with_combined[plddt_column].corr(df_with_combined['combined_score'])
    print(f"Correlation of combined metric with {plddt_column}: {corr:.4f}")
    
    return df_with_combined

def create_rosetta_correlation_plots(csv_file, output_dir=OUTPUT_DIR, output_prefix=None, 
                                   plddt_column=PLDDT_COLUMN, plot_width=PLOT_WIDTH, 
                                   plot_height=PLOT_HEIGHT, dpi=PLOT_DPI,
                                   filter_positive_dG=False, 
                                   enable_filtering=ENABLE_OUTLIER_FILTERING,
                                   outlier_method=OUTLIER_METHOD, 
                                   iqr_factor=IQR_FACTOR, z_threshold=Z_THRESHOLD,
                                   show_outlier_stats=SHOW_OUTLIER_STATS):
    """
    Create a 2x3 subplot figure of hexbin plots comparing pLDDT with various Rosetta metrics.
    Enhanced with optional outlier filtering capabilities.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    enable_filtering (bool): Whether to enable outlier filtering
    outlier_method (str): Method for outlier detection ('iqr', 'z_score', 'percentile')
    iqr_factor (float): IQR multiplier for outlier detection
    z_threshold (float): Z-score threshold for outlier detection
    show_outlier_stats (bool): Whether to print outlier statistics
    
    Returns:
    dict: Outlier statistics if filtering is enabled, empty dict otherwise
    """
    if enable_filtering:
        print(f"Creating Rosetta metric correlation plots with outlier filtering ({outlier_method.upper()}) for file: {csv_file}")
    else:
        print(f"Creating Rosetta metric correlation plots (no outlier filtering) for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return {}
    
    # Check if required columns exist
    required_columns = [plddt_column, 'dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print("Please ensure your CSV contains all required Rosetta metrics.")
        return {}
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG:
        original_count = len(df)
        df = df[df['dG_separated'] <= 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Add filter indicators to output prefix
    if filter_positive_dG:
        output_prefix = f"{output_prefix}_dG_filtered"
    if enable_filtering:
        output_prefix = f"{output_prefix}_outliers_filtered_{outlier_method}"
    
    # Define the metrics to plot
    plot_metrics = [
        ('dG_separated', 'dG_separated'),
        ('dSASA_int', 'dSASA'),
        ('dG_separated/dSASAx100', 'dG_separatedx100\n  dSASA'),
        ('sc_value', 'sc_value'),
        ('hbonds_int', 'hbonds_int'),
        ('hbond_E_fraction', 'hbond_E_fraction')
    ]
    
    # Create figure with 2x3 subplots and space for colorbar
    fig, axes = plt.subplots(2, 3, figsize=(plot_width, plot_height), sharey=False)
    fig.subplots_adjust(right=0.9)  # Make room for colorbar
    
    # Flatten the axes for easier iteration
    axes_flat = axes.flatten()
    
    # Create a colormap for density
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
    # Store outlier statistics
    outlier_stats = {}
    
    # For each metric, create a hexbin plot in the corresponding subplot
    for i, (metric_col, metric_title) in enumerate(plot_metrics):
        ax = axes_flat[i]
        
        # Calculate derived metrics if needed
        if metric_col == 'dG_separated/dSASAx100':
            df['dG_separated/dSASAx100'] = (df['dG_separated'] / df['dSASA_int']) * 100
        
        # Get data for this metric
        metric_data = df[[plddt_column, metric_col]].dropna()
        
        if len(metric_data) == 0:
            print(f"Warning: No valid data for {metric_col} plot")
            ax.text(0.5, 0.5, f'No valid data for\n{metric_title}', 
                   transform=ax.transAxes, ha='center', va='center',
                   fontsize=14, bbox=dict(facecolor='white', alpha=0.7))
            ax.set_title(metric_title, fontsize=25)
            continue
        
        original_count = len(metric_data)
        
        # Apply outlier filtering if enabled
        if enable_filtering:
            # Apply outlier filtering to both pLDDT and the metric
            plddt_outlier_mask = detect_outliers(metric_data[plddt_column], 
                                               method=outlier_method, 
                                               z_threshold=z_threshold, 
                                               iqr_factor=iqr_factor)
            
            metric_outlier_mask = detect_outliers(metric_data[metric_col], 
                                                method=outlier_method, 
                                                z_threshold=z_threshold, 
                                                iqr_factor=iqr_factor)
            
            # Combine masks (keep points that are non-outliers in BOTH dimensions)
            combined_mask = plddt_outlier_mask & metric_outlier_mask
            
            # Filter the data
            plot_data = metric_data[combined_mask].copy()
            filtered_count = len(plot_data)
            outliers_removed = original_count - filtered_count
            
            # Store outlier statistics
            outlier_stats[metric_col] = {
                'original_count': original_count,
                'filtered_count': filtered_count,
                'outliers_removed': outliers_removed,
                'outlier_percentage': (outliers_removed / original_count) * 100 if original_count > 0 else 0
            }
            
            if show_outlier_stats:
                print(f"{metric_title}: Removed {outliers_removed} outliers ({outlier_stats[metric_col]['outlier_percentage']:.1f}%) "
                      f"from {original_count} points, {filtered_count} remaining")
        else:
            # No filtering
            plot_data = metric_data.copy()
            outliers_removed = 0
        
        if len(plot_data) == 0:
            print(f"Warning: No data remaining for {metric_col} after outlier filtering")
            ax.text(0.5, 0.5, f'No data after\noutlier filtering', 
                   transform=ax.transAxes, ha='center', va='center',
                   fontsize=14, bbox=dict(facecolor='white', alpha=0.7))
            ax.set_title(metric_title, fontsize=25)
            continue
        
        # Calculate correlation coefficient
        r = plot_data[plddt_column].corr(plot_data[metric_col])
        
        # Create hexbin plot
        hexbin = ax.hexbin(
            plot_data[plddt_column], 
            plot_data[metric_col],
            gridsize=12, 
            cmap=custom_cmap,
            bins='log',  # Logarithmic binning for better visualization
            mincnt=1
        )
        
        # Add a title with the metric name
        ax.set_title(metric_title, fontsize=25)
        
        # Add correlation value and sample size in a box
        stats_text = f"r = {r:.2f}\nn = {len(plot_data)}"
        if enable_filtering and outliers_removed > 0:
            stats_text += f"\n({outliers_removed} outliers removed)"
        
        ax.text(
            0.95, 0.95, 
            stats_text, 
            transform=ax.transAxes,
            horizontalalignment='right',
            verticalalignment='top',
            bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
            fontsize=20
        )
        
        # Add a best fit line (in white)
        if len(plot_data) > 1:  # Need at least 2 points for polyfit
            z = np.polyfit(plot_data[plddt_column], plot_data[metric_col], 1)
            p = np.poly1d(z)
            x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
            ax.plot(x_range, p(x_range), 'w-', linewidth=5)
        
        # Set labels
        ax.set_xlabel("AF2 pLDDT", fontsize=25)
        
        # Only show y-label for the leftmost plots to avoid redundancy
        if i % 3 == 0:
            ax.set_ylabel(metric_title, fontsize=25)
        
        # Set x-axis limits
        ax.set_xlim(0, 100)
        if metric_col == 'hbonds_int':
            ax.set_ylim(-5, 20)
        
        # Add grid
        ax.grid(alpha=0.3)
        ax.tick_params(
            direction='in',
            width=2.0,         
            length=6)
    
    # Add a common colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
    if 'hexbin' in locals():
        cbar = fig.colorbar(hexbin, cax=cbar_ax)
        cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Set a tight layout for the subplots
    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust rect to accommodate colorbar
    
    # Add outlier filtering info to the plot
    if enable_filtering:
        filter_info = f"Outlier filtering: {outlier_method.upper()}"
        if outlier_method == 'iqr':
            filter_info += f" (factor: {iqr_factor})"
        elif outlier_method == 'z_score':
            filter_info += f" (threshold: {z_threshold})"
        
        fig.text(0.5, 0.02, filter_info, ha='center', fontsize=16,
                 bbox=dict(facecolor='lightblue', alpha=0.7, boxstyle='round'))
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_rosetta_metrics.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)
    
    # Print overall outlier summary
    if enable_filtering and show_outlier_stats and outlier_stats:
        print(f"\n=== OUTLIER FILTERING SUMMARY ===")
        print(f"Method: {outlier_method.upper()}")
        if outlier_method == 'iqr':
            print(f"IQR Factor: {iqr_factor}")
        elif outlier_method == 'z_score':
            print(f"Z-score Threshold: {z_threshold}")
        print("-" * 50)
        
        total_original = sum([stats['original_count'] for stats in outlier_stats.values()])
        total_filtered = sum([stats['filtered_count'] for stats in outlier_stats.values()])
        total_removed = sum([stats['outliers_removed'] for stats in outlier_stats.values()])
        
        for metric, stats in outlier_stats.items():
            print(f"{metric:<20}: {stats['outliers_removed']:>4} outliers removed "
                  f"({stats['outlier_percentage']:>5.1f}%) - {stats['filtered_count']:>4} remaining")
        
        print("-" * 50)
        if total_original > 0:
            print(f"{'TOTAL':<20}: {total_removed:>4} outliers removed "
                  f"({(total_removed/total_original)*100:>5.1f}%) - {total_filtered:>4} remaining")
    
    return outlier_stats

def create_all_metrics_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=None, 
                          plddt_column=PLDDT_COLUMN, plot_width=PLOT_WIDTH, 
                          plot_height=16, dpi=PLOT_DPI,
                          filter_positive_dG=False,
                          enable_filtering=ENABLE_OUTLIER_FILTERING,
                          outlier_method=OUTLIER_METHOD, 
                          iqr_factor=IQR_FACTOR, z_threshold=Z_THRESHOLD):
    """
    Create a 3x3 subplot figure (with one blank panel) comparing pLDDT with various Rosetta metrics
    and the combined metric, with optional outlier filtering.
    """
    if enable_filtering:
        print(f"Creating All Metrics correlation plots with outlier filtering ({outlier_method.upper()}) for file: {csv_file}")
    else:
        print(f"Creating All Metrics correlation plots (no outlier filtering) for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    required_columns = [plddt_column, 'dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print("Please ensure your CSV contains all required Rosetta metrics.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG:
        original_count = len(df)
        df = df[df['dG_separated'] <= 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
    
    # Create the combined metric
    df = create_combined_rosetta_metric(df, plddt_column)
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Add filter indicators to output prefix
    if filter_positive_dG:
        output_prefix = f"{output_prefix}_dG_filtered"
    if enable_filtering:
        output_prefix = f"{output_prefix}_outliers_filtered_{outlier_method}"
    
    # Define the metrics to plot (including combined)
    plot_metrics = [
        ('dG_separated', 'dG_separated'),
        ('dSASA_int', 'dSASA'),
        ('dG_separated/dSASAx100', 'dG_separatedx100\n  dSASA'),
        ('sc_value', 'sc_value'),
        ('hbonds_int', 'hbonds_int'),
        ('hbond_E_fraction', 'hbond_E_fraction'),
        ('combined_score', 'Combined\nScore')
    ]
    
    # Create a 3x3 grid for 7 plots (with 2 empty cells)
    fig, axes = plt.subplots(3, 3, figsize=(plot_width, plot_height))
    fig.subplots_adjust(right=0.9)  # Make room for colorbar
    
    # Flatten the axes for easier iteration
    axes_flat = axes.flatten()
    
    # Hide the extra subplots (8th and 9th)
    axes_flat[7].set_visible(False)
    axes_flat[8].set_visible(False)
    
    # Create a colormap for density
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
    # For each metric, create a hexbin plot in the corresponding subplot
    for i, (metric_col, metric_title) in enumerate(plot_metrics):
        ax = axes_flat[i]
        
        # Calculate derived metrics if needed
        if metric_col == 'dG_separated/dSASAx100':
            df['dG_separated/dSASAx100'] = (df['dG_separated'] / df['dSASA_int']) * 100
        
        # Get data for this metric
        metric_data = df[[plddt_column, metric_col]].dropna()
        
        if len(metric_data) == 0:
            print(f"Warning: No valid data for {metric_col} plot")
            continue
        
        # Apply outlier filtering if enabled
        if enable_filtering:
            plddt_outlier_mask = detect_outliers(metric_data[plddt_column], 
                                               method=outlier_method, 
                                               z_threshold=z_threshold, 
                                               iqr_factor=iqr_factor)
            
            metric_outlier_mask = detect_outliers(metric_data[metric_col], 
                                                method=outlier_method, 
                                                z_threshold=z_threshold, 
                                                iqr_factor=iqr_factor)
            
            # Combine masks
            combined_mask = plddt_outlier_mask & metric_outlier_mask
            
            # Filter the data
            plot_data = metric_data[combined_mask].copy()
            outliers_removed = len(metric_data) - len(plot_data)
        else:
            plot_data = metric_data.copy()
            outliers_removed = 0
        
        if len(plot_data) == 0:
            print(f"Warning: No data remaining for {metric_col} after outlier filtering")
            continue
        
        # Calculate correlation coefficient
        r = plot_data[plddt_column].corr(plot_data[metric_col])
        
        # Create hexbin plot
        hexbin = ax.hexbin(
            plot_data[plddt_column], 
            plot_data[metric_col],
            gridsize=12, 
            cmap=custom_cmap,
            bins='log',  # Logarithmic binning for better visualization
            mincnt=1
        )
        
        # Add a title with the metric name
        ax.set_title(metric_title, fontsize=16)
        
        # Add correlation value in a box
        stats_text = f"r = {r:.2f}\nn = {len(plot_data)}"
        if enable_filtering and outliers_removed > 0:
            stats_text += f"\n({outliers_removed} outliers removed)"
        
        ax.text(
            0.95, 0.95, 
            stats_text, 
            transform=ax.transAxes,
            horizontalalignment='right',
            verticalalignment='top',
            bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
            fontsize=20
        )
        
        # Add a best fit line (in white)
        if len(plot_data) > 1:  # Need at least 2 points for polyfit
            z = np.polyfit(plot_data[plddt_column], plot_data[metric_col], 1)
            p = np.poly1d(z)
            x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
            ax.plot(x_range, p(x_range), 'w-', linewidth=3)
        
        # Set labels
        ax.set_xlabel("AF2 pLDDT", fontsize=25)
        
        # Only show y-label for the leftmost plots to avoid redundancy
        if i % 3 == 0:
            ax.set_ylabel(metric_title, fontsize=25)
        
        # Set x-axis limits
        ax.set_xlim(0, 100)
        
        # Add grid
        ax.grid(alpha=0.3)
        
        ax.tick_params(
            direction='in',
            width=2.0,         
            length=6)
        
        # Make the combined score plot stand out
        if metric_col == 'combined_score':
            # Add a colored box around the combined score plot
            for spine in ax.spines.values():
                spine.set_linewidth(3)
                spine.set_color('blue')
            
            # Make the background slightly different
            ax.set_facecolor('#f0f0ff')
    
    # Add a common colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
    if 'hexbin' in locals():
        cbar = fig.colorbar(hexbin, cax=cbar_ax)
        cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Add formula for combined metric and outlier info
    formula_text = (
        "Combined Score = 0.4 × dG_separated_norm + "
        "0.25 × sc_value_norm + 0.2 × hbonds_int_norm + 0.15 × dSASA_int_norm"
    )
    
    if enable_filtering:
        filter_info = f"Outlier filtering: {outlier_method.upper()}"
        if outlier_method == 'iqr':
            filter_info += f" (factor: {iqr_factor})"
        elif outlier_method == 'z_score':
            filter_info += f" (threshold: {z_threshold})"
        
        combined_text = f"{formula_text}\n{filter_info}"
    else:
        combined_text = formula_text
    
    fig.text(0.5, 0.02, combined_text, ha='center', fontsize=20,
             bbox=dict(facecolor='lightblue', alpha=0.7, boxstyle='round'))
    
    # Set a tight layout for the subplots
    plt.tight_layout(rect=[0, 0.05, 0.9, 0.98])  # Adjust rect to accommodate colorbar and title
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_all_metrics.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

def create_outlier_visualization(csv_file, metric='dG_separated', 
                                plddt_column=PLDDT_COLUMN, 
                                outlier_method=OUTLIER_METHOD, 
                                iqr_factor=IQR_FACTOR, 
                                z_threshold=Z_THRESHOLD,
                                output_dir=OUTPUT_DIR):
    """
    Create a visualization showing which points are considered outliers
    """
    print(f"Creating outlier visualization for {metric} vs {plddt_column}")
    
    # Read data
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
        
    clean_data = df[[plddt_column, metric]].dropna()
    
    if len(clean_data) == 0:
        print("No valid data found!")
        return
    
    # Detect outliers
    plddt_outlier_mask = detect_outliers(clean_data[plddt_column], 
                                       method=outlier_method, 
                                       z_threshold=z_threshold, 
                                       iqr_factor=iqr_factor)
    
    metric_outlier_mask = detect_outliers(clean_data[metric], 
                                        method=outlier_method, 
                                        z_threshold=z_threshold, 
                                        iqr_factor=iqr_factor)
    
    # Create combined mask
    combined_mask = plddt_outlier_mask & metric_outlier_mask
    
    # Separate data
    inliers = clean_data[combined_mask]
    outliers = clean_data[~combined_mask]
    
    # Create plot
    plt.figure(figsize=(12, 8))
    
    # Plot inliers
    plt.scatter(inliers[plddt_column], inliers[metric], 
               alpha=0.6, c='blue', label=f'Inliers (n={len(inliers)})', s=50)
    
    # Plot outliers
    if len(outliers) > 0:
        plt.scatter(outliers[plddt_column], outliers[metric], 
                   alpha=0.8, c='red', label=f'Outliers (n={len(outliers)})', 
                   s=50, marker='x')
    
    # Calculate correlations
    r_all = clean_data[plddt_column].corr(clean_data[metric])
    r_filtered = inliers[plddt_column].corr(inliers[metric]) if len(inliers) > 1 else np.nan
    
    # Add correlation info
    plt.text(0.05, 0.95, f'All data: r = {r_all:.3f} (n={len(clean_data)})', 
             transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(facecolor='white', alpha=0.8))
    
    plt.text(0.05, 0.88, f'Filtered: r = {r_filtered:.3f} (n={len(inliers)})', 
             transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(facecolor='lightblue', alpha=0.8))
    
    plt.xlabel(plddt_column, fontsize=14)
    plt.ylabel(metric, fontsize=14)
    plt.title(f'Outlier Detection: {metric} vs {plddt_column}\nMethod: {outlier_method.upper()}', 
              fontsize=16)
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Save plot
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    plot_file = os.path.join(output_dir, f"{output_prefix}_outlier_visualization_{metric}_{outlier_method}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Outlier visualization saved as {plot_file}")
    
    if DISPLAY_PLOT:
        plt.show()
    plt.close()

def analyze_outlier_impact(csv_file, plddt_column=PLDDT_COLUMN):
    """
    Analyze the impact of different outlier filtering methods on correlations
    """
    print("=== ANALYZING OUTLIER IMPACT ON CORRELATIONS ===\n")
    
    # Read data
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return {}
    
    # Define metrics
    metrics = ['dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']
    
    # Test different methods
    methods = [
        ('none', {}),
        ('iqr', {'iqr_factor': 1.5}),
        ('iqr', {'iqr_factor': 2.0}),
        ('z_score', {'z_threshold': 2.5}),
        ('z_score', {'z_threshold': 3.0}),
        ('percentile', {})
    ]
    
    results = {}
    
    for method_name, params in methods:
        results[method_name] = {}
        
        for metric in metrics:
            if metric not in df.columns:
                continue
                
            # Get clean data
            clean_data = df[[plddt_column, metric]].dropna()
            
            if method_name == 'none':
                filtered_data = clean_data
            else:
                # Apply outlier filtering
                plddt_mask = detect_outliers(clean_data[plddt_column], method=method_name, **params)
                metric_mask = detect_outliers(clean_data[metric], method=method_name, **params)
                combined_mask = plddt_mask & metric_mask
                filtered_data = clean_data[combined_mask]
            
            # Calculate correlation
            if len(filtered_data) > 1:
                correlation = filtered_data[plddt_column].corr(filtered_data[metric])
                outliers_removed = len(clean_data) - len(filtered_data)
                outlier_percentage = (outliers_removed / len(clean_data)) * 100
                
                results[method_name][metric] = {
                    'correlation': correlation,
                    'n_points': len(filtered_data),
                    'outliers_removed': outliers_removed,
                    'outlier_percentage': outlier_percentage
                }
    
    # Print results table
    print(f"{'Method':<15} {'Metric':<15} {'Correlation':<12} {'N Points':<10} {'Outliers %':<12}")
    print("-" * 75)
    
    for method_name, method_results in results.items():
        for metric, stats in method_results.items():
            method_display = method_name
            if method_name == 'iqr':
                # Find the corresponding iqr_factor for this method
                for mn, params in methods:
                    if mn == method_name and method_display == 'iqr':
                        if 'iqr_factor' in params:
                            method_display += f" ({params['iqr_factor']})"
                        break
            elif method_name == 'z_score':
                # Find the corresponding z_threshold for this method
                for mn, params in methods:
                    if mn == method_name and method_display == 'z_score':
                        if 'z_threshold' in params:
                            method_display += f" ({params['z_threshold']})"
                        break
            
            print(f"{method_display:<15} {metric:<15} {stats['correlation']:<12.3f} "
                  f"{stats['n_points']:<10} {stats['outlier_percentage']:<12.1f}")
    
    return results

def process_rosetta_analysis(csv_file, 
                           filter_positive_dG=False,
                           create_2x3_plot=True,
                           create_3x3_plot=True,
                           create_outlier_viz=True,
                           analyze_impact=True):
    """
    Run complete Rosetta metrics analysis with outlier filtering
    
    Parameters:
    csv_file (str): Path to the CSV file
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    create_2x3_plot (bool): Whether to create the 2x3 Rosetta metrics plot
    create_3x3_plot (bool): Whether to create the 3x3 plot with combined metric
    create_outlier_viz (bool): Whether to create outlier visualization plots
    analyze_impact (bool): Whether to analyze outlier impact on correlations
    """
    if not os.path.exists(csv_file):
        print(f"Error: File not found: {csv_file}")
        return False
    
    print(f"\n{'='*60}")
    print(f"ROSETTA METRICS ANALYSIS WITH OUTLIER FILTERING")
    print(f"{'='*60}")
    print(f"File: {os.path.basename(csv_file)}")
    print(f"Outlier filtering: {'ENABLED' if ENABLE_OUTLIER_FILTERING else 'DISABLED'}")
    if ENABLE_OUTLIER_FILTERING:
        print(f"Method: {OUTLIER_METHOD.upper()}")
        if OUTLIER_METHOD == 'iqr':
            print(f"IQR Factor: {IQR_FACTOR}")
        elif OUTLIER_METHOD == 'z_score':
            print(f"Z-score Threshold: {Z_THRESHOLD}")
    print(f"Filter positive dG: {filter_positive_dG}")
    print(f"{'='*60}\n")
    
    success = True
    
    # 1. Create 2x3 Rosetta metrics plot
    if create_2x3_plot:
        try:
            print("1. Creating 2x3 Rosetta metrics correlation plot...")
            outlier_stats = create_rosetta_correlation_plots(csv_file, filter_positive_dG=filter_positive_dG)
            print("✓ 2x3 plot completed successfully\n")
        except Exception as e:
            print(f"✗ Error creating 2x3 plot: {e}")
            success = False
    
    # 2. Create 3x3 plot with combined metric
    if create_3x3_plot:
        try:
            print("2. Creating 3x3 plot with combined metric...")
            create_all_metrics_plot(csv_file, filter_positive_dG=filter_positive_dG)
            print("✓ 3x3 plot completed successfully\n")
        except Exception as e:
            print(f"✗ Error creating 3x3 plot: {e}")
            success = False
    
    # 3. Create outlier visualizations for key metrics
    if create_outlier_viz and ENABLE_OUTLIER_FILTERING:
        try:
            print("3. Creating outlier visualization plots...")
            key_metrics = ['dG_separated', 'sc_value', 'hbonds_int']
            for metric in key_metrics:
                try:
                    create_outlier_visualization(csv_file, metric=metric)
                    print(f"✓ Outlier visualization for {metric} completed")
                except Exception as e:
                    print(f"✗ Could not create outlier visualization for {metric}: {e}")
            print()
        except Exception as e:
            print(f"✗ Error in outlier visualization phase: {e}")
    
    # 4. Analyze outlier impact
    if analyze_impact:
        try:
            print("4. Analyzing outlier impact on correlations...")
            results = analyze_outlier_impact(csv_file)
            print("✓ Outlier impact analysis completed\n")
        except Exception as e:
            print(f"✗ Error in outlier impact analysis: {e}")
    
    print(f"{'='*60}")
    if success:
        print(f"✓ ANALYSIS COMPLETED SUCCESSFULLY")
        print(f"Check output directory: {OUTPUT_DIR}")
        print(f"Look for files with prefixes:")
        if ENABLE_OUTLIER_FILTERING:
            print(f"  - *_outliers_filtered_{OUTLIER_METHOD}_rosetta_metrics.svg")
            print(f"  - *_outliers_filtered_{OUTLIER_METHOD}_all_metrics.svg")
            print(f"  - *_outlier_visualization_*.png")
        else:
            print(f"  - *_rosetta_metrics.svg")
            print(f"  - *_all_metrics.svg")
    else:
        print(f"✗ ANALYSIS COMPLETED WITH SOME ERRORS")
    print(f"{'='*60}")
    
    return success

def print_usage_guide():
    """Print usage guide for the script"""
    print("""
=== ROSETTA METRICS ANALYSIS WITH OUTLIER FILTERING ===

This script creates correlation plots between AF2 pLDDT and Rosetta metrics with optional outlier filtering.

CONFIGURATION (Edit at top of script):
- ENABLE_OUTLIER_FILTERING: True/False to enable/disable filtering
- OUTLIER_METHOD: 'iqr' (recommended), 'z_score', or 'percentile'  
- IQR_FACTOR: 1.5 (standard) or 2.0 (conservative)
- Z_THRESHOLD: 3.0 (standard) or 2.5 (aggressive)

MAIN FUNCTIONS:

1. process_rosetta_analysis(csv_file) - Complete analysis pipeline
2. create_rosetta_correlation_plots(csv_file) - 2x3 subplot figure
3. create_all_metrics_plot(csv_file) - 3x3 subplot with combined metric
4. create_outlier_visualization(csv_file, metric) - Show outliers vs inliers
5. analyze_outlier_impact(csv_file) - Compare correlations before/after filtering

REQUIRED CSV COLUMNS:
- pLDDT: AF2 confidence scores
- dG_separated: Rosetta binding energy
- dSASA_int: Buried surface area
- sc_value: Side chain packing quality
- hbonds_int: Internal hydrogen bonds
- hbond_E_fraction: Hydrogen bond energy fraction

USAGE EXAMPLES:

# Complete analysis
process_rosetta_analysis("your_data.csv")

# Just the correlation plots
create_rosetta_correlation_plots("your_data.csv")

# With dG filtering
create_rosetta_correlation_plots("your_data.csv", filter_positive_dG=True)

# Analyze outlier impact
analyze_outlier_impact("your_data.csv")

# Visualize outliers for specific metric
create_outlier_visualization("your_data.csv", metric="dG_separated")

OUTPUT FILES:
- *_rosetta_metrics.svg: 2x3 correlation plots
- *_all_metrics.svg: 3x3 plots including combined metric
- *_outlier_visualization_*.png: Outlier identification plots

OUTLIER FILTERING BENEFITS:
- Improved correlation coefficients
- Cleaner, more interpretable plots
- Better trend line fits
- Removal of measurement/calculation errors
- More robust statistical relationships

RECOMMENDATIONS:
1. Start with IQR method (factor=1.5) - works for most datasets
2. Use Z-score (threshold=3.0) for normally distributed data
3. Compare results with/without filtering to assess improvement
4. Always visualize outliers before removing them
""")

def process_multiple_files(csv_files, 
                         filter_positive_dG=False,
                         create_2x3_plot=True,
                         create_3x3_plot=True,
                         create_outlier_viz=True,
                         analyze_impact=True):
    """
    Process multiple CSV files with Rosetta metrics analysis
    
    Parameters:
    csv_files (list): List of CSV file paths
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    create_2x3_plot (bool): Whether to create the 2x3 Rosetta metrics plot
    create_3x3_plot (bool): Whether to create the 3x3 plot with combined metric
    create_outlier_viz (bool): Whether to create outlier visualization plots
    analyze_impact (bool): Whether to analyze outlier impact on correlations
    """
    print(f"\n{'='*70}")
    print(f"PROCESSING MULTIPLE CSV FILES - ROSETTA METRICS ANALYSIS")
    print(f"{'='*70}")
    print(f"Number of files: {len(csv_files)}")
    print(f"Outlier filtering: {'ENABLED' if ENABLE_OUTLIER_FILTERING else 'DISABLED'}")
    if ENABLE_OUTLIER_FILTERING:
        print(f"Method: {OUTLIER_METHOD.upper()}")
        if OUTLIER_METHOD == 'iqr':
            print(f"IQR Factor: {IQR_FACTOR}")
        elif OUTLIER_METHOD == 'z_score':
            print(f"Z-score Threshold: {Z_THRESHOLD}")
    print(f"Filter positive dG: {filter_positive_dG}")
    print(f"{'='*70}\n")
    
    # Check which files exist
    existing_files = []
    missing_files = []
    
    for file_path in csv_files:
        if os.path.exists(file_path):
            existing_files.append(file_path)
        else:
            missing_files.append(file_path)
    
    if missing_files:
        print("⚠️  WARNING: The following files were not found:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        print()
    
    if not existing_files:
        print("❌ ERROR: No valid files found to process!")
        return False
    
    print(f"✅ Processing {len(existing_files)} files:\n")
    
    # Process each file
    success_count = 0
    total_files = len(existing_files)
    
    for i, csv_file in enumerate(existing_files, 1):
        file_name = os.path.basename(csv_file)
        print(f"\n{'='*50}")
        print(f"FILE {i}/{total_files}: {file_name}")
        print(f"{'='*50}")
        
        try:
            success = process_rosetta_analysis(
                csv_file,
                filter_positive_dG=filter_positive_dG,
                create_2x3_plot=create_2x3_plot,
                create_3x3_plot=create_3x3_plot,
                create_outlier_viz=create_outlier_viz,
                analyze_impact=analyze_impact
            )
            
            if success:
                success_count += 1
                print(f"✅ {file_name} completed successfully")
            else:
                print(f"⚠️  {file_name} completed with some errors")
                
        except Exception as e:
            print(f"❌ ERROR processing {file_name}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"BATCH PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Successfully processed: {success_count}/{total_files} files")
    if missing_files:
        print(f"Files not found: {len(missing_files)}")
    print(f"Check output directory: {OUTPUT_DIR}")
    print(f"{'='*70}")
    
    return success_count == total_files

def create_combined_analysis(csv_files, output_filename="combined_analysis", 
                           filter_positive_dG=False, combine_data=True):
    """
    Create a combined analysis from multiple CSV files
    
    Parameters:
    csv_files (list): List of CSV file paths
    output_filename (str): Name for combined output files
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    combine_data (bool): Whether to combine all data into single plots
    """
    if not combine_data:
        print("Combine_data is False - processing files individually")
        return process_multiple_files(csv_files, filter_positive_dG=filter_positive_dG)
    
    print(f"\n{'='*60}")
    print(f"CREATING COMBINED ANALYSIS FROM MULTIPLE FILES")
    print(f"{'='*60}")
    
    # Read and combine all CSV files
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
            
            print(f"✅ Loaded {file_name}: {len(df)} rows")
            combined_data.append(df)
            file_info.append({'name': file_name, 'rows': len(df)})
            
        except Exception as e:
            print(f"❌ Error reading {csv_file}: {e}")
    
    if not combined_data:
        print("❌ No valid data files found!")
        return False
    
    # Combine all dataframes
    print(f"\n📊 Combining {len(combined_data)} datasets...")
    try:
        combined_df = pd.concat(combined_data, ignore_index=True, sort=False)
        total_rows = len(combined_df)
        print(f"✅ Combined dataset: {total_rows:,} total rows")
        
        # Print summary by file
        print(f"\nFile Summary:")
        for info in file_info:
            percentage = (info['rows'] / total_rows) * 100
            print(f"  {info['name']:<40}: {info['rows']:>6,} rows ({percentage:>5.1f}%)")
        
    except Exception as e:
        print(f"❌ Error combining datasets: {e}")
        return False
    
    # Save combined dataset
    combined_csv_path = os.path.join(OUTPUT_DIR, f"{output_filename}_combined_data.csv")
    try:
        combined_df.to_csv(combined_csv_path, index=False)
        print(f"💾 Combined dataset saved: {combined_csv_path}")
    except Exception as e:
        print(f"⚠️  Could not save combined dataset: {e}")
    
    # Create plots from combined data
    print(f"\n📈 Creating combined analysis plots...")
    
    # Temporarily save combined data for analysis
    temp_combined_file = os.path.join(OUTPUT_DIR, "temp_combined_data.csv")
    combined_df.to_csv(temp_combined_file, index=False)
    
    try:
        # Update output prefix for combined analysis
        global OUTPUT_PREFIX
        original_prefix = None
        if 'output_prefix' in globals():
            original_prefix = output_prefix
        
        # Run analysis on combined data
        success = process_rosetta_analysis(
            temp_combined_file,
            filter_positive_dG=filter_positive_dG,
            create_2x3_plot=True,
            create_3x3_plot=True,
            create_outlier_viz=True,
            analyze_impact=True
        )
        
        # Restore original prefix
        if original_prefix:
            output_prefix = original_prefix
            
        # Clean up temp file
        if os.path.exists(temp_combined_file):
            os.remove(temp_combined_file)
        
        if success:
            print(f"✅ Combined analysis completed successfully!")
        else:
            print(f"⚠️  Combined analysis completed with some issues")
            
        return success
        
    except Exception as e:
        print(f"❌ Error in combined analysis: {e}")
        # Clean up temp file
        if os.path.exists(temp_combined_file):
            os.remove(temp_combined_file)
        return False

# Example usage
if __name__ == "__main__":
    # Print usage guide
    print_usage_guide()
    
    # ======= MULTIPLE CSV FILES CONFIGURATION =======
    # Replace these with your actual CSV file paths
    csv_files = [
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
        # # # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0_SeqAlign/all_files/mBG17_BB1_LIB1_seqalign_combined_data.csv',
        # # # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/all_files/mBG17_BB1_LIB1_mmalign_combined_data.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/all_files/mBG17_BB1_deduplicated_LIB1_mmalign_combined_data_10368.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/all_files/mBG17_BB1_deduplicated_LIB1_seqalign_combined_data_3888.csv',
        
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv',
        
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet/BB3_finenet_combined_data_1330.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet2/BB3_finenet2_combined_data_950.csv'
    ]
    
    # Or use your actual file paths like this:
    # csv_files = [
    #     "/path/to/mBG17_BB1_combined_data.csv",
    #     "/path/to/mBG17_BB2_combined_data.csv",
    #     "/path/to/mBG17_BB3_combined_data.csv",
    #     "/path/to/another_file.csv",
    #     "/path/to/yet_another_file.csv",
    #     "/path/to/final_file.csv"
    # ]
    
    # ======= PROCESSING OPTIONS =======
    
    # Option 1: Process each file individually (creates separate plots for each)
    # process_multiple_files(csv_files, filter_positive_dG=True)
    
    # Option 2: Combine all data into single plots
    create_combined_analysis(csv_files, output_filename="all_combined", 
                            filter_positive_dG=False, combine_data=True)
    
    # Option 3: Process individual files separately
    # process_multiple_files(csv_files, filter_positive_dG=True, combine_data=False)
    
    # Option 4: Just analyze one specific file
    # single_file = csv_files[0]  # First file
    # process_rosetta_analysis(single_file)
    
    print("\n" + "="*60)
    print("MULTIPLE FILES PROCESSING OPTIONS")
    print("="*60)
    print("1. Edit the csv_files list above with your actual file paths")
    print("2. Choose one of the processing options:")
    print("   - process_multiple_files(): Process each file separately")
    print("   - create_combined_analysis(): Combine all data into single plots")
    print("3. Uncomment your chosen option")
    print("4. Run the script")
    print("="*60)

#%%