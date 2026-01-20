#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from collections import defaultdict
from PIL import Image
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

import re

def extract_basename(name):
    """
    Extracts a robust basename for matching between combined data 
    and IPSAE summaries.
    """
    if pd.isna(name): return ""
    # Get basename if it's a path
    name = os.path.basename(str(name))
    # Remove extensions
    for ext in ['.pdb', '.txt', '.csv']:
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
            
    if name.endswith('_10_10'):
        name = name[:-6]
    
    # Remove AlphaFold specific suffixes
    name = re.sub(r'(_model_\d+|_rank_\d+|_seed_\d+|_unrelaxed|_relaxed)$', '', name)
    
    # Special handle for standard BB10-X models (e.g., BB10-1_53_3_relaxed -> BB10-1_53_3)
    parts = name.split('_')
    if len(parts) >= 3 and parts[0].startswith('BB10-') and len(parts[0]) <= 7:
        # Check if 2nd and 3rd parts are likely model identifiers
        if parts[1].isdigit() and parts[2].isdigit():
             return f"{parts[0]}_{parts[1]}_{parts[2]}"
    
    return name

def normalize_plddt(df):
    """
    Normalizes pLDDT columns to 0-1 range if they appear to be 0-100.
    Only processes numeric columns to avoid errors with string-encoded lists.
    """
    plddt_cols = [c for c in df.columns if 'pLDDT' in c or 'plddt' in c.lower()]
    for col in plddt_cols:
        # Only process if column is numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].max() > 1.0:
                df[col] = df[col] / 100.0
    return df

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
    plt.rc('axes', edgecolor='black')  # Black borders
    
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
    mpl.rcParams['xtick.color'] = 'black'  # Black tick marks
    mpl.rcParams['ytick.color'] = 'black'  # Black tick marks
    
    # Tick direction: 'in', 'out', or 'inout'
    mpl.rcParams['xtick.direction'] = 'in'
    mpl.rcParams['ytick.direction'] = 'in'
    
    # Show ticks on all sides for complete box
    mpl.rcParams['xtick.top'] = False
    mpl.rcParams['xtick.bottom'] = True
    mpl.rcParams['ytick.left'] = True
    mpl.rcParams['ytick.right'] = False
    
    # Axis label padding - creates space between labels and axes
    mpl.rcParams['axes.labelpad'] = labelpad

# Bootstrap configuration
N_BOOTSTRAP = 1000
CONFIDENCE_LEVEL = 0.68  # For ~1 standard deviation

# Image and circle configuration
CIRCLE_RADIUS = 8.0
CIRCLE_COLOR = 'red'
CIRCLE_LINEWIDTH = 2
CIRCLE_LINESTYLE = '--'
CIRCLE_ALPHA = 0.7
SHOW_CIRCLE = True
OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_XY_transparent.png'
IMAGE_ALPHA = 0.7
IMAGE_EXTENT = [-20.51, 24.70, -43.47, 5.85]
SHOW_OVERLAY = True

# Data file paths
data_paths = {
    'BB10': [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv"
    ],
    'BB10f': [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv"
    ],
    'BB10f2': [
        "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
    ]
}

# Optional: Separate CSV for ipSAE summary plots (Plot e)
# Set to None to use the main combined data
# SUMMARY_IPSAE_CSV = {
#     'BB10f': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/ipsae_10_10_output.csv',
#     'BB10f2': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/ipsae_10_10_output.csv'
# }

SUMMARY_IPSAE_CSV = {
    'BB10-1': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-1/ipsae_output.csv',
    'BB10-2': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-2/ipsae_output.csv',
    'BB10-3': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-3/ipsae_output.csv',
    'BB10-4': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-4/ipsae_output.csv',
    'BB10-5': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-5/ipsae_output.csv',
    'BB10f': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/ipsae_10_10_output_191.csv',
    'BB10f2': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/ipsae_10_10_output_192_16436.csv'
}

CUSTOM_MARKERS = ['s', 'o', 'P', '^', 'v', 'D', '*']

def classify_row(row, ipsae_thresh, iptm_thresh, plddt_thresh):
    """Classifies a row into one of 8 categories based on thresholds."""
    try:
        # Detect columns dynamically - prioritizing d0dom
        ipsae_col = next((c for c in ['ipSAE_d0dom', 'ipSAE_d0chn', 'Best_ipSAE_d0chn'] if c in row), None)
        iptm_col = next((c for c in ['ipTM_af', 'iPTM', 'ipTM_AF2'] if c in row), None)
        plddt_col = next((c for c in ['Mean_pLDDT_B', 'Mean_pLDDT_A', 'pLDDT'] if c in row), None)

        ipsae = float(row.get(ipsae_col, -1)) if ipsae_col else -1
        iptm = float(row.get(iptm_col, -1)) if iptm_col else -1
        plddt = float(row.get(plddt_col, -1)) if plddt_col else -1
    except (ValueError, TypeError):
        return "ERROR"

    high_ipsae = ipsae >= ipsae_thresh
    high_iptm = iptm >= iptm_thresh
    high_plddt = plddt >= plddt_thresh
    
    if high_ipsae and high_iptm:
        return "SUCCESS" if high_plddt else "INDUCED FIT"
    elif high_ipsae and not high_iptm: 
        return "GEOMETRIC LEAD" if high_plddt else "DOCKING NOISE"
    elif not high_ipsae and high_iptm: 
        return "MISFIT" if high_plddt else "GLOBAL ARTIFACT"
    else: 
        return "STIFF FLOATER" if high_plddt else "FAILURE"

def plot_final_binder_assessment(df, output_path, ipsae_d0dom_thresh, iptm_thresh, plddt_thresh, title):
    """
    Generates assessment plots using original column names.
    """
    # Detect best columns for this DataFrame
    ipsae_col = next((c for c in ['ipSAE_d0dom', 'ipSAE_d0chn', 'Best_ipSAE_d0chn'] if c in df.columns), 'ipSAE_d0dom')
    iptm_col = next((c for c in ['ipTM_af', 'iPTM', 'ipTM_AF2'] if c in df.columns), 'ipTM_AF2')
    plddt_col = next((c for c in ['Mean_pLDDT_B', 'Mean_pLDDT_A', 'pLDDT'] if c in df.columns), 'pLDDT')

    plt.figure(figsize=(12, 9))
    norm = mcolors.TwoSlopeNorm(vmin=0.4, vcenter=0.7, vmax=1.0)
    cmap = 'jet'
    
    group_col = next((col for col in ['dataset', 'Dataset', 'Method'] if col in df.columns), None)

    if group_col:
        groups = df[group_col].unique()
        for i, group in enumerate(groups):
            subset = df[df[group_col] == group]
            marker = CUSTOM_MARKERS[i % len(CUSTOM_MARKERS)]
            sc = plt.scatter(subset[ipsae_col], subset[iptm_col], 
                             c=subset[plddt_col], 
                             cmap=cmap, norm=norm, alpha=0.6, s=60, 
                             edgecolor='black', linewidth=0.5,
                             marker=marker, label=group)
        
        legend_elements = [Line2D([0], [0], marker=CUSTOM_MARKERS[i % len(CUSTOM_MARKERS)], 
                                  color='w', label=group, markerfacecolor='none', 
                                  markeredgecolor='black', markersize=8)
                           for i, group in enumerate(groups)]
        plt.legend(handles=legend_elements, title="Dataset", loc='upper left')
    else:
        sc = plt.scatter(df[ipsae_col], df[iptm_col], c=df[plddt_col], 
                         cmap=cmap, norm=norm, alpha=0.6, s=40, edgecolor='grey')

    plt.colorbar(sc).set_label(f'{plddt_col}', fontsize=12)
    plt.axvline(x=ipsae_d0dom_thresh, color='red', linestyle='--')
    plt.axhline(y=iptm_thresh, color='red', linestyle='--')
    
    plt.text(0.6, 0.63, "SUCCESS", fontsize=12, fontweight='bold', color='darkgreen', bbox=dict(facecolor='white', alpha=0.9, edgecolor='green'))
    plt.text(0.15, 0.62, "MISFIT", fontsize=12, color='blue', fontweight='bold', bbox=dict(facecolor='white', alpha=0.9, edgecolor='blue'))
    plt.text(0.15, 0.3, "FAILURE", fontsize=12, color='red', fontweight='bold', bbox=dict(facecolor='white', alpha=0.9, edgecolor='red'))
    
    plt.xlabel(f'{ipsae_col}', fontsize=12)
    plt.ylabel(f'{iptm_col}', fontsize=12)
    plt.title(title)
    plt.savefig(output_path, dpi=300)
    plt.close()

    # Second Plot: pLDDT vs ipSAE
    output_path_2 = output_path.replace('.svg', '').replace('.png', '') + "_plddt_vs_ipsae.png"
    plt.figure(figsize=(12, 9))
    norm_iptm = mcolors.TwoSlopeNorm(vmin=0.2, vcenter=iptm_thresh, vmax=0.8)
    
    if group_col:
        for i, group in enumerate(groups):
            subset = df[df[group_col] == group]
            marker = CUSTOM_MARKERS[i % len(CUSTOM_MARKERS)]
            plt.scatter(subset[ipsae_col], subset[plddt_col], c=subset[iptm_col], 
                        cmap=cmap, norm=norm_iptm, alpha=0.6, s=60, marker=marker)
        plt.legend(handles=legend_elements, title="Dataset", loc='upper left')
    else:
        plt.scatter(df[ipsae_col], df[plddt_col], c=df[iptm_col], cmap=cmap, norm=norm_iptm, alpha=0.6)

    plt.colorbar(plt.gca().collections[0]).set_label(f'{iptm_col}', fontsize=12)
    plt.axvline(x=ipsae_d0dom_thresh, color='red', linestyle='--')
    plt.axhline(y=plddt_thresh, color='red', linestyle='--')
    plt.xlabel(f'{ipsae_col}', fontsize=12)
    plt.ylabel(f'{plddt_col}', fontsize=12)
    plt.title(f"{title} (Colored by {iptm_col})")
    plt.savefig(output_path_2, dpi=300)
    plt.close()

def bootstrap_percentage(data, threshold=0.75, n_bootstrap=N_BOOTSTRAP, confidence_level=CONFIDENCE_LEVEL):
    """Calculate bootstrap confidence interval for percentage above threshold."""
    if len(data) == 0:
        return 0, 0
    
    # Original percentage
    original_percentage = (np.array(data) >= threshold).sum() / len(data) * 100
    
    # Bootstrap sampling
    bootstrap_percentages = []
    data_array = np.array(data)
    
    np.random.seed(42)  # For reproducibility
    for _ in range(n_bootstrap):
        # Resample with replacement
        bootstrap_sample = np.random.choice(data_array, size=len(data_array), replace=True)
        bootstrap_percentage = (bootstrap_sample >= threshold).sum() / len(bootstrap_sample) * 100
        bootstrap_percentages.append(bootstrap_percentage)
    
    bootstrap_percentages = np.array(bootstrap_percentages)
    bootstrap_std = np.std(bootstrap_percentages, ddof=1)
    
    print(f"Bootstrap results: {original_percentage:.1f}% ± {bootstrap_std:.1f}%")
    
    return original_percentage, bootstrap_std

def calculate_distance(row, wt_coords):
    """Calculate 3D Euclidean distance from wild type coordinates"""
    dx = row['ave_x'] - wt_coords[0]
    dy = row['ave_y'] - wt_coords[1]
    dz = row['ave_z'] - wt_coords[2]
    return np.sqrt(dx**2 + dy**2 + dz**2)

def bootstrap_spatial_percentage(data, wt_coords, distance_cutoff=8.0, n_bootstrap=N_BOOTSTRAP, confidence_level=CONFIDENCE_LEVEL):
    """Calculate bootstrap confidence interval for percentage within distance cutoff."""
    if len(data) == 0:
        return 0, 0
    
    # Calculate distances
    distances = data.apply(lambda row: calculate_distance(row, wt_coords), axis=1)
    
    # Original percentage
    original_percentage = (distances <= distance_cutoff).sum() / len(distances) * 100
    
    # Bootstrap sampling
    bootstrap_percentages = []
    
    np.random.seed(42)  # For reproducibility
    for _ in range(n_bootstrap):
        # Resample with replacement
        bootstrap_indices = np.random.choice(len(data), size=len(data), replace=True)
        bootstrap_data = data.iloc[bootstrap_indices]
        bootstrap_distances = bootstrap_data.apply(lambda row: calculate_distance(row, wt_coords), axis=1)
        bootstrap_percentage = (bootstrap_distances <= distance_cutoff).sum() / len(bootstrap_distances) * 100
        bootstrap_percentages.append(bootstrap_percentage)
    
    bootstrap_percentages = np.array(bootstrap_percentages)
    bootstrap_std = np.std(bootstrap_percentages, ddof=1)
    
    print(f"Spatial bootstrap results: {original_percentage:.1f}% ± {bootstrap_std:.1f}% within {distance_cutoff}Å")
    
    return original_percentage, bootstrap_std

def permutation_bootstrap_percentage(datasets_dict, threshold=0.75, n_bootstrap=2000, random_seed=42):
    """
    Permutation bootstrap to test if dataset variation is due to random sampling.
    Returns p-value testing if observed variation exceeds random sampling variation.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Calculate observed statistics for each dataset
    observed_percentages = []
    all_data_points = []
    dataset_sizes = []
    
    for dataset_name, dataset_data in datasets_dict.items():
        plddt_values = dataset_data['pLDDT'].dropna().values
        if len(plddt_values) > 0:
            percentage = (plddt_values >= threshold).sum() / len(plddt_values) * 100
            observed_percentages.append(percentage)
            all_data_points.extend(plddt_values)
            dataset_sizes.append(len(plddt_values))
    
    if len(observed_percentages) < 2:
        return {
            'observed_mean': observed_percentages[0] if observed_percentages else 0,
            'observed_std': 0,
            'p_value_std': 1.0,
            'significant': False
        }
    
    observed_percentages = np.array(observed_percentages)
    all_data_points = np.array(all_data_points)
    observed_mean = np.mean(observed_percentages)
    observed_std = np.std(observed_percentages, ddof=1)
    
    # Permutation bootstrap
    bootstrap_stds = []
    
    for i in range(n_bootstrap):
        shuffled_data = np.random.permutation(all_data_points)
        bootstrap_percentages = []
        start_idx = 0
        
        for size in dataset_sizes:
            end_idx = start_idx + size
            if end_idx <= len(shuffled_data):
                group_data = shuffled_data[start_idx:end_idx]
                group_percentage = (group_data >= threshold).sum() / len(group_data) * 100
                bootstrap_percentages.append(group_percentage)
            start_idx = end_idx
        
        if len(bootstrap_percentages) == len(dataset_sizes):
            bootstrap_stds.append(np.std(bootstrap_percentages, ddof=1))
    
    bootstrap_stds = np.array(bootstrap_stds)
    p_value_std = (bootstrap_stds >= observed_std).sum() / len(bootstrap_stds) if len(bootstrap_stds) > 0 else 1.0
    
    return {
        'observed_mean': observed_mean,
        'observed_std': observed_std,
        'bootstrap_std_mean': np.mean(bootstrap_stds) if len(bootstrap_stds) > 0 else 0,
        'p_value_std': p_value_std,
        'significant': p_value_std < 0.05
    }

def draw_reference_circle(ax, center_x, center_y, radius, color=CIRCLE_COLOR, 
                         linewidth=CIRCLE_LINEWIDTH, linestyle=CIRCLE_LINESTYLE, 
                         alpha=CIRCLE_ALPHA):
    """Draw a circle around the reference point."""
    if not SHOW_CIRCLE:
        return None
        
    circle = plt.Circle((center_x, center_y), radius, 
                       fill=False, color=color, linewidth=linewidth, 
                       linestyle=linestyle, alpha=alpha,
                       label=f'Reference Circle (r={radius}Å)')
    ax.add_patch(circle)
    return circle

def load_and_combine_data(data_dict):
    """Load and combine data from all datasets"""
    all_data = []
    dataset_labels = []
    
    for dataset_name, file_paths in data_dict.items():
        dataset_data = []
        for file_path in file_paths:
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    df = normalize_plddt(df)
                    df['dataset'] = dataset_name
                    df['subdataset'] = os.path.basename(file_path)
                    dataset_data.append(df)
                    print(f"Loaded {len(df)} rows from {os.path.basename(file_path)}")
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        if dataset_data:
            combined_dataset = pd.concat(dataset_data, ignore_index=True)
            all_data.append(combined_dataset)
            dataset_labels.extend([dataset_name] * len(combined_dataset))
            print(f"Total {dataset_name}: {len(combined_dataset)} rows")
    
    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        print(f"Combined total: {len(final_df)} rows")
        return final_df
    else:
        print("No data could be loaded!")
        return None

def calculate_statistics_by_dataset(df, threshold=0.75):
    """Calculate pLDDT statistics by dataset using bootstrap for error bars and p-values"""
    stats = {}
    datasets = df['dataset'].unique()
    
    # Prepare data for permutation test
    datasets_dict = {}
    for dataset in datasets:
        dataset_data = df[df['dataset'] == dataset][['pLDDT']].dropna()
        if len(dataset_data) > 0:
            datasets_dict[dataset] = dataset_data
    
    # Calculate p-values for each dataset (comparing its replicates if available)
    p_values = {}
    for dataset in datasets:
        # For BB10 with multiple subdatasets, calculate p-value
        if dataset == 'BB10':
            bb10_data = df[df['dataset'] == 'BB10']
            subdatasets = bb10_data['subdataset'].unique()
            
            if len(subdatasets) > 1:
                subdatasets_dict = {}
                for subdataset in subdatasets:
                    sub_data = bb10_data[bb10_data['subdataset'] == subdataset][['pLDDT']].dropna()
                    if len(sub_data) > 0:
                        subdatasets_dict[subdataset] = sub_data
                
                if len(subdatasets_dict) > 1:
                    perm_result = permutation_bootstrap_percentage(subdatasets_dict, threshold)
                    p_values[dataset] = perm_result['p_value_std']
                    print(f"{dataset} permutation test: p={perm_result['p_value_std']:.4f}")
                else:
                    p_values[dataset] = 1.0
            else:
                p_values[dataset] = 1.0
        else:
            # For single datasets (BB10f, BB10f2), no p-value
            p_values[dataset] = 1.0
    
    # Calculate bootstrap statistics
    for dataset in datasets:
        dataset_data = df[df['dataset'] == dataset]['pLDDT'].dropna()
        
        if len(dataset_data) > 0:
            print(f"\nCalculating bootstrap confidence interval for {dataset}:")
            
            percentage, error_bar = bootstrap_percentage(dataset_data, threshold)
            
            stats[dataset] = {
                'percentage': percentage,
                'std_error': error_bar,
                'count': len(dataset_data),
                'method': 'bootstrap',
                'p_value': p_values.get(dataset, 1.0)
            }
    
    return stats

def calculate_spatial_statistics_by_dataset(df, wt_coords, distance_cutoff=8.0):
    """Calculate spatial statistics by dataset using bootstrap for error bars"""
    spatial_stats = {}
    datasets = df['dataset'].unique()
    
    for dataset in datasets:
        dataset_data = df[(df['dataset'] == dataset) & (df['Name'] != 'mBG17')].copy()
        
        if len(dataset_data) > 0:
            print(f"\nCalculating spatial bootstrap for {dataset}:")
            
            # Use bootstrap for spatial analysis
            percentage, error_bar = bootstrap_spatial_percentage(
                dataset_data[['ave_x', 'ave_y', 'ave_z']], wt_coords, distance_cutoff
            )
            
            spatial_stats[dataset] = {
                'percentage': percentage,
                'std_error': error_bar,
                'count': len(dataset_data),
                'method': 'bootstrap'
            }
    
    return spatial_stats

def calculate_mean_distribution_bb10(df, use_sem=True):
    """Calculate mean distribution with SEM or std for BB10 across subdatasets"""
    bb10_data = df[df['dataset'] == 'BB10']
    subdatasets = bb10_data['subdataset'].unique()
    
    # Define bins for histogram
    bins = np.linspace(0, 1, 51)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    # Store histograms for each subdataset
    subdataset_hists = []
    
    for subdataset in subdatasets:
        subdataset_data = bb10_data[bb10_data['subdataset'] == subdataset]['pLDDT'].dropna()
        if len(subdataset_data) > 0:
            hist, _ = np.histogram(subdataset_data, bins=bins)
            subdataset_hists.append(hist)
    
    if subdataset_hists:
        subdataset_hists = np.array(subdataset_hists)
        
        # Calculate mean and std across subdatasets for each bin
        mean_hist = np.mean(subdataset_hists, axis=0)
        std_hist = np.std(subdataset_hists, axis=0, ddof=1)
        
        # Convert to SEM if requested
        if use_sem and len(subdataset_hists) > 1:
            std_hist = std_hist / np.sqrt(len(subdataset_hists))
        
        return bin_centers, mean_hist, std_hist
    else:
        return None, None, None
    
    
def permutation_p_between_two(df, dataset_a, dataset_b, threshold=0.75, n_perm=5000, seed=42, plddt_col="pLDDT"):
    """
    Two-sided permutation test on difference in proportions >= threshold
    between dataset_a and dataset_b. Returns p-value and observed difference.
    """
    rng = np.random.default_rng(seed)

    a = df[df['dataset'] == dataset_a][plddt_col].dropna().values
    b = df[df['dataset'] == dataset_b][plddt_col].dropna().values
    if a.size == 0 or b.size == 0:
        return np.nan, np.nan

    a_bin = (a >= threshold).astype(int)
    b_bin = (b >= threshold).astype(int)

    p_a = a_bin.mean()
    p_b = b_bin.mean()
    obs_diff = p_a - p_b

    pooled = np.concatenate([a_bin, b_bin])
    n_a = a_bin.size
    n_b = b_bin.size

    diffs = []
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diffs.append(perm[:n_a].mean() - perm[n_a:].mean())
    diffs = np.asarray(diffs)

    p_val = (np.abs(diffs) >= np.abs(obs_diff)).mean()
    return p_val, obs_diff

def create_plots(df, output_dir="plots", ipsae_df=None):
    """Create all required plots with consistent styling"""
    os.makedirs(output_dir, exist_ok=True)
    
    # --- helpers ---
    def p_to_stars(p):
        if p < 0.001: return "***"
        if p < 0.01:  return "**"
        if p < 0.05:  return "*"
        return "ns"
    
    def add_sig_bracket(ax, x1, x2, y, h, text, lw=2):
        """Draw a significance bracket from x1 to x2 at height y with text above"""
        ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], linewidth=lw, color="black", clip_on=False)
        ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom")
    
    # --- figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
                    
    # A(1,1): pLDDT distribution by dataset (density=True), with BB10 combined
    datasets_order = ['BB10', 'BB10f', 'BB10f2']
    colors = ['green', 'dodgerblue', 'lightcoral']
    color_map = dict(zip(datasets_order, colors))

    # --- BB10 combined histogram (no SEM) ---
    if 'BB10' in df['dataset'].values:
        bb10_all = df[df['dataset'] == 'BB10']['pLDDT'].dropna().values
        if bb10_all.size > 0:
            ax1.hist(
                bb10_all, bins=50, range=(0, 1), density=True,
                alpha=0.6, color=color_map['BB10'], edgecolor='black',
                label='BB10', zorder=2
            )

    # Then plot the others as density histograms
    for dataset in ['BB10f', 'BB10f2']:
        if dataset in df['dataset'].values:
            dataset_data = df[df['dataset'] == dataset]['pLDDT'].dropna().values
            if dataset_data.size > 0:
                ax1.hist(
                    dataset_data, bins=50, range=(0, 1), density=True,
                    alpha=0.6, color=color_map[dataset], edgecolor='black',
                    label=dataset, zorder=2
                )

    ax1.set_xlabel('AF2 pLDDT (0-1 scale)')
    ax1.set_ylabel('Density')
    ax1.set_xlim([0.2, 1])
    ax1.set_title('pLDDT Distribution by Dataset')

    # Force legend order (updated labels)
    handles, labels = ax1.get_legend_handles_labels()
    label_order = ['BB10', 'BB10f', 'BB10f2']
    order_map = {label: i for i, label in enumerate(label_order)}
    sorted_pairs = sorted(zip(handles, labels), key=lambda x: order_map.get(x[1], 999))
    if sorted_pairs:
        handles_sorted, labels_sorted = zip(*sorted_pairs)
        ax1.legend(handles_sorted, labels_sorted)
    else:
        ax1.legend()
    
    # A(1,2): Bar plot with bootstrap error bars + per-bar mean±std labels
    stats = calculate_statistics_by_dataset(df, threshold=0.75)

    datasets_ordered = [ds for ds in datasets_order if ds in stats.keys()]
    percentages = [stats[ds]['percentage'] for ds in datasets_ordered]
    errors      = [stats[ds]['std_error'] for ds in datasets_ordered]

    bars = ax2.bar(
        datasets_ordered, percentages, yerr=errors, capsize=8,
        error_kw={'elinewidth': 2, 'capthick': 2},
        color=colors[:len(datasets_ordered)], alpha=0.7
    )

    ax2.set_ylabel('Percentage of Data [%]')
    ax2.set_title('Percentage of Data with pLDDT ≥ 0.75')

    # --- helpers ---
    def p_to_stars(p):
        if p < 0.001: return "***"
        if p < 0.01:  return "**"
        if p < 0.05:  return "*"
        return "ns"

    def add_sig_bracket(ax, x1, x2, y, h, text, lw=2, fontsize=20):
        ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], linewidth=lw, color="black", clip_on=False)
        ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom", fontsize=fontsize)

    # Build headroom
    tops = [b.get_height() for b in bars]
    tops_with_err = [t + e for t, e in zip(tops, errors)]
    base_y = max(tops_with_err) if tops_with_err else 0

    # Per-bar mean±std labels (no per-bar p-values)
    for bar, pct, std in zip(bars, percentages, errors):
        label_y = bar.get_height() + std + max(base_y * 0.04, 0.6)
        ax2.text(
            bar.get_x() + bar.get_width()/2., label_y,
            f'{pct:.1f}±{std:.1f}%', ha='center', va='bottom', fontsize=20
        )

    # Provisional ylim
    ax2.set_ylim(0, base_y * 1.25 if base_y > 0 else 1)

    # OPTIONAL: baseline (first bar) vs others bracket stars only (no p-text)
    if len(bars) >= 2:
        h = max(base_y * 0.03, 0.6) *0     # bracket height
        step = max(base_y * 0.14, 1.2)  # vertical spacing
        x_positions = [bar.get_x() + bar.get_width() / 2.0 for bar in bars]

        # start above the highest per-bar label
        start_level = max(
            [b.get_height() + e + max(base_y * 0.04, 0.6) for b, e in zip(bars, errors)]
        ) + step * 0.3
        current_level = start_level

        # Draw baseline-vs-others stars (comment out this loop if you don't want baseline comparisons)
        for i in range(1, len(bars)):
            y_pair = max(tops_with_err[0], tops_with_err[i])
            y = max(y_pair + step * 0.2, current_level)
            # if you have per-dataset p-values vs baseline in stats, you can map to stars; else use "ns"
            stars = "ns"
            add_sig_bracket(ax2, x_positions[0], x_positions[i], y, h, stars)
            current_level = y + step

        # --- Dedicated pairwise test: BB10f vs BB10f2 ---
        if 'BB10f' in datasets_ordered and 'BB10f2' in datasets_ordered:
            idx_f  = datasets_ordered.index('BB10f')
            idx_f2 = datasets_ordered.index('BB10f2')

            p_pair, diff_pair = permutation_p_between_two(df, 'BB10f', 'BB10f2', threshold=0.75, n_perm=5000, seed=42)
            stars_pair = p_to_stars(p_pair) if not np.isnan(p_pair) else "ns"

            # place bracket above both bars (ensure it clears prior brackets)
            y_pairmax = max(tops_with_err[idx_f], tops_with_err[idx_f2])
            y = max(y_pairmax + step * 0.2, current_level)
            # show stars and numeric p-value together
            label_txt = f'{stars_pair} (p<0.001)' if p_pair < 0.001 else f'{stars_pair} (p={p_pair:.3f})'
            add_sig_bracket(ax2, x_positions[idx_f], x_positions[idx_f2], y, h, label_txt)
            current_level = y + step

        # Final ylim to include all brackets
        ax2.set_ylim(0, current_level + step * 0.8)


    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plot_a_plddt_analysis.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def create_ipsae_plddt_analysis_plot(df, ipsae_df, output_dir):
    """
    Creates a copy of Plot A but uses pLDDT from IPSAE summary for BB10 data.
    """
    if ipsae_df is None:
        print("Skipping IPSAE-based Plot A: ipsae_df is None")
        return
        
    print("Generating IPSAE-based pLDDT analysis plot (Plot A copy)...")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Build IPSAE lookup map
    ipsae_lookup = {}
    for _, row in ipsae_df.iterrows():
        # InputFile is the standard column in IPSAE summary
        name = row.get('InputFile') or row.get('Input') or row.get('Model')
        if pd.notna(name):
            bn = extract_basename(name)
            # Use Mean_pLDDT_B as the peptide pLDDT
            val = row.get('Mean_pLDDT_B', row.get('pLDDT'))
            if pd.notna(val):
                ipsae_lookup[bn] = val
                
    # 2. Enrich main dataframe
    plot_df = df.copy()
    
    def get_effective_plddt(row):
        # We only use IPSAE pLDDT for BB10 dataset as requested
        if row['dataset'] == 'BB10':
            # combined data has 'Name' for the model
            name = row.get('Name') or row.get('subdataset')
            bn = extract_basename(name)
            if bn in ipsae_lookup:
                return ipsae_lookup[bn]
        return row['pLDDT']
        
    plot_df['pLDDT_effective'] = plot_df.apply(get_effective_plddt, axis=1)
    
    # 3. Create plot (replicate Plot A logic)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    datasets_order = ['BB10', 'BB10f', 'BB10f2']
    colors = ['green', 'dodgerblue', 'lightcoral']
    color_map = dict(zip(datasets_order, colors))

    # Density Histograms
    for dataset in datasets_order:
        if dataset in plot_df['dataset'].values:
            dataset_data = plot_df[plot_df['dataset'] == dataset]['pLDDT_effective'].dropna().values
            if dataset_data.size > 0:
                ax1.hist(
                    dataset_data, bins=50, range=(0, 1), density=True,
                    alpha=0.6, color=color_map[dataset], edgecolor='black',
                    label=dataset, zorder=2
                )

    ax1.set_xlabel('AF2 pLDDT (IPSAE-enriched for BB10)')
    ax1.set_ylabel('Density')
    ax1.set_xlim([0.2, 1])
    ax1.set_title('pLDDT Distribution (BB10 = IPSAE Mean_B)')
    ax1.legend()
    
    # Bar Chart (% >= 0.75)
    # We need a custom stats calculation for this enriched data
    stats = {}
    for dataset in datasets_order:
        if dataset in plot_df['dataset'].values:
            data = plot_df[plot_df['dataset'] == dataset]['pLDDT_effective'].dropna().values
            if data.size > 0:
                perc = (data >= 0.75).mean() * 100
                # Approximation of error for the enriched plot
                err = np.sqrt(perc * (100 - perc) / len(data)) if len(data) > 0 else 0
                stats[dataset] = {'percentage': perc, 'std_error': err}
    
    datasets_ordered = [ds for ds in datasets_order if ds in stats]
    percentages = [stats[ds]['percentage'] for ds in datasets_ordered]
    errors      = [stats[ds]['std_error'] for ds in datasets_ordered]

    bars = ax2.bar(
        datasets_ordered, percentages, yerr=errors, capsize=8,
        color=colors[:len(datasets_ordered)], alpha=0.7
    )
    ax2.set_ylabel('Percentage of Data [%]')
    ax2.set_title('Percentage of Data with pLDDT ≥ 0.75\n(BB10 using IPSAE values)')

    # --- Significance Brackets (replicated from create_plots) ---
    def p_to_stars(p):
        if p < 0.001: return "***"
        if p < 0.01:  return "**"
        if p < 0.05:  return "*"
        return "ns"

    def add_sig_bracket(ax, x1, x2, y, h, text, lw=2, fontsize=20):
        ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], linewidth=lw, color="black", clip_on=False)
        ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom", fontsize=fontsize)

    tops = [b.get_height() for b in bars]
    tops_with_err = [t + e for t, e in zip(tops, errors)]
    base_y = max(tops_with_err) if tops_with_err else 0

    for bar, pct, std in zip(bars, percentages, errors):
        label_y = bar.get_height() + std + max(base_y * 0.04, 0.6)
        ax2.text(
            bar.get_x() + bar.get_width()/2., label_y,
            f'{pct:.1f}±{std:.1f}%', ha='center', va='bottom', fontsize=20
        )

    if len(bars) >= 2:
        h = 0
        step = max(base_y * 0.14, 1.2)
        x_positions = [bar.get_x() + bar.get_width() / 2.0 for bar in bars]
        start_level = max([t for t in tops_with_err]) + step * 0.5
        current_level = start_level

        # Baseline vs Others
        for i in range(1, len(bars)):
            y_pair = max(tops_with_err[0], tops_with_err[i])
            y = max(y_pair + step * 0.2, current_level)
            add_sig_bracket(ax2, x_positions[0], x_positions[i], y, h, "ns")
            current_level = y + step

        # BB10f vs BB10f2
        if 'BB10f' in datasets_ordered and 'BB10f2' in datasets_ordered:
            idx_f  = datasets_ordered.index('BB10f')
            idx_f2 = datasets_ordered.index('BB10f2')
            
            p_pair, _ = permutation_p_between_two(plot_df, 'BB10f', 'BB10f2', 
                                                 threshold=0.75, n_perm=5000, 
                                                 plddt_col='pLDDT_effective')
            stars_pair = p_to_stars(p_pair) if not np.isnan(p_pair) else "ns"
            y_pairmax = max(tops_with_err[idx_f], tops_with_err[idx_f2])
            y = max(y_pairmax + step * 0.2, current_level)
            label_txt = f'{stars_pair} (p<0.001)' if p_pair < 0.001 else f'{stars_pair} (p={p_pair:.3f})'
            add_sig_bracket(ax2, x_positions[idx_f], x_positions[idx_f2], y, h, label_txt)
            current_level = y + step
            
        ax2.set_ylim(0, current_level + step * 0.8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plot_a_ipsae_plddt_analysis_copy.svg'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
# Plot b: Spatial plots with overlay image and reference circle
    fig = plt.figure(figsize=(20, 8))
    
    # Create subplot layout with space for colorbar on the right
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.3)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cbar_ax = fig.add_subplot(gs[0, 2])
    
    # Filter data for spatial plots
    spatial_data = df[['ave_x', 'ave_y', 'ave_z', 'pLDDT']].dropna()
    
    # Find reference point
    ref_data = df[df['Name'] == 'mBG17']
    if not ref_data.empty:
        ave_x_ref = ref_data['ave_x'].iloc[0]
        ave_y_ref = ref_data['ave_y'].iloc[0]
        ave_z_ref = ref_data['ave_z'].iloc[0]
        wt_coords = (ave_x_ref, ave_y_ref, ave_z_ref)
    else:
        ave_x_ref = ave_y_ref = ave_z_ref = 0.0
        wt_coords = (0.0, 0.0, 0.0)
        print("Warning: mBG17 reference not found, using default coordinates (0,0,0)")
    
    # Calculate spatial statistics with bootstrap
    # spatial_stats = calculate_spatial_statistics_by_dataset(df, wt_coords, CIRCLE_RADIUS)
    spatial_stats = None
    
    # Load overlay image
    overlay_img = None
    if SHOW_OVERLAY and os.path.exists(OVERLAY_IMAGE_PATH):
        try:
            overlay_img = Image.open(OVERLAY_IMAGE_PATH)
            print(f"Loaded overlay image: {OVERLAY_IMAGE_PATH}")
        except Exception as e:
            print(f"Error loading overlay image: {e}")
    
    # Plot b(1,1): pLDDT >= 0.75 (SORT BY pLDDT ASCENDING so higher values plot on top)
    high_quality = spatial_data[spatial_data['pLDDT'] >= 0.75].copy()
    high_quality = high_quality.sort_values('pLDDT', ascending=True)  # Lower values first, higher on top
    
    if not high_quality.empty:
        scatter1 = ax1.scatter(high_quality['ave_x'], high_quality['ave_y'], 
                              c=high_quality['pLDDT'], cmap='jet', 
                              s=60, alpha=0.7, edgecolors='black', linewidths=0.5,
                              vmin=0, vmax=1)
    
    # Plot b(1,2): pLDDT < 0.75 (SORT BY pLDDT ASCENDING so higher values plot on top)
    low_quality = spatial_data[spatial_data['pLDDT'] < 0.75].copy()
    low_quality = low_quality.sort_values('pLDDT', ascending=True)  # Lower values first, higher on top
    
    if not low_quality.empty:
        scatter2 = ax2.scatter(low_quality['ave_x'], low_quality['ave_y'], 
                              c=low_quality['pLDDT'], cmap='jet',
                              s=60, alpha=0.7, edgecolors='black', linewidths=0.5,
                              vmin=0, vmax=1)
    
    # Add overlay image and reference elements to both subplots
    for ax in [ax1, ax2]:
        # Add overlay image if available
        if overlay_img is not None:
            ax.imshow(overlay_img, 
                     extent=IMAGE_EXTENT,
                     alpha=IMAGE_ALPHA, 
                     aspect='auto',
                     zorder=15)
        
        # Draw reference circle
        if SHOW_CIRCLE:
            draw_reference_circle(ax, ave_x_ref, ave_y_ref, CIRCLE_RADIUS)
        
        # Plot reference point
        ax.scatter(ave_x_ref, ave_y_ref,
                  marker='*',
                  s=600,
                  color='magenta',
                  edgecolors='black',
                  linewidths=1.5,
                  label='mBG17 Reference',
                  zorder=20)
        
        # Set common properties
        ax.set_xlabel('Ave. X Coordinates')
        ax.set_ylabel('Ave. Y Coordinates')
        ax.set_xlim(-10, 30)
        ax.set_ylim(-30, 10)
        ax.legend(loc='lower right')
    
    # Add spatial statistics text with bootstrap std
    if spatial_stats:
        stats_text = "Within 8Å of WT (Bootstrap ±std):\n"
        for dataset in datasets_order:
            if dataset in spatial_stats:
                pct = spatial_stats[dataset]['percentage']
                std = spatial_stats[dataset]['std_error']
                stats_text += f"{dataset}: {pct:.1f}±{std:.1f}%\n"
        
        # Add text box to one of the subplots
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', 
                facecolor='white', alpha=0.8))
    
    # Add colorbar on the right side
    scatter_for_cbar = scatter2 if not low_quality.empty else scatter1
    cbar = plt.colorbar(scatter_for_cbar, cax=cbar_ax)
    cbar.set_label('AF2 pLDDT')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plot_b_spatial_analysis.svg'), dpi=300, bbox_inches='tight')
    plt.show()
    
# Plot e: ipSAE / ipTM / pDockQ2 vs pLDDT + ipSAE vs ipTM (2×3 grid)
    # Use separate ipSAE dataframe if provided, otherwise use the main df
    plot_df = ipsae_df.copy() if ipsae_df is not None else df
    
    # Filter for B -> A asym rows if interaction columns exist (typical for Chai/Separate CSVs)
    if ipsae_df is not None and {'Type', 'Chn1', 'Chn2'}.issubset(plot_df.columns):
        initial_len = len(plot_df)
        plot_df = plot_df[(plot_df['Type'] == 'asym') & (plot_df['Chn1'] == 'B') & (plot_df['Chn2'] == 'A')].copy()
        print(f"Filtered ipSAE data for B->A asym rows: {initial_len} -> {len(plot_df)}")

    # Detect best columns for this DataFrame
    ipsae_col = next((c for c in ['ipSAE_d0dom', 'ipSAE_d0chn', 'Best_ipSAE_d0chn'] if c in plot_df.columns), 'ipSAE_d0dom')
    iptm_col = next((c for c in ['ipTM_af', 'iPTM', 'ipTM_AF2'] if c in plot_df.columns), 'ipTM_AF2')
    plddt_col = next((c for c in ['Mean_pLDDT_B', 'Mean_pLDDT_A', 'pLDDT'] if c in plot_df.columns), 'pLDDT')
    pdockq_col = next((c for c in ['pDockQ2', 'pDockQ'] if c in plot_df.columns), 'pDockQ2')

    # Also check for presence of BA-specific columns in main df if any
    ba_ipsae_col = next((c for c in ['BA_ipSAE_d0dom', 'BA_ipSAE_d0chn'] if c in plot_df.columns), 'BA_ipSAE_d0dom')

    available = [c for c in [plddt_col, ipsae_col, ba_ipsae_col, iptm_col, pdockq_col] if c in plot_df.columns]
    
    if plddt_col not in available or len(available) < 2:
        print(f"Warning (plot e): insufficient columns for analysis. Found: {available}. Skipping plot e.")
    else:
        # Collect clean data once
        pairs = []
        if ipsae_col in available:
            pairs.append((plddt_col, ipsae_col, plddt_col, ipsae_col))
        if ba_ipsae_col in available:
            pairs.append((plddt_col, ba_ipsae_col, plddt_col, ba_ipsae_col))
        if iptm_col in available:
            pairs.append((plddt_col, iptm_col, plddt_col, iptm_col))
        if pdockq_col in available:
            pairs.append((plddt_col, pdockq_col, plddt_col, pdockq_col))
        if iptm_col in available and ipsae_col in available:
            pairs.append((iptm_col, ipsae_col, iptm_col, ipsae_col))

        def _hex_with_fit(ax, x, y, xlabel, ylabel):
            # Hexbin with log bins
            hb = ax.hexbin(x, y, gridsize=22, cmap='viridis', bins='log', mincnt=1)
            # Linear fit
            try:
                slope, intercept = np.polyfit(x, y, 1)
                xlim = ax.get_xlim()
                xline = np.array([xlim[0], xlim[1]])
                yline = slope * xline + intercept
                ax.plot(xline, yline, color='red', linewidth=3, linestyle='--', alpha=0.8, label='Linear fit')
            except Exception as e:
                print(f"Fit failed ({xlabel} vs {ylabel}): {e}")
                hb = hb  # no-op, just to keep hb defined
            # r
            if len(x) > 1 and len(y) > 1:
                r = np.corrcoef(x, y)[0, 1]
                ax.text(0.05, 0.95, f"r = {r:.3f}",
                        transform=ax.transAxes, va='top',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            return hb

        # Figure and grid with a shared colorbar - CHANGED TO 2x3 plots + colorbar
        fig = plt.figure(figsize=(24, 14))
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], hspace=0.35, wspace=0.35)
        
        # Create as many axes as we have pairs
        axes = []
        for i in range(len(pairs)):
            row = i // 3
            col = i % 3
            axes.append(fig.add_subplot(gs[row, col]))
        
        cbar_ax = fig.add_subplot(gs[:, 3])

        hexes = []
        for ax, (xcol, ycol, xlabel, ylabel) in zip(axes, pairs):
            sub = plot_df[[xcol, ycol]].replace([np.inf, -np.inf], np.nan).dropna()
            if sub.empty or len(sub) < 5:
                ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center')
                ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
                continue
            hb = _hex_with_fit(ax, sub[xcol].values, sub[ycol].values, xlabel, ylabel)
            ax.set_title(f'{ylabel} vs {xlabel}')
            hexes.append(hb)

        # Shared colorbar (use first available hexbin)
        if hexes:
            cbar = plt.colorbar(hexes[0], cax=cbar_ax)
            cbar.set_label('log₁₀ N [count]')

        fig.suptitle('ipSAE / ipTM / pDockQ2 vs AF2 pLDDT (plus ipSAE vs ipTM)', fontsize=22, y=0.98)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'plot_c_ipsae_iptm_pdockq2.svg'),
                    dpi=300, bbox_inches='tight')
        plt.show()

        # --- New Chai-style Assessment Plots ---
        if ipsae_df is not None:
            print("Generating Chai-style assessment plots...")
            ipsae_d0dom_thresh = 0.5
            iptm_thresh = 0.4
            plddt_thresh = 0.75
            
            # Use the already mapped plot_df which has 'Best_ipSAE_d0chn', 'ipTM_AF2', 'pLDDT'
            plot_df['Classification'] = plot_df.apply(lambda row: classify_row(row, ipsae_d0dom_thresh, iptm_thresh, plddt_thresh), axis=1)
            
            # Save the classified CSV
            csv_out = os.path.join(output_dir, 'ipsae_summary_classified.csv')
            plot_df.to_csv(csv_out, index=False)
            print(f"Saved classified ipSAE data to {csv_out}")

            plot_final_binder_assessment(plot_df, 
                                        os.path.join(output_dir, 'plot_d_chai_style_assessment.png'),
                                        ipsae_d0dom_thresh, iptm_thresh, plddt_thresh,
                                        "Binder Assessment: Stability vs Confidence")

    
def generate_high_plddt_csv(df, ipsae_df, output_dir):
    """
    Generates a CSV for BB10 dataset for sequences with pLDDT >= 75 in SUMMARY_IPSAE_CSV.
    Records: Sequence, pLDDT (from IPSAE), pLDDT (from data_paths/main df), Model Name.
    """
    if ipsae_df is None:
        print("Skipping High pLDDT CSV: ipsae_df is None")
        return

    print("Generating High pLDDT CSV for BB10...")
    
    # 1. Filter IPSAE summary for BB10 and pLDDT >= 0.75
    # BB10 datasets in SUMMARY_IPSAE_CSV are keys 'BB10-1' to 'BB10-5'
    # We assume data is normalized to 0-1, so 75 -> 0.75
    threshold = 0.75
    
    # Identify BB10 rows in IPSAE df
    # Filter for datasets starting with BB10- (BB10-1, BB10-2, etc.)
    # Exclude BB10f, BB10f2 etc if they are not considered "BB10 only" (User said "data set BB10 only", implying the main BB10 group)
    bb10_ipsae = ipsae_df[ipsae_df['Dataset'].astype(str).str.match(r'^BB10-\d+$')].copy()
    
    # Check normalization. If max > 1, assume 0-100 and use 75. 
    # But normalize_plddt is called on loaing, so should be 0-1.
    # Note: Mean_pLDDT_B is usually the peptide pLDDT column of interest.
    
    # Handle column name variations
    plddt_col_ipsae = 'Mean_pLDDT_B' if 'Mean_pLDDT_B' in bb10_ipsae.columns else 'pLDDT'
    
    # Filter high pLDDT
    high_plddt_ipsae = bb10_ipsae[bb10_ipsae[plddt_col_ipsae] >= threshold].copy()
    
    print(f"Found {len(high_plddt_ipsae)} BB10 models with IPSAE pLDDT >= {threshold}")
    
    if high_plddt_ipsae.empty:
        print("No models found meeting criteria.")
        return

    # 2. Map to main DF (dataset == 'BB10') to get Sequence and local pLDDT
    main_bb10 = df[df['dataset'] == 'BB10'].copy()
    
    # Create lookup for main DF: Basename -> Row
    main_lookup = {}
    for idx, row in main_bb10.iterrows():
        name = row.get('Name') or row.get('subdataset')
        bn = extract_basename(name)
        main_lookup[bn] = row
        
    results = []
    
    for _, ip_row in high_plddt_ipsae.iterrows():
        # Get basename
        name = ip_row.get('InputFile') or ip_row.get('Input') or ip_row.get('Model')
        bn = extract_basename(name)
        
        # IPSAE pLDDT
        ip_plddt = ip_row[plddt_col_ipsae]
        
        # Find in main
        if bn in main_lookup:
            main_row = main_lookup[bn]
            
            # Get Sequence (Sequence_B is usually peptide in some contexts, but let's check columns)
            # Typically 'Sequence' or 'sequence' or 'Sequence_B'
            # Check available columns in main_row
            seq = main_row.get('Sequence') or main_row.get('sequence') or \
                  main_row.get('Sequence_A') or main_row.get('Sequence_B') or "N/A"
            
            # Get pLDDT from data_paths
            main_plddt = main_row.get('pLDDT', -1)
            
            results.append({
                'Model': bn,
                'Dataset': ip_row['Dataset'],
                'Sequence': seq,
                'pLDDT_IPSAE_Summary': ip_plddt,
                'pLDDT_DataPaths_File': main_plddt
            })
    
    # 3. Save CSV
    if results:
        results_df = pd.DataFrame(results)
        # Sort by IPSAE pLDDT descending
        results_df = results_df.sort_values('pLDDT_IPSAE_Summary', ascending=False)
        
        out_path = os.path.join(output_dir, "BB10_fancyAF2_high_plddt.csv")
        results_df.to_csv(out_path, index=False)
        print(f"Saved {len(results_df)} high pLDDT sequences to {out_path}")
    else:
        print("No matching models found in main dataset (data_paths).")

def main():
    set_plot_style()

    """Main execution function"""
    print("Loading data...")
    
    # Load and combine data
    df = load_and_combine_data(data_paths)
    
    # Load separate ipSAE summary data if configured
    ipsae_df = None
    if SUMMARY_IPSAE_CSV:
        if isinstance(SUMMARY_IPSAE_CSV, dict):
            print("Loading multiple ipSAE summary CSVs...")
            ipsae_dfs = []
            for name, path in SUMMARY_IPSAE_CSV.items():
                if os.path.exists(path):
                    try:
                        temp_df = pd.read_csv(path)
                        temp_df = normalize_plddt(temp_df)
                        temp_df['Dataset'] = name
                        ipsae_dfs.append(temp_df)
                        print(f"Loaded {len(temp_df)} rows for {name}")
                    except Exception as e:
                        print(f"Error loading {path}: {e}")
                else:
                    print(f"Warning: path does not exist: {path}")
            if ipsae_dfs:
                ipsae_df = pd.concat(ipsae_dfs, ignore_index=True)
        elif isinstance(SUMMARY_IPSAE_CSV, str) and os.path.exists(SUMMARY_IPSAE_CSV):
            try:
                ipsae_df = pd.read_csv(SUMMARY_IPSAE_CSV)
                print(f"Loaded separate ipSAE summary data from {os.path.basename(SUMMARY_IPSAE_CSV)}")
            except Exception as e:
                print(f"Error loading SUMMARY_IPSAE_CSV: {e}")

    if df is None:
        print("Failed to load data. Please check file paths.")
        return
    
    print(f"\nDataset summary:")
    print(f"Total rows: {len(df)}")
    print(f"Available columns: {list(df.columns)}")
    print(f"Datasets: {df['dataset'].value_counts().to_dict()}")
    
    # Check for required columns
    required_cols = ['pLDDT', 'ave_x', 'ave_y']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"Warning: Missing required columns: {missing_cols}")
        return
    
    # Create output directory
    output_dir = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/01_plddt_spatial_analysis"

    print(f"\nCreating plots in directory: {output_dir}")
    
    # Generate all plots
    create_plots(df, output_dir, ipsae_df=ipsae_df)
    
    # NEW: Generate IPSAE-based Plot A copy
    create_ipsae_plddt_analysis_plot(df, ipsae_df, output_dir)
    
    # NEW: Generate High pLDDT CSV
    generate_high_plddt_csv(df, ipsae_df, output_dir)
    
    print(f"\nAll plots have been saved to: {output_dir}")
    print("Generated files:")
    print("- plot_a_plddt_analysis.svg")
    print("- plot_a_ipsae_plddt_analysis_copy.svg")
    print("- plot_b_spatial_analysis.svg") 
    print("- plot_c_ipsae_iptm_pdockq2.svg")
    print("- BB10_fancyAF2_high_plddt.csv")

if __name__ == "__main__":
    main()
# %%