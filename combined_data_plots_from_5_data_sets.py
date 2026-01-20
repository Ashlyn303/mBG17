#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from pathlib import Path
import warnings
import re
import os
from PIL import Image
warnings.filterwarnings('ignore')

# CONFIGURATION: Set your desired cutoffs here
DISTANCE_CUTOFF = 8.0  # Change this to 5, 8, 10, or any value you want
PLDDT_CUTOFF = 75      # Change this to 70, 80, 90, or any value you want
CONFIDENCE_LEVEL = 0.95  # Confidence level for intervals
OUTPUT_DIR = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/01_BBall_plddt_spatial_analysis"

# Spatial plot configuration
PLDDT_CUTOFF_2 = 100      # Change this to 70, 80, 90, or any value you want
CIRCLE_RADIUS = 8.0  # Should match DISTANCE_CUTOFF
SHOW_CIRCLE = True
SHOW_OVERLAY = True  # Set to True if you have an overlay image
IMAGE_EXTENT = [-20.51, 24.70, -43.47, 5.85]
IMAGE_ALPHA = 0.7
OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_XY_transparent.png'


def ensure_output_dir():
    """Create output directory if it doesn't exist"""
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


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

from itertools import combinations

def permutation_pvalue_diff_means(group_a, group_b, n_perm=10000, seed=None):
    """
    Two-sided permutation test on difference in means between two groups.
    Returns p-value. Handles unequal sizes.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan

    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    observed = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])

    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        a_sim = pooled[:len(a)]
        b_sim = pooled[len(a):]
        if abs(a_sim.mean() - b_sim.mean()) >= observed:
            count += 1

    # add 1 to numerator and denominator for a tiny bit of stability
    pval = (count + 1) / (n_perm + 1)
    return float(pval)

def _p_to_text(p):
    if np.isnan(p):
        return "n/a"
    if p < 1e-3:
        return "p<0.001"
    if p < 1e-2:
        return f"p={p:.3f}"
    return f"p={p:.2f}"

def annotate_sig_brackets(ax, x_positions, pairs, pvals, y_start=None, step=0.05, text_offset=0.01, fontsize=14):
    """
    Draws significance brackets between bars.
    - x_positions: list of x coords (one per bar, in the same order as labels)
    - pairs: list of (i, j) index tuples into x_positions
    - pvals: list of p-values matching pairs
    - y_start: starting top (as a fraction of y-axis max) or absolute y; if None, inferred
    - step: vertical step (fraction of y span) between stacked brackets
    """
    ylim = ax.get_ylim()
    y_span = ylim[1] - ylim[0]
    if y_start is None:
        y = ylim[1] - 0.05 * y_span
    else:
        # allow fractional input
        y = ylim[0] + y_start * y_span if 0 < y_start < 1 else y_start

    # keep track of how many brackets share a bar to stagger them
    level_for_pair = {}
    used_levels = {}

    def _next_level(i, j):
        used = set()
        for (ii, jj), lvl in level_for_pair.items():
            # overlaps if bars overlap or share
            if not (j < ii or jj < i):
                used.add(lvl)
        lvl = 0
        while lvl in used:
            lvl += 1
        return lvl

    # draw each pair
    for (i, j), p in zip(pairs, pvals):
        if i > j:
            i, j = j, i
        lvl = _next_level(i, j)
        level_for_pair[(i, j)] = lvl

        x1 = x_positions[i]
        x2 = x_positions[j]
        h = (step * y_span) * (lvl + 1)  # height above current top proportional to level
        y_bracket = y + h

        # horizontal line
        ax.plot([x1, x1, x2, x2], [y_bracket, y_bracket + 0.01*y_span, y_bracket + 0.01*y_span, y_bracket],
                lw=2, c='k', clip_on=False)
        # text in the middle
        ax.text((x1 + x2)/2, y_bracket + text_offset*y_span, _p_to_text(p),
                ha='center', va='bottom', fontsize=fontsize)

    # expand ylim to fit brackets
    max_level = max(level_for_pair.values()) if level_for_pair else 0
    top_extra = (step * y_span) * (max_level + 2)
    ax.set_ylim(ylim[0], max(ylim[1], y + top_extra))


def draw_reference_circle(ax, center_x, center_y, radius):
    """Draw a reference circle on the plot"""
    circle = plt.Circle((center_x, center_y), radius, 
                        color='red', fill=False, 
                        linestyle='--', linewidth=2, 
                        label=f'{radius}Å radius', zorder=10)
    ax.add_patch(circle)


def extract_bb_info_from_path(file_path):
    """Extract BB number and dataset number from file path"""
    path_str = str(file_path)
    # Look for pattern like mBG17_BB10-3 or mBG17_BB8-1
    match = re.search(r'mBG17_BB(\d+)-(\d+)', path_str)
    if match:
        bb_number = match.group(1)
        dataset_number = match.group(2)
        return f"mBG17_BB{bb_number}-{dataset_number}", bb_number
    
    # Fallback: try to extract from directory structure
    parts = Path(path_str).parts
    for part in parts:
        if 'mBG17_BB' in part:
            match = re.search(r'mBG17_BB(\d+)', part)
            if match:
                bb_number = match.group(1)
                return part, bb_number
    
    # Final fallback
    return f"Dataset_{len(file_path)}", "unknown"

def load_datasets(combined_file_paths, xyz_rfd_file_paths):
    """Load all CSV datasets from specified paths and return dictionaries with dataset names and dataframes"""
    combined_datasets = {}
    xyz_rfd_datasets = {}
    
    # Load combined data files
    for i, path in enumerate(combined_file_paths):
        try:
            df_combined = pd.read_csv(path)
            dataset_name, bb_number = extract_bb_info_from_path(path)
            combined_datasets[dataset_name] = df_combined
            print(f"Loaded {dataset_name} combined: {len(df_combined)} peptides")
        except FileNotFoundError:
            print(f"Warning: Combined file not found - {path}")
        except Exception as e:
            print(f"Error loading combined file {path}: {e}")
    
    # Load xyz_rfd data files
    for i, path in enumerate(xyz_rfd_file_paths):
        try:
            df_xyz_rfd = pd.read_csv(path)
            dataset_name, bb_number = extract_bb_info_from_path(path)
            xyz_rfd_datasets[dataset_name] = df_xyz_rfd
            print(f"Loaded {dataset_name} xyz_rfd: {len(df_xyz_rfd)} peptides")
        except FileNotFoundError:
            print(f"Warning: xyz_rfd file not found - {path}")
        except Exception as e:
            print(f"Error loading xyz_rfd file {path}: {e}")
            
    return combined_datasets, xyz_rfd_datasets

def find_wild_type_coordinates(datasets):
    """Find wild type (mBG17) coordinates from any dataset that contains it"""
    wt_coords = None
    for dataset_name, df in datasets.items():
        wt_row = df[df['Name'] == 'mBG17']
        if not wt_row.empty:
            wt_coords = (
                wt_row['ave_x'].iloc[0],
                wt_row['ave_y'].iloc[0], 
                wt_row['ave_z'].iloc[0]
            )
            print(f"Found wild type coordinates in {dataset_name}: ({wt_coords[0]:.2f}, {wt_coords[1]:.2f}, {wt_coords[2]:.2f})")
            return wt_coords
    
    print("Warning: Wild type 'mBG17' not found in any dataset. Using origin (0,0,0) as reference.")
    return (0.0, 0.0, 0.0)

def calculate_distance(row, wt_coords):
    """Calculate 3D Euclidean distance from wild type coordinates"""
    dx = row['ave_x'] - wt_coords[0]
    dy = row['ave_y'] - wt_coords[1]
    dz = row['ave_z'] - wt_coords[2]
    return np.sqrt(dx**2 + dy**2 + dz**2)

def get_bb_number_from_dataset_name(dataset_name):
    """Extract BB number from dataset name"""
    match = re.search(r'BB(\d+)', dataset_name)
    return match.group(1) if match else "unknown"

def calculate_histogram_data(datasets, bins=50, range_vals=(0, 100), use_sem=False):
    """Calculate histogram data for all datasets in a group"""
    bin_edges = np.linspace(range_vals[0], range_vals[1], bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    all_histograms = []
    
    for name, df in datasets.items():
        # Exclude mBG17 from analysis
        df_filtered = df[df['Name'] != 'mBG17'].copy()
        
        if len(df_filtered) == 0:
            continue
            
        # Calculate histogram
        hist, _ = np.histogram(df_filtered['pLDDT'], bins=bin_edges, density=False)
        all_histograms.append(hist)
    
    if not all_histograms:
        return bin_centers, np.array([]), np.array([])
    
    all_histograms = np.array(all_histograms)
    mean_hist = np.mean(all_histograms, axis=0)
    std_hist = np.std(all_histograms, axis=0, ddof=1)
    
    # Convert to SEM if requested
    if use_sem and len(all_histograms) > 1:
        std_hist = std_hist / np.sqrt(len(all_histograms))
    
    return bin_centers, mean_hist, std_hist

def analyze_plddt_distribution(datasets, plddt_cutoff, dataset_type="combined"):
    """Analyze pLDDT distribution and create visualization, excluding mBG17"""
    output_path = ensure_output_dir()
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
    
    # Colors for each dataset
    colors = plt.cm.Set1(np.linspace(0, 1, len(datasets)))
    
    # Store statistics
    stats = {}
    percentages_for_stats = []  # Store percentages for mean/std calculation
    
    # Plot 1: Average distribution with std bands
    bin_centers, mean_hist, std_hist = calculate_histogram_data(datasets)
    
    if len(mean_hist) > 0:
        # Plot mean line
        ax1.plot(bin_centers, mean_hist, 'b-', label=f'Mean distribution (n={len(datasets)})')
        
        # Plot std bands
        ax1.fill_between(bin_centers, 
                        np.maximum(0, mean_hist - std_hist), 
                        mean_hist + std_hist, 
                        alpha=0.3, color='blue', label='± 1 Std')
        
        # Add individual dataset lines (optional, lighter)
        for i, (name, df) in enumerate(datasets.items()):
            df_filtered = df[df['Name'] != 'mBG17'].copy()
            if len(df_filtered) > 0:
                ax1.hist(df_filtered['pLDDT'], bins=50, alpha=0.1, density=False, 
                        color=colors[i], histtype='step', linewidth=1)
    
    ax1.set_xlabel('AF2 pLDDT')
    ax1.set_ylabel('N [count]')
    ax1.set_title(f'Average pLDDT Distribution - {dataset_type.title()} Data (excluding mBG17)')
    ax1.set_xlim(0, 100)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=plddt_cutoff, color='red', linestyle='--', alpha=0.7, label=f'pLDDT = {plddt_cutoff}')
    
    # Plot 2: Individual dataset histograms for comparison
    for i, (name, df) in enumerate(datasets.items()):
        # Exclude mBG17 from analysis
        df_filtered = df[df['Name'] != 'mBG17'].copy()
        
        if len(df_filtered) == 0:
            print(f"Warning: No data left after excluding mBG17 from {name}")
            continue
            
        ax2.hist(df_filtered['pLDDT'], bins=30, alpha=0.6, label=name, color=colors[i], density=False)
        
        # Calculate percentage >= cutoff
        pct_high_plddt = (df_filtered['pLDDT'] >= plddt_cutoff).sum() / len(df_filtered) * 100
        percentages_for_stats.append(pct_high_plddt)
        
        stats[name] = {
            'total_peptides': len(df_filtered),
            'excluded_wt': len(df) - len(df_filtered),
            'pct_plddt_ge_cutoff': pct_high_plddt,
            'plddt_cutoff': plddt_cutoff,
            'mean_plddt': df_filtered['pLDDT'].mean(),
            'std_plddt': df_filtered['pLDDT'].std()
        }
    
    ax2.set_xlabel('AF2 pLDDT')
    ax2.set_ylabel('Number of Data Points')
    ax2.set_title(f'Individual pLDDT Distributions - {dataset_type.title()} Data')
    ax2.set_xlim(0, 100)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=plddt_cutoff, color='red', linestyle='--', alpha=0.7, label=f'pLDDT = {plddt_cutoff}')
    
    # Plot 3: Bar chart of percentage >= cutoff
    if stats:  # Only create bar chart if we have data
        dataset_names = list(stats.keys())
        percentages = [stats[name]['pct_plddt_ge_cutoff'] for name in dataset_names]
        
        bars = ax3.bar(dataset_names, percentages, color=colors[:len(dataset_names)])
        ax3.set_ylabel('Percentage [%]')
        
        # Calculate and display mean ± std in title
        if len(percentages_for_stats) > 1:
            mean_pct = np.mean(percentages_for_stats)
            std_pct = np.std(percentages_for_stats, ddof=1)  # Sample standard deviation
            title = f'Percentage with pLDDT ≥ {plddt_cutoff} - {dataset_type.title()} Data\nMean ± Std: {mean_pct:.2f} ± {std_pct:.2f}%'
        else:
            title = f'Percentage with pLDDT ≥ {plddt_cutoff} - {dataset_type.title()} Data'
        
        ax3.set_title(title)
        ax3.set_ylim(0, 100)  # Set y-axis limits from 0 to 100
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
        
        # Add percentage labels on bars
        for bar, pct in zip(bars, percentages):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{pct:.1f}%', ha='center', va='bottom')
        
        ax3.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save figure
    save_path = output_path / f'plddt_distribution_{dataset_type}.svg'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    
    plt.show()
    
    # Add summary statistics to return
    if len(percentages_for_stats) > 1:
        stats['summary'] = {
            'mean_percentage': np.mean(percentages_for_stats),
            'std_percentage': np.std(percentages_for_stats, ddof=1),
            'n_datasets': len(percentages_for_stats)
        }
    
    return stats

def permutation_bootstrap_spatial(datasets, wt_coords, distance_cutoff, n_bootstrap=2000, 
                                 random_seed=None):
    """
    Permutation bootstrap to test if spatial dataset variation is due to random sampling
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Calculate observed statistics
    observed_percentages = []
    all_distances = []
    dataset_sizes = []  # Track actual sizes
    
    for name, df in datasets.items():
        df_filtered = df[df['Name'] != 'mBG17'].copy()
        if len(df_filtered) == 0:
            continue
        distances = df_filtered.apply(lambda row: calculate_distance(row, wt_coords), axis=1).values
        percentage = (distances <= distance_cutoff).sum() / len(distances) * 100
        observed_percentages.append(percentage)
        all_distances.extend(distances)
        dataset_sizes.append(len(distances))  # Store actual size
    
    if len(observed_percentages) == 0:
        return {
            'observed_mean': np.nan,
            'observed_std': np.nan,
            'bootstrap_std_mean': np.nan,
            'p_value_std': np.nan,
            'significant': False
        }
    
    observed_percentages = np.array(observed_percentages)
    all_distances = np.array(all_distances)
    observed_mean = np.mean(observed_percentages)
    observed_std = np.std(observed_percentages, ddof=1) if len(observed_percentages) > 1 else 0
    
    # Permutation bootstrap using actual dataset sizes
    n_groups = len(observed_percentages)
    bootstrap_stds = []
    
    for i in range(n_bootstrap):
        shuffled_distances = np.random.permutation(all_distances)
        bootstrap_percentages = []
        start_idx = 0
        
        for group_size in dataset_sizes:
            end_idx = start_idx + group_size
            if end_idx <= len(shuffled_distances):
                group_distances = shuffled_distances[start_idx:end_idx]
                group_percentage = (group_distances <= distance_cutoff).sum() / len(group_distances) * 100
                bootstrap_percentages.append(group_percentage)
            start_idx = end_idx
        
        if len(bootstrap_percentages) == n_groups:
            bootstrap_stds.append(np.std(bootstrap_percentages, ddof=1) if len(bootstrap_percentages) > 1 else 0)
    
    if len(bootstrap_stds) == 0:
        return {
            'observed_mean': observed_mean,
            'observed_std': observed_std,
            'bootstrap_std_mean': np.nan,
            'p_value_std': np.nan,
            'significant': False
        }
    
    bootstrap_stds = np.array(bootstrap_stds)
    p_value_std = (bootstrap_stds >= observed_std).sum() / len(bootstrap_stds)
    
    return {
        'observed_mean': observed_mean,
        'observed_std': observed_std,
        'bootstrap_std_mean': np.mean(bootstrap_stds),
        'p_value_std': p_value_std,
        'significant': p_value_std < 0.05
    }

def permutation_bootstrap_datasets(datasets, cutoff, n_bootstrap=2000, 
                                  group_size=2000, random_seed=None):
    """
    Permutation bootstrap to test if dataset variation is due to random sampling
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Calculate observed statistics
    observed_percentages = []
    all_data_points = []
    
    for name, df in datasets.items():
        df_filtered = df[df['Name'] != 'mBG17'].copy()
        if len(df_filtered) == 0:
            continue
        plddt_values = df_filtered['pLDDT'].values
        percentage = (plddt_values >= cutoff).sum() / len(plddt_values) * 100
        observed_percentages.append(percentage)
        all_data_points.extend(plddt_values)
    
    observed_percentages = np.array(observed_percentages)
    all_data_points = np.array(all_data_points)
    observed_mean = np.mean(observed_percentages)
    observed_std = np.std(observed_percentages, ddof=1)
    
    # Permutation bootstrap
    n_groups = len(observed_percentages)
    bootstrap_stds = []
    
    for i in range(n_bootstrap):
        shuffled_data = np.random.permutation(all_data_points)
        bootstrap_percentages = []
        for g in range(n_groups):
            start_idx = g * group_size
            end_idx = start_idx + group_size
            if end_idx <= len(shuffled_data):
                group_data = shuffled_data[start_idx:end_idx]
                group_percentage = (group_data >= cutoff).sum() / len(group_data) * 100
                bootstrap_percentages.append(group_percentage)
        
        if len(bootstrap_percentages) == n_groups:
            bootstrap_stds.append(np.std(bootstrap_percentages, ddof=1))
    
    bootstrap_stds = np.array(bootstrap_stds)
    p_value_std = (bootstrap_stds >= observed_std).sum() / len(bootstrap_stds)
    
    return {
        'observed_mean': observed_mean,
        'observed_std': observed_std,
        'bootstrap_std_mean': np.mean(bootstrap_stds),
        'p_value_std': p_value_std,
        'significant': p_value_std < 0.05
    }

def simple_subsampling_bootstrap(datasets, cutoff, n_bootstrap=100, 
                               subsample_size=2000, random_seed=None):
    """
    Simple subsampling bootstrap: randomly select subsample_size points from 
    pooled data and calculate percentage, repeat n_bootstrap times.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Pool all data points from all datasets
    all_data_points = []
    
    for name, df in datasets.items():
        df_filtered = df[df['Name'] != 'mBG17'].copy()
        if len(df_filtered) == 0:
            continue
        plddt_values = df_filtered['pLDDT'].values
        all_data_points.extend(plddt_values)
    
    all_data_points = np.array(all_data_points)
    original_pooled_pct = (all_data_points >= cutoff).sum() / len(all_data_points) * 100
    
    if len(all_data_points) < subsample_size:
        subsample_size = len(all_data_points)
    
    # Bootstrap subsampling
    bootstrap_percentages = []
    for i in range(n_bootstrap):
        if subsample_size < len(all_data_points):
            subsample_indices = np.random.choice(len(all_data_points), 
                                               size=subsample_size, replace=False)
            subsample = all_data_points[subsample_indices]
        else:
            subsample = all_data_points.copy()
        
        subsample_pct = (subsample >= cutoff).sum() / len(subsample) * 100
        bootstrap_percentages.append(subsample_pct)
    
    bootstrap_percentages = np.array(bootstrap_percentages)
    bootstrap_mean = np.mean(bootstrap_percentages)
    bootstrap_std = np.std(bootstrap_percentages, ddof=1)
    
    alpha = 1 - CONFIDENCE_LEVEL
    ci_lower = np.percentile(bootstrap_percentages, (alpha/2) * 100)
    ci_upper = np.percentile(bootstrap_percentages, (1 - alpha/2) * 100)
    
    return {
        'original_pooled_pct': original_pooled_pct,
        'bootstrap_mean': bootstrap_mean,
        'bootstrap_std': bootstrap_std,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'bootstrap_percentages': bootstrap_percentages
    }

def create_spatial_scatter_plots(all_bb_datasets, all_bb_datasets_xyz_rfd, bb_numbers=['8', '9'], overlay_image_path=None):
    """
    Create spatial scatter plots for specified BB datasets (BB8 and BB9 by default)
    Left panel: xyz_rfd positions (X vs Y) - single color
    Right panel: AF2-predicted MPNN designs with pLDDT coloring
    Higher pLDDT points are plotted on top
    """
    output_path = ensure_output_dir()
    
    # Color mapping for BB numbers
    bb_colors = {'8': '#1f77b4', '9': '#ff7f0e', '10': '#2ca02c', '11': '#d62728'}
    
    # XYZ_RFD overlay configuration
    XYZ_RFD_IMAGE_EXTENT = [-20.51, 24.70, -43.47, 5.85]  # [left, right, bottom, top]
    XYZ_RFD_REFERENCE_X = 0.2818
    XYZ_RFD_REFERENCE_Y = 0.8044
    
    for bb_num in bb_numbers:
        if bb_num not in all_bb_datasets:
            print(f"Warning: BB{bb_num} data not found in combined datasets, skipping...")
            continue
        
        # Get datasets
        combined_datasets = all_bb_datasets[bb_num]
        xyz_rfd_datasets = all_bb_datasets_xyz_rfd.get(bb_num, {})
        
        if not combined_datasets:
            continue
        
        # Combine all datasets for this BB number
        all_data_combined = pd.concat([df for df in combined_datasets.values()], ignore_index=True)
        
        if xyz_rfd_datasets:
            all_data_xyz_rfd = pd.concat([df for df in xyz_rfd_datasets.values()], ignore_index=True)
        else:
            all_data_xyz_rfd = pd.DataFrame()
            print(f"Warning: No xyz_rfd data found for BB{bb_num}")
        
        # Find reference point for combined data (right panel)
        ref_data = all_data_combined[all_data_combined['Name'] == 'mBG17']
        if not ref_data.empty:
            ave_x_ref = ref_data['ave_x'].iloc[0]
            ave_y_ref = ref_data['ave_y'].iloc[0]
            ave_z_ref = ref_data['ave_z'].iloc[0]
            wt_coords = (ave_x_ref, ave_y_ref, ave_z_ref)
        else:
            ave_x_ref = ave_y_ref = ave_z_ref = 0.0
            wt_coords = (0.0, 0.0, 0.0)
            print(f"Warning: mBG17 reference not found in BB{bb_num}, using default coordinates (0,0,0)")
        
        # Filter data for spatial plots
        spatial_data_combined = all_data_combined[['ave_x', 'ave_y', 'ave_z', 'pLDDT', 'Name']].dropna()
        
        # Create figure
        fig = plt.figure(figsize=(20, 8))
        
        # Create subplot layout with space for colorbar on the right
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.3)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        cbar_ax = fig.add_subplot(gs[0, 2])
        
        # Load overlay image if available
        overlay_img = None
        if overlay_image_path and os.path.exists(overlay_image_path):
            try:
                overlay_img = Image.open(overlay_image_path)
                print(f"Loaded overlay image: {overlay_image_path}")
            except Exception as e:
                print(f"Error loading overlay image: {e}")
        
        # Get single color for this BB number
        single_color = bb_colors.get(bb_num, 'gray')
        
        # ==================== LEFT PANEL: XYZ_RFD POSITIONS ====================
        if not all_data_xyz_rfd.empty:
            spatial_data_xyz_rfd = all_data_xyz_rfd[['ave_x', 'ave_y', 'ave_z', 'Name']].dropna()
            
            # Remove mBG17 from xyz_rfd data for plotting
            spatial_data_xyz_rfd_no_wt = spatial_data_xyz_rfd[spatial_data_xyz_rfd['Name'] != 'mBG17'].copy()
            
            if not spatial_data_xyz_rfd_no_wt.empty:
                # Plot all xyz_rfd positions with single color
                ax1.scatter(spatial_data_xyz_rfd_no_wt['ave_x'], 
                           spatial_data_xyz_rfd_no_wt['ave_y'],
                           c=single_color, 
                           s=60, alpha=0.7, edgecolors='black', linewidths=0.5,
                           label=f'BB{bb_num} RFdiffusion backbone')
            
            # Add overlay image if available
            if overlay_img is not None:
                ax1.imshow(overlay_img, 
                         extent=XYZ_RFD_IMAGE_EXTENT,
                         alpha=IMAGE_ALPHA, 
                         aspect='auto',
                         zorder=15)
            
            # Draw reference circle at xyz_rfd reference point
            if SHOW_CIRCLE:
                # circle1 = plt.Circle((XYZ_RFD_REFERENCE_X, XYZ_RFD_REFERENCE_Y), CIRCLE_RADIUS, 
                #                     color='red', fill=False, 
                #                     linestyle='--', linewidth=2, 
                #                     label=f'{CIRCLE_RADIUS}Å radius', zorder=10)
                circle1 = plt.Circle((XYZ_RFD_REFERENCE_X, XYZ_RFD_REFERENCE_Y), CIRCLE_RADIUS, 
                    color='red', fill=False, 
                    linestyle='--', linewidth=2, zorder=10)
                ax1.add_patch(circle1)
                
            
            # # Plot xyz_rfd reference point
            # ax1.scatter(XYZ_RFD_REFERENCE_X, XYZ_RFD_REFERENCE_Y,
            #           marker='*',
            #           s=600,
            #           color='magenta',
            #           edgecolors='black',
            #           linewidths=1.5,
            #           label='WT Reference',
            #           zorder=20)
            
            # Plot xyz_rfd reference point
            ax1.scatter(XYZ_RFD_REFERENCE_X, XYZ_RFD_REFERENCE_Y,
                      marker='*',
                      s=600,
                      color='magenta',
                      edgecolors='black',
                      linewidths=1.5,
                      zorder=20)
            
            # Calculate statistics for xyz_rfd
            if not spatial_data_xyz_rfd_no_wt.empty:
                distances_xyz = np.sqrt((spatial_data_xyz_rfd_no_wt['ave_x'] - XYZ_RFD_REFERENCE_X)**2 + 
                                       (spatial_data_xyz_rfd_no_wt['ave_y'] - XYZ_RFD_REFERENCE_Y)**2 + 
                                       (spatial_data_xyz_rfd_no_wt['ave_z'] - 0)**2)  # Assuming z_ref = 0
                within_radius_xyz = (distances_xyz <= CIRCLE_RADIUS).sum()
                pct_within_xyz = (within_radius_xyz / len(spatial_data_xyz_rfd_no_wt)) * 100
            else:
                pct_within_xyz = 0
            
            # Add statistics text box
            stats_text_xyz = f"Within {CIRCLE_RADIUS}Å of WT:\n"
            stats_text_xyz += f"RFdiffusion: {pct_within_xyz:.1f}%"
            
            ax1.text(0.02, 0.98, stats_text_xyz, transform=ax1.transAxes, 
                    verticalalignment='top', bbox=dict(boxstyle='round', 
                    facecolor='white', alpha=0.8), fontsize=14)
            
            # ax1.set_title(f'BB{bb_num}: RFdiffusion Backbone Positions')
        else:
            ax1.text(0.5, 0.5, 'No xyz_rfd data available', 
                    ha='center', va='center', transform=ax1.transAxes, fontsize=16)
            ax1.set_title(f'BB{bb_num}: RFdiffusion Backbone Positions (No Data)')
        
        # Set properties for left panel
        ax1.set_xlabel('Ave. X Coordinates')
        ax1.set_ylabel('Ave. Y Coordinates')
        ax1.set_xlim([-45, 50])
        ax1.set_ylim([-80,20])
        ax1.legend(loc='lower right')
        
        # ==================== RIGHT PANEL: AF2-PREDICTED WITH pLDDT ====================
        # Sort by pLDDT so higher values plot on top
        spatial_data_combined_sorted = spatial_data_combined.copy()
        spatial_data_combined_sorted = spatial_data_combined_sorted.sort_values('pLDDT', ascending=True)
        
        # Remove mBG17 from plotting (but keep for statistics)
        spatial_data_combined_no_wt = spatial_data_combined_sorted[spatial_data_combined_sorted['Name'] != 'mBG17'].copy()
        
        if not spatial_data_combined_no_wt.empty:
            scatter2 = ax2.scatter(spatial_data_combined_no_wt['ave_x'], 
                                  spatial_data_combined_no_wt['ave_y'], 
                                  c=spatial_data_combined_no_wt['pLDDT'], 
                                  cmap='jet',
                                  s=60, alpha=0.7, edgecolors='black', linewidths=0.5,
                                  vmin=0, vmax=100)
            # ax2.set_title(f'BB{bb_num}: AF2-Predicted MPNN Designs (All pLDDT)')
        
        # Add overlay image if available (use default extent for combined data)
        if overlay_img is not None:
            ax2.imshow(overlay_img, 
                     extent=IMAGE_EXTENT,
                     alpha=IMAGE_ALPHA, 
                     aspect='auto',
                     zorder=15)
        
        # Draw reference circle for combined data
        if SHOW_CIRCLE:
            circle2 = plt.Circle((ave_x_ref, ave_y_ref), CIRCLE_RADIUS, 
                                color='red', fill=False, 
                                linestyle='--', linewidth=2, 
                                label=f'{CIRCLE_RADIUS}Å radius', zorder=10)
            ax2.add_patch(circle2)
        
        # Plot reference point for combined data
        ax2.scatter(ave_x_ref, ave_y_ref,
                  marker='*',
                  s=600,
                  color='magenta',
                  edgecolors='black',
                  linewidths=1.5,
                  label='WT Reference',
                  zorder=20)
        
        # Calculate statistics for combined data
        spatial_data_combined_no_wt_all = spatial_data_combined[spatial_data_combined['Name'] != 'mBG17'].copy()
        if not spatial_data_combined_no_wt_all.empty:
            distances_combined = np.sqrt((spatial_data_combined_no_wt_all['ave_x'] - ave_x_ref)**2 + 
                                        (spatial_data_combined_no_wt_all['ave_y'] - ave_y_ref)**2 + 
                                        (spatial_data_combined_no_wt_all['ave_z'] - ave_z_ref)**2)
            within_radius_combined = (distances_combined <= CIRCLE_RADIUS).sum()
            pct_within_combined = (within_radius_combined / len(spatial_data_combined_no_wt_all)) * 100
            
            # High quality statistics
            high_quality = spatial_data_combined_no_wt_all[spatial_data_combined_no_wt_all['pLDDT'] >= PLDDT_CUTOFF]
            if not high_quality.empty:
                hq_distances = np.sqrt((high_quality['ave_x'] - ave_x_ref)**2 + 
                                      (high_quality['ave_y'] - ave_y_ref)**2 + 
                                      (high_quality['ave_z'] - ave_z_ref)**2)
                hq_within = (hq_distances <= CIRCLE_RADIUS).sum()
                pct_hq_within = (hq_within / len(high_quality)) * 100
            else:
                pct_hq_within = 0
        else:
            pct_within_combined = 0
            pct_hq_within = 0
        
        # Add statistics text box
        stats_text_combined = f"Within {CIRCLE_RADIUS}Å of WT:\n"
        stats_text_combined += f"All designs: {pct_within_combined:.1f}%\n"
        stats_text_combined += f"pLDDT≥{PLDDT_CUTOFF}: {pct_hq_within:.1f}%"
        
        ax2.text(0.02, 0.98, stats_text_combined, transform=ax2.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', 
                facecolor='white', alpha=0.8), fontsize=14)
        
        # Set properties for right panel
        ax2.set_xlabel('Ave. X Coordinates')
        ax2.set_ylabel('Ave. Y Coordinates')
        ax2.set_xlim(-10, 30)
        ax2.set_ylim(-30, 10)
        ax2.legend(loc='lower right')
        
        # Add colorbar on the right side
        if not spatial_data_combined_no_wt.empty:
            cbar = plt.colorbar(scatter2, cax=cbar_ax)
            cbar.set_label('AF2 pLDDT')
        
        plt.tight_layout()
        
        # Save figure
        save_path = output_path / f'spatial_scatter_BB{bb_num}.svg'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        
        plt.show()

def create_comprehensive_plddt_comparison(all_bb_datasets, pairwise_mode="adjacent",
                                          n_perm=10000, seed=None,
                                          show_per_bar_values=True):

    """
    Create comprehensive pLDDT comparison with SEM curves (left) and
    pooled bootstrap bars (right), plus pairwise significance BETWEEN bars.

    pairwise_mode: "adjacent" or "all" (default).
    """
    
    output_path = ensure_output_dir()

    # ---------- helpers ----------
    def p_to_sig(p):
        if p is None or (isinstance(p, float) and np.isnan(p)): return "n/a"
        if p < 1e-4: return "****"
        if p < 1e-3: return "***"
        if p < 1e-2: return "**"
        if p < 5e-2: return "*"
        return "ns"

    def draw_sig_brackets(ax, x_positions, pairs, pvals,
                          y_start_frac=0.90, step_frac=0.06, text_offset_frac=0.02,
                          fontsize=16, line_width=2):
        """Draw significance brackets at uniform, axis-fraction heights, using symbols."""
        ymin, ymax = ax.get_ylim()
        yrange = ymax - ymin
        for k, ((i, j), p) in enumerate(zip(pairs, pvals)):
            y = ymin + (y_start_frac + k * step_frac) * yrange
            xi, xj = x_positions[i], x_positions[j]
            h = y*0.05
            ax.plot([xi, xi, xj, xj],
                    [y +h - 0.0*yrange, y+h, y+h, y+h - 0.0*yrange],
                    lw=line_width, c="k")
            ax.text((xi + xj) / 2.0, y +h + text_offset_frac * yrange, p_to_sig(p),
                    ha='center', va='bottom', fontsize=fontsize)

    def adaptive_ylim(ax, means, stds, bracket_levels=4):
        """Compute a balanced y-limit based on bar height and number of brackets."""
        top_bar = max(np.array(means) + np.array(stds)) if len(means) else ax.get_ylim()[1]
        margin = 0.10 + 0.05 * max(bracket_levels, 0)   # 10% base + 5% per bracket row
        ymax = top_bar * (1 + margin)
        ax.set_ylim(0, ymax)
        return ymax

    # ---------- plotting ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    bb_colors = {'8': '#1f77b4', '9': '#ff7f0e', '10': '#2ca02c', '11': '#d62728'}

    # consistent binning for all groups
    bins = np.linspace(0, 100, 50)

    for bb_num, datasets in all_bb_datasets.items():
        if not datasets:
            continue

        # combine all 5 datasets for this backbone group
        all_plddt = pd.concat(df['pLDDT'] for df in datasets.values())

        # histogram (normalized to density)
        hist, bin_edges = np.histogram(all_plddt, bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        color = bb_colors.get(bb_num, 'black')

        # faint histogram in background
        ax1.bar(bin_centers, hist, width=(bins[1] - bins[0]),
                color=color, alpha=0.2, align='center', edgecolor='black', zorder=1)
        # smooth line overlaid on top
        ax1.plot(bin_centers, hist, '-', color=color, linewidth=3,
                label=f'BB{bb_num}', zorder=2)
        

    # vertical cutoff line
    ax1.axvline(x=PLDDT_CUTOFF, color='red', linestyle='--', lw=2, alpha=0.7)    


    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    ax_inset = inset_axes(
        ax1,
        width="40%", height="40%",
        loc='lower right',
        borderpad=1.5,
        bbox_to_anchor=(0.05, 0, 1, 1),
        bbox_transform=ax1.transAxes
    )

    for bb_num, datasets in all_bb_datasets.items():
        all_plddt = pd.concat(df['pLDDT'] for df in datasets.values())
        hist, bin_edges = np.histogram(all_plddt, bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        color = bb_colors.get(bb_num, 'black')
        ax_inset.bar(bin_centers, hist, width=(bins[1] - bins[0]), color=color,
                alpha=0.2, align='center', edgecolor='black')
        ax_inset.plot(bin_centers, hist, '-', color=color, lw=2)

    # highlight cutoff line
    ax_inset.axvline(x=PLDDT_CUTOFF, color='red', linestyle='--', lw=2)

    # inset focus range
    ax_inset.set_xlim(50, 100)
    ax_inset.set_ylim(0, 0.003)
    # style cleanup
    ax_inset.set_xticks([60, 75, 90])
    ax_inset.tick_params(axis='both', labelsize=16)
    ax_inset.grid(alpha=0.25)
    
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, None)
    ax1.set_xlabel('AF2 pLDDT')
    ax1.set_ylabel('Probability density')
    ax1.set_title('AF2 pLDDT Distribution')
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(alpha=0.3)


    # ----- Right: Bars with error bars -----
    bb_results = {}
    bb_labels = []
    bb_bootstrap_means = []
    bb_bootstrap_stds = []
    bb_p_values_var = []
    bb_dataset_percentages = {}

    print("\n" + "="*80)
    print("BOOTSTRAP ANALYSIS FOR ALL BB GROUPS")
    print("="*80)

    for bb_num, datasets in all_bb_datasets.items():
        if not datasets:
            continue

        # dataset-level %≥PLDDT_CUTOFF (excluding mBG17)
        percs = []
        for name, df in datasets.items():
            df_filtered = df[df['Name'] != 'mBG17'].copy()
            if len(df_filtered) == 0:
                continue
            pct_high = (df_filtered['pLDDT'] >= PLDDT_CUTOFF).mean() * 100.0
            percs.append(pct_high)
        bb_dataset_percentages[bb_num] = percs

        # pooled analyses
        perm_result = permutation_bootstrap_datasets(datasets, PLDDT_CUTOFF)
        subs_result = simple_subsampling_bootstrap(datasets, PLDDT_CUTOFF)

        bb_results[bb_num] = {'permutation': perm_result, 'subsampling': subs_result}
        bb_labels.append(f'BB{bb_num}')
        bb_bootstrap_means.append(subs_result['bootstrap_mean'])
        bb_bootstrap_stds.append(subs_result['bootstrap_std'])
        bb_p_values_var.append(perm_result['p_value_std'])

        print(f"  BB{bb_num} pooled bootstrap: {subs_result['bootstrap_mean']:.2f}% ± {subs_result['bootstrap_std']:.2f}%")
        print(f"  BB{bb_num} dataset-variation p: {perm_result['p_value_std']:.4f}")

    if bb_results:
        x_pos = np.arange(len(bb_labels))
        colors_list = [bb_colors.get(lbl.replace('BB', ''), 'lightgray') for lbl in bb_labels]
        ax2.bar(x_pos, bb_bootstrap_means, yerr=bb_bootstrap_stds,
                color=colors_list, alpha=0.7, capsize=8,
                error_kw={'elinewidth': 2, 'capthick': 2})

        # Per-bar labels: mean±std% (no per-bar p)
        if show_per_bar_values:
            for i, (m, s) in enumerate(zip(bb_bootstrap_means, bb_bootstrap_stds)):
                label_y = m + s + max(bb_bootstrap_means) * 0.05
                ax2.text(i, label_y, f'{m:.2f}±{s:.2f}%',
                         ha='center', va='bottom', fontsize=16)


        ax2.set_ylabel('Percentage [%]')
        ax2.set_title(f'Designs with AF2 pLDDT ≥ {PLDDT_CUTOFF}')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(bb_labels)
        ax2.grid(True, alpha=0.3, axis='y')

        # Pairwise BETWEEN-BAR tests (symbols)
        if pairwise_mode not in {"adjacent", "all"}:
            pairwise_mode = "all"
        pairs = [(i, i+1) for i in range(len(x_pos)-1)] if pairwise_mode == "adjacent" \
                else [(i, j) for i in range(len(x_pos)) for j in range(i+1, len(x_pos))]

        pvals = []
        for (i, j) in pairs:
            bb_i = bb_labels[i].replace('BB', '')
            bb_j = bb_labels[j].replace('BB', '')
            g1 = bb_dataset_percentages.get(bb_i, [])
            g2 = bb_dataset_percentages.get(bb_j, [])
            pvals.append(permutation_pvalue_diff_means(g1, g2, n_perm=n_perm, seed=seed))

        # Ensure headroom, then draw symbol brackets
        adaptive_ylim(ax2, bb_bootstrap_means, bb_bootstrap_stds, bracket_levels=len(pairs))
        draw_sig_brackets(ax2, x_pos, pairs, pvals,
                          y_start_frac=0.80, step_frac=0.06, text_offset_frac=0.02,
                          fontsize=16, line_width=2)
    ax2.set_ylim(0, 0.45)
    
    plt.tight_layout()
    
    # Save figure
    save_path = output_path / 'comprehensive_plddt_comparison.svg'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    
    plt.show()

    # Console summary
    print(f"\n" + "="*80)
    print("BOOTSTRAP SUMMARY")
    print("="*80)
    print("\nSignificance codes: ****<1e-4, ***<1e-3, **<1e-2, *<0.05, ns≥0.05")

    for bb_num, result in bb_results.items():
        print(f"\nBB{bb_num}:")
        print(f"  Pooled bootstrap: {result['subsampling']['bootstrap_mean']:.2f}% ± {result['subsampling']['bootstrap_std']:.2f}%")
        print(f"  95% CI: [{result['subsampling']['ci_lower']:.2f}%, {result['subsampling']['ci_upper']:.2f}%]")
        print(f"  Dataset variation test: {p_to_sig(result['permutation']['p_value_std'])} "
              f"(p={result['permutation']['p_value_std']:.4g})")

    return bb_results


def create_comprehensive_spatial_comparison(
    all_bb_datasets,
    all_bb_datasets_xyz_rfd,
    wt_coords,
    pairwise_mode="adjacent",
    n_perm=10000,
    seed=None,
    show_per_bar_values=True
):
    """
    Comprehensive spatial comparison with BETWEEN-BAR significance (symbol) labels.
    """
    
    output_path = ensure_output_dir()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    # Consistent colors for BB groups
    bb_colors = {'8': '#1f77b4', '9': '#ff7f0e', '10': '#2ca02c', '11': '#d62728'}

    # --- helpers ---
    def p_to_sig(p):
        if p is None or np.isnan(p):
            return "n/a"
        if p < 1e-4: return "****"
        if p < 1e-3: return "***"
        if p < 1e-2: return "**"
        if p < 5e-2: return "*"
        return "ns"

    def draw_sig_brackets(ax, x_positions, pairs, pvals,
                          y_start_frac=0.90, step_frac=0.07, text_offset_frac=0.02,
                          fontsize=16, line_width=2):
        """
        Draws significance brackets at uniform, axis-fraction heights.
        """
        ymin, ymax = ax.get_ylim()
        yrange = ymax - ymin
        for k, ((i, j), p) in enumerate(zip(pairs, pvals)):
            # convert axis-fraction to data coords
            y = ymin + (y_start_frac + k * step_frac) * yrange
            xi = x_positions[i]
            xj = x_positions[j]
            h = y*0.05
            ax.plot([xi, xi, xj, xj], [y+h - 0.0*yrange, y+h, y+h, y+h - 0.0*yrange],
                    lw=line_width, c="k")
            ax.text((xi + xj) / 2.0, y +h + text_offset_frac * yrange, p_to_sig(p),
                    ha='center', va='bottom', fontsize=fontsize)

    def process_datasets_with_pvalues(datasets, dataset_type):
        """
        For each BB group:
          - compute per-dataset % within DISTANCE_CUTOFF (excluding mBG17),
          - compute mean±std across datasets,
          - run your existing 'variation test' (perm over pooled distances).
        Returns dicts/lists needed for plotting and pairwise tests.
        """
        bb_percentages = {}   # '8' -> [pct_by_dataset, ...]
        bb_labels = []        # ["BB8","BB9",...]
        mean_percentages = []
        std_percentages = []
        p_values_var = []     # from permutation_bootstrap_spatial variation test

        print(f"\n{dataset_type.upper()} BOOTSTRAP ANALYSIS:")
        for bb_num, bb_dsets in datasets.items():
            if not bb_dsets:
                continue

            # per-dataset percentages
            percentages = []
            for _name, df in bb_dsets.items():
                df_filtered = df[df['Name'] != 'mBG17'].copy()
                if len(df_filtered) == 0:
                    continue
                distances = df_filtered.apply(lambda row: calculate_distance(row, wt_coords), axis=1)
                pct = (distances <= DISTANCE_CUTOFF).mean() * 100.0
                percentages.append(pct)

            if percentages:
                # existing variation test on distances
                perm_var = permutation_bootstrap_spatial(bb_dsets, wt_coords, DISTANCE_CUTOFF)

                bb_percentages[str(bb_num)] = percentages
                bb_labels.append(f'BB{bb_num}')
                mean_percentages.append(np.mean(percentages))
                std_percentages.append(np.std(percentages, ddof=1) if len(percentages) > 1 else 0.0)
                p_values_var.append(perm_var.get('p_value_std', np.nan))

                print(f"  BB{bb_num}: {np.mean(percentages):.1f}±{(np.std(percentages, ddof=1) if len(percentages)>1 else 0):.1f}%, "
                      f"p={perm_var.get('p_value_std', np.nan):.4f}")

        return bb_percentages, bb_labels, mean_percentages, std_percentages, p_values_var

    # Left panel: xyz_rfd
    bb_pct_xyz, bb_labels_xyz, means_xyz, stds_xyz, pvars_xyz = process_datasets_with_pvalues(
        all_bb_datasets_xyz_rfd, "xyz_rfd"
    )

    # Right panel: combined
    bb_pct_comb, bb_labels_comb, means_comb, stds_comb, pvars_comb = process_datasets_with_pvalues(
        all_bb_datasets, "combined"
    )

    # ---------- Plot 1: xyz_rfd ----------
    if bb_labels_xyz and means_xyz:
        x_pos1 = np.arange(len(bb_labels_xyz))
        colors1 = [bb_colors.get(lbl.replace('BB', ''), 'lightgray') for lbl in bb_labels_xyz]

        ax1.bar(
            x_pos1, means_xyz, yerr=stds_xyz, capsize=5,
            color=colors1, alpha=0.7, error_kw={'elinewidth': 2, 'capthick': 2}
        )

        if show_per_bar_values:
            for i, (m, s) in enumerate(zip(means_xyz, stds_xyz)):
                label_y = (m + s) + max(means_xyz) * 0.06
                ax1.text(i, label_y, f'{m:.1f}±{s:.1f}%',
                         ha='center', va='bottom', fontsize=16)


        ax1.set_ylabel('Percentage [%]')
        ax1.set_title(f'RFDiffusion Backbone\n(within {DISTANCE_CUTOFF:.1f} Å of Wild Type Epitope)')
        ax1.grid(True, alpha=0.3, axis='y')

        # Use BB8..BB11 labels on the x-axis
        ax1.set_xticks(x_pos1, bb_labels_xyz)

        # Pairwise BETWEEN-BAR tests (on per-dataset percentages)
        if pairwise_mode not in {"adjacent", "all"}:
            pairwise_mode = "all"
        pairs1 = [(i, i+1) for i in range(len(x_pos1)-1)] if pairwise_mode == "adjacent" \
                 else [(i, j) for i in range(len(x_pos1)) for j in range(i+1, len(x_pos1))]

        pvals1 = []
        for (i, j) in pairs1:
            bb_i = bb_labels_xyz[i].replace('BB', '')
            bb_j = bb_labels_xyz[j].replace('BB', '')
            g1 = bb_pct_xyz.get(bb_i, [])
            g2 = bb_pct_xyz.get(bb_j, [])
            pvals1.append(permutation_pvalue_diff_means(g1, g2, n_perm=n_perm, seed=seed))

        # Add headroom and draw brackets at uniform heights
        top_needed1 = max(np.array(means_xyz) + np.array(stds_xyz)) * 1.5
        ax1.set_ylim(0, max(ax1.get_ylim()[1], top_needed1))
        draw_sig_brackets(ax1, x_pos1, pairs1, pvals1,
                          y_start_frac=0.70, step_frac=0.07, text_offset_frac=0.02,
                          fontsize=16, line_width=2)

    # ---------- Plot 2: combined ----------
    if bb_labels_comb and means_comb:
        x_pos2 = np.arange(len(bb_labels_comb))
        colors2 = [bb_colors.get(lbl.replace('BB', ''), 'lightgray') for lbl in bb_labels_comb]

        ax2.bar(
            x_pos2, means_comb, yerr=stds_comb, capsize=5,
            color=colors2, alpha=0.7, error_kw={'elinewidth': 2, 'capthick': 2}
        )

        if show_per_bar_values:
            for i, (m, s) in enumerate(zip(means_comb, stds_comb)):
                label_y = (m + s) + max(means_comb) * 0.06
                ax2.text(i, label_y, f'{m:.1f}±{s:.1f}%',
                         ha='center', va='bottom', fontsize=16)


        ax2.set_ylabel('Percentage [%]')
        ax2.set_title(f'AF2-Predicted MPNN Designs (Peptide)\n(within {DISTANCE_CUTOFF:.1f} Å of Wild Type Epitope)')
        ax2.grid(True, alpha=0.3, axis='y')

        # Use BB8..BB11 labels on the x-axis
        ax2.set_xticks(x_pos2, bb_labels_comb)

        # Pairwise BETWEEN-BAR tests
        pairs2 = [(i, i+1) for i in range(len(x_pos2)-1)] if pairwise_mode == "adjacent" \
                 else [(i, j) for i in range(len(x_pos2)) for j in range(i+1, len(x_pos2))]

        pvals2 = []
        for (i, j) in pairs2:
            bb_i = bb_labels_comb[i].replace('BB', '')
            bb_j = bb_labels_comb[j].replace('BB', '')
            g1 = bb_pct_comb.get(bb_i, [])
            g2 = bb_pct_comb.get(bb_j, [])
            pvals2.append(permutation_pvalue_diff_means(g1, g2, n_perm=n_perm, seed=seed))

        # Add headroom and draw brackets at uniform heights
        top_needed2 = max(np.array(means_comb) + np.array(stds_comb)) * 1.5
        ax2.set_ylim(0, max(ax2.get_ylim()[1], top_needed2))
        draw_sig_brackets(ax2, x_pos2, pairs2, pvals2,
                          y_start_frac=0.75, step_frac=0.07, text_offset_frac=0.02,
                          fontsize=16, line_width=2)

    plt.tight_layout()
    
    # Save figure
    save_path = output_path / 'comprehensive_spatial_comparison.svg'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    
    plt.show()

    # Return useful raw numbers for any downstream reporting
    return bb_pct_comb, bb_pct_xyz


def analyze_spatial_distribution(datasets, wt_coords, distance_cutoff, dataset_type="combined"):
    """Analyze spatial distribution relative to wild type, excluding mBG17 from calculations"""
    output_path = ensure_output_dir()
    
    spatial_stats = {}
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    colors = plt.cm.Set1(np.linspace(0, 1, len(datasets)))
    
    dataset_names = []
    within_cutoff_percentages = []
    
    for i, (name, df) in enumerate(datasets.items()):
        # Exclude mBG17 from the analysis (it's the reference point)
        df_filtered = df[df['Name'] != 'mBG17'].copy()
        
        if len(df_filtered) == 0:
            print(f"Warning: No data left after excluding mBG17 from {name}")
            continue
            
        # Calculate distances
        distances = df_filtered.apply(lambda row: calculate_distance(row, wt_coords), axis=1)
        
        # Calculate percentage within cutoff distance
        within_cutoff = (distances <= distance_cutoff).sum()
        pct_within_cutoff = within_cutoff / len(df_filtered) * 100
        
        spatial_stats[name] = {
            'total_peptides': len(df_filtered),
            'excluded_wt': len(df) - len(df_filtered),
            'within_cutoff': within_cutoff,
            'pct_within_cutoff': pct_within_cutoff,
            'distance_cutoff': distance_cutoff,
            'mean_distance': distances.mean(),
            'std_distance': distances.std(),
            'min_distance': distances.min(),
            'max_distance': distances.max()
        }
        
        dataset_names.append(name)
        within_cutoff_percentages.append(pct_within_cutoff)
    
    if not dataset_names:
        print("No valid datasets to plot.")
        return spatial_stats
    
    # Create bar chart
    bars = ax.bar(dataset_names, within_cutoff_percentages, color=colors[:len(dataset_names)])
    ax.set_ylabel('Percentage [%]')
    
    # Calculate and display mean ± std in title
    if len(within_cutoff_percentages) > 1:
        mean_pct = np.mean(within_cutoff_percentages)
        std_pct = np.std(within_cutoff_percentages, ddof=1)
        title = f'Percentage of Peptides within {distance_cutoff}Å of Wild Type (mBG17) - {dataset_type.title()} Data\nMean ± Std: {mean_pct:.1f} ± {std_pct:.1f}%'
    else:
        title = f'Percentage of Peptides within {distance_cutoff}Å of Wild Type (mBG17) - {dataset_type.title()} Data'
    
    ax.set_title(title)
    ax.set_ylim(0, 100)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    # Add percentage labels on bars
    for bar, pct in zip(bars, within_cutoff_percentages):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{pct:.1f}%', ha='center', va='bottom')
    
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    # Save figure
    save_path = output_path / f'spatial_distribution_{dataset_type}.svg'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    
    plt.show()
    
    # Add summary statistics
    if len(within_cutoff_percentages) > 1:
        spatial_stats['summary'] = {
            'mean_percentage': np.mean(within_cutoff_percentages),
            'std_percentage': np.std(within_cutoff_percentages, ddof=1),
            'n_datasets': len(within_cutoff_percentages)
        }
    
    return spatial_stats

def print_summary_statistics(plddt_stats_combined, spatial_stats_combined, spatial_stats_xyz_rfd, distance_cutoff, plddt_cutoff):
    """Print comprehensive summary statistics"""
    print("\n" + "="*80)
    print(f"COMPREHENSIVE DATASET SUMMARY (mBG17 excluded from all calculations)")
    print(f"Distance cutoff: {distance_cutoff}Å")
    print(f"pLDDT cutoff: {plddt_cutoff}")
    print("="*80)
    
    # Print overall summary statistics first
    if 'summary' in plddt_stats_combined:
        print(f"\nOVERALL SUMMARY STATISTICS:")
        print(f"  pLDDT Analysis (Combined Data):")
        print(f"    Mean percentage ≥ {plddt_cutoff}: {plddt_stats_combined['summary']['mean_percentage']:.1f} ± {plddt_stats_combined['summary']['std_percentage']:.1f}% (n={plddt_stats_combined['summary']['n_datasets']})")
    
    if 'summary' in spatial_stats_combined:
        print(f"  Spatial Analysis (Combined Data):")
        print(f"    Mean percentage within {distance_cutoff}Å: {spatial_stats_combined['summary']['mean_percentage']:.1f} ± {spatial_stats_combined['summary']['std_percentage']:.1f}% (n={spatial_stats_combined['summary']['n_datasets']})")
    
    if 'summary' in spatial_stats_xyz_rfd:
        print(f"  Spatial Analysis (XYZ_RFD Data):")
        print(f"    Mean percentage within {distance_cutoff}Å: {spatial_stats_xyz_rfd['summary']['mean_percentage']:.1f} ± {spatial_stats_xyz_rfd['summary']['std_percentage']:.1f}% (n={spatial_stats_xyz_rfd['summary']['n_datasets']})")
    
    # Print individual dataset details
    print(f"\nINDIVIDUAL DATASET DETAILS:")
    for dataset_name in plddt_stats_combined.keys():
        if dataset_name == 'summary':
            continue
            
        print(f"\n{dataset_name}:")
        print(f"  Combined Data:")
        print(f"    Analyzed peptides: {plddt_stats_combined[dataset_name]['total_peptides']} (excluded {plddt_stats_combined[dataset_name]['excluded_wt']} reference)")
        print(f"    pLDDT Statistics:")
        print(f"      Mean ± Std: {plddt_stats_combined[dataset_name]['mean_plddt']:.2f} ± {plddt_stats_combined[dataset_name]['std_plddt']:.2f}")
        print(f"      Percentage ≥ {plddt_cutoff}: {plddt_stats_combined[dataset_name]['pct_plddt_ge_cutoff']:.1f}%")
        
        if dataset_name in spatial_stats_combined:
            print(f"    Spatial Statistics:")
            print(f"      Mean distance from WT: {spatial_stats_combined[dataset_name]['mean_distance']:.2f} ± {spatial_stats_combined[dataset_name]['std_distance']:.2f} Å")
            print(f"      Distance range: {spatial_stats_combined[dataset_name]['min_distance']:.2f} - {spatial_stats_combined[dataset_name]['max_distance']:.2f} Å")
            print(f"      Percentage within {distance_cutoff}Å: {spatial_stats_combined[dataset_name]['pct_within_cutoff']:.1f}%")
        
        if dataset_name in spatial_stats_xyz_rfd:
            print(f"  XYZ_RFD Data (Spatial Only):")
            print(f"    Analyzed peptides: {spatial_stats_xyz_rfd[dataset_name]['total_peptides']} (excluded {spatial_stats_xyz_rfd[dataset_name]['excluded_wt']} reference)")
            print(f"    Spatial Statistics:")
            print(f"      Mean distance from WT: {spatial_stats_xyz_rfd[dataset_name]['mean_distance']:.2f} ± {spatial_stats_xyz_rfd[dataset_name]['std_distance']:.2f} Å")
            print(f"      Distance range: {spatial_stats_xyz_rfd[dataset_name]['min_distance']:.2f} - {spatial_stats_xyz_rfd[dataset_name]['max_distance']:.2f} Å")
            print(f"      Percentage within {distance_cutoff}Å: {spatial_stats_xyz_rfd[dataset_name]['pct_within_cutoff']:.1f}%")

def load_all_bb_datasets():
    """Load all BB datasets for comprehensive comparison"""
    all_bb_datasets = {}
    
    # Define all file paths
    bb_configs = {
        '8': {
            'combined': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-1/all_files/mBG17_BB8-1_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-2/all_files/mBG17_BB8-2_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-3/all_files/mBG17_BB8-3_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-4/all_files/mBG17_BB8-4_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-5/all_files/mBG17_BB8-5_combined_data.csv"
            ]
        },
        '9': {
            'combined': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-1/all_files/mBG17_BB9-1_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-2/all_files/mBG17_BB9-2_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-3/all_files/mBG17_BB9-3_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-4/all_files/mBG17_BB9-4_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-5/all_files/mBG17_BB9-5_combined_data.csv"
            ]
        },
        '10': {
            'combined': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv"
            ]
        },
        '11': {
            'combined': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-1/all_files/mBG17_BB11-1_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-2/all_files/mBG17_BB11-2_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-3/all_files/mBG17_BB11-3_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-4/all_files/mBG17_BB11-4_combined_data.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-5/all_files/mBG17_BB11-5_combined_data.csv"
            ]
        }
    }
    
    for bb_num, paths in bb_configs.items():
        datasets = {}
        for path in paths['combined']:
            try:
                df = pd.read_csv(path)
                dataset_name, _ = extract_bb_info_from_path(path)
                datasets[dataset_name] = df
                print(f"Loaded {dataset_name} for comparison: {len(df)} peptides")
            except FileNotFoundError:
                print(f"Warning: File not found - {path}")
            except Exception as e:
                print(f"Error loading file {path}: {e}")
        
        if datasets:
            all_bb_datasets[bb_num] = datasets
    
    return all_bb_datasets

def load_all_bb_datasets_xyz_rfd():
    """Load all BB xyz_rfd datasets for comprehensive comparison"""
    all_bb_datasets_xyz_rfd = {}
    
    # Define all file paths for xyz_rfd
    bb_configs_xyz_rfd = {
        '8': {
            'xyz_rfd': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-1/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-2/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-3/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-4/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB8/mBG17_BB8-5/all_files/xyz_rfd.csv"
            ]
        },
        '9': {
            'xyz_rfd': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-1/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-2/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-3/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-4/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-5/all_files/xyz_rfd.csv"
            ]
        },
        '10': {
            'xyz_rfd': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/xyz_rfd.csv"
            ]
        },
        '11': {
            'xyz_rfd': [
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-1/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-2/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-3/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-4/all_files/xyz_rfd.csv",
                "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB11/mBG17_BB11-5/all_files/xyz_rfd.csv"
            ]
        }
    }
    
    for bb_num, paths in bb_configs_xyz_rfd.items():
        datasets = {}
        for path in paths['xyz_rfd']:
            try:
                df = pd.read_csv(path)
                dataset_name, _ = extract_bb_info_from_path(path)
                datasets[dataset_name] = df
                print(f"Loaded {dataset_name} xyz_rfd for comparison: {len(df)} peptides")
            except FileNotFoundError:
                print(f"Warning: xyz_rfd file not found - {path}")
            except Exception as e:
                print(f"Error loading xyz_rfd file {path}: {e}")
        
        if datasets:
            all_bb_datasets_xyz_rfd[bb_num] = datasets
    
    return all_bb_datasets_xyz_rfd
def main():
    # Apply styling FIRST, before any plotting
    set_plot_style()
    
    # First, create comprehensive comparison across all BB sets
    print("="*80)
    print("LOADING ALL BB DATASETS FOR COMPREHENSIVE COMPARISON")
    print("="*80)
    all_bb_datasets = load_all_bb_datasets()
    
    if all_bb_datasets:
        print(f"\nCreating comprehensive pLDDT comparison across all BB sets...")
        create_comprehensive_plddt_comparison(all_bb_datasets)
        
        # Load xyz_rfd datasets
        all_bb_datasets_xyz_rfd = load_all_bb_datasets_xyz_rfd()
        
        # Find wild type coordinates for spatial analysis
        wt_coords = find_wild_type_coordinates(list(all_bb_datasets.values())[0])
        if wt_coords != (0.0, 0.0, 0.0):
            print(f"\nCreating comprehensive spatial distribution comparison across all BB sets...")
            create_comprehensive_spatial_comparison(all_bb_datasets, all_bb_datasets_xyz_rfd, wt_coords)
        else:
            print("Warning: Could not find wild type coordinates for comprehensive spatial analysis")
        
        # Create spatial scatter plots for BB8 and BB9 ONLY
        print(f"\nCreating spatial scatter plots for BB8 and BB9...")
        # Update OVERLAY_IMAGE_PATH if you have an image
        create_spatial_scatter_plots(all_bb_datasets, all_bb_datasets_xyz_rfd, 
                                    bb_numbers=['9', '10'], 
                                    overlay_image_path=OVERLAY_IMAGE_PATH if SHOW_OVERLAY else None)

    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
#%%