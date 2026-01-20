#%%
#!/usr/bin/env python3
"""
Enhanced Comparison Analysis with:
1. Bootstrap Confidence Intervals
2. Alignment Coverage Analysis
3. Win Rate Calculations
4. Effect Size (Cohen's d)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
import matplotlib as mpl

warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

# ==============================================================================
# CONFIGURATION - Update with your dataset paths
# ==============================================================================
DATASET_PAIRS = [
    {
        'name': 'BB10-1',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv'      ,
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    {
        'name': 'BB10-2',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    
    {
        'name': 'BB10-3',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    
    {
        'name': 'BB10-4',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    
    {
        'name': 'BB10-5',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    
    
    {
        'name': 'BB10f',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    
    {
        'name': 'BB10f2',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    
    # {
    #     'name': 'BBWT',
    #     'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
    #     'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    # },
    
]

OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/alignment_comparison_output'


# ==============================================================================
# DATA LOADING FUNCTIONS
# ==============================================================================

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
    
def load_mmalign_data(filepath):
    """Load MMalign data - ORIGINAL ALIGNMENT ONLY"""
    df = pd.read_csv(filepath)
    df_processed = pd.DataFrame({
        'Model': df['Model'],
        'RMSD': df['RMSD'],
        'TM_score': df['TM-score'],
        'Alignment': df['Structural Alignment'],
        'Method': 'MMalign'
    })
    
    def calculate_mmalign_aligned_length(alignment_str):
        if pd.notna(alignment_str):
            try:
                import ast
                parsed = ast.literal_eval(alignment_str)
                seq1 = parsed[0]  # Reference sequence
                seq2 = parsed[2]  # Query sequence
                
                # Count positions where BOTH have non-gap residues
                aligned_pairs = 0
                for i in range(min(len(seq1), len(seq2))):
                    if seq1[i] != '-' and seq2[i] != '-':
                        aligned_pairs += 1
                return aligned_pairs
            except:
                return 0
        return 0

    # Apply correct calculation
    df_processed['Aligned_Length'] = df_processed['Alignment'].apply(calculate_mmalign_aligned_length)
    return df_processed

def load_usalign_data(filepath):
    """Load USalign data - ORIGINAL ALIGNMENT ONLY"""
    df = pd.read_csv(filepath)
    df_processed = pd.DataFrame({
        'Model': df['Model'],
        'RMSD': df['RMSD'],
        'TM_score': df['TM-score'],
        'Aligned_Length': df['Aligned_Length'],
        'Alignment': df['Query_Peptide_Alignment'],
        'Method': 'USalign'
    })
    return df_processed

def merge_datasets(mmalign_df, usalign_df):
    """Merge datasets"""
    merged = pd.merge(mmalign_df, usalign_df, on='Model', suffixes=('_MMalign', '_USalign'))
    merged['TM_score_diff'] = merged['TM_score_MMalign'] - merged['TM_score_USalign']
    merged['RMSD_diff'] = merged['RMSD_MMalign'] - merged['RMSD_USalign']
    merged['AlignedLength_diff'] = merged['Aligned_Length_MMalign'] - merged['Aligned_Length_USalign']
    return merged

# ==============================================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ==============================================================================

def bootstrap_ci(data, n_bootstrap=10000, ci=95):
    """
    Calculate bootstrap confidence intervals for mean
    
    Parameters:
    -----------
    data : array-like
        Data to bootstrap
    n_bootstrap : int
        Number of bootstrap samples
    ci : float
        Confidence interval percentage (e.g., 95 for 95% CI)
    
    Returns:
    --------
    dict with mean, lower_ci, upper_ci, std_error
    """
    bootstrapped_means = []
    n = len(data)
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        sample = np.random.choice(data, size=n, replace=True)
        bootstrapped_means.append(np.mean(sample))
    
    bootstrapped_means = np.array(bootstrapped_means)
    
    alpha = (100 - ci) / 2
    lower_percentile = alpha
    upper_percentile = 100 - alpha
    
    return {
        'mean': np.mean(data),
        'lower_ci': np.percentile(bootstrapped_means, lower_percentile),
        'upper_ci': np.percentile(bootstrapped_means, upper_percentile),
        'std_error': np.std(bootstrapped_means),
        'bootstrap_std': np.std(bootstrapped_means)
    }

def bootstrap_difference_ci(data1, data2, n_bootstrap=10000, ci=95):
    """
    Bootstrap CI for difference between two groups
    """
    bootstrapped_diffs = []
    n = len(data1)
    
    for _ in range(n_bootstrap):
        sample1 = np.random.choice(data1, size=n, replace=True)
        sample2 = np.random.choice(data2, size=n, replace=True)
        bootstrapped_diffs.append(np.mean(sample1) - np.mean(sample2))
    
    bootstrapped_diffs = np.array(bootstrapped_diffs)
    
    alpha = (100 - ci) / 2
    lower_percentile = alpha
    upper_percentile = 100 - alpha
    
    return {
        'mean_diff': np.mean(data1) - np.mean(data2),
        'lower_ci': np.percentile(bootstrapped_diffs, lower_percentile),
        'upper_ci': np.percentile(bootstrapped_diffs, upper_percentile),
        'std_error': np.std(bootstrapped_diffs)
    }

# ==============================================================================
# EFFECT SIZE (COHEN'S D)
# ==============================================================================

def cohens_d(group1, group2):
    """
    Calculate Cohen's d effect size
    
    Interpretation:
    d < 0.2: Small effect
    d = 0.5: Medium effect
    d > 0.8: Large effect
    d > 1.2: Very large effect
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    # Cohen's d
    d = (np.mean(group1) - np.mean(group2)) / pooled_std
    
    # Interpretation
    if abs(d) < 0.2:
        interpretation = "Small"
    elif abs(d) < 0.5:
        interpretation = "Medium"
    elif abs(d) < 0.8:
        interpretation = "Large"
    elif abs(d) < 1.2:
        interpretation = "Very Large"
    else:
        interpretation = "Huge"
    
    return d, interpretation

# ==============================================================================
# BOOTSTRAP COHEN'S d (and optional Hedges' g)
# ==============================================================================

def bootstrap_cohens_d(group1, group2, n_bootstrap=10000, ci=95, use_hedges_g=False, random_state=None):
    """
    Bootstrap confidence interval for Cohen's d (or Hedges' g if use_hedges_g=True).

    Parameters
    ----------
    group1, group2 : array-like
        Independent samples (e.g., MMalign metric vs USalign metric).
    n_bootstrap : int
        Number of bootstrap resamples.
    ci : float
        Confidence level (e.g., 95 for 95% CI).
    use_hedges_g : bool
        If True, apply small-sample bias correction: g = J * d.
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    dict with keys: 'mean', 'lower_ci', 'upper_ci', 'std_error', 'estimator'
    """
    rng = np.random.default_rng(random_state)

    g1 = np.asarray(group1, dtype=float)
    g2 = np.asarray(group2, dtype=float)
    n1, n2 = len(g1), len(g2)

    # precompute J for Hedges' g (constant across resamples if n1,n2 fixed)
    if use_hedges_g:
        J = 1.0 - (3.0 / (4.0 * (n1 + n2) - 9.0))
    else:
        J = 1.0

    ds = []
    for _ in range(n_bootstrap):
        s1 = g1[rng.integers(0, n1, n1)]
        s2 = g2[rng.integers(0, n2, n2)]
        d_val, _ = cohens_d(s1, s2)     # uses pooled SD with ddof=1
        ds.append(J * d_val)

    ds = np.asarray(ds)
    alpha = (100 - ci) / 2.0
    return {
        'mean': float(np.mean(ds)),
        'lower_ci': float(np.percentile(ds, alpha)),
        'upper_ci': float(np.percentile(ds, 100 - alpha)),
        'std_error': float(np.std(ds, ddof=1)),
        'estimator': 'Hedges g' if use_hedges_g else "Cohen's d"
    }

# ==============================================================================
# WIN RATE ANALYSIS
# ==============================================================================

def calculate_win_rates(merged_df):
    """Calculate win rates for each method"""
    total = len(merged_df)
    
    # TM-score wins (higher is better)
    mm_tm_wins = (merged_df['TM_score_MMalign'] > merged_df['TM_score_USalign']).sum()
    us_tm_wins = (merged_df['TM_score_USalign'] > merged_df['TM_score_MMalign']).sum()
    tm_ties = total - mm_tm_wins - us_tm_wins
    
    # RMSD wins (lower is better)
    mm_rmsd_wins = (merged_df['RMSD_MMalign'] < merged_df['RMSD_USalign']).sum()
    us_rmsd_wins = (merged_df['RMSD_USalign'] < merged_df['RMSD_MMalign']).sum()
    rmsd_ties = total - mm_rmsd_wins - us_rmsd_wins
    
    # Overall wins (win on both metrics)
    mm_both_wins = ((merged_df['TM_score_MMalign'] > merged_df['TM_score_USalign']) & 
                    (merged_df['RMSD_MMalign'] < merged_df['RMSD_USalign'])).sum()
    us_both_wins = ((merged_df['TM_score_USalign'] > merged_df['TM_score_MMalign']) & 
                    (merged_df['RMSD_USalign'] < merged_df['RMSD_MMalign'])).sum()
    
    # When USalign wins, by how much?
    us_tm_advantage = merged_df[merged_df['TM_score_USalign'] > merged_df['TM_score_MMalign']]['TM_score_diff'].abs().mean()
    mm_tm_advantage = merged_df[merged_df['TM_score_MMalign'] > merged_df['TM_score_USalign']]['TM_score_diff'].abs().mean()
    
    us_rmsd_advantage = merged_df[merged_df['RMSD_USalign'] < merged_df['RMSD_MMalign']]['RMSD_diff'].abs().mean()
    mm_rmsd_advantage = merged_df[merged_df['RMSD_MMalign'] < merged_df['RMSD_USalign']]['RMSD_diff'].abs().mean()
    
    return {
        'total': total,
        'tm_score': {
            'MMalign_wins': mm_tm_wins,
            'USalign_wins': us_tm_wins,
            'ties': tm_ties,
            'MMalign_win_pct': 100 * mm_tm_wins / total,
            'USalign_win_pct': 100 * us_tm_wins / total,
            'MMalign_avg_advantage': mm_tm_advantage if mm_tm_wins > 0 else 0,
            'USalign_avg_advantage': us_tm_advantage if us_tm_wins > 0 else 0
        },
        'rmsd': {
            'MMalign_wins': mm_rmsd_wins,
            'USalign_wins': us_rmsd_wins,
            'ties': rmsd_ties,
            'MMalign_win_pct': 100 * mm_rmsd_wins / total,
            'USalign_win_pct': 100 * us_rmsd_wins / total,
            'MMalign_avg_advantage': mm_rmsd_advantage if mm_rmsd_wins > 0 else 0,
            'USalign_avg_advantage': us_rmsd_advantage if us_rmsd_wins > 0 else 0
        },
        'both_metrics': {
            'MMalign_wins': mm_both_wins,
            'USalign_wins': us_both_wins,
            'MMalign_win_pct': 100 * mm_both_wins / total,
            'USalign_win_pct': 100 * us_both_wins / total
        }
    }

# ==============================================================================
# COMPREHENSIVE ANALYSIS
# ==============================================================================

def comprehensive_analysis(merged_df, dataset_name):
    """Perform all enhanced analyses"""
    
    results = {
        'dataset_name': dataset_name,
        'n_structures': len(merged_df)
    }
    
    print(f"\n{'='*80}")
    print(f"Analyzing: {dataset_name}")
    print(f"{'='*80}")
    
    # 1. Bootstrap Confidence Intervals
    print("\n1. Bootstrap Confidence Intervals (10,000 samples)...")
    
    # TM-score bootstrap
    tm_mm_boot = bootstrap_ci(merged_df['TM_score_MMalign'])
    tm_us_boot = bootstrap_ci(merged_df['TM_score_USalign'])
    tm_diff_boot = bootstrap_difference_ci(merged_df['TM_score_MMalign'], 
                                          merged_df['TM_score_USalign'])
    
    results['tm_score_bootstrap'] = {
        'MMalign': tm_mm_boot,
        'USalign': tm_us_boot,
        'difference': tm_diff_boot
    }
    
    # RMSD bootstrap
    rmsd_mm_boot = bootstrap_ci(merged_df['RMSD_MMalign'])
    rmsd_us_boot = bootstrap_ci(merged_df['RMSD_USalign'])
    rmsd_diff_boot = bootstrap_difference_ci(merged_df['RMSD_MMalign'], 
                                             merged_df['RMSD_USalign'])
    
    results['rmsd_bootstrap'] = {
        'MMalign': rmsd_mm_boot,
        'USalign': rmsd_us_boot,
        'difference': rmsd_diff_boot
    }
    
    # Alignment length bootstrap
    alen_mm_boot = bootstrap_ci(merged_df['Aligned_Length_MMalign'])
    alen_us_boot = bootstrap_ci(merged_df['Aligned_Length_USalign'])
    
    results['aligned_length_bootstrap'] = {
        'MMalign': alen_mm_boot,
        'USalign': alen_us_boot
    }
    
    # 2. Effect Sizes
    print("2. Calculating Effect Sizes (Cohen's d)...")
    
    tm_cohens_d, tm_interpretation = cohens_d(merged_df['TM_score_MMalign'], 
                                              merged_df['TM_score_USalign'])
    rmsd_cohens_d, rmsd_interpretation = cohens_d(merged_df['RMSD_MMalign'], 
                                                   merged_df['RMSD_USalign'])
    
    results['effect_sizes'] = {
        'tm_score': {'cohens_d': tm_cohens_d, 'interpretation': tm_interpretation},
        'rmsd': {'cohens_d': rmsd_cohens_d, 'interpretation': rmsd_interpretation}
    }
    
    # 2b. Bootstrap CIs for effect sizes (Cohen's d; set use_hedges_g=True if you prefer g)
    tm_d_boot = bootstrap_cohens_d(merged_df['TM_score_MMalign'],
                                   merged_df['TM_score_USalign'],
                                   n_bootstrap=10000, ci=95, use_hedges_g=False)

    rmsd_d_boot = bootstrap_cohens_d(merged_df['RMSD_MMalign'],
                                     merged_df['RMSD_USalign'],
                                     n_bootstrap=10000, ci=95, use_hedges_g=False)

    results['effect_sizes_bootstrap'] = {
        'tm_score': tm_d_boot,
        'rmsd': rmsd_d_boot
    }

    
    # 3. Win Rates
    print("3. Calculating Win Rates...")
    
    win_rates = calculate_win_rates(merged_df)
    results['win_rates'] = win_rates
    
    # 4. Alignment Coverage Statistics
    print("4. Analyzing Alignment Coverage...")
    
    results['coverage'] = {
        'MMalign': {
            'mean': merged_df['Aligned_Length_MMalign'].mean(),
            'median': merged_df['Aligned_Length_MMalign'].median(),
            'std': merged_df['Aligned_Length_MMalign'].std(),
            'min': merged_df['Aligned_Length_MMalign'].min(),
            'max': merged_df['Aligned_Length_MMalign'].max()
        },
        'USalign': {
            'mean': merged_df['Aligned_Length_USalign'].mean(),
            'median': merged_df['Aligned_Length_USalign'].median(),
            'std': merged_df['Aligned_Length_USalign'].std(),
            'min': merged_df['Aligned_Length_USalign'].min(),
            'max': merged_df['Aligned_Length_USalign'].max()
        }
    }
    
    return results

# ==============================================================================
# VISUALIZATION FUNCTIONS
# ==============================================================================
def create_bootstrap_plots(results_for_plots, output_dir):
    """TM-score & RMSD bars with 95% CIs; annotate p-values ONLY for BB10."""
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)

    dataset_names = [r['dataset_name'] for r in results_for_plots]
    n = len(dataset_names); x = np.arange(n); width = 0.35

    tm_mm_mean = [r['tm_score_bootstrap']['MMalign']['mean'] for r in results_for_plots]
    tm_mm_lo   = [r['tm_score_bootstrap']['MMalign']['lower_ci'] for r in results_for_plots]
    tm_mm_up   = [r['tm_score_bootstrap']['MMalign']['upper_ci'] for r in results_for_plots]
    tm_us_mean = [r['tm_score_bootstrap']['USalign']['mean'] for r in results_for_plots]
    tm_us_lo   = [r['tm_score_bootstrap']['USalign']['lower_ci'] for r in results_for_plots]
    tm_us_up   = [r['tm_score_bootstrap']['USalign']['upper_ci'] for r in results_for_plots]

    rmsd_mm_mean = [r['rmsd_bootstrap']['MMalign']['mean'] for r in results_for_plots]
    rmsd_mm_lo   = [r['rmsd_bootstrap']['MMalign']['lower_ci'] for r in results_for_plots]
    rmsd_mm_up   = [r['rmsd_bootstrap']['MMalign']['upper_ci'] for r in results_for_plots]
    rmsd_us_mean = [r['rmsd_bootstrap']['USalign']['mean'] for r in results_for_plots]
    rmsd_us_lo   = [r['rmsd_bootstrap']['USalign']['lower_ci'] for r in results_for_plots]
    rmsd_us_up   = [r['rmsd_bootstrap']['USalign']['upper_ci'] for r in results_for_plots]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # --- TM-score ---
    axes[0].bar(x - width/2, tm_mm_mean, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[0].errorbar(x - width/2, tm_mm_mean,
                     yerr=[np.array(tm_mm_mean) - np.array(tm_mm_lo),
                           np.array(tm_mm_up) - np.array(tm_mm_mean)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    axes[0].bar(x + width/2, tm_us_mean, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[0].errorbar(x + width/2, tm_us_mean,
                     yerr=[np.array(tm_us_mean) - np.array(tm_us_lo),
                           np.array(tm_us_up) - np.array(tm_us_mean)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    axes[0].set_xlabel('Dataset'); axes[0].set_ylabel('Mean TM-score')
    axes[0].set_title('TM-score (95% Bootstrap CIs) — BB10 pooled')
    axes[0].set_xticks(x); axes[0].set_xticklabels(dataset_names)
    axes[0].legend(); axes[0].grid(True, alpha=0.3, axis='y')
    
    # --- RMSD ---
    axes[1].bar(x - width/2, rmsd_mm_mean, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[1].errorbar(x - width/2, rmsd_mm_mean,
                     yerr=[np.array(rmsd_mm_mean) - np.array(rmsd_mm_lo),
                           np.array(rmsd_mm_up) - np.array(rmsd_mm_mean)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    axes[1].bar(x + width/2, rmsd_us_mean, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[1].errorbar(x + width/2, rmsd_us_mean,
                     yerr=[np.array(rmsd_us_mean) - np.array(rmsd_us_lo),
                           np.array(rmsd_us_up) - np.array(rmsd_us_mean)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    axes[1].set_xlabel('Dataset'); axes[1].set_ylabel('Mean RMSD (Å)')
    axes[1].set_title('RMSD (95% Bootstrap CIs) — BB10 pooled')
    axes[1].set_xticks(x); axes[1].set_xticklabels(dataset_names)
    axes[1].legend(); axes[1].grid(True, alpha=0.3, axis='y')


    plt.tight_layout()
    plt.savefig(output_dir / 'bootstrap_confidence_intervals.svg', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: bootstrap_confidence_intervals.svg")

def create_coverage_plots(results_for_plots, output_dir):
    """Alignment coverage comparison; annotate p-value ONLY for BB10."""
    output_dir = Path(output_dir)

    dataset_names = [r['dataset_name'] for r in results_for_plots]
    x = np.arange(len(dataset_names)); width = 0.35

    mm_cov = [r['coverage']['MMalign']['mean'] for r in results_for_plots]
    us_cov = [r['coverage']['USalign']['mean'] for r in results_for_plots]
    mm_std = [r['coverage']['MMalign']['std'] for r in results_for_plots]
    us_std = [r['coverage']['USalign']['std'] for r in results_for_plots]

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(x - width/2, mm_cov, width, label='MMalign', alpha=0.8, color='#5B9BD5', yerr=mm_std, capsize=5)
    ax.bar(x + width/2, us_cov, width, label='USalign', alpha=0.8, color='#ED7D31', yerr=us_std, capsize=5)

    ax.set_xlabel('Dataset'); ax.set_ylabel('Mean Aligned Length (residues)')
    ax.set_title('Alignment Coverage Comparison — BB10 pooled')
    ax.set_xticks(x); ax.set_xticklabels(dataset_names)
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_dir / 'alignment_coverage_comparison.svg', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: alignment_coverage_comparison.svg")


def create_win_rate_plots(results_for_plots, output_dir):
    """Create win rate visualization"""
    output_dir = Path(output_dir)
    
    dataset_names = [r['dataset_name'] for r in results_for_plots]
    n_datasets = len(dataset_names)
    
    # Win rates
    tm_mm_wins = [r['win_rates']['tm_score']['MMalign_win_pct'] for r in results_for_plots]
    tm_us_wins = [r['win_rates']['tm_score']['USalign_win_pct'] for r in results_for_plots]
    
    rmsd_mm_wins = [r['win_rates']['rmsd']['MMalign_win_pct'] for r in results_for_plots]
    rmsd_us_wins = [r['win_rates']['rmsd']['USalign_win_pct'] for r in results_for_plots]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    x = np.arange(n_datasets)
    width = 0.35
    
    # TM-score win rates
    axes[0].bar(x - width/2, tm_mm_wins, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[0].bar(x + width/2, tm_us_wins, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[0].axhline(50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='50% (tie)')
    axes[0].set_xlabel('Dataset',  fontweight='bold')
    axes[0].set_ylabel('Win Rate (%)',  fontweight='bold')
    axes[0].set_title('TM-score Win Rates',  fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_ylim([0, 105])
    
    # RMSD win rates
    axes[1].bar(x - width/2, rmsd_mm_wins, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[1].bar(x + width/2, rmsd_us_wins, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[1].axhline(50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='50% (tie)')
    axes[1].set_xlabel('Dataset',  fontweight='bold')
    axes[1].set_ylabel('Win Rate (%)',  fontweight='bold')
    axes[1].set_title('RMSD Win Rates (Lower is Better)',  fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'win_rate_comparison.svg', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: win_rate_comparison.svg")

def create_effect_size_plot(results_for_plots, output_dir):
    """Cohen's d for TM and RMSD, with bootstrap CIs; annotate p ONLY for BB10."""
    output_dir = Path(output_dir)

    dataset_names = [r['dataset_name'] for r in results_for_plots]
    x = np.arange(len(dataset_names))

    tm_d  = [r['effect_sizes']['tm_score']['cohens_d'] for r in results_for_plots]
    rmsd_d = [r['effect_sizes']['rmsd']['cohens_d'] for r in results_for_plots]
    tm_lo = [r['effect_sizes_bootstrap']['tm_score']['lower_ci'] for r in results_for_plots]
    tm_up = [r['effect_sizes_bootstrap']['tm_score']['upper_ci'] for r in results_for_plots]
    rm_lo = [r['effect_sizes_bootstrap']['rmsd']['lower_ci'] for r in results_for_plots]
    rm_up = [r['effect_sizes_bootstrap']['rmsd']['upper_ci'] for r in results_for_plots]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # TM d
    colors_tm = ['green' if d < 0 else 'red' for d in tm_d]
    axes[0].bar(x, tm_d, alpha=0.7, color=colors_tm)
    axes[0].errorbar(x, tm_d,
        yerr=[np.array(tm_d) - np.array(tm_lo), np.array(tm_up) - np.array(tm_d)],
        fmt='none', ecolor='black', elinewidth=1.3, capsize=4, alpha=0.9)
    axes[0].axhline(0, color='black', linewidth=0.5)
    axes[0].axhline(0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='|d|=0.8')
    axes[0].axhline(-0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5)
    axes[0].set_title("Effect Size: TM-score (neg = USalign better)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(dataset_names); axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].legend()

    # # Annotate p only for BB10 (use paired t-test on TM)
    # for i, r in enumerate(results_for_plots):
    #     if r['dataset_name'] == COMBINED_NAME and 'p_values' in r:
    #         p = r['p_values'].get('tm_score', np.nan)
    #         y = max(tm_up[i], tm_d[i]) + 0.15
    #         axes[0].text(i, y, f"{format_p(p)}", ha='center', va='bottom', fontsize=10)

    # RMSD d
    colors_r = ['green' if d > 0 else 'red' for d in rmsd_d]
    axes[1].bar(x, rmsd_d, alpha=0.7, color=colors_r)
    axes[1].errorbar(x, rmsd_d,
        yerr=[np.array(rmsd_d) - np.array(rm_lo), np.array(rm_up) - np.array(rmsd_d)],
        fmt='none', ecolor='black', elinewidth=1.3, capsize=4, alpha=0.9)
    axes[1].axhline(0, color='black', linewidth=0.5)
    axes[1].axhline(0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='|d|=0.8')
    axes[1].axhline(-0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].set_title("Effect Size: RMSD (pos = USalign better)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(dataset_names); axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].legend()

    # # Annotate p only for BB10 (use paired t-test on RMSD)
    # for i, r in enumerate(results_for_plots):
    #     if r['dataset_name'] == COMBINED_NAME and 'p_values' in r:
    #         p = r['p_values'].get('rmsd', np.nan)
    #         y = max(rm_up[i], rmsd_d[i]) + 0.15
    #         axes[1].text(i, y, f"{format_p(p)}", ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'effect_sizes_cohens_d.svg', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: effect_sizes_cohens_d.svg")


# ==============================================================================
# REPORT GENERATION
# ==============================================================================

def generate_enhanced_report(all_results, output_file):
    """Generate comprehensive report with all analyses"""
    
    with open(output_file, 'w') as f:
        f.write("="*100 + "\n")
        f.write("ENHANCED ALIGNMENT COMPARISON REPORT\n")
        f.write("MMalign vs USalign - Comprehensive Statistical Analysis\n")
        f.write("="*100 + "\n\n")
        
        f.write(f"Total datasets analyzed: {len(all_results)}\n")
        f.write(f"Bootstrap samples: 10,000 per metric\n")
        f.write(f"Confidence interval: 95%\n\n")
        
        # Per-dataset analysis
        for result in all_results:
            f.write("\n" + "="*100 + "\n")
            f.write(f"DATASET: {result['dataset_name']}\n")
            f.write(f"Structures: {result['n_structures']}\n")
            f.write("="*100 + "\n\n")
            
            # 1. Bootstrap Confidence Intervals
            f.write("-"*100 + "\n")
            f.write("1. BOOTSTRAP CONFIDENCE INTERVALS (95% CI)\n")
            f.write("-"*100 + "\n\n")
            
            f.write("TM-SCORE:\n")
            tm_mm = result['tm_score_bootstrap']['MMalign']
            tm_us = result['tm_score_bootstrap']['USalign']
            tm_diff = result['tm_score_bootstrap']['difference']
            
            f.write(f"  MMalign: {tm_mm['mean']:.4f} [{tm_mm['lower_ci']:.4f}, {tm_mm['upper_ci']:.4f}]\n")
            f.write(f"  USalign: {tm_us['mean']:.4f} [{tm_us['lower_ci']:.4f}, {tm_us['upper_ci']:.4f}]\n")
            f.write(f"  Difference (MM-US): {tm_diff['mean_diff']:.4f} [{tm_diff['lower_ci']:.4f}, {tm_diff['upper_ci']:.4f}]\n")
            f.write(f"  → CI does NOT include zero: {tm_diff['lower_ci'] * tm_diff['upper_ci'] > 0}\n\n")
            
            f.write("RMSD:\n")
            rmsd_mm = result['rmsd_bootstrap']['MMalign']
            rmsd_us = result['rmsd_bootstrap']['USalign']
            rmsd_diff = result['rmsd_bootstrap']['difference']
            
            f.write(f"  MMalign: {rmsd_mm['mean']:.4f} Å [{rmsd_mm['lower_ci']:.4f}, {rmsd_mm['upper_ci']:.4f}]\n")
            f.write(f"  USalign: {rmsd_us['mean']:.4f} Å [{rmsd_us['lower_ci']:.4f}, {rmsd_us['upper_ci']:.4f}]\n")
            f.write(f"  Difference (MM-US): {rmsd_diff['mean_diff']:.4f} Å [{rmsd_diff['lower_ci']:.4f}, {rmsd_diff['upper_ci']:.4f}]\n")
            f.write(f"  → CI does NOT include zero: {rmsd_diff['lower_ci'] * rmsd_diff['upper_ci'] > 0}\n\n")
            
            # 2. Effect Sizes
            f.write("-"*100 + "\n")
            f.write("2. EFFECT SIZES (Cohen's d)\n")
            f.write("-"*100 + "\n\n")
            
            tm_d = result['effect_sizes']['tm_score']
            rmsd_d = result['effect_sizes']['rmsd']
            
            f.write(f"TM-score Cohen's d: {tm_d['cohens_d']:.4f} ({tm_d['interpretation']})\n")
            f.write(f"RMSD Cohen's d: {rmsd_d['cohens_d']:.4f} ({rmsd_d['interpretation']})\n\n")
            
            f.write("Interpretation:\n")
            f.write("  |d| < 0.2: Small effect\n")
            f.write("  |d| = 0.5: Medium effect\n")
            f.write("  |d| = 0.8: Large effect\n")
            f.write("  |d| > 1.2: Very large to huge effect\n\n")
            
            # Bootstrap CI for effect sizes
            tm_d_boot = result['effect_sizes_bootstrap']['tm_score']
            rmsd_d_boot = result['effect_sizes_bootstrap']['rmsd']

            f.write(f"TM-score d bootstrap 95% CI: [{tm_d_boot['lower_ci']:.3f}, {tm_d_boot['upper_ci']:.3f}] "
                    f"(mean boot d = {tm_d_boot['mean']:.3f})\n")
            f.write(f"RMSD d bootstrap 95% CI:    [{rmsd_d_boot['lower_ci']:.3f}, {rmsd_d_boot['upper_ci']:.3f}] "
                    f"(mean boot d = {rmsd_d_boot['mean']:.3f})\n\n")

            
            # 3. Win Rates
            f.write("-"*100 + "\n")
            f.write("3. WIN RATES\n")
            f.write("-"*100 + "\n\n")
            
            wr = result['win_rates']
            
            f.write("TM-SCORE (higher is better):\n")
            f.write(f"  MMalign wins: {wr['tm_score']['MMalign_wins']}/{wr['total']} ({wr['tm_score']['MMalign_win_pct']:.1f}%)\n")
            f.write(f"  USalign wins: {wr['tm_score']['USalign_wins']}/{wr['total']} ({wr['tm_score']['USalign_win_pct']:.1f}%)\n")
            f.write(f"  Ties: {wr['tm_score']['ties']}\n")
            if wr['tm_score']['USalign_wins'] > 0:
                f.write(f"  When USalign wins, avg advantage: +{wr['tm_score']['USalign_avg_advantage']:.4f}\n")
            if wr['tm_score']['MMalign_wins'] > 0:
                f.write(f"  When MMalign wins, avg advantage: +{wr['tm_score']['MMalign_avg_advantage']:.4f}\n")
            f.write("\n")
            
            f.write("RMSD (lower is better):\n")
            f.write(f"  MMalign wins: {wr['rmsd']['MMalign_wins']}/{wr['total']} ({wr['rmsd']['MMalign_win_pct']:.1f}%)\n")
            f.write(f"  USalign wins: {wr['rmsd']['USalign_wins']}/{wr['total']} ({wr['rmsd']['USalign_win_pct']:.1f}%)\n")
            f.write(f"  Ties: {wr['rmsd']['ties']}\n")
            if wr['rmsd']['USalign_wins'] > 0:
                f.write(f"  When USalign wins, avg advantage: -{wr['rmsd']['USalign_avg_advantage']:.4f} Å\n")
            if wr['rmsd']['MMalign_wins'] > 0:
                f.write(f"  When MMalign wins, avg advantage: -{wr['rmsd']['MMalign_avg_advantage']:.4f} Å\n")
            f.write("\n")
            
            f.write("BOTH METRICS (win on both TM-score AND RMSD):\n")
            f.write(f"  MMalign: {wr['both_metrics']['MMalign_wins']}/{wr['total']} ({wr['both_metrics']['MMalign_win_pct']:.1f}%)\n")
            f.write(f"  USalign: {wr['both_metrics']['USalign_wins']}/{wr['total']} ({wr['both_metrics']['USalign_win_pct']:.1f}%)\n\n")
            
            # 4. Alignment Coverage
            f.write("-"*100 + "\n")
            f.write("4. ALIGNMENT COVERAGE\n")
            f.write("-"*100 + "\n\n")
            
            cov = result['coverage']
            alen_mm = result['aligned_length_bootstrap']['MMalign']
            alen_us = result['aligned_length_bootstrap']['USalign']
            
            f.write(f"MMalign: {cov['MMalign']['mean']:.2f} ± {cov['MMalign']['std']:.2f} residues\n")
            f.write(f"  95% CI: [{alen_mm['lower_ci']:.2f}, {alen_mm['upper_ci']:.2f}]\n")
            f.write(f"  Range: [{cov['MMalign']['min']:.0f}, {cov['MMalign']['max']:.0f}]\n\n")
            
            f.write(f"USalign: {cov['USalign']['mean']:.2f} ± {cov['USalign']['std']:.2f} residues\n")
            f.write(f"  95% CI: [{alen_us['lower_ci']:.2f}, {alen_us['upper_ci']:.2f}]\n")
            f.write(f"  Range: [{cov['USalign']['min']:.0f}, {cov['USalign']['max']:.0f}]\n\n")
            
            coverage_diff = cov['MMalign']['mean'] - cov['USalign']['mean']
            f.write(f"Difference: {coverage_diff:+.2f} residues ")
            if coverage_diff > 0:
                f.write("(MMalign aligns more residues)\n\n")
            else:
                f.write("(USalign aligns more residues)\n\n")
        
        # Summary across all datasets
        f.write("\n" + "="*100 + "\n")
        f.write("SUMMARY ACROSS ALL DATASETS\n")
        f.write("="*100 + "\n\n")
        
        us_tm_wins = sum(1 for r in all_results if r['win_rates']['tm_score']['USalign_win_pct'] > 50)
        us_rmsd_wins = sum(1 for r in all_results if r['win_rates']['rmsd']['USalign_win_pct'] > 50)
        
        f.write(f"Datasets where USalign wins (TM-score): {us_tm_wins}/{len(all_results)}\n")
        f.write(f"Datasets where USalign wins (RMSD): {us_rmsd_wins}/{len(all_results)}\n\n")
        
        avg_tm_effect = np.mean([r['effect_sizes']['tm_score']['cohens_d'] for r in all_results])
        avg_rmsd_effect = np.mean([r['effect_sizes']['rmsd']['cohens_d'] for r in all_results])
        
        f.write(f"Average Cohen's d (TM-score): {avg_tm_effect:.4f}\n")
        f.write(f"Average Cohen's d (RMSD): {avg_rmsd_effect:.4f}\n\n")
        
        f.write("="*100 + "\n")


# --- Combine BB10 replicates into one pooled dataset ----


BB10_REPS = ['BB10-1','BB10-2','BB10-3','BB10-4','BB10-5']
COMBINED_NAME = 'BB10'  # label used in plots

def build_combined_bb10_df():
    merged_all = []
    for cfg in DATASET_PAIRS:
        if cfg['name'] in BB10_REPS:
            mm_df = load_mmalign_data(cfg['mmalign'])
            us_df = load_usalign_data(cfg['usalign'])
            merged_all.append(merge_datasets(mm_df, us_df))
    if not merged_all:
        return None
    return pd.concat(merged_all, ignore_index=True)

from scipy.stats import ttest_rel

def paired_p_values_all(merged_df):
    """Paired t-tests for TM, RMSD, and Aligned Length (MMalign vs USalign)."""
    t_tm,   p_tm   = ttest_rel(merged_df['TM_score_MMalign'],    merged_df['TM_score_USalign'],    nan_policy='omit')
    t_rmsd, p_rmsd = ttest_rel(merged_df['RMSD_MMalign'],        merged_df['RMSD_USalign'],        nan_policy='omit')
    t_al,   p_al   = ttest_rel(merged_df['Aligned_Length_MMalign'], merged_df['Aligned_Length_USalign'], nan_policy='omit')
    return {'tm_score': p_tm, 'rmsd': p_rmsd, 'aligned_length': p_al}

def format_p(p):
    if np.isnan(p): 
        return "p = n/a"
    if p < 1e-4:
        return "p < 1e-4"
    return f"p = {p:.3e}"
from scipy.stats import f_oneway, kruskal

BB10_REPS = ['BB10-1','BB10-2','BB10-3','BB10-4','BB10-5']

def _groups_from_map(merged_dfs_map, rep_names, col):
    """Collect non-NaN arrays for each replicate for the given column."""
    groups = []
    for n in rep_names:
        if n not in merged_dfs_map:
            continue
        g = merged_dfs_map[n][col]
        g = pd.to_numeric(g, errors='coerce').dropna().values
        if g.size > 0:
            groups.append(g)
    return groups

def anova_or_kruskal(groups, prefer_nonparam=False):
    """
    Run one-way ANOVA (default). If prefer_nonparam=True or any group has <~8 samples,
    fall back to Kruskal–Wallis (more robust).
    Returns (test_name, stat, pval).
    """
    if len(groups) < 2:
        return ("n/a", float('nan'), float('nan'))
    small_sample = any(len(g) < 8 for g in groups)
    if prefer_nonparam or small_sample:
        stat, p = kruskal(*groups)
        return ("Kruskal", stat, p)
    else:
        stat, p = f_oneway(*groups)
        return ("ANOVA", stat, p)

def print_pooling_validity_table(merged_dfs_map, alpha=0.05, prefer_nonparam=False):
    """
    For BB10-1..5, test if replicates are consistent within each method (MM vs US).
    Prints a table with p-values for TM, RMSD, and Aligned Length.
    """
    # metric → (MM column, US column, nice label)
    metrics = [
        ('TM_score_MMalign',         'TM_score_USalign',         'TM-score'),
        ('RMSD_MMalign',             'RMSD_USalign',             'RMSD'),
        ('Aligned_Length_MMalign',   'Aligned_Length_USalign',   'Aligned Length'),
    ]

    print("\n" + "="*80)
    print("POOLING VALIDITY: BB10-1 .. BB10-5 (within-method replicate consistency)")
    print("="*80)
    header = f"{'Metric':<18}{'Test(MM)':>10}{'p_MM':>12}{'Test(US)':>10}{'p_US':>12}{'Combine?':>12}"
    print(header)
    print("-"*74)

    for mm_col, us_col, label in metrics:
        g_mm = _groups_from_map(merged_dfs_map, BB10_REPS, mm_col)
        g_us = _groups_from_map(merged_dfs_map, BB10_REPS, us_col)

        test_mm, stat_mm, p_mm = anova_or_kruskal(g_mm, prefer_nonparam=prefer_nonparam)
        test_us, stat_us, p_us = anova_or_kruskal(g_us, prefer_nonparam=prefer_nonparam)

        ok = (pd.notna(p_mm) and p_mm >= alpha) and (pd.notna(p_us) and p_us >= alpha)
        decision = "Yes" if ok else "Check"

        def pfmt(p):
            if pd.isna(p): return "n/a"
            return f"{p:.3e}"

        print(f"{label:<18}{test_mm:>10}{pfmt(p_mm):>12}{test_us:>10}{pfmt(p_us):>12}{decision:>12}")

    print("-"*74)
    print(f"Rule: Combine when p_MM ≥ {alpha} AND p_US ≥ {alpha} (no replicate effect).")
    print("="*80 + "\n")



# ==============================================================================
# MAIN WORKFLOW
# ==============================================================================


def main():
    set_plot_style()
    print("\n" + "="*80)
    print("ENHANCED ALIGNMENT COMPARISON ANALYSIS")
    print("="*80)

    all_results = []
    merged_dfs_map = {}  # keep merged dfs by dataset name

    # Analyze each dataset (as before)
    for dataset_config in DATASET_PAIRS:
        mmalign_df = load_mmalign_data(dataset_config['mmalign'])
        usalign_df = load_usalign_data(dataset_config['usalign'])
        merged_df = merge_datasets(mmalign_df, usalign_df)
        merged_dfs_map[dataset_config['name']] = merged_df

        results = comprehensive_analysis(merged_df, dataset_config['name'])
        all_results.append(results)

    # --- Check if BB10-1..5 can be pooled (within-method consistency) ---
    print_pooling_validity_table(merged_dfs_map, alpha=0.05, prefer_nonparam=False)


    # --- Build the combined BB10 pooled dataset & results (recompute everything) ---
    combined_df = build_combined_bb10_df()
    if combined_df is None:
        raise RuntimeError("Could not build the combined BB10 dataset; check file paths.")
    combined_results = comprehensive_analysis(combined_df, COMBINED_NAME)

    # Attach p-values ONLY for BB10 (as requested)
    combined_results['p_values'] = paired_p_values_all(combined_df)

    # Prepare plotting list: BB10 (pooled) + other sets WITHOUT p-values
    results_for_plots = [combined_results]
    for name in ['BB10f', 'BB10f2', 'BBWT']:
        # include only if analyzed
        try:
            res = next(r for r in all_results if r['dataset_name'] == name)
            results_for_plots.append(res)  # no p-values added for these
        except StopIteration:
            pass

    # OUTPUTS
    output_dir = Path(OUTPUT_DIR); output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("Creating Visualizations (BB10 pooled; p-values only for BB10)...")
    print(f"{'='*80}\n")

    create_bootstrap_plots(results_for_plots, output_dir)    # TM & RMSD; p only on BB10
    create_coverage_plots(results_for_plots, output_dir)     # Aligned length; p only on BB10
    create_win_rate_plots(results_for_plots, output_dir)     # No p-values here
    create_effect_size_plot(results_for_plots, output_dir)   # Cohen's d; p only on BB10

    print(f"\n{'='*80}")
    print("Generating Report...")
    print(f"{'='*80}\n")
    generate_enhanced_report(all_results, output_dir / 'enhanced_analysis_report.txt')

    print("\n" + "="*80)
    print("ENHANCED ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nOutputs saved to: {output_dir}")
    print("  - enhanced_analysis_report.txt")
    print("  - bootstrap_confidence_intervals.svg")
    print("  - alignment_coverage_comparison.svg")
    print("  - win_rate_comparison.svg")
    print("  - effect_sizes_cohens_d.svg")
    print()

if __name__ == "__main__":
    main()
#%%