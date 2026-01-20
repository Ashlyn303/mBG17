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
    
    {
        'name': 'BBWT',
        'mmalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv',
        'usalign': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/usalign_alignment_pLDDT_0_combined_data.csv'
    },
    
]

OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/alignment_comparison_output'


# ==============================================================================
# DATA LOADING FUNCTIONS
# ==============================================================================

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

def create_bootstrap_plots(all_results, output_dir):
    """Create plots with bootstrap confidence intervals"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_names = [r['dataset_name'] for r in all_results]
    n_datasets = len(dataset_names)
    
    # Prepare data
    tm_mm_means = [r['tm_score_bootstrap']['MMalign']['mean'] for r in all_results]
    tm_mm_lower = [r['tm_score_bootstrap']['MMalign']['lower_ci'] for r in all_results]
    tm_mm_upper = [r['tm_score_bootstrap']['MMalign']['upper_ci'] for r in all_results]
    
    tm_us_means = [r['tm_score_bootstrap']['USalign']['mean'] for r in all_results]
    tm_us_lower = [r['tm_score_bootstrap']['USalign']['lower_ci'] for r in all_results]
    tm_us_upper = [r['tm_score_bootstrap']['USalign']['upper_ci'] for r in all_results]
    
    rmsd_mm_means = [r['rmsd_bootstrap']['MMalign']['mean'] for r in all_results]
    rmsd_mm_lower = [r['rmsd_bootstrap']['MMalign']['lower_ci'] for r in all_results]
    rmsd_mm_upper = [r['rmsd_bootstrap']['MMalign']['upper_ci'] for r in all_results]
    
    rmsd_us_means = [r['rmsd_bootstrap']['USalign']['mean'] for r in all_results]
    rmsd_us_lower = [r['rmsd_bootstrap']['USalign']['lower_ci'] for r in all_results]
    rmsd_us_upper = [r['rmsd_bootstrap']['USalign']['upper_ci'] for r in all_results]
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    x = np.arange(n_datasets)
    width = 0.35
    
    # TM-score with CI
    axes[0].bar(x - width/2, tm_mm_means, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[0].errorbar(x - width/2, tm_mm_means, 
                     yerr=[np.array(tm_mm_means) - np.array(tm_mm_lower),
                           np.array(tm_mm_upper) - np.array(tm_mm_means)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    
    axes[0].bar(x + width/2, tm_us_means, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[0].errorbar(x + width/2, tm_us_means,
                     yerr=[np.array(tm_us_means) - np.array(tm_us_lower),
                           np.array(tm_us_upper) - np.array(tm_us_means)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    
    axes[0].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Mean TM-score', fontsize=12, fontweight='bold')
    axes[0].set_title('TM-score Comparison with 95% Bootstrap Confidence Intervals', 
                      fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # RMSD with CI
    axes[1].bar(x - width/2, rmsd_mm_means, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[1].errorbar(x - width/2, rmsd_mm_means,
                     yerr=[np.array(rmsd_mm_means) - np.array(rmsd_mm_lower),
                           np.array(rmsd_mm_upper) - np.array(rmsd_mm_means)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    
    axes[1].bar(x + width/2, rmsd_us_means, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[1].errorbar(x + width/2, rmsd_us_means,
                     yerr=[np.array(rmsd_us_means) - np.array(rmsd_us_lower),
                           np.array(rmsd_us_upper) - np.array(rmsd_us_means)],
                     fmt='none', color='black', capsize=5, linewidth=1.5)
    
    axes[1].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Mean RMSD (Å)', fontsize=12, fontweight='bold')
    axes[1].set_title('RMSD Comparison with 95% Bootstrap Confidence Intervals', 
                      fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'bootstrap_confidence_intervals.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: bootstrap_confidence_intervals.png")

def create_coverage_plots(all_results, output_dir):
    """Create alignment coverage comparison plots"""
    output_dir = Path(output_dir)
    
    dataset_names = [r['dataset_name'] for r in all_results]
    n_datasets = len(dataset_names)
    
    mm_coverage = [r['coverage']['MMalign']['mean'] for r in all_results]
    us_coverage = [r['coverage']['USalign']['mean'] for r in all_results]
    
    mm_std = [r['coverage']['MMalign']['std'] for r in all_results]
    us_std = [r['coverage']['USalign']['std'] for r in all_results]
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    x = np.arange(n_datasets)
    width = 0.35
    
    ax.bar(x - width/2, mm_coverage, width, label='MMalign', alpha=0.8, 
           color='#5B9BD5', yerr=mm_std, capsize=5)
    ax.bar(x + width/2, us_coverage, width, label='USalign', alpha=0.8, 
           color='#ED7D31', yerr=us_std, capsize=5)
    
    ax.set_xlabel('Dataset', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Aligned Length (residues)', fontsize=12, fontweight='bold')
    ax.set_title('Alignment Coverage Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_names, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'alignment_coverage_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: alignment_coverage_comparison.png")

def create_win_rate_plots(all_results, output_dir):
    """Create win rate visualization"""
    output_dir = Path(output_dir)
    
    dataset_names = [r['dataset_name'] for r in all_results]
    n_datasets = len(dataset_names)
    
    # Win rates
    tm_mm_wins = [r['win_rates']['tm_score']['MMalign_win_pct'] for r in all_results]
    tm_us_wins = [r['win_rates']['tm_score']['USalign_win_pct'] for r in all_results]
    
    rmsd_mm_wins = [r['win_rates']['rmsd']['MMalign_win_pct'] for r in all_results]
    rmsd_us_wins = [r['win_rates']['rmsd']['USalign_win_pct'] for r in all_results]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    x = np.arange(n_datasets)
    width = 0.35
    
    # TM-score win rates
    axes[0].bar(x - width/2, tm_mm_wins, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[0].bar(x + width/2, tm_us_wins, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[0].axhline(50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='50% (tie)')
    axes[0].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Win Rate (%)', fontsize=12, fontweight='bold')
    axes[0].set_title('TM-score Win Rates', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_ylim([0, 105])
    
    # RMSD win rates
    axes[1].bar(x - width/2, rmsd_mm_wins, width, label='MMalign', alpha=0.8, color='#5B9BD5')
    axes[1].bar(x + width/2, rmsd_us_wins, width, label='USalign', alpha=0.8, color='#ED7D31')
    axes[1].axhline(50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='50% (tie)')
    axes[1].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Win Rate (%)', fontsize=12, fontweight='bold')
    axes[1].set_title('RMSD Win Rates (Lower is Better)', fontsize=13, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'win_rate_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: win_rate_comparison.png")

def create_effect_size_plot(all_results, output_dir):
    """Create effect size visualization"""
    output_dir = Path(output_dir)
    
    dataset_names = [r['dataset_name'] for r in all_results]
    # tm_effect_sizes = [r['effect_sizes']['tm_score']['cohens_d'] for r in all_results]
    # rmsd_effect_sizes = [r['effect_sizes']['rmsd']['cohens_d'] for r in all_results]
    
    tm_effect_sizes = [r['effect_sizes']['tm_score']['cohens_d'] for r in all_results]
    rmsd_effect_sizes = [r['effect_sizes']['rmsd']['cohens_d'] for r in all_results]

    # bootstrap CIs
    tm_lower = [r['effect_sizes_bootstrap']['tm_score']['lower_ci'] for r in all_results]
    tm_upper = [r['effect_sizes_bootstrap']['tm_score']['upper_ci'] for r in all_results]
    rmsd_lower = [r['effect_sizes_bootstrap']['rmsd']['lower_ci'] for r in all_results]
    rmsd_upper = [r['effect_sizes_bootstrap']['rmsd']['upper_ci'] for r in all_results]



    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    x = np.arange(len(dataset_names))
    
    # TM-score effect sizes
    colors_tm = ['green' if d < 0 else 'red' for d in tm_effect_sizes]
    axes[0].bar(x, tm_effect_sizes, color=colors_tm, alpha=0.7)
    axes[0].errorbar(
        x, tm_effect_sizes,
        yerr=[np.array(tm_effect_sizes) - np.array(tm_lower),
              np.array(tm_upper) - np.array(tm_effect_sizes)],
        fmt='none', ecolor='black', elinewidth=1.3, capsize=4, alpha=0.9
    )
    axes[0].axhline(0, color='black', linewidth=0.5)
    axes[0].axhline(0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Large effect (d=0.8)')
    axes[0].axhline(-0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5)
    axes[0].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Cohen's d", fontsize=12, fontweight='bold')
    axes[0].set_title("Effect Size: TM-score\n(Negative = USalign better)", 
                     fontsize=13, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
        # RMSD effect sizes (positive => USalign better because lower RMSD)
    colors_rmsd = ['green' if d > 0 else 'red' for d in rmsd_effect_sizes]
    axes[1].bar(x, rmsd_effect_sizes, color=colors_rmsd, alpha=0.7)
    axes[1].errorbar(
        x, rmsd_effect_sizes,
        yerr=[np.array(rmsd_effect_sizes) - np.array(rmsd_lower),
              np.array(rmsd_upper) - np.array(rmsd_effect_sizes)],
        fmt='none', ecolor='black', elinewidth=1.3, capsize=4, alpha=0.9
    )
    axes[1].axhline(0, color='black', linewidth=0.5)
    axes[1].axhline(0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Large effect (d=0.8)')
    axes[1].axhline(-0.8, color='orange', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].set_xlabel('Dataset', fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Cohen's d", fontsize=12, fontweight='bold')
    axes[1].set_title("Effect Size: RMSD\n(Positive = USalign better, lower RMSD)", 
                     fontsize=13, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dataset_names, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'effect_sizes_cohens_d.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: effect_sizes_cohens_d.png")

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


# ==============================================================================
# MAIN WORKFLOW
# ==============================================================================

def main():
    """Main analysis workflow"""
    print("\n" + "="*80)
    print("ENHANCED ALIGNMENT COMPARISON ANALYSIS")
    print("="*80)
    
    all_results = []
    
    # Analyze each dataset
    for dataset_config in DATASET_PAIRS:
        # Load data
        mmalign_df = load_mmalign_data(dataset_config['mmalign'])
        usalign_df = load_usalign_data(dataset_config['usalign'])
        
        # Merge
        merged_df = merge_datasets(mmalign_df, usalign_df)
        
        # Comprehensive analysis
        results = comprehensive_analysis(merged_df, dataset_config['name'])
        all_results.append(results)
    
    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print(f"\n{'='*80}")
    print("Creating Visualizations...")
    print(f"{'='*80}\n")
    
    create_bootstrap_plots(all_results, output_dir)
    create_coverage_plots(all_results, output_dir)
    create_win_rate_plots(all_results, output_dir)
    create_effect_size_plot(all_results, output_dir)
    
        # ------------------------------------------------------------------
    # PRINT SUMMARY TABLE OF ALL BOOTSTRAP MEAN ± STD VALUES + RANGE ROW
    # ------------------------------------------------------------------
    print("\n" + "="*80)
    print("SUMMARY TABLE: MEAN ± BOOTSTRAP STD FOR ALL DATASETS")
    print("="*80)
    header = (f"{'Dataset':<12}"
              f"{'TM_MMalign':>15} {'TM_USalign':>15}"
              f"{'RMSD_MMalign':>15} {'RMSD_USalign':>15}"
              f"{'AlignLen_MM':>15} {'AlignLen_US':>15}")
    print(header)
    print("-"*95)

    # Collect values for range computation
    tm_mm_vals, tm_us_vals = [], []
    rmsd_mm_vals, rmsd_us_vals = [], []
    al_mm_vals, al_us_vals = [], []

    for r in all_results:
        name = r['dataset_name']
        tm_mm = r['tm_score_bootstrap']['MMalign']
        tm_us = r['tm_score_bootstrap']['USalign']
        rmsd_mm = r['rmsd_bootstrap']['MMalign']
        rmsd_us = r['rmsd_bootstrap']['USalign']
        al_mm = r['aligned_length_bootstrap']['MMalign']
        al_us = r['aligned_length_bootstrap']['USalign']

        # print row
        print(f"{name:<12}"
              f"{tm_mm['mean']:.2f}±{tm_mm['bootstrap_std']:.2f} "
              f"{tm_us['mean']:.2f}±{tm_us['bootstrap_std']:.2f} "
              f"{rmsd_mm['mean']:.2f}±{rmsd_mm['bootstrap_std']:.2f} "
              f"{rmsd_us['mean']:.2f}±{rmsd_us['bootstrap_std']:.2f} "
              f"{al_mm['mean']:.2f}±{al_mm['bootstrap_std']:.2f} "
              f"{al_us['mean']:.2f}±{al_us['bootstrap_std']:.2f}")

        # store for range
        tm_mm_vals.append(tm_mm['mean'])
        tm_us_vals.append(tm_us['mean'])
        rmsd_mm_vals.append(rmsd_mm['mean'])
        rmsd_us_vals.append(rmsd_us['mean'])
        al_mm_vals.append(al_mm['mean'])
        al_us_vals.append(al_us['mean'])

    # Compute range summary
    def range_str(vals, prec=4):
        return f"{min(vals):.{prec}f}–{max(vals):.{prec}f}"
    
    # Generate report
    print(f"\n{'='*80}")
    print("Generating Report...")
    print(f"{'='*80}\n")
    
    generate_enhanced_report(all_results, output_dir / 'enhanced_analysis_report.txt')
    
    print("\n" + "="*80)
    print("ENHANCED ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nOutputs saved to: {output_dir}")
    print("  - enhanced_analysis_report.txt")
    print("  - bootstrap_confidence_intervals.png")
    print("  - alignment_coverage_comparison.png")
    print("  - win_rate_comparison.png")
    print("  - effect_sizes_cohens_d.png")
    print()

if __name__ == "__main__":
    main()
#%%