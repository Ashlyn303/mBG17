#!/usr/bin/env python3
"""
Comprehensive comparison of MMalign vs USalign structural alignment results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_mmalign_data(filepath):
    """Load and process MMalign data - ORIGINAL ALIGNMENT ONLY (no flipped)"""
    df = pd.read_csv(filepath)
    
    # Extract key columns - USE ORIGINAL VALUES ONLY
    df_processed = pd.DataFrame({
        'Model': df['Model'],
        'RMSD': df['RMSD'],  # Original RMSD, not Flip_RMSD
        'TM_score': df['TM-score'],  # Original TM-score, not Flip_TM-score
        'Alignment': df['Structural Alignment'],  # Original alignment, not Final
        'Method': 'MMalign'
    })
    
    # Calculate alignment length from the structural alignment string
    df_processed['Aligned_Length'] = df_processed['Alignment'].apply(
        lambda x: len(x.split("', '")[0].replace('(', '').replace("'", '').replace('-', '').strip()) 
        if pd.notna(x) else 0
    )
    
    return df_processed

def load_usalign_data(filepath):
    """Load and process USalign data - ORIGINAL ALIGNMENT ONLY (no flipped)"""
    df = pd.read_csv(filepath)
    
    # Use ORIGINAL values only (not flipped or final)
    df_processed = pd.DataFrame({
        'Model': df['Model'],
        'RMSD': df['RMSD'],  # Original RMSD, not Flip_RMSD
        'TM_score': df['TM-score'],  # Original TM-score, not Flip_TM-score
        'Aligned_Length': df['Aligned_Length'],  # Original aligned length
        'Alignment': df['Query_Peptide_Alignment'],  # Original alignment, not flipped
        'Method': 'USalign'
    })
    
    return df_processed

def merge_datasets(mmalign_df, usalign_df):
    """Merge MMalign and USalign datasets on Model"""
    merged = pd.merge(
        mmalign_df, 
        usalign_df, 
        on='Model', 
        suffixes=('_MMalign', '_USalign')
    )
    
    # Calculate differences
    merged['TM_score_diff'] = merged['TM_score_MMalign'] - merged['TM_score_USalign']
    merged['RMSD_diff'] = merged['RMSD_MMalign'] - merged['RMSD_USalign']
    merged['AlignedLength_diff'] = merged['Aligned_Length_MMalign'] - merged['Aligned_Length_USalign']
    
    return merged

def perform_statistical_tests(merged_df):
    """Perform statistical tests comparing the two methods"""
    results = {}
    
    # Paired t-test for TM-score
    t_stat_tm, p_val_tm = stats.ttest_rel(
        merged_df['TM_score_MMalign'], 
        merged_df['TM_score_USalign']
    )
    results['TM_score'] = {
        't_statistic': t_stat_tm,
        'p_value': p_val_tm,
        'mean_diff': merged_df['TM_score_diff'].mean(),
        'std_diff': merged_df['TM_score_diff'].std()
    }
    
    # Paired t-test for RMSD
    t_stat_rmsd, p_val_rmsd = stats.ttest_rel(
        merged_df['RMSD_MMalign'], 
        merged_df['RMSD_USalign']
    )
    results['RMSD'] = {
        't_statistic': t_stat_rmsd,
        'p_value': p_val_rmsd,
        'mean_diff': merged_df['RMSD_diff'].mean(),
        'std_diff': merged_df['RMSD_diff'].std()
    }
    
    # Wilcoxon signed-rank test (non-parametric alternative)
    w_stat_tm, w_pval_tm = stats.wilcoxon(
        merged_df['TM_score_MMalign'], 
        merged_df['TM_score_USalign']
    )
    results['TM_score_wilcoxon'] = {
        'w_statistic': w_stat_tm,
        'p_value': w_pval_tm
    }
    
    w_stat_rmsd, w_pval_rmsd = stats.wilcoxon(
        merged_df['RMSD_MMalign'], 
        merged_df['RMSD_USalign']
    )
    results['RMSD_wilcoxon'] = {
        'w_statistic': w_stat_rmsd,
        'p_value': w_pval_rmsd
    }
    
    # Correlation analysis
    results['correlation'] = {
        'TM_score_pearson': stats.pearsonr(
            merged_df['TM_score_MMalign'], 
            merged_df['TM_score_USalign']
        ),
        'RMSD_pearson': stats.pearsonr(
            merged_df['RMSD_MMalign'], 
            merged_df['RMSD_USalign']
        )
    }
    
    return results

def create_comparison_plots(merged_df, output_dir):
    """Create comprehensive comparison plots"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 1. TM-score comparison scatter plot
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(merged_df['TM_score_USalign'], merged_df['TM_score_MMalign'], 
               alpha=0.5, s=30)
    
    # Add diagonal line (perfect agreement)
    max_val = max(merged_df['TM_score_MMalign'].max(), merged_df['TM_score_USalign'].max())
    ax.plot([0, max_val], [0, max_val], 'r--', label='Perfect agreement', linewidth=2)
    
    ax.set_xlabel('USalign TM-score', fontsize=12)
    ax.set_ylabel('MMalign TM-score', fontsize=12)
    ax.set_title('TM-score Comparison: MMalign vs USalign', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'tm_score_scatter.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. RMSD comparison scatter plot
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(merged_df['RMSD_USalign'], merged_df['RMSD_MMalign'], 
               alpha=0.5, s=30)
    
    max_val = max(merged_df['RMSD_MMalign'].max(), merged_df['RMSD_USalign'].max())
    ax.plot([0, max_val], [0, max_val], 'r--', label='Perfect agreement', linewidth=2)
    
    ax.set_xlabel('USalign RMSD (Å)', fontsize=12)
    ax.set_ylabel('MMalign RMSD (Å)', fontsize=12)
    ax.set_title('RMSD Comparison: MMalign vs USalign', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'rmsd_scatter.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Difference distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # TM-score differences
    axes[0, 0].hist(merged_df['TM_score_diff'], bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0, 0].set_xlabel('TM-score Difference (MMalign - USalign)', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('TM-score Difference Distribution', fontsize=12, fontweight='bold')
    
    # RMSD differences
    axes[0, 1].hist(merged_df['RMSD_diff'], bins=50, edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0, 1].set_xlabel('RMSD Difference (MMalign - USalign)', fontsize=11)
    axes[0, 1].set_ylabel('Frequency', fontsize=11)
    axes[0, 1].set_title('RMSD Difference Distribution', fontsize=12, fontweight='bold')
    
    # Box plots for TM-score
    data_tm = [merged_df['TM_score_MMalign'], merged_df['TM_score_USalign']]
    axes[1, 0].boxplot(data_tm, labels=['MMalign', 'USalign'])
    axes[1, 0].set_ylabel('TM-score', fontsize=11)
    axes[1, 0].set_title('TM-score Distribution by Method', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Box plots for RMSD
    data_rmsd = [merged_df['RMSD_MMalign'], merged_df['RMSD_USalign']]
    axes[1, 1].boxplot(data_rmsd, labels=['MMalign', 'USalign'])
    axes[1, 1].set_ylabel('RMSD (Å)', fontsize=11)
    axes[1, 1].set_title('RMSD Distribution by Method', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Bland-Altman plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # TM-score Bland-Altman
    tm_mean = (merged_df['TM_score_MMalign'] + merged_df['TM_score_USalign']) / 2
    tm_diff = merged_df['TM_score_diff']
    axes[0].scatter(tm_mean, tm_diff, alpha=0.5, s=30)
    axes[0].axhline(tm_diff.mean(), color='red', linestyle='-', linewidth=2, label='Mean difference')
    axes[0].axhline(tm_diff.mean() + 1.96*tm_diff.std(), color='red', linestyle='--', linewidth=1.5, label='±1.96 SD')
    axes[0].axhline(tm_diff.mean() - 1.96*tm_diff.std(), color='red', linestyle='--', linewidth=1.5)
    axes[0].set_xlabel('Mean TM-score', fontsize=12)
    axes[0].set_ylabel('TM-score Difference (MMalign - USalign)', fontsize=12)
    axes[0].set_title('Bland-Altman Plot: TM-score', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # RMSD Bland-Altman
    rmsd_mean = (merged_df['RMSD_MMalign'] + merged_df['RMSD_USalign']) / 2
    rmsd_diff = merged_df['RMSD_diff']
    axes[1].scatter(rmsd_mean, rmsd_diff, alpha=0.5, s=30)
    axes[1].axhline(rmsd_diff.mean(), color='red', linestyle='-', linewidth=2, label='Mean difference')
    axes[1].axhline(rmsd_diff.mean() + 1.96*rmsd_diff.std(), color='red', linestyle='--', linewidth=1.5, label='±1.96 SD')
    axes[1].axhline(rmsd_diff.mean() - 1.96*rmsd_diff.std(), color='red', linestyle='--', linewidth=1.5)
    axes[1].set_xlabel('Mean RMSD (Å)', fontsize=12)
    axes[1].set_ylabel('RMSD Difference (MMalign - USalign)', fontsize=12)
    axes[1].set_title('Bland-Altman Plot: RMSD', fontsize=13, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'bland_altman.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Alignment length comparison
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(merged_df['Aligned_Length_USalign'], merged_df['Aligned_Length_MMalign'], 
               alpha=0.5, s=30)
    
    max_val = max(merged_df['Aligned_Length_MMalign'].max(), merged_df['Aligned_Length_USalign'].max())
    ax.plot([0, max_val], [0, max_val], 'r--', label='Perfect agreement', linewidth=2)
    
    ax.set_xlabel('USalign Aligned Length', fontsize=12)
    ax.set_ylabel('MMalign Aligned Length', fontsize=12)
    ax.set_title('Aligned Length Comparison: MMalign vs USalign', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'aligned_length_scatter.png', dpi=300, bbox_inches='tight')
    plt.close()

def generate_summary_report(merged_df, stats_results, output_file):
    """Generate a text summary report"""
    with open(output_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("ALIGNMENT COMPARISON REPORT: MMalign vs USalign\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Total structures compared: {len(merged_df)}\n\n")
        
        f.write("-"*80 + "\n")
        f.write("DESCRIPTIVE STATISTICS\n")
        f.write("-"*80 + "\n\n")
        
        # TM-score statistics
        f.write("TM-SCORE:\n")
        f.write(f"  MMalign - Mean: {merged_df['TM_score_MMalign'].mean():.4f}, "
                f"Median: {merged_df['TM_score_MMalign'].median():.4f}, "
                f"Std: {merged_df['TM_score_MMalign'].std():.4f}\n")
        f.write(f"  USalign - Mean: {merged_df['TM_score_USalign'].mean():.4f}, "
                f"Median: {merged_df['TM_score_USalign'].median():.4f}, "
                f"Std: {merged_df['TM_score_USalign'].std():.4f}\n")
        f.write(f"  Difference (MMalign - USalign):\n")
        f.write(f"    Mean: {stats_results['TM_score']['mean_diff']:.4f}\n")
        f.write(f"    Std: {stats_results['TM_score']['std_diff']:.4f}\n\n")
        
        # RMSD statistics
        f.write("RMSD (Å):\n")
        f.write(f"  MMalign - Mean: {merged_df['RMSD_MMalign'].mean():.4f}, "
                f"Median: {merged_df['RMSD_MMalign'].median():.4f}, "
                f"Std: {merged_df['RMSD_MMalign'].std():.4f}\n")
        f.write(f"  USalign - Mean: {merged_df['RMSD_USalign'].mean():.4f}, "
                f"Median: {merged_df['RMSD_USalign'].median():.4f}, "
                f"Std: {merged_df['RMSD_USalign'].std():.4f}\n")
        f.write(f"  Difference (MMalign - USalign):\n")
        f.write(f"    Mean: {stats_results['RMSD']['mean_diff']:.4f}\n")
        f.write(f"    Std: {stats_results['RMSD']['std_diff']:.4f}\n\n")
        
        # Aligned Length statistics
        f.write("ALIGNED LENGTH:\n")
        f.write(f"  MMalign - Mean: {merged_df['Aligned_Length_MMalign'].mean():.2f}, "
                f"Median: {merged_df['Aligned_Length_MMalign'].median():.2f}\n")
        f.write(f"  USalign - Mean: {merged_df['Aligned_Length_USalign'].mean():.2f}, "
                f"Median: {merged_df['Aligned_Length_USalign'].median():.2f}\n\n")
        
        f.write("-"*80 + "\n")
        f.write("STATISTICAL TESTS\n")
        f.write("-"*80 + "\n\n")
        
        # Paired t-test results
        f.write("PAIRED T-TEST:\n")
        f.write(f"  TM-score:\n")
        f.write(f"    t-statistic: {stats_results['TM_score']['t_statistic']:.4f}\n")
        f.write(f"    p-value: {stats_results['TM_score']['p_value']:.6f}\n")
        if stats_results['TM_score']['p_value'] < 0.05:
            f.write(f"    Result: SIGNIFICANT difference (p < 0.05)\n")
        else:
            f.write(f"    Result: No significant difference (p >= 0.05)\n")
        
        f.write(f"\n  RMSD:\n")
        f.write(f"    t-statistic: {stats_results['RMSD']['t_statistic']:.4f}\n")
        f.write(f"    p-value: {stats_results['RMSD']['p_value']:.6f}\n")
        if stats_results['RMSD']['p_value'] < 0.05:
            f.write(f"    Result: SIGNIFICANT difference (p < 0.05)\n")
        else:
            f.write(f"    Result: No significant difference (p >= 0.05)\n")
        
        # Wilcoxon test results
        f.write(f"\nWILCOXON SIGNED-RANK TEST (non-parametric):\n")
        f.write(f"  TM-score:\n")
        f.write(f"    W-statistic: {stats_results['TM_score_wilcoxon']['w_statistic']:.4f}\n")
        f.write(f"    p-value: {stats_results['TM_score_wilcoxon']['p_value']:.6f}\n")
        
        f.write(f"\n  RMSD:\n")
        f.write(f"    W-statistic: {stats_results['RMSD_wilcoxon']['w_statistic']:.4f}\n")
        f.write(f"    p-value: {stats_results['RMSD_wilcoxon']['p_value']:.6f}\n")
        
        # Correlation results
        f.write(f"\nCORRELATION ANALYSIS:\n")
        tm_corr, tm_pval = stats_results['correlation']['TM_score_pearson']
        f.write(f"  TM-score Pearson correlation: {tm_corr:.4f} (p={tm_pval:.6f})\n")
        rmsd_corr, rmsd_pval = stats_results['correlation']['RMSD_pearson']
        f.write(f"  RMSD Pearson correlation: {rmsd_corr:.4f} (p={rmsd_pval:.6f})\n\n")
        
        f.write("-"*80 + "\n")
        f.write("PERFORMANCE COMPARISON\n")
        f.write("-"*80 + "\n\n")
        
        # Which method performs better
        better_tm = (merged_df['TM_score_MMalign'] > merged_df['TM_score_USalign']).sum()
        better_rmsd = (merged_df['RMSD_MMalign'] < merged_df['RMSD_USalign']).sum()
        
        f.write(f"Structures where MMalign has higher TM-score: {better_tm}/{len(merged_df)} "
                f"({100*better_tm/len(merged_df):.1f}%)\n")
        f.write(f"Structures where MMalign has lower RMSD: {better_rmsd}/{len(merged_df)} "
                f"({100*better_rmsd/len(merged_df):.1f}%)\n\n")
        
        # High quality alignments (TM-score > 0.5)
        high_qual_mm = (merged_df['TM_score_MMalign'] > 0.5).sum()
        high_qual_us = (merged_df['TM_score_USalign'] > 0.5).sum()
        f.write(f"High-quality alignments (TM-score > 0.5):\n")
        f.write(f"  MMalign: {high_qual_mm}/{len(merged_df)} ({100*high_qual_mm/len(merged_df):.1f}%)\n")
        f.write(f"  USalign: {high_qual_us}/{len(merged_df)} ({100*high_qual_us/len(merged_df):.1f}%)\n\n")
        
        f.write("-"*80 + "\n")
        f.write("INTERPRETATION\n")
        f.write("-"*80 + "\n\n")
        
        # Provide interpretation
        if stats_results['TM_score']['p_value'] < 0.05:
            if stats_results['TM_score']['mean_diff'] > 0:
                f.write("• MMalign produces significantly higher TM-scores than USalign.\n")
            else:
                f.write("• USalign produces significantly higher TM-scores than MMalign.\n")
        else:
            f.write("• No significant difference in TM-scores between methods.\n")
        
        if stats_results['RMSD']['p_value'] < 0.05:
            if stats_results['RMSD']['mean_diff'] > 0:
                f.write("• MMalign produces significantly higher RMSD values than USalign.\n")
            else:
                f.write("• MMalign produces significantly lower RMSD values than USalign.\n")
        else:
            f.write("• No significant difference in RMSD between methods.\n")
        
        if tm_corr > 0.8:
            f.write("• Strong positive correlation between methods suggests high consistency.\n")
        elif tm_corr > 0.5:
            f.write("• Moderate positive correlation between methods.\n")
        else:
            f.write("• Low correlation between methods suggests different alignment strategies.\n")
        
        f.write("\n" + "="*80 + "\n")

def main():
    """Main analysis workflow"""
    # File paths
    mmalign_file = '/mnt/user-data/uploads/mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0.csv'
    usalign_file = '/mnt/user-data/uploads/usalign_alignment_pLDDT_0.csv'
    output_dir = '/mnt/user-data/outputs'
    
    print("Loading MMalign data...")
    mmalign_df = load_mmalign_data(mmalign_file)
    print(f"  Loaded {len(mmalign_df)} structures")
    
    print("Loading USalign data...")
    usalign_df = load_usalign_data(usalign_file)
    print(f"  Loaded {len(usalign_df)} structures")
    
    print("Merging datasets...")
    merged_df = merge_datasets(mmalign_df, usalign_df)
    print(f"  Merged dataset contains {len(merged_df)} structures")
    
    print("Performing statistical tests...")
    stats_results = perform_statistical_tests(merged_df)
    
    print("Creating comparison plots...")
    create_comparison_plots(merged_df, output_dir)
    
    print("Generating summary report...")
    generate_summary_report(merged_df, stats_results, f'{output_dir}/comparison_report.txt')
    
    # Save merged dataset
    print("Saving merged dataset...")
    merged_df.to_csv(f'{output_dir}/merged_comparison_data.csv', index=False)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nOutputs saved to: {output_dir}")
    print("  - comparison_report.txt: Detailed statistical report")
    print("  - merged_comparison_data.csv: Combined dataset with differences")
    print("  - tm_score_scatter.png: TM-score comparison")
    print("  - rmsd_scatter.png: RMSD comparison")
    print("  - distribution_comparison.png: Distribution plots")
    print("  - bland_altman.png: Bland-Altman agreement plots")
    print("  - aligned_length_scatter.png: Alignment length comparison")
    print("\n")

if __name__ == "__main__":
    main()