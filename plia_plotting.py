#%%
#!/usr/bin/env python3
"""
PLI Analyzer Data Visualization Script
Analyzes protein-ligand interaction data from PLI Analyzer
for scFv (chain A) and designed peptides (chain B, 10aa)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_data():
    """Load both CSV files"""
    print("Loading data files...")
    aggregated_df = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/plia_features_aggregated.csv')
    
    print(f"Aggregated data shape: {aggregated_df.shape}")
    
    return aggregated_df

def extract_peptide_info(df):
    """Extract peptide sequence information from model names"""
    # Try to extract peptide sequences from model names
    # Pattern examples: "BB10-5_248_5.pdb_E10P_Q3M" or "BB10-5_248_5.pdb_A4K"
    peptide_info = []
    
    for model in df['model']:
        # Look for patterns like _A4K_ or _E10P_Q3M_
        parts = model.split('_')
        peptide = None
        for i, part in enumerate(parts):
            # Check if part looks like a peptide mutation notation (letter + number + letter)
            if len(part) >= 3 and part[0].isalpha() and part[-1].isalpha():
                if any(c.isdigit() for c in part[1:-1]):
                    peptide = part
                    break
        peptide_info.append(peptide if peptide else 'Unknown')
    
    df['peptide_variant'] = peptide_info
    return df

def plot_interaction_distributions(agg_df):
    """Plot distributions of key interaction metrics"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Distribution of Key Interaction Metrics', fontsize=16, fontweight='bold')
    
    # 1. Number of pair contacts distribution
    axes[0, 0].hist(agg_df['n_pair_contacts'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(agg_df['n_pair_contacts'].mean(), color='red', linestyle='--', label=f'Mean: {agg_df["n_pair_contacts"].mean():.1f}')
    axes[0, 0].set_xlabel('Number of Pair Contacts')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Pair Contacts')
    axes[0, 0].legend()
    
    # 2. Contacts per peptide residue
    axes[0, 1].hist(agg_df['contacts_per_pep_res_mean'], bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[0, 1].axvline(agg_df['contacts_per_pep_res_mean'].mean(), color='red', linestyle='--', 
                        label=f'Mean: {agg_df["contacts_per_pep_res_mean"].mean():.2f}')
    axes[0, 1].set_xlabel('Mean Contacts per Peptide Residue')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Contact Distribution per Peptide Residue')
    axes[0, 1].legend()
    
    # 3. Contact density
    axes[0, 2].hist(agg_df['contact_density'], bins=30, edgecolor='black', alpha=0.7, color='green')
    axes[0, 2].axvline(agg_df['contact_density'].mean(), color='red', linestyle='--', 
                        label=f'Mean: {agg_df["contact_density"].mean():.2f}')
    axes[0, 2].set_xlabel('Contact Density')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Contact Density Distribution')
    axes[0, 2].legend()
    
    # 4. Interface pLDDT for peptide
    axes[1, 0].hist(agg_df['interface_pLDDT_pep_mean'], bins=30, edgecolor='black', alpha=0.7, color='purple')
    axes[1, 0].axvline(agg_df['interface_pLDDT_pep_mean'].mean(), color='red', linestyle='--',
                        label=f'Mean: {agg_df["interface_pLDDT_pep_mean"].mean():.1f}')
    axes[1, 0].set_xlabel('Mean pLDDT (Peptide Interface)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Peptide Interface Confidence (pLDDT)')
    axes[1, 0].legend()
    
    # 5. Interface pLDDT for antibody
    axes[1, 1].hist(agg_df['interface_pLDDT_ab_mean'], bins=30, edgecolor='black', alpha=0.7, color='brown')
    axes[1, 1].axvline(agg_df['interface_pLDDT_ab_mean'].mean(), color='red', linestyle='--',
                        label=f'Mean: {agg_df["interface_pLDDT_ab_mean"].mean():.1f}')
    axes[1, 1].set_xlabel('Mean pLDDT (Antibody Interface)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Antibody Interface Confidence (pLDDT)')
    axes[1, 1].legend()
    
    # 6. Peptide coverage distribution
    axes[1, 2].hist(agg_df['peptide_coverage'], bins=30, edgecolor='black', alpha=0.7, color='teal')
    axes[1, 2].axvline(agg_df['peptide_coverage'].mean(), color='red', linestyle='--',
                        label=f'Mean: {agg_df["peptide_coverage"].mean():.2f}')
    axes[1, 2].set_xlabel('Peptide Coverage')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title('Peptide Coverage Distribution')
    axes[1, 2].legend()
    
    plt.tight_layout()
    return fig

def plot_correlation_heatmap(df):
    """Create correlation heatmap of numerical features"""
    # Select numerical columns
    numerical_cols = ['n_res_contacts_A', 'n_res_contacts_B', 'n_pair_contacts',
                      'peptide_coverage', 'max_contiguous_pep_contacts',
                      'contacts_per_pep_res_mean', 'contacts_per_pep_res_max',
                      'contact_density', 'interface_pLDDT_pep_mean',
                      'interface_pLDDT_pep_min', 'interface_pLDDT_ab_mean',
                      'interface_pLDDT_ab_min']
    
    # Calculate correlation matrix
    corr_matrix = df[numerical_cols].corr()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap of Interaction Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_quality_vs_interactions(agg_df):
    """Plot relationship between quality metrics and interaction strength"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Quality Metrics vs Interaction Strength', fontsize=16, fontweight='bold')
    
    # 1. pLDDT peptide vs number of contacts
    axes[0, 0].scatter(agg_df['n_pair_contacts'], agg_df['interface_pLDDT_pep_mean'], 
                       alpha=0.5, s=20)
    z = np.polyfit(agg_df['n_pair_contacts'], agg_df['interface_pLDDT_pep_mean'], 1)
    p = np.poly1d(z)
    axes[0, 0].plot(agg_df['n_pair_contacts'].sort_values(), 
                    p(agg_df['n_pair_contacts'].sort_values()), 
                    "r--", alpha=0.8, label=f'Linear fit')
    axes[0, 0].set_xlabel('Number of Pair Contacts')
    axes[0, 0].set_ylabel('Mean pLDDT (Peptide)')
    axes[0, 0].set_title('Peptide Confidence vs Contact Number')
    axes[0, 0].legend()
    
    # 2. pLDDT antibody vs number of contacts
    axes[0, 1].scatter(agg_df['n_pair_contacts'], agg_df['interface_pLDDT_ab_mean'], 
                       alpha=0.5, s=20, color='orange')
    z = np.polyfit(agg_df['n_pair_contacts'], agg_df['interface_pLDDT_ab_mean'], 1)
    p = np.poly1d(z)
    axes[0, 1].plot(agg_df['n_pair_contacts'].sort_values(), 
                    p(agg_df['n_pair_contacts'].sort_values()), 
                    "r--", alpha=0.8, label=f'Linear fit')
    axes[0, 1].set_xlabel('Number of Pair Contacts')
    axes[0, 1].set_ylabel('Mean pLDDT (Antibody)')
    axes[0, 1].set_title('Antibody Confidence vs Contact Number')
    axes[0, 1].legend()
    
    # 3. Contact density vs pLDDT
    axes[1, 0].scatter(agg_df['contact_density'], agg_df['interface_pLDDT_pep_mean'], 
                       alpha=0.5, s=20, color='green')
    axes[1, 0].set_xlabel('Contact Density')
    axes[1, 0].set_ylabel('Mean pLDDT (Peptide)')
    axes[1, 0].set_title('Contact Density vs Peptide Confidence')
    
    # 4. Peptide coverage vs pLDDT
    axes[1, 1].scatter(agg_df['peptide_coverage'], agg_df['interface_pLDDT_pep_mean'], 
                       alpha=0.5, s=20, color='purple')
    axes[1, 1].set_xlabel('Peptide Coverage')
    axes[1, 1].set_ylabel('Mean pLDDT (Peptide)')
    axes[1, 1].set_title('Peptide Coverage vs Confidence')
    
    plt.tight_layout()
    return fig

def plot_top_performers(agg_df, n_top=20):
    """Analyze and visualize top performing peptides"""
    # Get top N by number of pair contacts
    top_n = agg_df.nlargest(n_top, 'n_pair_contacts')
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Analysis of Top {n_top} Performing Peptides (by Pair Contacts)', fontsize=16, fontweight='bold')
    
    # 1. Bar plot of pair contacts
    axes[0, 0].barh(range(len(top_n)), top_n['n_pair_contacts'].values)
    axes[0, 0].set_yticks(range(len(top_n)))
    axes[0, 0].set_yticklabels([f"#{i+1}" for i in range(len(top_n))], fontsize=8)
    axes[0, 0].set_xlabel('Number of Pair Contacts')
    axes[0, 0].set_title(f'Top {n_top} by Pair Contacts')
    axes[0, 0].invert_yaxis()
    
    # 2. Contacts comparison
    x = np.arange(len(top_n))
    width = 0.35
    axes[0, 1].bar(x - width/2, top_n['n_pair_contacts'], width, label='Pair Contacts')
    axes[0, 1].bar(x + width/2, top_n['contacts_per_pep_res_mean']*10, width, 
                   label='Contacts/Residue × 10')
    axes[0, 1].set_xlabel('Peptide Rank')
    axes[0, 1].set_ylabel('Contact Metrics')
    axes[0, 1].set_title('Contact Metrics for Top Peptides')
    axes[0, 1].legend()
    axes[0, 1].set_xticks(x[::2])
    axes[0, 1].set_xticklabels([f"#{i+1}" for i in range(0, len(top_n), 2)])
    
    # 3. pLDDT comparison
    axes[1, 0].scatter(top_n['interface_pLDDT_pep_mean'], 
                       top_n['interface_pLDDT_ab_mean'], 
                       c=range(len(top_n)), cmap='viridis', s=100)
    axes[1, 0].set_xlabel('Peptide pLDDT Mean')
    axes[1, 0].set_ylabel('Antibody pLDDT Mean')
    axes[1, 0].set_title('pLDDT Scores for Top Peptides')
    axes[1, 0].plot([80, 100], [80, 100], 'k--', alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(axes[1, 0].collections[0], ax=axes[1, 0])
    cbar.set_label('Rank', rotation=270, labelpad=15)
    
    # 4. Contact density distribution
    axes[1, 1].boxplot([top_n['contact_density'], agg_df['contact_density']], 
                        labels=[f'Top {n_top}', 'All'])
    axes[1, 1].set_ylabel('Contact Density')
    axes[1, 1].set_title(f'Contact Density: Top {n_top} vs All')
    
    plt.tight_layout()
    return fig

def plot_peptide_variants_analysis(df):
    """Analyze different peptide variants if extractable"""
    df = extract_peptide_info(df)
    
    # Count variants
    variant_counts = df['peptide_variant'].value_counts()
    
    # Filter out 'Unknown' and get top variants
    known_variants = variant_counts[variant_counts.index != 'Unknown'].head(15)
    
    if len(known_variants) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Peptide Variant Analysis', fontsize=16, fontweight='bold')
        
        # 1. Variant frequency
        axes[0, 0].barh(range(len(known_variants)), known_variants.values)
        axes[0, 0].set_yticks(range(len(known_variants)))
        axes[0, 0].set_yticklabels(known_variants.index, fontsize=9)
        axes[0, 0].set_xlabel('Frequency')
        axes[0, 0].set_title('Top 15 Most Common Peptide Variants')
        axes[0, 0].invert_yaxis()
        
        # 2. Performance by variant (top 10 variants)
        top_variants = known_variants.head(10).index
        variant_performance = []
        for variant in top_variants:
            variant_data = df[df['peptide_variant'] == variant]
            variant_performance.append({
                'variant': variant,
                'mean_contacts': variant_data['n_pair_contacts'].mean(),
                'mean_pLDDT_pep': variant_data['interface_pLDDT_pep_mean'].mean(),
                'mean_density': variant_data['contact_density'].mean()
            })
        
        perf_df = pd.DataFrame(variant_performance)
        
        # Plot mean contacts
        axes[0, 1].bar(range(len(perf_df)), perf_df['mean_contacts'])
        axes[0, 1].set_xticks(range(len(perf_df)))
        axes[0, 1].set_xticklabels(perf_df['variant'], rotation=45, ha='right')
        axes[0, 1].set_ylabel('Mean Pair Contacts')
        axes[0, 1].set_title('Average Contacts by Variant')
        
        # Plot mean pLDDT
        axes[1, 0].bar(range(len(perf_df)), perf_df['mean_pLDDT_pep'], color='orange')
        axes[1, 0].set_xticks(range(len(perf_df)))
        axes[1, 0].set_xticklabels(perf_df['variant'], rotation=45, ha='right')
        axes[1, 0].set_ylabel('Mean pLDDT (Peptide)')
        axes[1, 0].set_title('Average pLDDT by Variant')
        
        # Plot mean density
        axes[1, 1].bar(range(len(perf_df)), perf_df['mean_density'], color='green')
        axes[1, 1].set_xticks(range(len(perf_df)))
        axes[1, 1].set_xticklabels(perf_df['variant'], rotation=45, ha='right')
        axes[1, 1].set_ylabel('Mean Contact Density')
        axes[1, 1].set_title('Average Contact Density by Variant')
        
        plt.tight_layout()
        return fig
    else:
        print("Could not extract peptide variant information for analysis")
        return None

def plot_confidence_thresholds(df):
    """Analyze performance at different pLDDT confidence thresholds"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Analysis by pLDDT Confidence Thresholds', fontsize=16, fontweight='bold')
    
    # Define confidence levels
    thresholds = [0, 50, 70, 80, 90]
    colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
    
    # 1. Distribution of peptide pLDDT scores
    for i in range(len(thresholds)-1):
        mask = (df['interface_pLDDT_pep_mean'] >= thresholds[i]) & \
               (df['interface_pLDDT_pep_mean'] < thresholds[i+1])
        axes[0, 0].hist(df[mask]['interface_pLDDT_pep_mean'], 
                        bins=20, alpha=0.7, color=colors[i],
                        label=f'{thresholds[i]}-{thresholds[i+1]}')
    
    axes[0, 0].set_xlabel('Peptide pLDDT Mean')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Distribution of Peptide Confidence Scores')
    axes[0, 0].legend()
    
    # 2. Number of contacts vs confidence level
    confidence_levels = pd.cut(df['interface_pLDDT_pep_mean'], 
                               bins=thresholds, 
                               labels=['Very Low', 'Low', 'Medium', 'High'])
    
    contact_by_conf = df.groupby(confidence_levels)['n_pair_contacts'].agg(['mean', 'std'])
    axes[0, 1].bar(range(len(contact_by_conf)), contact_by_conf['mean'], 
                   yerr=contact_by_conf['std'], capsize=5)
    axes[0, 1].set_xticks(range(len(contact_by_conf)))
    axes[0, 1].set_xticklabels(contact_by_conf.index)
    axes[0, 1].set_ylabel('Mean Pair Contacts')
    axes[0, 1].set_title('Contacts by Confidence Level')
    
    # 3. Scatter plot colored by confidence
    scatter = axes[1, 0].scatter(df['n_pair_contacts'], 
                                  df['contact_density'],
                                  c=df['interface_pLDDT_pep_mean'], 
                                  cmap='RdYlGn', s=20, alpha=0.6)
    axes[1, 0].set_xlabel('Number of Pair Contacts')
    axes[1, 0].set_ylabel('Contact Density')
    axes[1, 0].set_title('Contacts vs Density (colored by pLDDT)')
    plt.colorbar(scatter, ax=axes[1, 0], label='pLDDT')
    
    # 4. High confidence subset analysis
    high_conf = df[df['interface_pLDDT_pep_mean'] >= 80]
    low_conf = df[df['interface_pLDDT_pep_mean'] < 50]
    
    comparison_data = [
        high_conf['n_pair_contacts'].values if len(high_conf) > 0 else [0],
        low_conf['n_pair_contacts'].values if len(low_conf) > 0 else [0]
    ]
    
    bp = axes[1, 1].boxplot(comparison_data, 
                             labels=['High Conf.\n(pLDDT≥80)', 'Low Conf.\n(pLDDT<50)'])
    axes[1, 1].set_ylabel('Number of Pair Contacts')
    axes[1, 1].set_title('Contact Distribution by Confidence')
    
    # Add sample sizes
    for i, data in enumerate(comparison_data):
        axes[1, 1].text(i+1, axes[1, 1].get_ylim()[1]*0.95, 
                        f'n={len(data)}', ha='center')
    
    plt.tight_layout()
    return fig

def generate_summary_statistics(agg_df):
    """Generate and print summary statistics"""
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    print("\n### Dataset Overview ###")
    print(f"Total number of models: {len(agg_df)}")
    print(f"Mean pair contacts: {agg_df['n_pair_contacts'].mean():.2f} ± {agg_df['n_pair_contacts'].std():.2f}")
    print(f"Mean contact density: {agg_df['contact_density'].mean():.3f} ± {agg_df['contact_density'].std():.3f}")
    print(f"Mean peptide pLDDT: {agg_df['interface_pLDDT_pep_mean'].mean():.2f} ± {agg_df['interface_pLDDT_pep_mean'].std():.2f}")
    print(f"Mean antibody pLDDT: {agg_df['interface_pLDDT_ab_mean'].mean():.2f} ± {agg_df['interface_pLDDT_ab_mean'].std():.2f}")
    print(f"Mean peptide coverage: {agg_df['peptide_coverage'].mean():.2f} ± {agg_df['peptide_coverage'].std():.2f}")
    
    print("\n### Key Metrics ###")
    print(f"Max pair contacts: {agg_df['n_pair_contacts'].max():.0f}")
    print(f"Min pair contacts: {agg_df['n_pair_contacts'].min():.0f}")
    print(f"Median pair contacts: {agg_df['n_pair_contacts'].median():.2f}")

def main():
    """Main execution function"""
    OUTPUT_DIR = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020"
    # Load data
    agg_df = load_data()
    
    # Generate summary statistics
    generate_summary_statistics(agg_df)
    
    # Create all plots
    print("\nGenerating visualizations...")
    
    # 1. Distribution plots
    fig1 = plot_interaction_distributions(agg_df)
    fig1.savefig(OUTPUT_DIR + '/pli_distributions.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: pli_distributions.png")
    
    # 2. Correlation heatmap
    fig2 = plot_correlation_heatmap(agg_df)
    fig2.savefig(OUTPUT_DIR + '/pli_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: pli_correlation_heatmap.png")
    
    # 3. Quality vs Interactions
    fig3 = plot_quality_vs_interactions(agg_df)
    fig3.savefig(OUTPUT_DIR + '/pli_quality_vs_interactions.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: pli_quality_vs_interactions.png")
    
    # 4. Top performers analysis
    fig4 = plot_top_performers(agg_df)
    fig4.savefig(OUTPUT_DIR + '/pli_top_performers.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: pli_top_performers.png")
    
    # 5. Peptide variants analysis
    fig5 = plot_peptide_variants_analysis(agg_df)
    if fig5 is not None:
        fig5.savefig(OUTPUT_DIR + '/pli_peptide_variants.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: pli_peptide_variants.png")
    
    # 6. Confidence threshold analysis
    fig6 = plot_confidence_thresholds(agg_df)
    fig6.savefig(OUTPUT_DIR + '/pli_confidence_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: pli_confidence_analysis.png")
    
    # Show all plots (optional - comment out if running in batch mode)
    plt.show()
    
    print("\n" + "="*60)
    print("Analysis complete! All plots have been saved to OUTPUT_DIR/")
    print("="*60)

if __name__ == "__main__":
    main()
#%%