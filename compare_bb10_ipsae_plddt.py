#%%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from scipy.stats import pearsonr

# Configuration
BB10_FILES = {
    'BB10-1': "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv",
    'BB10-2': "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv",
    'BB10-3': "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv",
    'BB10-4': "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv",
    'BB10-5': "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv"
}

SUMMARY_IPSAE_CSV = {
    'BB10-1': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-1/ipsae_output.csv',
    'BB10-2': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-2/ipsae_output.csv',
    'BB10-3': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-3/ipsae_output.csv',
    'BB10-4': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-4/ipsae_output.csv',
    'BB10-5': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-5/ipsae_output.csv'
}

OUTPUT_CSV = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/bb10_vs_ipsae_plddt_comparison.csv"
OUTPUT_PLOT = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/bb10_vs_ipsae_plddt_comparison.png"

def normalize_plddt(val):
    """Normalize pLDDT to 0-1 scale if it's 0-100."""
    try:
        val = float(val)
        if val > 1.0:
            return val / 100.0
        return val
    except (ValueError, TypeError):
        return np.nan

def extract_basename_bb10(name):
    """Extract 'BB10-1_53_3' from 'BB10-1_53_3.pdb'."""
    return str(name).replace('.pdb', '')

def extract_basename_ipsae(name):
    """Extract 'BB10-1_53_3' from 'BB10-1_53_3_relaxed_rank_001_...'."""
    if pd.isna(name): return ""
    # Split by underscore and rejoin the first 3 parts (e.g., BB10-1, 53, 3)
    parts = str(name).split('_')
    if len(parts) >= 3:
        return f"{parts[0]}_{parts[1]}_{parts[2]}"
    return name

def main():
    all_merged_data = []

    for key in BB10_FILES.keys():
        bb10_path = BB10_FILES[key]
        ipsae_path = SUMMARY_IPSAE_CSV[key]

        if not os.path.exists(bb10_path) or not os.path.exists(ipsae_path):
            print(f"Skipping {key}: file not found")
            continue

        print(f"Processing {key}...")
        
        # Load BB10 data
        # Note: combined_data.csv has two pLDDT columns. Column 2 is the average pLDDT.
        df_bb10 = pd.read_csv(bb10_path)
        # Use simple column indexing or name matching. In my research, col 2 was 'pLDDT'
        # The specific column for average pLDDT isUsually the first one or named 'pLDDT'
        plddt_col_bb10 = [c for c in df_bb10.columns if c == 'pLDDT'][0]
        
        df_bb10['BaseName'] = df_bb10['Name'].apply(extract_basename_bb10)
        df_bb10['pLDDT_BB10'] = df_bb10[plddt_col_bb10].apply(normalize_plddt)
        df_bb10 = df_bb10[['BaseName', 'pLDDT_BB10']]

        # Load IPSAE data
        df_ipsae = pd.read_csv(ipsae_path)
        # Only take B->A interaction if available, or just deduplicate models
        # Based on research, Sequence_B is the peptide and Mean_pLDDT_B is its pLDDT
        df_ipsae['BaseName'] = df_ipsae['InputFile'].apply(extract_basename_ipsae)
        df_ipsae['pLDDT_IPSAE'] = df_ipsae['Mean_pLDDT_B'].apply(normalize_plddt)
        
        # Deduplicate IPSAE: multiple rows for same InputFile (asym/max) usually have same Mean_pLDDT_B
        df_ipsae = df_ipsae.drop_duplicates(subset=['BaseName'])
        df_ipsae = df_ipsae[['BaseName', 'pLDDT_IPSAE']]

        # Merge
        merged = pd.merge(df_bb10, df_ipsae, on='BaseName', how='inner')
        merged['Dataset'] = key
        all_merged_data.append(merged)

    if not all_merged_data:
        print("No data merged!")
        return

    final_df = pd.concat(all_merged_data, ignore_index=True)
    final_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved merged data to {OUTPUT_CSV}")

    # Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 8))
    
    # Subplot 1: Scatter plot
    sns.scatterplot(data=final_df, x='pLDDT_BB10', y='pLDDT_IPSAE', hue='Dataset', alpha=0.6, s=60, edgecolor='black', ax=ax1)
    
    # Statistics
    mask = final_df['pLDDT_BB10'].notna() & final_df['pLDDT_IPSAE'].notna()
    if mask.any():
        r, p = pearsonr(final_df.loc[mask, 'pLDDT_BB10'], final_df.loc[mask, 'pLDDT_IPSAE'])
        ax1.set_title(f"pLDDT Comparison: BB10 vs IPSAE\nPearson R = {r:.4f} (n={mask.sum()})")
    else:
        ax1.set_title("pLDDT Comparison: BB10 vs IPSAE (No shared data)")

    # Reference line y=x
    lims = [0, 1]
    ax1.plot(lims, lims, 'r--', alpha=0.75, zorder=0, label='y=x')
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel('BB10 Combined Data pLDDT')
    ax1.set_ylabel('IPSAE Mean_B_pLDDT')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Distribution Comparison
    # Melt the dataframe for easy plotting with seaborn
    df_melted = final_df.melt(id_vars=['BaseName', 'Dataset'], value_vars=['pLDDT_BB10', 'pLDDT_IPSAE'], 
                             var_name='Source', value_name='pLDDT')
    
    # Replace labels for better legend
    df_melted['Source'] = df_melted['Source'].replace({'pLDDT_BB10': 'BB10 Combined', 'pLDDT_IPSAE': 'IPSAE Mean_B'})
    
    sns.histplot(data=df_melted, x='pLDDT', hue='Source', element="step", kde=True, bins=30, ax=ax2, alpha=0.4)
    ax2.set_xlim(0, 1)
    ax2.set_title('pLDDT Distribution Comparison')
    ax2.set_xlabel('AF2 pLDDT (0-1 scale)')
    ax2.set_ylabel('Count')
    ax2.grid(True, alpha=0.3)
    
    # Threshold analysis (0.75)
    thresh = 0.75
    total_high_bb10 = (final_df['pLDDT_BB10'] >= thresh).sum()
    total_high_ipsae = (final_df['pLDDT_IPSAE'] >= thresh).sum()
    lost_high = final_df[(final_df['pLDDT_BB10'] >= thresh) & (final_df['pLDDT_IPSAE'] < thresh)]
    gained_high = final_df[(final_df['pLDDT_BB10'] < thresh) & (final_df['pLDDT_IPSAE'] >= thresh)]
    
    print(f"\nThreshold Analysis ({thresh}):")
    print(f"Total matched models: {len(final_df)}")
    print(f"Total BB10 pLDDT >= {thresh}: {total_high_bb10}")
    print(f"Total IPSAE Mean_B_pLDDT >= {thresh}: {total_high_ipsae}")
    print(f"Models that fell BELOW {thresh} in IPSAE (from >= {thresh} in BB10): {len(lost_high)}")
    print(f"Models that rose ABOVE {thresh} in IPSAE (from < {thresh} in BB10): {len(gained_high)}")

    # Subplot 3: Violin Plot for High-BB10 models
    high_bb10_subset = final_df[final_df['pLDDT_BB10'] >= thresh]
    if not high_bb10_subset.empty:
        # Melt for categorical plotting
        subset_melted = high_bb10_subset.melt(value_vars=['pLDDT_BB10', 'pLDDT_IPSAE'], 
                                             var_name='Source', value_name='pLDDT')
        subset_melted['Source'] = subset_melted['Source'].replace({'pLDDT_BB10': f'Original (>= {thresh})', 'pLDDT_IPSAE': 'New (IPSAE)'})
        
        sns.violinplot(data=subset_melted, x='Source', y='pLDDT', palette=['blue', 'green'], inner="stick", cut=0, ax=ax3)
        ax3.set_ylim(0, 1)
        ax3.set_title(f'pLDDT Shift for High-Confidence Models\n(BB10 original pLDDT >= {thresh}, n={len(high_bb10_subset)})')
        ax3.set_ylabel('pLDDT (0-1 scale)')
        ax3.set_xlabel('')
        ax3.grid(True, alpha=0.3)
        # Add a horizontal line at threshold
        ax3.axhline(thresh, color='red', linestyle='--', alpha=0.8, label=f'Thresh={thresh}')
        ax3.legend()
    else:
        ax3.set_title(f"No models with pLDDT >= {thresh}")

    # Add text to plot
    info_text = (f"Threshold ({thresh}) Analysis:\n"
                 f"BB10 >= {thresh}: {total_high_bb10}\n"
                 f"IPSAE >= {thresh}: {total_high_ipsae}\n"
                 f"Fell Below: {len(lost_high)}\n"
                 f"Rose Above: {len(gained_high)}")
    ax1.text(0.05, 0.95, info_text, transform=ax1.transAxes, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), fontsize=10)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    print(f"Saved plot to {OUTPUT_PLOT}")

if __name__ == "__main__":
    main()
#%%