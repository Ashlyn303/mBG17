#%%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# File paths
file_paths = [
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv'
]

# Labels for the datasets
labels = ['mBG17_BB2', 'mBG17_BB2_FineNet', 'mBG17_BB2_FineNet2']

# Colors for each dataset
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

def load_data(file_paths):
    """Load data from CSV files and return list of dataframes"""
    dataframes = []
    for i, path in enumerate(file_paths):
        try:
            df = pd.read_csv(path)
            # Check if pLDDT column exists (case-insensitive)
            plddt_col = None
            for col in df.columns:
                if col.lower() in ['plddt', 'plddt_score', 'confidence']:
                    plddt_col = col
                    break
            
            if plddt_col is None:
                print(f"Warning: No pLDDT column found in {path}")
                print(f"Available columns: {df.columns.tolist()}")
                continue
            
            # Add dataset label
            df['dataset'] = labels[i]
            dataframes.append(df[[plddt_col, 'dataset']].rename(columns={plddt_col: 'pLDDT'}))
            print(f"Loaded {len(df)} rows from {labels[i]}")
            
        except Exception as e:
            print(f"Error loading {path}: {e}")
    
    return dataframes

def plot_combined_distribution(dataframes):
    """Plot 1: Combined distribution of all datasets"""
    # Combine all dataframes
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    plt.figure(figsize=(12, 8))
    
    # Create histogram
    plt.subplot(2, 1, 1)
    plt.hist(combined_df['pLDDT'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Combined pLDDT Distribution (All Datasets)', fontsize=14, fontweight='bold')
    plt.xlabel('pLDDT Score')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    mean_plddt = combined_df['pLDDT'].mean()
    median_plddt = combined_df['pLDDT'].median()
    std_plddt = combined_df['pLDDT'].std()
    
    plt.axvline(mean_plddt, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_plddt:.2f}')
    plt.axvline(median_plddt, color='green', linestyle='--', linewidth=2, label=f'Median: {median_plddt:.2f}')
    plt.legend()
    
    # Create density plot
    plt.subplot(2, 1, 2)
    combined_df['pLDDT'].plot.density(alpha=0.7, color='skyblue', linewidth=2)
    plt.title('Combined pLDDT Density Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('pLDDT Score')
    plt.ylabel('Density')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('combined_plddt_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\n=== Combined Dataset Statistics ===")
    print(f"Total samples: {len(combined_df)}")
    print(f"Mean pLDDT: {mean_plddt:.2f}")
    print(f"Median pLDDT: {median_plddt:.2f}")
    print(f"Standard deviation: {std_plddt:.2f}")
    print(f"Min pLDDT: {combined_df['pLDDT'].min():.2f}")
    print(f"Max pLDDT: {combined_df['pLDDT'].max():.2f}")

def plot_separated_distributions(dataframes):
    """Plot 2: Separated distributions in one plot"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Overlapping histograms
    ax1 = axes[0, 0]
    for i, df in enumerate(dataframes):
        ax1.hist(df['pLDDT'], bins=30, alpha=0.6, label=labels[i], 
                color=colors[i], edgecolor='black', linewidth=0.5)
    ax1.set_title('pLDDT Distribution Comparison (Histograms)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('pLDDT Score')
    ax1.set_ylabel('Frequency')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Overlapping density plots
    ax2 = axes[0, 1]
    for i, df in enumerate(dataframes):
        df['pLDDT'].plot.density(ax=ax2, alpha=0.7, label=labels[i], 
                                color=colors[i], linewidth=2)
    ax2.set_title('pLDDT Density Distribution Comparison', fontsize=12, fontweight='bold')
    ax2.set_xlabel('pLDDT Score')
    ax2.set_ylabel('Density')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Box plots
    ax3 = axes[1, 0]
    combined_df = pd.concat(dataframes, ignore_index=True)
    sns.boxplot(data=combined_df, x='dataset', y='pLDDT', ax=ax3, palette=colors)
    ax3.set_title('pLDDT Distribution Box Plots', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Dataset')
    ax3.set_ylabel('pLDDT Score')
    ax3.tick_params(axis='x', rotation=45)
    
    # Plot 4: Violin plots
    ax4 = axes[1, 1]
    sns.violinplot(data=combined_df, x='dataset', y='pLDDT', ax=ax4, palette=colors)
    ax4.set_title('pLDDT Distribution Violin Plots', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Dataset')
    ax4.set_ylabel('pLDDT Score')
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('separated_plddt_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print individual statistics
    print("\n=== Individual Dataset Statistics ===")
    for i, df in enumerate(dataframes):
        print(f"\n{labels[i]}:")
        print(f"  Samples: {len(df)}")
        print(f"  Mean pLDDT: {df['pLDDT'].mean():.2f}")
        print(f"  Median pLDDT: {df['pLDDT'].median():.2f}")
        print(f"  Std deviation: {df['pLDDT'].std():.2f}")
        print(f"  Min pLDDT: {df['pLDDT'].min():.2f}")
        print(f"  Max pLDDT: {df['pLDDT'].max():.2f}")

def main():
    """Main function to execute the analysis"""
    print("Loading data from CSV files...")
    dataframes = load_data(file_paths)
    
    if len(dataframes) == 0:
        print("No valid data loaded. Please check your file paths and column names.")
        return
    
    print(f"\nSuccessfully loaded {len(dataframes)} datasets")
    
    # Generate plots
    print("\nGenerating combined distribution plot...")
    plot_combined_distribution(dataframes)
    
    print("\nGenerating separated distribution plots...")
    plot_separated_distributions(dataframes)
    
    print("\nAnalysis complete! Plots saved as PNG files.")

if __name__ == "__main__":
    # Set style for better-looking plots
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    main()