#%%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
import os
import glob

def load_and_combine_csv_files(csv_files, file_labels=None):
    """
    Load and combine multiple CSV files into a single DataFrame
    
    Parameters:
    csv_files (list): List of CSV file paths
    file_labels (list): Optional list of labels for each file (for tracking source)
    
    Returns:
    pandas.DataFrame: Combined dataframe with optional source column
    """
    
    combined_data = []
    
    for i, csv_file in enumerate(csv_files):
        try:
            df = pd.read_csv(csv_file)
            
            # Add source file information
            if file_labels and i < len(file_labels):
                df['Source_File'] = file_labels[i]
            else:
                df['Source_File'] = os.path.basename(csv_file)
            
            combined_data.append(df)
            print(f"Loaded {len(df)} rows from {os.path.basename(csv_file)}")
            
        except Exception as e:
            print(f"Error loading {csv_file}: {e}")
            continue
    
    if not combined_data:
        raise ValueError("No CSV files were successfully loaded")
    
    # Combine all dataframes
    combined_df = pd.concat(combined_data, ignore_index=True)
    print(f"\nTotal combined data: {len(combined_df)} rows from {len(combined_data)} files")
    
    return combined_df

def create_analysis_plots(csv_files, file_labels=None, output_dir=None, color_by_source=False):
    """
    Create three scatter plots analyzing the relationship between Average_pLDDT and 
    sequence alignment metrics from multiple CSV files
    
    Parameters:
    csv_files (list or str): List of CSV file paths, or single file path, or directory path with wildcards
    file_labels (list): Optional list of labels for each file
    output_dir (str): Optional directory to save plots
    color_by_source (bool): Whether to color points by source file
    """
    
    # Handle different input types for csv_files
    if isinstance(csv_files, str):
        if '*' in csv_files or '?' in csv_files:
            # Handle wildcard patterns
            csv_files = glob.glob(csv_files)
            if not csv_files:
                raise ValueError(f"No files found matching pattern")
        elif os.path.isdir(csv_files):
            # Handle directory input
            csv_files = glob.glob(os.path.join(csv_files, "*.csv"))
            if not csv_files:
                raise ValueError(f"No CSV files found in directory {csv_files}")
        else:
            # Single file
            csv_files = [csv_files]
    
    print(f"Processing {len(csv_files)} CSV files...")
    for file in csv_files:
        print(f"  - {os.path.basename(file)}")
    
    # Load and combine data
    try:
        df = load_and_combine_csv_files(csv_files, file_labels)
    except Exception as e:
        print(f"Error combining CSV files: {e}")
        return
    
    # Check if required columns exist
    required_columns = ['Average_pLDDT', 'Exact_Matches', 'Property_Matches', 'Blosum62']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Error: Missing columns in the dataset: {missing_columns}")
        print(f"Available columns: {list(df.columns)}")
        return
    
    # Remove any rows with NaN values in the required columns
    df_clean = df[required_columns + ['Source_File']].dropna()
    print(f"After removing NaN values: {len(df_clean)} rows")
    
    # Print data distribution by source
    print(f"\nData distribution by source file:")
    source_counts = df_clean['Source_File'].value_counts()
    for source, count in source_counts.items():
        print(f"  {source}: {count} rows")
    
    # Set up the plotting style
    plt.style.use('default')
    
    # Create figure with three subplots
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('Protein Sequence Analysis: pLDDT vs Alignment Metrics (Combined Data)', 
                 fontsize=16, fontweight='bold')
    
    # Define the metrics to plot
    metrics = [
        ('Exact_Matches', 'Exact Matches', 'tab:blue'),
        ('Property_Matches', 'Property Matches', 'tab:orange'), 
        ('Blosum62', 'BLOSUM62 Score', 'tab:green')
    ]
    
    # Set up colors for different source files if requested
    if color_by_source and len(csv_files) > 1:
        unique_sources = df_clean['Source_File'].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_sources)))
        source_color_map = dict(zip(unique_sources, colors))
    
    # Create scatter plots
    for i, (metric_col, metric_name, default_color) in enumerate(metrics):
        ax = axes[i]
        
        # Create scatter plot
        if color_by_source and len(csv_files) > 1:
            # Plot each source file with different colors
            for source in df_clean['Source_File'].unique():
                source_data = df_clean[df_clean['Source_File'] == source]
                ax.scatter(source_data['Average_pLDDT'], source_data[metric_col], 
                          alpha=0.6, c=[source_color_map[source]], s=30, 
                          edgecolors='white', linewidth=0.5, label=source)
        else:
            # Single color for all data
            scatter = ax.scatter(df_clean['Average_pLDDT'], df_clean[metric_col], 
                               alpha=0.6, c=default_color, s=30, 
                               edgecolors='white', linewidth=0.5)
        
        # Calculate and plot trend line
        try:
            # Calculate linear regression
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                df_clean['Average_pLDDT'], df_clean[metric_col]
            )
            
            # Create trend line
            x_trend = np.linspace(df_clean['Average_pLDDT'].min(), 
                                df_clean['Average_pLDDT'].max(), 100)
            y_trend = slope * x_trend + intercept
            
            ax.plot(x_trend, y_trend, color='red', linewidth=2, alpha=0.8, 
                   linestyle='--', label=f'Trend (R² = {r_value**2:.3f})')
            
            # Add correlation info to the plot
            ax.text(0.05, 0.95, f'R² = {r_value**2:.3f}\np = {p_value:.2e}\nn = {len(df_clean)}', 
                   transform=ax.transAxes, fontsize=10, 
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                   verticalalignment='top')
            
        except Exception as e:
            print(f"Warning: Could not calculate trend line for {metric_name}: {e}")
        
        # Customize the plot
        ax.set_xlabel('Average pLDDT', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_name, fontsize=12, fontweight='bold')
        ax.set_title(f'pLDDT vs {metric_name}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add legend (limit entries to avoid overcrowding)
        if color_by_source and len(csv_files) > 1:
            if len(df_clean['Source_File'].unique()) <= 10:
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
            else:
                ax.legend(['Trend line'], loc='upper right')
        else:
            ax.legend(['Trend line'], loc='upper right')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or display plots
    if output_dir:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Save combined plot
        plt.savefig(f"{output_dir}/pLDDT_vs_all_metrics_combined.png", dpi=300, bbox_inches='tight')
        
        # Save individual plots
        for i, (metric_col, metric_name, default_color) in enumerate(metrics):
            fig_single = plt.figure(figsize=(10, 8))
            ax_single = fig_single.add_subplot(111)
            
            # Recreate individual plot
            if color_by_source and len(csv_files) > 1:
                for source in df_clean['Source_File'].unique():
                    source_data = df_clean[df_clean['Source_File'] == source]
                    ax_single.scatter(source_data['Average_pLDDT'], source_data[metric_col], 
                                    alpha=0.6, c=[source_color_map[source]], s=30, 
                                    edgecolors='white', linewidth=0.5, label=source)
            else:
                scatter = ax_single.scatter(df_clean['Average_pLDDT'], df_clean[metric_col], 
                                          alpha=0.6, c=default_color, s=30, 
                                          edgecolors='white', linewidth=0.5)
            
            # Add trend line
            try:
                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    df_clean['Average_pLDDT'], df_clean[metric_col]
                )
                x_trend = np.linspace(df_clean['Average_pLDDT'].min(), 
                                    df_clean['Average_pLDDT'].max(), 100)
                y_trend = slope * x_trend + intercept
                ax_single.plot(x_trend, y_trend, color='red', linewidth=2, alpha=0.8, linestyle='--')
                
                ax_single.text(0.05, 0.95, f'R² = {r_value**2:.3f}\np = {p_value:.2e}\nn = {len(df_clean)}', 
                             transform=ax_single.transAxes, fontsize=12, 
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                             verticalalignment='top')
            except:
                pass
            
            ax_single.set_xlabel('Average pLDDT', fontsize=12, fontweight='bold')
            ax_single.set_ylabel(metric_name, fontsize=12, fontweight='bold')
            ax_single.set_title(f'pLDDT vs {metric_name} (Combined Data)', fontsize=14, fontweight='bold')
            ax_single.grid(True, alpha=0.3)
            
            if color_by_source and len(csv_files) > 1 and len(df_clean['Source_File'].unique()) <= 10:
                ax_single.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/pLDDT_vs_{metric_col}_combined.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"Plots saved to {output_dir}")
    
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS (COMBINED DATA)")
    print("="*80)
    
    print(f"\nCombined dataset: {len(df_clean)} data points from {len(csv_files)} files")
    print(f"Average pLDDT range: {df_clean['Average_pLDDT'].min():.1f} - {df_clean['Average_pLDDT'].max():.1f}")
    
    for metric_col, metric_name, _ in metrics:
        print(f"\n{metric_name}:")
        print(f"  Range: {df_clean[metric_col].min()} - {df_clean[metric_col].max()}")
        print(f"  Mean: {df_clean[metric_col].mean():.2f}")
        print(f"  Std: {df_clean[metric_col].std():.2f}")
        
        # Calculate correlation
        correlation = df_clean['Average_pLDDT'].corr(df_clean[metric_col])
        print(f"  Correlation with pLDDT: {correlation:.3f}")
    
    # Print statistics by source file
    if len(csv_files) > 1:
        print(f"\n" + "="*60)
        print("STATISTICS BY SOURCE FILE")
        print("="*60)
        
        for source in df_clean['Source_File'].unique():
            source_data = df_clean[df_clean['Source_File'] == source]
            print(f"\n{source} ({len(source_data)} data points):")
            print(f"  pLDDT: {source_data['Average_pLDDT'].mean():.1f} ± {source_data['Average_pLDDT'].std():.1f}")
            
            for metric_col, metric_name, _ in metrics:
                mean_val = source_data[metric_col].mean()
                std_val = source_data[metric_col].std()
                print(f"  {metric_name}: {mean_val:.2f} ± {std_val:.2f}")

def main():
    """
    Main function to run the analysis with multiple CSV files
    """
    
    # Method 1: List specific files
    csv_files = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv',
    '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv',
    
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv',
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv',
    
    '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mmalign_3_ansgstrom_alignment_RMSD_20_cutoff_pLDDT_0_v2.csv',
    ]
    
    # Method 2: Use wildcard pattern (uncomment to use)
    # csv_files = '/path/to/your/files/*_v2.csv'
    
    # Method 3: Use directory (uncomment to use)
    # csv_files = '/path/to/your/directory'
    
    # Optional: Custom labels for each file (must match number of files)
    file_labels = [
        'BB1_SeqAlign',
        'BB2_Data',
        'BB3_Data',
    ]
    
    # Optional: specify output directory to save plots
    output_dir = None  # Set to a directory path if you want to save plots
    # output_dir = '/path/to/output/directory'
    
    # Whether to color points by source file (useful when combining multiple datasets)
    color_by_source = True
    
    # Create the plots
    create_analysis_plots(csv_files, file_labels, output_dir, color_by_source)

if __name__ == "__main__":
    main()

#%%