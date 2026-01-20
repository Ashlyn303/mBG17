#%%
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import os

'---Image settings-----'
size = 25
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
plt.rc('xtick.major', width=3)     # x axis tick width
plt.rc('ytick.major', width=3)     # y axis tick width
plt.rc('xtick.major', size=8)      # x axis tick length
plt.rc('ytick.major', size=8)      # y axis tick length
plt.rc('xtick.minor', width=1.5)   # minor tick width
plt.rc('ytick.minor', width=1.5)   # minor tick width
plt.rc('xtick.minor', size=4)      # minor tick length
plt.rc('ytick.minor', size=4)      # minor tick length
mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

def analyze_distribution(data):
    """
    Perform statistical analysis on the pLDDT distribution.
    """
    analysis = {
        'count': len(data),
        'mean': np.mean(data),
        'median': np.median(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'skewness': stats.skew(data),
        'kurtosis': stats.kurtosis(data)
    }
    
    # Calculate percentiles
    percentiles = [25, 50, 75, 90, 95]
    for p in percentiles:
        analysis[f'percentile_{p}'] = np.percentile(data, p)
    
    # Perform normality test
    _, p_value = stats.normaltest(data)
    analysis['normality_test_p_value'] = p_value
    
    return analysis

def plot_distribution(data, title, save_path=None):
    """
    Create and save distribution plots for pLDDT values.
    """
    plt.figure(figsize=(12, 8))
    
    # Create subplot for the main distribution
    # plt.subplot(2, 1, 1)
    sns.histplot(data, bins=50, kde=True)
    plt.title(f'AF2 pLDDT Distribution - {title}')
    plt.xlabel('pLDDT Score')
    plt.ylabel('Count')
    
    # Add mean and median lines
    plt.axvline(np.mean(data), color='red', linestyle='dashed', label=f'Mean: {np.mean(data):.2f}')
    plt.axvline(np.median(data), color='green', linestyle='dashed', label=f'Median: {np.median(data):.2f}')
    plt.legend()
    
    # Create subplot for the Q-Q plot
    # plt.subplot(2, 1, 2)
    # stats.probplot(data, dist="norm", plot=plt)
    # plt.title('Q-Q Plot')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def analyze_csv_file(file_path, output_dir):
    """
    Analyze a single CSV file.
    """
    try:
        # Read the CSV file
        df = pd.read_csv(file_path)
        
        if 'pLDDT' not in df.columns:
            print(f"Warning: 'pLDDT' column not found in {file_path}")
            return None
        
        # Get pLDDT data and remove any NaN values
        plddt_data = df['pLDDT'].dropna().values
        
        if len(plddt_data) == 0:
            print(f"Warning: No valid pLDDT data found in {file_path}")
            return None
        
        # Perform analysis
        analysis_results = analyze_distribution(plddt_data)
        
        # Create file name base from the original file name
        file_base = Path(file_path).stem
        
        # Save plots
        plot_distribution(
            plddt_data, 
            title=file_base,
            save_path=os.path.join(output_dir, f'{file_base}_distribution.png')
        )
        
        # Save analysis results
        results_df = pd.DataFrame([analysis_results])
        results_df.to_csv(os.path.join(output_dir, f'{file_base}_analysis.csv'), index=False)
        
        return analysis_results
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def main():
    # Set the directory path
    directory = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_bindcraft_berg/mBG17_100_CDRs/all_files"

    # Create output directory for results
    output_dir = os.path.join(directory, 'analysis_results')
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a summary DataFrame to store results from all files
    all_results = []
    
    # Process each CSV file
    for csv_file in Path(directory).glob('*.csv'):
        print(f"\nProcessing: {csv_file.name}")
        results = analyze_csv_file(csv_file, output_dir)
        
        if results:
            results['filename'] = csv_file.name
            all_results.append(results)
    
    # Create and save summary report
    if all_results:
        summary_df = pd.DataFrame(all_results)
        summary_df.set_index('filename', inplace=True)
        summary_path = os.path.join(output_dir, 'summary_analysis.csv')
        summary_df.to_csv(summary_path)
        
        print(f"\nAnalysis complete! Results saved to: {output_dir}")
        print(f"Summary report saved as: {summary_path}")
        
        # Print summary statistics
        print("\nSummary of pLDDT scores across all files:")
        print("-" * 50)
        print(summary_df[['mean', 'median', 'std']].round(2))
    else:
        print("\nNo valid data was processed.")

if __name__ == "__main__":
    main()
#%%