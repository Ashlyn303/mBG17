#%%
import json
import numpy as np
import os
import pandas as pd
from pathlib import Path

def read_json_data(json_file):
    """
    Read data from JSON file.
    
    Args:
        json_file (str): Path to the JSON file
        
    Returns:
        dict: JSON data
    """
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error reading {json_file}: {str(e)}")
        return None

def calculate_chain_plddt(plddt_list, chain_range):
    """
    Calculate average pLDDT for a specific chain.
    
    Args:
        plddt_list (list): List of pLDDT values
        chain_range (tuple): (start, end) indices for the chain
        
    Returns:
        float: Average pLDDT for the chain
    """
    chain_start, chain_end = chain_range
    chain_plddt = plddt_list[chain_start:chain_end+1]
    return np.mean(chain_plddt)

def calculate_ipae(pae_matrix, chain1_range, chain2_range):
    """
    Calculate interface PAE between two chains by averaging both interface regions.
    
    Args:
        pae_matrix (numpy.ndarray): Full PAE matrix
        chain1_range (tuple): (start, end) indices for first chain
        chain2_range (tuple): (start, end) indices for second chain
        
    Returns:
        float: Average interface PAE value from both interface regions
    """
    # Extract interface region
    chain1_start, chain1_end = chain1_range
    chain2_start, chain2_end = chain2_range
    
    # Get interface PAE values from both regions
    interface_region_B = pae_matrix[chain1_start:chain1_end+1, chain2_start:chain2_end+1]
    interface_region_C = pae_matrix[chain2_start:chain2_end+1, chain1_start:chain1_end+1]
    
    print('interface_region_B:', interface_region_B)
    print('interface_region_C:', interface_region_C)
    
    # Calculate average PAE for both interface regions
    ipae = (np.sum(interface_region_B) + np.sum(interface_region_C)) / (interface_region_B.size + interface_region_C.size)
    
    return ipae

def process_json_files(folder_path, chain1_range, chain2_range):
    """
    Process all JSON files in the folder and extract metrics.
    
    Args:
        folder_path (str): Path to folder containing JSON files
        chain1_range (tuple): (start, end) indices for first chain
        chain2_range (tuple): (start, end) indices for second chain
        
    Returns:
        pandas.DataFrame: DataFrame containing extracted metrics
    """
    results = []
    
    # Get all JSON files in the folder
    json_files = list(Path(folder_path).glob('*.json'))
    
    for json_file in json_files:
        data = read_json_data(json_file)
        if data is None:
            continue
            
        try:
            # Extract metrics
            metrics = {
                'filename': json_file.name,
                'chain_B_pLDDT': calculate_chain_plddt(data['plddt'], chain2_range) if 'plddt' in data else None,
                'pTM': data.get('ptm', None),
                'iPTM': data.get('iptm', None),
                'PAE': np.mean(data['pae']) if 'pae' in data else None,
                'iPAE': calculate_ipae(np.array(data['pae']), chain1_range, chain2_range) if 'pae' in data else None
            }
            results.append(metrics)
            
        except Exception as e:
            print(f"Error processing {json_file.name}: {str(e)}")
            continue
    
    # Create DataFrame and sort by filename
    df = pd.DataFrame(results)
    df = df.sort_values('filename')
    
    return df

def main():
    # Configuration
    folder_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_json"  # Replace with your folder path
    
    # Define chain ranges (adjust based on your protein structure)
    chain1_range = (0, 244)    # Example: Chain A residues 1-101
    chain2_range = (245, 255)  # Example: Chain B residues 102-201
    
    # Process all JSON files
    results_df = process_json_files(folder_path, chain1_range, chain2_range)
    
    # Save results to CSV
    output_file = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_figure/json_metrics.csv"
    results_df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")
    
    # Display summary statistics
    print("\nSummary Statistics:")
    print(results_df.describe())
    
    # Optional: Create visualizations
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Create correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(results_df.select_dtypes('number').corr(), annot=True, cmap='coolwarm')
        plt.title('Correlation between metrics')
        plt.tight_layout()
        plt.savefig('metrics_correlation.png')
        plt.close()
        
        # Create box plots for each metric
        plt.figure(figsize=(12, 6))
        results_df.select_dtypes('number').boxplot()
        plt.xticks(rotation=45)
        plt.title('Distribution of metrics')
        plt.tight_layout()
        plt.savefig('metrics_distribution.png')
        plt.close()
        
    except Exception as e:
        print(f"Error creating visualizations: {str(e)}")

if __name__ == "__main__":
    main()

#%%