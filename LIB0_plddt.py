#%%
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

'---Image settings-----'
size = 25
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

def analyze_plddt_distribution(folder_path):
    """
    Analyze pLDDT values from Excel files in the specified folder and save sequences with their pLDDT scores.
    Also includes file name and model information.
    """
    # List to store all pLDDT values
    all_plddt_values = []
    # List to store sequence and pLDDT pairs with additional information
    data_collection = []
    
    # Get all Excel files in the folder
    excel_files = list(Path(folder_path).glob('*.xlsx'))
    
    if not excel_files:
        print(f"No Excel files found in {folder_path}")
        return
    
    print(f"Found {len(excel_files)} Excel files")
    
    # Process each Excel file
    for file_path in excel_files:
        try:
            # Read the Excel file
            df = pd.read_excel(file_path)
            
            print(f"\nFile: {file_path.name}")
            print("Columns in this file:")
            for col in df.columns:
                print(f"  - '{col}' (type: {type(col)})")
            
            # Try different possible formats of the pLDDT column name
            possible_plddt_columns = ['77.84', 77.84, ' 77.84', '77.84 ']
            found_plddt_column = None
            
            for col in possible_plddt_columns:
                if col in df.columns:
                    found_plddt_column = col
                    break
            
            # Required columns
            sequence_column = 'Original seq.'
            model_column = 'Model'
            
            if found_plddt_column is not None and sequence_column in df.columns:
                # Get the base filename without extension
                file_name = file_path.stem
                
                # Prepare data for collection
                valid_data = df[[sequence_column, found_plddt_column]]
                if model_column in df.columns:
                    valid_data[model_column] = df[model_column]
                else:
                    valid_data[model_column] = None  # or some default value
                
                # Drop rows with NaN values in essential columns
                valid_data = valid_data.dropna(subset=[sequence_column, found_plddt_column])
                
                # Add to our collection
                for _, row in valid_data.iterrows():
                    data_entry = {
                        'file_name': file_name,
                        'model': row[model_column] if model_column in df.columns else None,
                        'chain_b_sequence': row[sequence_column],
                        'mean_plddt': row[found_plddt_column]
                    }
                    data_collection.append(data_entry)
                
                # Collect pLDDT values for distribution plot
                all_plddt_values.extend(valid_data[found_plddt_column].tolist())
                
                print(f"Successfully processed {len(valid_data)} rows")
            else:
                missing_cols = []
                if found_plddt_column is None:
                    missing_cols.append("pLDDT column (77.84)")
                if sequence_column not in df.columns:
                    missing_cols.append(f"sequence column ({sequence_column})")
                print(f"Missing required columns: {', '.join(missing_cols)}")
                
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
    
    if not data_collection:
        print("No valid data found to save")
        return
    
    # Create DataFrame from collected data and save to CSV
    output_df = pd.DataFrame(data_collection)
    csv_path = os.path.join(folder_path, 'sequence_plddt_data.csv')
    output_df.to_csv(csv_path, index=False)
    print(f"\nSaved sequence and pLDDT data to: {csv_path}")
    
    if not all_plddt_values:
        print("No pLDDT values found to plot")
        return
    
    print(f"\nTotal number of pLDDT values collected: {len(all_plddt_values)}")
    
    # Create the distribution plot
    plt.figure(figsize=(10, 6))
    plt.hist(all_plddt_values, bins=50, edgecolor='black')
    plt.xlabel('AF2 pLDDT')
    plt.ylabel('Frequency')
    plt.title('Distribution of pLDDT Scores')
    
    # Save the plot
    plot_path = os.path.join(folder_path, 'plddt_distribution.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved as '{plot_path}'")
    
    # Calculate and print some basic statistics
    stats = pd.Series(all_plddt_values).describe()
    print("\nSummary Statistics:")
    print(f"Count: {stats['count']:.0f}")
    print(f"Mean pLDDT: {stats['mean']:.2f}")
    print(f"Std Dev: {stats['std']:.2f}")
    print(f"Min: {stats['min']:.2f}")
    print(f"Max: {stats['max']:.2f}")

if __name__ == "__main__":
    folder_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/All_designs_excel_files/"
    analyze_plddt_distribution(folder_path)