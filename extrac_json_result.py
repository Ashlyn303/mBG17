# #%%
# import os
# import json
# import csv
# import glob

# def process_json_files(folder_path, output_csv):
#     # List to store all the data
#     data_list = []
    
#     # Find all .json files in the folder
#     json_files = glob.glob(os.path.join(folder_path, "*.json"))
    
#     # Process each JSON file
#     for json_file in json_files:
#         try:
#             with open(json_file, 'r') as f:
#                 # Get just the filename without the path
#                 filename = os.path.basename(json_file)
                
#                 # Read the JSON content
#                 data = json.load(f)
                
#                 # Extract ptm and iptm values
#                 ptm = data.get('ptm', '')  # Using get() with default value if key doesn't exist
#                 iptm = data.get('iptm', '')
                
#                 # Add to our list
#                 data_list.append({
#                     'filename': filename,
#                     'ptm': ptm,
#                     'iptm': iptm
#                 })
                
#         except json.JSONDecodeError as e:
#             print(f"Error reading {json_file}: {e}")
#         except Exception as e:
#             print(f"Unexpected error with {json_file}: {e}")
    
#     # Write to CSV
#     if data_list:
#         with open(output_csv, 'w', newline='') as f:
#             writer = csv.DictWriter(f, fieldnames=['filename', 'ptm', 'iptm'])
#             writer.writeheader()
#             writer.writerows(data_list)
#         print(f"Successfully created {output_csv}")
#     else:
#         print("No data was collected to write to CSV")

# # Usage example
# if __name__ == "__main__":
#     # Replace these paths with your actual folder and desired output location
#     folder_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_json"
#     output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_figure/json_output_results.csv"
    
#     process_json_files(folder_path, output_csv)
#%%
import os
import json
import csv
import glob
import pandas as pd

def process_json_and_csv(json_folder_path, input_csv_path, output_csv_path):
    # Read the existing CSV file
    try:
        # Read CSV with pandas to handle the special format
        df = pd.read_csv(input_csv_path, skip_blank_lines=True)
        
        # Initialize new columns
        df['ptm'] = ''
        df['iptm'] = ''
        
        # Process JSON files
        json_files = glob.glob(os.path.join(json_folder_path, "*.json"))
        
        # Create a dictionary to store JSON data
        json_data = {}
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    filename = os.path.basename(json_file)
                    # Remove .json extension if present
                    filename_base = os.path.splitext(filename)[0]
                    
                    data = json.load(f)
                    json_data[filename_base] = {
                        'ptm': data.get('ptm', ''),
                        'iptm': data.get('iptm', '')
                    }
            except json.JSONDecodeError as e:
                print(f"Error reading {json_file}: {e}")
            except Exception as e:
                print(f"Unexpected error with {json_file}: {e}")
        
        # Update the dataframe with ptm and iptm values
        for index, row in df.iterrows():
            # Get the sequence name without the "**" markers
            sequence_name = row['Name'].strip('*')
            
            if sequence_name in json_data:
                df.at[index, 'ptm'] = json_data[sequence_name]['ptm']
                df.at[index, 'iptm'] = json_data[sequence_name]['iptm']
        
        # Write the updated dataframe to a new CSV file
        df.to_csv(output_csv_path, index=False)
        print(f"Successfully created {output_csv_path}")
        
    except Exception as e:
        print(f"Error processing CSV file: {e}")

# Usage example
if __name__ == "__main__":
    # Replace these paths with your actual folder and file locations
    json_folder_path =  "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_json"
    input_csv_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_rosetta/output_sequence_1-8640.csv"
    output_csv_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_figure/json_output_results.csv"
    
    # json_folder_path =  "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_json"
    # input_csv_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB1_001_rosetta/output_sequence_1-8640.csv"
    # output_csv_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_figure/json_output_results.csv"
    
    process_json_and_csv(json_folder_path, input_csv_path, output_csv_path)
#%%