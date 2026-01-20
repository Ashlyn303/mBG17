#%%
import os
import re
import shutil

def extract_number(filename):
    # Extract the first number from the filename
    match = re.match(r'^(\d+)', filename)
    if match:
        return int(match.group(1))
    return 0

def rename_files(source_folder, destination_folder):
    # Create destination folder if it doesn't exist
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)
        print(f"Created destination folder: {destination_folder}")
    
    # Get all files in the directory that contain "Sequence_5640"
    files = [f for f in os.listdir(source_folder) if "Sequence_mBG17" in f]
    
    # Sort files based on their leading number
    files.sort(key=extract_number)
    
    # Initialize counters
    main_counter = 3821
    mutant_counter = 1
    
    for filename in files:
        # Construct the full source file path
        old_path = os.path.join(source_folder, filename)
        
        # Check if it's a mutant or original file
        if "mutant" in filename:
            # Replace the first number and mutant number
            new_name = re.sub(r'^\d+', str(main_counter), filename)  # Removed zfill
            new_name = re.sub(r'mutant_\d+', f'mutant_{mutant_counter}', new_name)  # Removed zfill
            mutant_counter += 1
        else:
            # Replace only the first number for original files
            new_name = re.sub(r'^\d+', str(main_counter), filename)  # Removed zfill
        
        # Construct the new file path in destination folder
        new_path = os.path.join(destination_folder, new_name)
        
        # Copy the file to new location with new name
        shutil.copy2(old_path, new_path)
        print(f"Copied and renamed: {filename} -> {new_name}")
        
        main_counter += 1

# Usage
if __name__ == "__main__":
    # Replace with your source and destination folder paths
    # source_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_json"
    # destination_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_json_renamed"
    
    # Print preview of changes
    print("Copying files with new names:")
    rename_files(source_folder, destination_folder)