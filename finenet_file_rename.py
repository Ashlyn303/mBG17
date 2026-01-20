import os
import re
import shutil
from datetime import datetime

def rename_files(source_directory, target_directory):
    # Create the target directory if it doesn't exist
    os.makedirs(target_directory, exist_ok=True)
    
    # Get all .pdb files in the source directory with their modification times
    files = [(f, os.path.getmtime(os.path.join(source_directory, f))) 
             for f in os.listdir(source_directory) if f.endswith('.pdb')]
    
    # Sort files based on modification time
    files.sort(key=lambda x: x[1])
    
    for new_index, (filename, _) in enumerate(files, start=1):
        # Check if the file contains 'original'
        if 'original' in filename:
            new_filename = f"{filename}"
        else:
            # Extract the mutant number
            match = re.search(r'mutant_(\d+)', filename)
            if match:
                old_mutant_num = int(match.group(1))
                new_mutant_num = max(1, old_mutant_num - 20)  # Ensure it doesn't go below 1
                new_filename = re.sub(r'mutant_\d+', f'mutant_{new_mutant_num:01d}', filename)
            else:
                new_filename = filename

        # Replace the initial number
        new_filename = f"{new_index:01d}" + new_filename[new_filename.index('_'):]
        
        # Copy and rename the file
        old_path = os.path.join(source_directory, filename)
        new_path = os.path.join(target_directory, new_filename)
        shutil.copy2(old_path, new_path)
        print(f"Copied and renamed: {filename} -> {new_filename}")

# Usage
# source_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001"
# target_directory = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/out.mBG17_comb_library_LIB2_finenet_001_renamed"

rename_files(source_directory, target_directory)
