#%%
import os
import pandas as pd
import itertools
import random
import numpy as np
from collections import Counter
from colorama import Fore

def unicount(lst):
    count = Counter(lst)
    total_occur = np.sum([occur for item, occur in count.items()])
    high_occur_items = []
    for item, occurrences in count.items():
        percentage = occurrences/total_occur*100
        if percentage > 10:
            print(Fore.GREEN+f"{item}: {occurrences}, {percentage:.2f}%")
            high_occur_items.append(item)
        else: 
            print(Fore.RED+f"{item}: {occurrences}, {percentage:.2f}%")
    print(Fore.RESET)
    return high_occur_items

def generate_combinatorial_library(directory, num_combinations=100, sort_key='name', reverse=False, high_occur_only=False):
    Model, good_hits_num = [], 0
    # D1, D2, F3, S4, K5, Q6, L7, Q8, Q9, S10 = [], [], [], [], [], [], [], [], [], []

    # # Get the list of files and sort them
    # files = os.listdir(directory)
    # for file in files:
    #     if file.endswith('.xlsx'):
    #         print(f"Processing file: {file}")
    #         df = pd.read_excel(os.path.join(directory, file))
    #         df = df.rename(columns={77.84: 'average pLDDT'})
    #         good_hits = df[(df['average pLDDT'] > 75) & (df['iPAE'] < 10)]
    #         good_hits_num += len(good_hits)    
    #         for idx, row in good_hits.iterrows():
    #             Model.append(row['Model'])
    #             sequence = list(row['Original seq.'])
    #             D1.append(sequence[0])
    #             D2.append(sequence[1])
    #             F3.append(sequence[2])
    #             S4.append(sequence[3])
    #             K5.append(sequence[4])
    #             Q6.append(sequence[5])
    #             L7.append(sequence[6])
    #             Q8.append(sequence[7])
    #             Q9.append(sequence[8])
    #             S10.append(sequence[9])
    
    # D1, D2, F3, S4, K5, Q6, L7, Q8, Q9, S10 = ['S','D'], ['F','R'], ['S','N'], ['E','K','A','S'], ['E','L','D'], ['L','V'], ['E','Q'], ['K','A','E','N'], ['S','H'], ['Y','D']
    D1, D2, F3, S4, K5, Q6, L7, Q8, Q9, S10 = ['D'], ['F','R'], ['S','N','D'], ['E','K','A'], ['E','L','D', 'A'], ['L','V'], ['E','Q'], ['K','A','N'], ['S','H'], ['Y','D','A']

    print('Designing library ...')
    # Create sets of unique amino acids for each position
    print('D1')
    high_occur_D1 = unicount(D1)
    print('D2') 
    high_occur_D2 = unicount(D2)
    print('F3') 
    high_occur_F3 = unicount(F3)
    print('S4') 
    high_occur_S4 = unicount(S4)
    print('K5')
    high_occur_K5 = unicount(K5)
    print('Q6')
    high_occur_Q6 = unicount(Q6)
    print('L7')
    high_occur_L7 = unicount(L7)
    print('Q8')
    high_occur_Q8 = unicount(Q8)
    print('Q9')
    high_occur_Q9 = unicount(Q9)
    print('S10')
    high_occur_S10 = unicount(S10)

    if high_occur_only:
        unique_positions = [set(pos) for pos in [high_occur_D1, high_occur_D2, high_occur_F3, high_occur_S4, high_occur_K5, high_occur_Q6, high_occur_L7, high_occur_Q8, high_occur_Q9, high_occur_S10]]
    else:
        unique_positions = [set(pos) for pos in [D1, D2, F3, S4, K5, Q6, L7, Q8, Q9, S10]]

    # # Add the specific sequence "DDFSKQLQQS" only if the residue is not already present
    # specific_sequence = list("DDFSKQLQQS")
    # for i, aa in enumerate(specific_sequence):
    #     if aa not in unique_positions[i]:
    #         unique_positions[i].add(aa)

    print('Total combination = {}'.format(np.prod([len(pos) for pos in unique_positions])))
    print('There are {} good hits sequences'.format(good_hits_num))

    # Generate all possible combinations
    all_combinations = list(itertools.product(*unique_positions))
    
    print('Selecting library ...')
    if num_combinations=='All':
        selected_combinations = all_combinations
    else:
        # Randomly select a subset of combinations
        selected_combinations = random.sample(all_combinations, min(num_combinations - 1, len(all_combinations)))
        # # Add the specific sequence to the selected combinations if it's not already present
        # if tuple(specific_sequence) not in selected_combinations:
        #     selected_combinations.append(tuple(specific_sequence))

    # Create a new dataframe with the selected combinations
    combinatorial_library = pd.DataFrame(selected_combinations, columns=['D1', 'D2', 'F3', 'S4', 'K5', 'Q6', 'L7', 'Q8', 'Q9', 'S10'])

    return combinatorial_library

def write_fasta(filename, df):
    """
    Write a FASTA file with multiple sequences from a pandas DataFrame.

    :param filename: Name of the output FASTA file
    :param df: pandas DataFrame where each row is a sequence and each column is an amino acid position
    """
    with open(filename, 'w') as f:
        for idx, row in df.iterrows():
            # Generate a sequence ID based on the row index
            sequence_id = f"Sequence_{idx + 1}"
            
            # Join all columns to form the sequence
            sequence = ''.join(row)

            f.write(f">{sequence_id}\n")

            # Write sequence in lines of 60 characters
            for i in range(0, len(sequence), 60):
                f.write(f"MAEVKLEESGGGLVQPGGSMKFSCVASGFTFSDYWMNWVRQSPDKGLEWVAEIRLKSNNYATHYAASVKGRFTISRDDSKSSVYLQMNNLRAEDSGIYYCTRSAMDYWGQGTSVTVSSGGGGSGGGGSGGGGSDIVMSQSPSSLAVSVGEKITMSCKSSQSLLYTSDQKNYLAWFQQKPGQSPKLLIFWASTRDSGVPDRFTGSGSGTDFTLTISSVKAEDLAVYYCQQFYNYPRTFGGGTKLEI:{sequence[i:i+60]}\n")

directory = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/All_designs_excel_files/'
num_combinations = 'All'

# Generate combinatorial library with high occurrence residues only
combinatorial_library_high = generate_combinatorial_library(directory, num_combinations=num_combinations, sort_key='name', reverse=False, high_occur_only=False)

# Save the high occurrence combinatorial library to a new Excel file
output_file_high = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/LIB1_from_2000_LIB0.xlsx'
combinatorial_library_high.to_excel(output_file_high, index=False)
print(f"Combinatorial protein library (high occurrence residues) saved to {output_file_high}")

write_fasta("/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/LIB1_from_2000_LIB0.fasta", combinatorial_library_high)
print(f"Library sequences (high occurrence residues) saved to LIB1_from_2000_LIB0.fasta")
#%%