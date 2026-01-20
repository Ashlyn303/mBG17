import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from collections import defaultdict
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from itertools import product, combinations
import openpyxl
from openpyxl.styles import Font
from sklearn.metrics import r2_score
from scipy.sparse import csr_matrix, hstack, vstack
import logomaker
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
import seaborn as sns
from colorama import Fore, Style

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

def extract_plddt(pdb_file, high_plddt_sequences, mid_plddt_sequences, low_plddt_sequences):
    residue_data = defaultdict(lambda: {'total atom plddt': 0, 'atom count': 0, 'residue_type': ''})
    
    with open(pdb_file, 'r') as file:
        for line in file:
            if line.startswith("ATOM") and line[21] == "B":  # Check for Chain B
                residue_number = int(line[22:26])
                if 1 <= residue_number <= 10:  # Only consider the first 10 residues
                    plddt = float(line[60:66])
                    residue_type = line[17:20].strip()  # Extract residue type
                    
                    residue_data[residue_number]['total atom plddt'] += plddt
                    residue_data[residue_number]['atom count'] += 1
                    residue_data[residue_number]['residue_type'] = residue_type

    # Prepare separate lists for each piece of information
    residue_numbers = []
    residue_types = []
    avg_plddts = []
    
    for residue_number, data in sorted(residue_data.items()):
        residue_avg_plddt = data['total atom plddt'] / data['atom count'] if data['atom count'] > 0 else 0
        residue_numbers.append(residue_number)
        residue_types.append(data['residue_type'])
        avg_plddts.append(residue_avg_plddt)
    
    mean_plddt = np.mean(avg_plddts)
    if mean_plddt > 80: 
        print(Fore.GREEN + "Sequence {0} has average pLDDT {1:.1f}".format(pdb_file.split('/')[-1].split('_')[0], mean_plddt))
        print(Fore.RESET)
        sequence = ''.join([AA_3TO1[aa] for aa in residue_types])
        high_plddt_sequences.append((sequence, mean_plddt))
    elif 50 < mean_plddt < 80: 
        print(Fore.RED + "Sequence {0} has average pLDDT {1:.1f}".format(pdb_file.split('/')[-1].split('_')[0], mean_plddt))
        print(Fore.RESET)
        sequence = ''.join([AA_3TO1[aa] for aa in residue_types])
        mid_plddt_sequences.append((sequence, mean_plddt))
    elif  mean_plddt < 50: 
        print(Fore.CYAN + "Sequence {0} has average pLDDT {1:.1f}".format(pdb_file.split('/')[-1].split('_')[0], mean_plddt))
        print(Fore.RESET)
        sequence = ''.join([AA_3TO1[aa] for aa in residue_types])
        low_plddt_sequences.append((sequence, mean_plddt))
    return residue_types, residue_numbers, avg_plddts

def plot_logo(plddt_sequences, title, output_file):
    print(plddt_sequences[:10])
    # Create a matrix of amino acid counts
    seq_length = len(plddt_sequences[0][0])  # Length of each sequence
    aa_counts = {aa: [0] * seq_length for aa in 'ACDEFGHIKLMNPQRSTVWY'}
    
    for seq, _ in plddt_sequences:
        for i, aa in enumerate(seq):
            aa_counts[aa][i] += 1
    
    # Convert counts to probabilities
    total_seqs = len(plddt_sequences)
    for aa in aa_counts:
        aa_counts[aa] = [count / total_seqs for count in aa_counts[aa]]
    
    # Create a DataFrame from the probabilities
    df = pd.DataFrame(aa_counts)
    
    # Create a logo object
    logo = logomaker.Logo(df,
                          font_name='Arial',
                          color_scheme='dmslogo_funcgroup')
    
    # Style using Logo methods
    logo.style_spines(visible=False)
    logo.style_spines(spines=['left', 'bottom'], visible=True)
    logo.style_xticks(rotation=90, fmt='%d', anchor=0)
    
    # Style using Axes methods
    logo.ax.set_ylabel("Letter probability")
    logo.ax.set_title(f"{title}")
    
    # Save the logo
    plt.tight_layout()
    plt.savefig(output_file, format='svg', dpi=400, bbox_inches='tight')
    plt.close()

ALL_AMINO_ACIDS = list('ACDEFGHIKLMNPQRSTVWY')

def plot_plddt_distribution(all_data, directory):
    all_plddts = [np.mean(data[2]) for data in all_data]
    
    plt.figure(figsize=(10, 6))
    plt.hist(all_plddts, bins=50, edgecolor='black')
    plt.xlabel('AF2 pLDDT')
    plt.ylabel('Frequency')
    plt.title('Distribution of pLDDT Scores')
    plt.savefig(f'{directory}_figure/plddt_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

def export_to_excel(all_data, directory, output_file='plddt_data.xlsx'):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "pLDDT Data"

    # Add headers
    headers = ["Sequence Name", "Sequence", "Average pLDDT"]
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = Font(bold=True)

    # Get list of PDB files in directory
    pdb_files = [f for f in os.listdir(directory) if '_relaxed_rank_001' in f]
    
    # Add data
    for row, (data, pdb_file) in enumerate(zip(all_data, pdb_files), start=2):
        residue_types, _, avg_plddts = data
        sequence = ''.join([AA_3TO1[aa] for aa in residue_types])
        avg_plddt = sum(avg_plddts) / len(avg_plddts)
        
        # Extract sequence name from PDB filename
        #seq_name = pdb_file.split('_')[1]  # Assuming format like "prefix_SEQNAME_suffix"
        seq_name = pdb_file  # Assuming format like "prefix_SEQNAME_suffix"

        ws.cell(row=row, column=1, value=seq_name)  # Sequence Name
        ws.cell(row=row, column=2, value=sequence)  # Sequence
        ws.cell(row=row, column=3, value=round(avg_plddt, 2))  # Average pLDDT

    # Adjust column widths
    for column in ws.columns:
        max_length = 0
        column_letter = column[0].column_letter
        for cell in column:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(cell.value)
            except:
                pass
        adjusted_width = (max_length + 2)
        ws.column_dimensions[column_letter].width = adjusted_width

    wb.save(output_file)
    print(f"Data exported to {output_file}")

def analyze_high_plddt_sequences(high_plddt_sequences):
    """
    Analyze the frequency of amino acids at each position for high pLDDT sequences.
    
    Args:
        high_plddt_sequences: List of tuples (sequence, plddt_score)
    """
    if not high_plddt_sequences:
        print("No sequences with high pLDDT found.")
        return
        
    # Get sequence length from first sequence
    seq_length = len(high_plddt_sequences[0][0])
    total_sequences = len(high_plddt_sequences)
    
    # Initialize position-specific counts
    position_counts = [{aa: 0 for aa in ALL_AMINO_ACIDS} for _ in range(seq_length)]
    
    # Count amino acids at each position
    for seq, _ in high_plddt_sequences:
        for pos, aa in enumerate(seq):
            position_counts[pos][aa] += 1
    
    # Print analysis for each position
    print(f"\nAnalysis of {total_sequences} sequences with pLDDT > 80:")
    print("=" * 50)
    
    for pos in range(seq_length):
        pos_counts = position_counts[pos]
        # Sort amino acids by frequency
        sorted_aas = sorted(pos_counts.items(), key=lambda x: x[1], reverse=True)
        # Calculate percentages and filter out zeros
        aa_percentages = [(aa, (count/total_sequences)*100) for aa, count in sorted_aas if count > 0]
        
        print(f"\nPosition {pos + 1}:")
        for aa, percentage in aa_percentages:
            if percentage > 0:  # Only print if amino acid appears at least once
                print(f"{aa}: {percentage:.1f}%")
        print("-" * 30)



#Define all standard amino acids
#STANDARD_AAS = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 
#                'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']

AA_3TO1 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
           'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}
#AA_1TO3 = {v: k for k, v in AA_3TO1.items()}
#aa_to_index = {aa: i for i, aa in enumerate(AA_3TO1.values())}

directory = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_LIB2_finenet_001'

all_data = []
high_plddt_sequences = []
mid_plddt_sequences = []
low_plddt_sequences = []
for file in os.listdir(directory):
    if '_relaxed_rank_001' in file:
        pdb_file = os.path.join(directory, file)
        results = extract_plddt(pdb_file, high_plddt_sequences, mid_plddt_sequences, low_plddt_sequences)
        all_data.append(results)

if high_plddt_sequences:
    print('Logo plotting pLDDT > 80')
    plot_logo(high_plddt_sequences, 'pLDDT > 80', f'{directory}_figure/high_plddt_logo_80.svg')
    analyze_high_plddt_sequences(high_plddt_sequences)

if mid_plddt_sequences:
    print('Logo plotting 50 < pLDDT < 80')
    plot_logo(mid_plddt_sequences, '50 < pLDDT < 80', f'{directory}_figure/mid_plddt_logo_80_50.svg')
else:
    print("No sequences with pLDDt < 75 found.")


if low_plddt_sequences:
    print('Logo plotting pLDDT < 50')
    plot_logo(low_plddt_sequences, 'pLDDT < 50', f'{directory}_figure/low_plddt_logo_50.svg')
else:
    print("No sequences with pLDDt < 50 found.")


export_to_excel(all_data, directory, output_file=f'{directory}_figure/plddt_data.xlsx')

# Generate the pLDDT distribution plot
plot_plddt_distribution(all_data, directory)

