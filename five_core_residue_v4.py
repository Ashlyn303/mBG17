#%%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from collections import Counter

file_name = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/all_files_v2/mBG17_BB2_combined_data'
# file_name = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data'

df = pd.read_csv(file_name+'.csv')

print(df.columns)

#%%
if 'pLDDT' in df.columns:
    print(f"Original number of sequences: {len(df)}")
    df_filtered = df[df['pLDDT'] >= 80]
    print(f"Number of sequences after filtering for pLDDT >= 80: {len(df_filtered)}")
    
    # Use filtered dataframe for the analysis
    df = df_filtered
else:
    print("Column 'mean_plddt' not found in the dataset. Using all sequences.")

# Accessing all 10 positions from the DDFSKQLQQS sequence
# Based on the screenshot, we need columns for all positions
positions = ["D1", "D2", "F3", "S4", "K5", "Q6", "L7", "Q8", "Q9", "S10"]
pos_columns = []
consensus_sequence = ""

# Define the indices for each column
# Assuming indices 4-13 correspond to D, D, F, S, K, Q, L, Q, Q, S respectively
pos_indices = list(range(4, 14))
for i, idx in enumerate(pos_indices):
    pos_columns.append(df.iloc[:, idx])

# Create a function to analyze amino acid frequencies at each position
def analyze_position(aa_list, position_name):
    aa_counter = Counter()
    aa_total = 0
    
    for aa in aa_list:
        if aa != '-':
            aa_total += 1
            aa_counter[aa] += 1
    
    # Calculate percentages
    aa_percentages = {aa: count/aa_total*100 for aa, count in aa_counter.items()}
    
    # Sort by frequency
    aa_sorted = sorted(aa_percentages.items(), key=lambda x: x[1], reverse=True)
    
    # Print detailed breakdown
    print(f"\n{position_name} amino acid breakdown:")
    for aa, pct in aa_sorted:
        print(f"{aa}: {pct:.2f}%")
    
    # Find consensus (most frequent amino acid)
    consensus = aa_sorted[0][0] if aa_sorted else "X"
    consensus_pct = aa_sorted[0][1] if aa_sorted else 0
    print(f"Consensus for {position_name}: {consensus} ({consensus_pct:.2f}%)")
    
    return aa_counter, aa_total, aa_sorted, consensus

# Analyze all 10 positions
results = []
consensus_full = ""

for i, col in enumerate(pos_columns):
    aa_counter, aa_total, aa_sorted, consensus = analyze_position(col, positions[i])
    results.append((aa_counter, aa_total, aa_sorted, consensus))
    consensus_full += consensus

# Print the 5-position consensus sequence (original positions of interest)
print("\nConsensus sequence for 5 key positions (D2, F3, S4, L7, Q8):")
print(f"{results[1][3]}{results[2][3]}{results[3][3]}{results[6][3]}{results[7][3]}")

# Print the full consensus sequence for all 10 positions
print("\nConsensus sequence for all 10 positions:")
print(consensus_full)

# Plot the 5 essential positions (original analysis)
width = 0.7
fig, ax = plt.subplots(figsize=(10, 8))
positions_5 = ['D2', 'F3', 'S4', 'L7', 'Q8']
pos_indices_5 = [1, 2, 3, 6, 7]  # Indices in the results list

# For each of the 5 positions
for i, pos_idx in enumerate(pos_indices_5):
    aa_counter, aa_total, aa_sorted, _ = results[pos_idx]
    
    # Plot each amino acid as a segment in the bar
    bottom = 0
    colors = plt.cm.tab20(np.linspace(0, 1, len(aa_sorted)))
    
    for j, (aa, pct) in enumerate(aa_sorted):
        color = colors[j]
        bar = ax.bar([positions_5[i]], [pct], width=width, bottom=[bottom], color=color)
        if pct > 3:  # Only label if percentage is significant
            ax.bar_label(bar, labels=[f'{aa}'], label_type='center')
        bottom += pct

ax.set_xlabel('Five essential residues')
ax.set_ylabel('Percentage [%]')
ax.set_ylim([0, 100])
ax.set_title('Amino acid distribution at key positions (pLDDT ≥ 80)')
plt.savefig(file_name+'_5_residues_detailed_filtered.png', dpi=300)
plt.show()

# Create a new figure for all 10 positions
fig2, ax2 = plt.subplots(figsize=(15, 8))
positions_10 = positions

# For each of the 10 positions
for i, pos_idx in enumerate(range(10)):
    aa_counter, aa_total, aa_sorted, _ = results[pos_idx]
    
    # Plot each amino acid as a segment in the bar
    bottom = 0
    colors = plt.cm.tab20(np.linspace(0, 1, len(aa_sorted)))
    
    for j, (aa, pct) in enumerate(aa_sorted):
        color = colors[j]
        bar = ax2.bar([positions_10[i]], [pct], width=width, bottom=[bottom], color=color)
        if pct > 5:  # Threshold increased for clarity with more positions
            ax2.bar_label(bar, labels=[f'{aa}'], label_type='center')
        bottom += pct

ax2.set_xlabel('All ten positions in DDFSKQLQQS')
ax2.set_ylabel('Percentage [%]')
ax2.set_ylim([0, 100])
ax2.set_title('Amino acid distribution across all positions (pLDDT ≥ 80)')
plt.tight_layout()
plt.savefig(file_name+'_all_10_positions_filtered.png', dpi=300)
plt.show()

# Create a figure showing the consensus sequence
fig3, ax3 = plt.subplots(figsize=(12, 4))
ax3.axis('off')  # Turn off axes

# Create a visual representation of the consensus sequence
for i, aa in enumerate(consensus_full):
    ax3.text(i/10, 0.5, aa, fontsize=24, ha='center', 
             bbox=dict(boxstyle="round,pad=0.3", fc="lightblue", ec="blue", alpha=0.8))

ax3.set_xlim(-0.05, 1.05)
ax3.set_ylim(0, 1)
ax3.set_title('Consensus Sequence (pLDDT ≥ 80): ' + consensus_full, fontsize=16)
plt.tight_layout()
plt.savefig(file_name+'_consensus_sequence_filtered.png', dpi=300)
plt.show()

# Create a table showing the top 3 amino acids at each position
fig4, ax4 = plt.subplots(figsize=(15, 5))
ax4.axis('off')

# Create table data and cell colors
table_data = []
cell_colors = []

# Add position row
table_data.append(positions)
cell_colors.append(['lightgray']*10)

# Add consensus row
consensus_row = [results[i][3] for i in range(10)]
table_data.append(consensus_row)
cell_colors.append(['lightblue']*10)

# Add top 3 amino acids for each position
for rank in range(3):
    row = []
    row_colors = []
    for pos in range(10):
        aa_sorted = results[pos][2]
        if rank < len(aa_sorted):
            aa, pct = aa_sorted[rank]
            row.append(f"{aa} ({pct:.1f}%)")
            
            # Color coding based on percentage
            if pct > 50:
                row_colors.append('#a1d99b')  # Strong green
            elif pct > 25:
                row_colors.append('#c7e9c0')  # Light green
            elif pct > 10:
                row_colors.append('#fee8c8')  # Light orange
            else:
                row_colors.append('#ffffff')  # White
        else:
            row.append("-")
            row_colors.append('#ffffff')
    
    table_data.append(row)
    cell_colors.append(row_colors)

# Create the table
table = ax4.table(cellText=table_data, 
                 cellColours=cell_colors,
                 loc='center', 
                 cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 1.5)

# Add row labels
row_labels = ['Position', 'Consensus'] + [f'Rank {i+1}' for i in range(3)]
for i, label in enumerate(row_labels):
    ax4.text(-0.11, 1 - (i + 0.5) / len(table_data), label, fontsize=12, 
             va='center', ha='right', weight='bold')

ax4.set_title('Top amino acids at each position (pLDDT ≥ 80)', fontsize=16)
plt.tight_layout()
plt.savefig(file_name+'_amino_acid_table_filtered.png', dpi=300)
plt.show()

# Print summary report
print("\n=== SUMMARY REPORT (pLDDT ≥ 80) ===")
print(f"Total sequences analyzed: {results[0][1]}")
print(f"Full consensus sequence: {consensus_full}")
print(f"5-position consensus (D2,F3,S4,L7,Q8): {results[1][3]}{results[2][3]}{results[3][3]}{results[6][3]}{results[7][3]}")
print("\nTop amino acids at each position:")
for i, pos in enumerate(positions):
    aa_sorted = results[i][2]
    top_aas = ", ".join([f"{aa} ({pct:.1f}%)" for aa, pct in aa_sorted[:3]])
    print(f"{pos}: {top_aas}")

# New addition: Print combinatorial amino acids at each position with occurrence > 5%
print("\n=== COMBINATORIAL AMINO ACIDS (≥10% OCCURRENCE) ===")
combinatorial_string = ""
position_combinations = []

for i, pos in enumerate(positions):
    aa_sorted = results[i][2]
    aa_over_5pct = [aa for aa, pct in aa_sorted if pct >= 10]
    position_combinations.append(aa_over_5pct)
    
    if aa_over_5pct:
        aa_string = ''.join(aa_over_5pct)
        combinatorial_string += f"[{aa_string}]"
    else:
        combinatorial_string += "[]"  # Empty position if no amino acids have >5% occurrence

print(f"Combinatorial representation: {combinatorial_string}")

# Calculate the total number of possible combinations
total_combinations = 1
for pos_aas in position_combinations:
    total_combinations *= max(1, len(pos_aas))  # Use 1 if position has no amino acids >5%

print(f"Total number of possible combinations: {total_combinations}")

# Create a visual representation of the combinatorial possibilities
fig5, ax5 = plt.subplots(figsize=(15, 5))
ax5.axis('off')

# Display the position headers
for i, pos in enumerate(positions):
    ax5.text(i/10, 1.1, pos, fontsize=14, ha='center', weight='bold')

# Display the amino acids at each position with color coding by frequency
for i, pos_aas in enumerate(position_combinations):
    aa_sorted = results[i][2]
    aa_dict = {aa: pct for aa, pct in aa_sorted}
    
    for j, aa in enumerate(pos_aas):
        pct = aa_dict[aa]
        # Color based on percentage
        if pct > 50:
            color = '#a1d99b'  # Strong green
        elif pct > 25:
            color = '#c7e9c0'  # Light green
        elif pct > 10:
            color = '#fee8c8'  # Light orange
        else:
            color = '#f7fbff'  # Very light blue
            
        ax5.text(i/10, 0.9 - (j * 0.15), f"{aa} ({pct:.1f}%)", fontsize=12, ha='center',
                bbox=dict(boxstyle="round,pad=0.2", fc=color, ec="gray", alpha=0.8))

ax5.set_xlim(-0.05, 1.05)
ax5.set_ylim(0, 1.2)
ax5.set_title('Amino Acids with ≥10% Occurrence at Each Position', fontsize=16)
plt.tight_layout()
plt.savefig(file_name+'_combinatorial_possibilities.png', dpi=300)
plt.show()
# %%