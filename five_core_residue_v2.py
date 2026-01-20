#%%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from collections import Counter

file_name = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_new/sequence_results/chain_b_sequence_analysis'
df = pd.read_csv(file_name+'.csv')
print(df.columns)

#%%
# Accessing the correct columns for D2, F3, S4, L7, Q8
# Based on screenshot, we need the second D column, F column, S column, L column, and second Q column
D2 = df.iloc[:, 5]  # Second D column
F3 = df.iloc[:, 6]  # F column
S4 = df.iloc[:, 7]  # S column
L7 = df.iloc[:, 11]  # L column
Q8 = df.iloc[:, 12]  # Second Q column

# D2 analysis
D_all = 0
D2D = 0
D2E = 0
D2L = 0
D2S = 0
D2_others = Counter()  # Use Counter to track individual "else" amino acids

for d in D2:
    if d != '-':
        D_all += 1
        if d == 'D':
            D2D += 1
        elif d == 'E':
            D2E += 1
        elif d == 'L':
            D2L += 1
        elif d == 'S':
            D2S += 1
        else:
            D2_others[d] += 1  # Count each "other" amino acid separately

# Convert D2_others to percentages and sort
D2_others_pct = {aa: count/D_all*100 for aa, count in D2_others.items()}
D2_others_sorted = sorted(D2_others_pct.items(), key=lambda x: x[1], reverse=True)

# F3 analysis
F_all = 0
F3F = 0
F3R = 0
F3L = 0
F3_others = Counter()

for f in F3:
    if f != '-':
        F_all += 1
        if f == 'F':
            F3F += 1
        elif f == 'R':
            F3R += 1
        elif f == 'L':
            F3L += 1
        else:
            F3_others[f] += 1

# Convert F3_others to percentages and sort
F3_others_pct = {aa: count/F_all*100 for aa, count in F3_others.items()}
F3_others_sorted = sorted(F3_others_pct.items(), key=lambda x: x[1], reverse=True)

# S4 analysis
S_all = 0
S4S = 0
S4N = 0
S4E = 0
S4H = 0
S4_others = Counter()

for s in S4:
    if s != '-':
        S_all += 1
        if s == 'S':
            S4S += 1
        elif s == 'N':
            S4N += 1
        elif s == 'E':
            S4E += 1
        elif s == 'H':
            S4H += 1
        else:
            S4_others[s] += 1

# Convert S4_others to percentages and sort
S4_others_pct = {aa: count/S_all*100 for aa, count in S4_others.items()}
S4_others_sorted = sorted(S4_others_pct.items(), key=lambda x: x[1], reverse=True)

# L7 analysis
L_all = 0
L7L = 0
L7V = 0
L7I = 0
L7ST = 0  # Combined S and T
L7_others = Counter()

for l in L7:
    if l != '-':
        L_all += 1
        if l == 'L':
            L7L += 1
        elif l == 'V':
            L7V += 1
        elif l == 'I':
            L7I += 1
        elif l == 'S' or l == 'T':
            L7ST += 1
        else:
            L7_others[l] += 1

# Convert L7_others to percentages and sort
L7_others_pct = {aa: count/L_all*100 for aa, count in L7_others.items()}
L7_others_sorted = sorted(L7_others_pct.items(), key=lambda x: x[1], reverse=True)

# Q8 analysis
Q_all = 0
Q8Q = 0
Q8D = 0
Q8E = 0
Q8_others = Counter()

for q in Q8:
    if q != '-':
        Q_all += 1
        if q == 'Q':
            Q8Q += 1
        elif q == 'D':
            Q8D += 1
        elif q == 'E':
            Q8E += 1
        else:
            Q8_others[q] += 1

# Convert Q8_others to percentages and sort
Q8_others_pct = {aa: count/Q_all*100 for aa, count in Q8_others.items()}
Q8_others_sorted = sorted(Q8_others_pct.items(), key=lambda x: x[1], reverse=True)

# Print breakdown of the "else" categories
print("\nD2 'other' amino acids breakdown:")
for aa, pct in D2_others_sorted:
    print(f"{aa}: {pct:.2f}%")

print("\nF3 'other' amino acids breakdown:")
for aa, pct in F3_others_sorted:
    print(f"{aa}: {pct:.2f}%")

print("\nS4 'other' amino acids breakdown:")
for aa, pct in S4_others_sorted:
    print(f"{aa}: {pct:.2f}%")

print("\nL7 'other' amino acids breakdown:")
for aa, pct in L7_others_sorted:
    print(f"{aa}: {pct:.2f}%")

print("\nQ8 'other' amino acids breakdown:")
for aa, pct in Q8_others_sorted:
    print(f"{aa}: {pct:.2f}%")

# Original plotting code
width = 0.7
fig, ax = plt.subplots(figsize=(10, 8))
bottom = np.zeros(5)

# Plot the main categories
bar1 = ax.bar(['D2','F3','S4','L7','Q8'], 
              [D2D/D_all*100, F3F/F_all*100, S4S/S_all*100, L7L/L_all*100, Q8Q/Q_all*100],
              width=width, bottom=bottom, color='tab:blue')
ax.bar_label(bar1, labels=['D2D', 'F3F', 'S4S', 'L7L', 'Q8Q'], label_type='center')
bottom += [D2D/D_all*100, F3F/F_all*100, S4S/S_all*100, L7L/L_all*100, Q8Q/Q_all*100]

bar2 = ax.bar(['D2','F3','S4','L7','Q8'], 
              [D2E/D_all*100, F3R/F_all*100, S4N/S_all*100, L7V/L_all*100, Q8E/Q_all*100],
              width=width, bottom=bottom, color='tab:orange')
ax.bar_label(bar2, labels=['D2E', 'F3R', 'S4N', 'L7V', 'Q8E'], label_type='center')
bottom += [D2E/D_all*100, F3R/F_all*100, S4N/S_all*100, L7V/L_all*100, Q8E/Q_all*100]

bar3 = ax.bar(['D2','F3','S4','L7','Q8'], 
              [D2L/D_all*100, F3L/F_all*100, S4E/S_all*100, L7I/L_all*100, Q8D/Q_all*100],
              width=width, bottom=bottom, color='tab:green')
ax.bar_label(bar3, labels=['D2L', 'F3L', 'S4E', 'L7I', 'Q8D'], label_type='center')
bottom += [D2L/D_all*100, F3L/F_all*100, S4E/S_all*100, L7I/L_all*100, Q8D/Q_all*100]

bar4 = ax.bar(['D2','F3','S4','L7','Q8'], 
              [D2S/D_all*100, 0, S4H/S_all*100, L7ST/L_all*100, 0],
              width=width, bottom=bottom, color='tab:pink')
ax.bar_label(bar4, labels=['D2S', '', 'S4H', 'L7S,T', ''], label_type='center')
bottom += [D2S/D_all*100, 0, S4H/S_all*100, L7ST/L_all*100, 0]

# Now plot the "else" categories separately
D2_others_bottom = bottom[0]
F3_others_bottom = bottom[1]
S4_others_bottom = bottom[2]
L7_others_bottom = bottom[3]
Q8_others_bottom = bottom[4]

# Define a list of colors for the "other" categories
colors = ['#8dd3c7', '#ffffb3', '#bebada', '#fb8072', '#80b1d3', '#fdb462', '#b3de69', '#fccde5', '#d9d9d9', '#bc80bd']

# D2 others
for i, (aa, pct) in enumerate(D2_others_sorted):
    color = colors[i % len(colors)]
    bar = ax.bar(['D2'], [pct], width=width, bottom=[D2_others_bottom], color=color)
    if pct > 3:  # Only label if percentage is significant
        ax.bar_label(bar, labels=[f'{aa}'], label_type='center')
    D2_others_bottom += pct

# F3 others
for i, (aa, pct) in enumerate(F3_others_sorted):
    color = colors[i % len(colors)]
    bar = ax.bar(['F3'], [pct], width=width, bottom=[F3_others_bottom], color=color)
    if pct > 3:
        ax.bar_label(bar, labels=[f'{aa}'], label_type='center')
    F3_others_bottom += pct

# S4 others
for i, (aa, pct) in enumerate(S4_others_sorted):
    color = colors[i % len(colors)]
    bar = ax.bar(['S4'], [pct], width=width, bottom=[S4_others_bottom], color=color)
    if pct > 3:
        ax.bar_label(bar, labels=[f'{aa}'], label_type='center')
    S4_others_bottom += pct

# L7 others
for i, (aa, pct) in enumerate(L7_others_sorted):
    color = colors[i % len(colors)]
    bar = ax.bar(['L7'], [pct], width=width, bottom=[L7_others_bottom], color=color)
    if pct > 3:
        ax.bar_label(bar, labels=[f'{aa}'], label_type='center')
    L7_others_bottom += pct

# Q8 others
for i, (aa, pct) in enumerate(Q8_others_sorted):
    color = colors[i % len(colors)]
    bar = ax.bar(['Q8'], [pct], width=width, bottom=[Q8_others_bottom], color=color)
    if pct > 3:
        ax.bar_label(bar, labels=[f'{aa}'], label_type='center')
    Q8_others_bottom += pct

# ax.legend()
plt.xlabel('Five essential residues')
plt.ylabel('Percentage [%]')
plt.ylim([0,100])
plt.title('Amino acid distribution at key positions')
plt.savefig(file_name+'_5_residues_detailed.png', dpi=300)
plt.show()

# Create a second figure with just the breakdown of "others"
fig2, axes = plt.subplots(1, 5, figsize=(15, 6))
fig2.suptitle('Breakdown of "Other" Amino Acids at Each Position')

# D2 others pie chart
sizes = [count/sum(D2_others.values())*100 for aa, count in D2_others.items()]
labels = D2_others.keys()
axes[0].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
axes[0].set_title('D2 Others')

# F3 others pie chart
sizes = [count/sum(F3_others.values())*100 for aa, count in F3_others.items()]
labels = F3_others.keys()
axes[1].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
axes[1].set_title('F3 Others')

# S4 others pie chart
sizes = [count/sum(S4_others.values())*100 for aa, count in S4_others.items()]
labels = S4_others.keys()
axes[2].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
axes[2].set_title('S4 Others')

# L7 others pie chart
sizes = [count/sum(L7_others.values())*100 for aa, count in L7_others.items()]
labels = L7_others.keys()
axes[3].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
axes[3].set_title('L7 Others')

# Q8 others pie chart
sizes = [count/sum(Q8_others.values())*100 for aa, count in Q8_others.items()]
labels = Q8_others.keys()
axes[4].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
axes[4].set_title('Q8 Others')

plt.tight_layout()
plt.savefig(file_name+'_5_residues_others_breakdown.png', dpi=300)
plt.show()
#%%