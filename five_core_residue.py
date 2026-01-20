#%%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

file_name = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_new/sequence_results/chain_b_sequence_analysis'
df = pd.read_csv(file_name+'.csv')
print(df.columns)

#%%
# Accessing the correct columns for D2, F3, S4, L7, Q8
# Based on screenshot, we need the second D column, F column, S column, L column, and second Q column
# Let's extract these columns - their position in DDFSKQLQQS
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
D2else = 0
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
            D2else += 1

# F3 analysis
F_all = 0
F3F = 0
F3R = 0
F3L = 0
F3else = 0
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
            F3else += 1

# S4 analysis
S_all = 0
S4S = 0
S4N = 0
S4E = 0
S4H = 0
S4else = 0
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
            S4else += 1

# L7 analysis
L_all = 0
L7L = 0
L7V = 0
L7I = 0
L7ST = 0
L7else = 0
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
            L7else += 1

# Q8 analysis
Q_all = 0
Q8Q = 0
Q8D = 0
Q8E = 0
Q8else = 0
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
            Q8else += 1

# Plotting
width = 0.7
fig, ax = plt.subplots()
bottom = np.zeros(5)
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

bar5 = ax.bar(['D2','F3','S4','L7','Q8'], 
              [D2else/D_all*100, F3else/F_all*100, S4else/S_all*100, L7else/L_all*100, Q8else/Q_all*100],
              width=width, bottom=bottom, color='tab:cyan')
ax.bar_label(bar5, labels=['A,R,H,K,Q', 'S,S,A,I,N', 'V,Y,D,G', 'D,H,E,A', 'Y,N,A'], label_type='center')

# ax.legend()
plt.xlabel('Five essential residues')
plt.ylabel('Percentage [%]')
plt.ylim([0,100])
plt.savefig(file_name+'_5_residues.png', dpi=300)
plt.show()
#%%