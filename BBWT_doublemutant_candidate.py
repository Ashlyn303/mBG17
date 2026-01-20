#%%
import pandas as pd

# 1. SETTINGS - Set these to whatever you want!
N_INTRA = 900      # Target number for Intra-motif
N_CROSS = 1000     # Target number for Cross-talk
N_HIGH  = 416      # Target number for any other high pLDDT mutants

# Load your data
df = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/mBG17_BBWT_combined_data_16436.csv')
wt_seq = "DDFSKQLQQS"

def get_mutated_positions(seq, wt):
    return [i for i, (a, b) in enumerate(zip(seq, wt)) if a != b]

df['mut_pos'] = df['sequence'].apply(lambda x: get_mutated_positions(x, wt_seq))

# Define Motif Indices (0-indexed)
dfs_pos = {2, 3, 4} # Positions 3, 4, 5
kq_pos = {5, 6}    # Positions 6, 7

# --- STEP 1: Select Intra-motif ---
is_intra = lambda x: set(x).issubset(dfs_pos) or set(x).issubset(kq_pos)
intra_selection = df[df['mut_pos'].apply(is_intra)].sort_values('pLDDT', ascending=False).head(N_INTRA).copy()
intra_selection['category'] = 'Intra-motif'

# --- STEP 2: Select Cross-talk ---
is_cross = lambda x: any(p in dfs_pos for p in x) and any(p in kq_pos for p in x)
cross_pool = df[df['mut_pos'].apply(is_cross)]
# Ensure no duplicates from Step 1
cross_pool = cross_pool[~cross_pool['sequence'].isin(intra_selection['sequence'])]
cross_selection = cross_pool.sort_values('pLDDT', ascending=False).head(N_CROSS).copy()
cross_selection['category'] = 'Cross-talk'

# --- STEP 3: Select High pLDDT Residual ---
picked_so_far = pd.concat([intra_selection, cross_selection])
residual_pool = df[~df['sequence'].isin(picked_so_far['sequence'])]
residual_selection = residual_pool.sort_values('pLDDT', ascending=False).head(N_HIGH).copy()
residual_selection['category'] = 'High-pLDDT-Residual'

# --- FINAL MERGE ---
final_df = pd.concat([intra_selection, cross_selection, residual_selection])

# Save result
final_df[['sequence', 'pLDDT', 'category']].to_csv('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/double_mutant_candidate.csv', index=False)

print(f"Selection Complete!")
print(f"Final total sequences selected: {len(final_df)}")
print("\nBreakdown:")
print(final_df['category'].value_counts())
#%%