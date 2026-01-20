from snowpeek.msms import calc_sasa_per_residue
from snowpeek.pdbtools import PDB
import pandas as pd

#file_name = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN4_1000designs_10aa_06032024/tables/'
#df = pd.read_csv(file_name+'mmalign_3_ansgstrom_alignment_2000_all.csv')
file_name = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN3_1000designs_15aa_05082024/tables/'
df = pd.read_csv(file_name+'mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0_all_corrected_seq_direction_v3.csv')
pdb_files = df['Model']
direction = df['direction']
direction = ['normal'] + direction.to_list()

area_buried_list=[]
for pdb in ['mBG17'] + pdb_files.to_list():
    #P = PDB('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN4_1000designs_10aa_06032024/pdbs/'+pdb+'.pdb')
    P = PDB('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN3_1000designs_15aa_05082024/pdbs/'+pdb+'.pdb')
    peptide = P[1]
    sasa = calc_sasa_per_residue(P)
    sasa_peptide = calc_sasa_per_residue(peptide)
    print(pdb)
    print(sasa_peptide)
    print(' #    m+p    p-only')
    area_list=[]
    area_buried=[]
    for area in sasa:
        if area[1]=='B':
            area_list.append(sasa[area])
    for index, area in enumerate(sasa_peptide):
        if sasa_peptide[area]==0:
            area_buried.append(sasa_peptide[area]-area_list[index])
            print('{0:2d}:{1:7.2f}; {2:7.2f} (buried={3:7.2f}%)'.format(index+1, area_list[index], sasa_peptide[area], sasa_peptide[area]-area_list[index]))
        else:
            area_buried.append((sasa_peptide[area]-area_list[index])/sasa_peptide[area]*100)
            print('{0:2d}:{1:7.2f}; {2:7.2f} (buried={3:7.2f}%)'.format(index+1, area_list[index], sasa_peptide[area], (sasa_peptide[area]-area_list[index])/sasa_peptide[area]*100))
    area_buried_list.append(area_buried)

import xlsxwriter
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd 

def cmap(value, cmap_name='winter'):
    """ Get the hex color code from a colormap at the specified value.
    Args:
    value (float): A value between 0 and 1 indicating the position in the colormap.
    cmap_name (str): Name of the colormap.

    Returns:
    str: Hexadecimal color code.
    """
    cmap = plt.get_cmap(cmap_name)
    rgba_color = cmap(value)
    # Convert RGBA to hex
    hex_color = mpl.colors.rgb2hex(rgba_color)
    return hex_color

ori_seq=['DDFSKQLQQS']
for pdb in pdb_files:
    pdb_df = df.loc[df['Model'] == pdb]
    seq = pdb_df['Original seq.']
    ori_seq.append(seq.iat[0])

wb = xlsxwriter.Workbook(file_name+'sasa.xlsx')
ws = wb.add_worksheet()

pdb_files = ['mBG17'] + pdb_files.to_list()

# Apply the colors based on values
for idx, seq_buried in enumerate(zip(ori_seq, area_buried_list)):
    ws.write('A'+str(idx+1), pdb_files[idx])
    seq = seq_buried[0]
    if direction[idx] == 'normal':
        buried = seq_buried[1]
    elif direction[idx] == 'reversed':
        buried = seq_buried[1][::-1]
    
    elements=[]
    for s, b in zip(seq, buried):
        color = cmap(float(b)/100)
        cell_format = wb.add_format({'align': 'center', 'font_color': color})
        elements.extend([cell_format, s])
    ws.write_rich_string('B'+str(idx+1), *elements)
    ws.write('C'+str(idx+1),str(buried))
# Save and close the workbook
wb.close()

