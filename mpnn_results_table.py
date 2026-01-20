#%%
import os
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import xlsxwriter
import matplotlib.pyplot as plt
import matplotlib as mpl

def cmap(value, cmap_name='jet'):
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

# Load the data from the CSV
peptide_length = 10
folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/'
#folder += '/'
#folder += 'ProteinMPNN3_1000designs_15aa_05082024/'
folder += 'ProteinMPNN4_2000designs_10aa_06032024/'

# folder += 'Partial_diffusion_1_10aa_08132024/'
#folder += 'Partial_diffusion_5_10aa_08132024/'
#folder += 'Partial_diffusion_10_10aa_08102024/'
#folder += 'Partial_diffusion_15_10aa_08102024/'
#folder += 'Partial_diffusion_20_10aa_08022024/'
#folder += 'Partial_diffusion_25_10aa_08102024/'
#folder += 'Partial_diffusion_40_10aa_08022024/'
#folder += 'Partial_diffusion_50_10aa_08052024/'

# folder += 'Partial_diffusion_1_10aa_provideSeq_08192024/'
#folder += 'Partial_diffusion_5_10aa_provideSeq_08202024/'
#folder += 'Partial_diffusion_10_10aa_provideSeq_08162024/'
#folder += 'Partial_diffusion_15_10aa_provideSeq_08202024/'
#folder += 'Partial_diffusion_20_10aa_provideSeq_08202024/'
#folder += 'Partial_diffusion_25_10aa_provideSeq_08212024/'

# folder += 'Partial_diffusion_1_10aa_provideSeq_09092024/'
# folder += 'Partial_diffusion_5_10aa_provideSeq_09092024/'
# folder += 'Partial_diffusion_10_10aa_provideSeq_09092024/'
# folder += 'Partial_diffusion_15_10aa_provideSeq_09092024/'
# folder += 'Partial_diffusion_20_10aa_provideSeq_09092024/'

#folder += 'Partial_diffusion_1_10aa_provideSeq_Hotspot_08252024/'
#folder += 'Partial_diffusion_5_10aa_provideSeq_Hotspot_08252024/'
#folder += 'Partial_diffusion_10_10aa_provideSeq_Hotspot_08252024/'
#folder += 'Partial_diffusion_15_10aa_provideSeq_Hotspot_08292024/'
#folder += 'Partial_diffusion_20_10aa_provideSeq_Hotspot_08292024/'
#folder += 'Partial_diffusion_25_10aa_provideSeq_Hotspot_08292024/'

directory = folder + 'mpnn_results/'
save_directory = folder + 'tables/'
iPAE = []
iPTM = []
MPNN = []
RMSD = []
pLDDT = []
Models = []

files = os.listdir(directory)
sort_key='date'   
reverse=False
if sort_key == 'name':
    sorted_files = sorted(files, reverse=reverse)
elif sort_key == 'date':
    sorted_files = sorted(files, key=lambda x: os.path.getmtime(os.path.join(directory, x)), reverse=reverse)
elif sort_key == 'size':
    sorted_files = sorted(files, key=lambda x: os.path.getsize(os.path.join(directory, x)), reverse=reverse)
else:
    raise ValueError("Invalid sort_key. Choose 'name', 'date', or 'size'.")

for run, file in enumerate(sorted_files, start=1):
    if file == '.DS_Store':
        pass
    else:
        print(file)
        df = pd.read_csv(directory+file)
        plddt = df['plddt'].to_list()
        i_pae = df['i_pae'].to_list()
        i_ptm = df['i_ptm'].to_list()
        mpnn = df['mpnn'].to_list()
        rmsd = df['rmsd'].to_list()
        for design, data in enumerate(i_pae):
            iPAE.append(data)
            Models.extend([str(peptide_length)+'_'+str(run)+'_'+str(design)])
        for _ in plddt:
            pLDDT.append(_)
        for _ in i_ptm:
            iPTM.append(_)
        for _ in mpnn:
            MPNN.append(_)
        for _ in rmsd:
            RMSD.append(_)

wb = xlsxwriter.Workbook(save_directory+'model_mpnn_results.xlsx')
ws = wb.add_worksheet()

ws.write('A1', 'Model')
ws.write('B1', 'pLDDT')
ws.write('C1', 'mpnn')
ws.write('D1', 'iPAE')
ws.write('E1', 'iPTM')
ws.write('F1', 'RMSD')

for idx, (model, plddt, mpnn, ipae, iptm, rmsd) in enumerate(zip(Models, pLDDT, MPNN, iPAE, iPTM, RMSD), start=2):
    color1 = 'green' if float(plddt) > 0.75 else 'red'
    plddt_format = wb.add_format({'font_color': color1})
    color2 = 'green' if float(mpnn) < 1.2 else 'red'
    mpnn_format = wb.add_format({'font_color': color2})
    color3 = 'green' if float(ipae) < 10.0 else 'red'
    ipae_format = wb.add_format({'font_color': color3})
    color4 = 'green' if float(iptm) > 0.8 else 'red'
    iptm_format = wb.add_format({'font_color': color4})
    color5 = 'green' if float(rmsd) < 1.0 else 'red'
    rmsd_format = wb.add_format({'font_color': color5})
    
    ws.write(f'A{idx}', model)
    ws.write(f'B{idx}', round(float(plddt*100),2), plddt_format)
    ws.write(f'C{idx}', round(float(mpnn),2), mpnn_format)
    ws.write(f'D{idx}', round(float(ipae),2), ipae_format)
    ws.write(f'E{idx}', round(float(iptm),2), iptm_format)
    ws.write(f'F{idx}', round(float(rmsd),2), rmsd_format)

# Save and close the workbook
wb.close()
#%%
