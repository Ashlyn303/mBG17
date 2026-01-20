#%%
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import xlsxwriter
import matplotlib.pyplot as plt
import matplotlib as mpl

# Define a function to convert a value to a color code in RGB format
# def cmap(value, min_value, max_value):
#     # Normalize the value
#     normalized = (value - min_value) / (max_value - min_value)
    
#     # Calculate red and blue components
#     red = int(255 * normalized)
#     blue = int(255 * (1 - normalized))
    
#     # Return as hex color code
#     return f'#{"{:02X}".format(red)}00{"{:02X}".format(blue)}'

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
directory = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17'
#directory += '/ProteinMPNN3_1000designs_15aa_05082024/tables/'
#directory += '/ProteinMPNN4_2000designs_10aa_06032024/tables/'

#directory += '/Partial_diffusion_10_10aa_08102024/tables/'
#directory += '/Partial_diffusion_15_10aa_08102024/tables/'
#directory += '/Partial_diffusion_25_10aa_08102024/tables/'
#directory += '/Partial_diffusion_40_10aa_08022024/tables/'
#directory += '/Partial_diffusion_50_10aa_08052024/tables/'

#directory += '/Partial_diffusion_1_10aa_08132024/tables/'
#directory += '/Partial_diffusion_5_10aa_08132024/tables/'

#directory += '/Partial_diffusion_1_10aa_provideSeq_09092024/tables/'
#directory += '/Partial_diffusion_5_10aa_provideSeq_09092024/tables/'
#directory += '/Partial_diffusion_5_10aa_provideSeq_08202024/tables/'
#directory += '/Partial_diffusion_10_10aa_provideSeq_09092024/tables/'
#directory += '/Partial_diffusion_15_10aa_provideSeq_09092024/tables/'
directory += '/Partial_diffusion_20_10aa_provideSeq_09092024/tables/'
 
#directory += '/Partial_diffusion_10_10aa_provideSeq_08162024/tables/'
#directory += '/Partial_diffusion_20_10aa_provideSeq_08202024/tables/'
#directory += '/Partial_diffusion_15_10aa_provideSeq_08202024/tables/'
#directory += '/Partial_diffusion_25_10aa_provideSeq_08212024/tables/'

#directory += '/Partial_diffusion_5_10aa_provideSeq_Hotspot_08252024/tables/'
#directory += '/Partial_diffusion_1_10aa_provideSeq_Hotspot_08252024/tables/'
#directory += '/Partial_diffusion_10_10aa_provideSeq_Hotspot_08252024/tables/'
#directory += '/Partial_diffusion_15_10aa_provideSeq_Hotspot_08292024/tables/'
#directory += '/Partial_diffusion_20_10aa_provideSeq_Hotspot_08292024/tables/'
#directory += '/Partial_diffusion_25_10aa_provideSeq_Hotspot_08292024/tables/'
#df = pd.read_csv(file_name+'mmalign_3_ansgstrom_alignment_2000_all.csv')
#df = pd.read_csv(file_name+'mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0_all.csv')
df = pd.read_csv(directory+'mmalign_3_ansgstrom_alignment_RMSD_10_cutoff_pLDDT_0_all_corrected_seq_direction.csv')
pLDDT = df['pLDDT']
ori_seq = df['Original seq.']
models = df['Model']
df = df.drop(columns=['pLDDT'])

wb = xlsxwriter.Workbook(directory+'pLDDT.xlsx')
ws = wb.add_worksheet()


seq = ['D','D','F','S','K','Q','L','Q','Q','S']
plddt = [55.90, 75.03, 80.21, 82.81, 83.05, 82.05, 84.44, 86.77, 77.92, 70.22]
plddt_sorted = np.sort(plddt)
mBG17_pTop3 = np.sum(plddt_sorted[-3:])
ave_mBG17_plddt = sum(plddt) / len(plddt)
elements=[]
for s, p in zip(seq, plddt):
    color = cmap(float(p)/100)
    cell_format = wb.add_format({'align': 'center', 'font_color': color})
    elements.extend([cell_format, s])
ws.write('A1', 'mBG17')
ws.write_rich_string('B1', *elements)
ws.write('C1', mBG17_pTop3)
ws.write('D1', ave_mBG17_plddt)

# Apply the colors based on values
for idx, seq_plddt in enumerate(zip(ori_seq, pLDDT)):
    seq = seq_plddt[0]
    plddt = seq_plddt[1]
    plddt= plddt.split('[')[1].split(']')[0].split(',')
    plddt_sorted = np.sort([float(p) for p in plddt])
    pTop3 = np.sum(plddt_sorted[-3:])
    ave_plddt = np.mean(plddt_sorted)

    if ave_plddt > ave_mBG17_plddt:
        color1 = 'green'
    elif ave_mBG17_plddt > ave_plddt > 75:
        color1 = 'cyan'
    else:
        color1 = 'red'

    if pTop3 > mBG17_pTop3:
        color2 = 'green'
    else:
        color2 = 'red'
    ave_plddt_color = wb.add_format({'font_color': color1})
    pTop3_color = wb.add_format({'font_color': color2}) 
    
    elements=[]
    for s, p in zip(seq, plddt):
        color = cmap(float(p)/100)
        cell_format = wb.add_format({'align': 'center', 'font_color': color})
        elements.extend([cell_format, s])
    ws.write('A'+str(idx+2), models[idx])
    ws.write_rich_string('B'+str(idx+2), *elements)
    ws.write('C'+str(idx+2), pTop3, pTop3_color)
    ws.write('D'+str(idx+2), ave_plddt, ave_plddt_color)

# Save and close the workbook
wb.close()

# Define a dictionary mapping letters to color codes
color_map = {
    'H': 'FFFF66',  # Yellow, Basic
    'K': 'FFFF66',  # Yellow, Basic
    'R': 'FFFF66',  # Yellow, Basic
    
    'E': 'FFCCFF',  # Light Pink, Acidic
    'D': 'FFCCFF',  # Light Pink, Acidic
    
    'G': '66FFFF',  # Cyan, Hydrophobic
    'A': '66FFFF',  # Cyan, Hydrophobic
    'V': '66FFFF',  # Cyan, Hydrophobic
    'L': '66FFFF',  # Cyan, Hydrophobic
    'I': '66FFFF',  # Cyan, Hydrophobic
    'M': '66FFFF',  # Cyan, Hydrophobic
    'P': '66FFFF',  # Cyan, Hydrophobic
    
    'F': '0066FF',  # Navy Blue, Aromatic
    'Y': '0066FF',  # Navy Blue, Aromatic
    'W': '0066FF',  # Navy Blue, Aromatic
    
    'N': 'FFCC33',  # Orange, Polar
    'Q': 'FFCC33',  # Orange, Polar
    'S': 'FFCC33',  # Orange, Polar
    'T': 'FFCC33',  # Orange, Polar
    
    'C': 'C0C0C0',  # Silver
}

'Define the font for certain columns'
arial_font = Font(name='Arial')
grey_font = Font(name='Arial', color='A9A9A9')
bold_font = Font(name='Arial', bold=True)
normal_font = Font(bold=False)
grey_fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')

'Create a new workbook and select the active sheet'
wb = Workbook()
ws = wb.active

'Write the DataFrame to the worksheet, with styles'
for r_idx, row in enumerate(df.itertuples(index=False), start=1):
    for c_idx, value in enumerate(row, start=1):
        # Add cell to worksheet
        cell = ws.cell(row=r_idx + 1, column=c_idx, value=value)
        cell.alignment = Alignment(horizontal='center')

        if c_idx == 1:  # Apply styles to the first column
            cell.font = bold_font
            cell.fill = grey_fill
            
        # Apply grey font to the 'D', 'K', 'Q', 'Q.2', and 'S.2' columns
        if df.columns[c_idx - 1] in ['D', 'K', 'Q', 'Q.2', 'S.1']:
            cell.font = grey_font
            
        # Apply color based on content for other columns
        elif value in color_map:
            cell.fill = PatternFill(start_color=color_map[value], end_color=color_map[value], fill_type='solid')
            cell.font = arial_font = Font(name='Arial')

'Write the head row, with styles'
top_cells = ws[1]
for cell in top_cells:
    cell.alignment = Alignment(horizontal='center')
for i in [4,5,6,9,10]:
    top_cells[i].font = bold_font
    top_cells[i].fill = grey_fill

# Font not bold for columns in the worksheet
columns_to_no_bold = ['D', 'K', 'Q', 'Q.2', 'S.1']
for idx, col in enumerate(df.columns, start=1):
    if col in columns_to_no_bold:
        ws.cell(row=1, column=idx).font = normal_font

# Rename the columns in the worksheet
columns_to_rename = {'D.1': 'D', 'Q.1': 'Q', 'Q.2': 'Q', 'S.1': 'S'}
for idx, col in enumerate(df.columns, start=1):
    new_column_name = columns_to_rename.get(col, col)
    ws.cell(row=1, column=idx).value = new_column_name

'Define width for each columns'
column_widths = [8, 5, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 20, 60]
for i, column_width in enumerate(column_widths,1):  # ,1 to start at 1
    ws.column_dimensions[get_column_letter(i)].width = column_width

# Save the workbook to a file
wb.save(directory + 'styled_table.xlsx')
# %%
