#%%
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# Load the data from the CSV, excluding the 'Original seq.' column
df = pd.read_csv('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/MMalign_04012024/mmalign_3_ansgstrom_alignment_RMSD_5.3_cutoff_v2.csv')

# Define a dictionary mapping letters to color codes
# color_map = {
#     'H': 'FFFF66',  # Yellow, Basic
#     'K': 'FFFF66',  # Yellow, Basic
#     'R': 'FFFF66',  # Yellow, Basic
#     'E': 'FFCCFF',  # Light Pink, Acidic
#     'D': 'FFCCFF',  # Light Pink, Acidic
#     'V': '66FFFF',  # Cyan, Hydrophobic
#     'L': '66FFFF',  # Cyan, Hydrophobic
#     'I': '66FFFF',  # Cyan, Hydrophobic
#     'N': '00FF00',  # Lime Green, Amide
#     'Q': '00FF00',  # Lime Green, Amide
#     'F': '0066FF',  # Navy Blue, Aromatic
#     'Y': '0066FF',  # Navy Blue, Aromatic
#     'W': '0066FF',  # Navy Blue, Aromatic
#     'S': 'FFCC33',  # Orange, Nucleophilic
#     'T': 'FFCC33',  # Orange, Nucleophilic
#     'C': 'FFCC33',  # Orange, Nucleophilic
#     'A': 'C0C0C0',  # Sliver, Small
#     'G': 'C0C0C0'   # Silver, Small
# }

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

wb.save('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/MMalign_04012024/styled_table_v1.xlsx')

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

wb.save('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/MMalign_04012024/styled_table_v2.xlsx')

'Define width for each columns'
column_widths = [8, 5, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 20]
for i, column_width in enumerate(column_widths,1):  # ,1 to start at 1
    ws.column_dimensions[get_column_letter(i)].width = column_width

# Save the workbook to a file
wb.save('/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/MMalign_04012024/styled_table_v3.xlsx')
# %%
