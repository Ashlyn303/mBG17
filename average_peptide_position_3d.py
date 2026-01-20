#%%
import os
import numpy as np
from snowpeek.pdbtools import PDB
from matplotlib import pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D

size = 25
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
# mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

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

# fig = plt.figure(figsize=(15, 15))
# ax = fig.add_subplot(projection='3d')

# (plane, (elev, azim, roll))
views = [('XY',   (90, -90)),
         ('XZ',    (0, -90)),
         ('YZ',    (0,   0)),]

layout = [['XY'], ['XZ'], ['YZ']]
fig, ax = plt.subplot_mosaic(layout, subplot_kw={'projection': '3d'},
                              figsize=(50, 30))

dir = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN3_1000designs_15aa_05082024/rotated_pdbs/'
# dir = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/ProteinMPNN4_2000designs_10aa_06032024/rotated_pdbs/'
# pdb_files = [f for f in os.listdir(dir) if f.endswith('.pdb')]
# for pdb_file in pdb_files:
#     pdb_name = pdb_file.split('.')[0]
#     pdb_path = os.path.join(dir, pdb_file)
#     P = PDB(pdb_path)
#     peptide = P[1]
#     CA = peptide['name CA']
#     coords = CA.GetCoords()
#     x = coords[:,0]
#     y = coords[:,1]
#     z = coords[:,2]
#     ave_x, std_x = [np.mean(x), np.std(x)]
#     ave_y, std_y = [np.mean(y), np.std(y)] 
#     ave_z, std_z = [np.mean(z), np.std(z)] 
#     ave_xN, ave_xC = [np.mean(x[:4]), np.mean(x[-4:])]
#     ave_yN, ave_yC = [np.mean(y[:4]), np.mean(y[-4:])]
#     ave_zN, ave_zC = [np.mean(z[:4]), np.mean(z[-4:])]
#     vector = [ave_xC-ave_xN, ave_yC-ave_yN, ave_zC-ave_zN]
#     distance = np.sqrt(vector[0]**2 + vector[1]**2 + vector[2]**2)
#     unit_vector = [i/distance for i in vector] 
#     bfact = CA.bfactor()
#     ave_bfactor = np.mean(bfact)
#     if ave_bfactor >= 70:
#         if pdb_name == 'rotated_mBG17':
#             pass
#         else:
#             for plane, angles in views:
#                 ax[plane].set_xlabel('x')
#                 ax[plane].set_ylabel('y')
#                 ax[plane].set_zlabel('z')
#                 ax[plane].set_proj_type('ortho')
#                 ax[plane].view_init(elev=angles[0], azim=angles[1])
#                 ax[plane].set_box_aspect(None, zoom=1.25)
#                 ax[plane].quiver(ave_x, ave_y, ave_z, 
#                         unit_vector[0], unit_vector[1], unit_vector[2], 
#                         color=cmap(float(ave_bfactor)/100))
#                 ax[plane].scatter(ave_x, ave_y, ave_z, color=cmap(float(ave_bfactor)/100), s=50)
            
pdb_path = os.path.join(dir, 'rotated_mBG17.pdb')
P = PDB(pdb_path)
peptide = P[1]
CA = peptide['name CA']
coords = CA.GetCoords()
x = coords[:,0]
y = coords[:,1]
z = coords[:,2]
ave_x, std_x = [np.mean(x), np.std(x)]
ave_y, std_y = [np.mean(y), np.std(y)]
ave_z, std_z = [np.mean(z), np.std(z)]
ave_xN, ave_xC = [np.mean(x[:4]), np.mean(x[-4:])]
ave_yN, ave_yC = [np.mean(y[:4]), np.mean(y[-4:])]
ave_zN, ave_zC = [np.mean(z[:4]), np.mean(z[-4:])]
vector = [ave_xC-ave_xN, ave_yC-ave_yN, ave_zC-ave_zN]
distance = np.sqrt(vector[0]**2 + vector[1]**2 + vector[2]**2)
unit_vector = [i/distance for i in vector] 

bfact = CA.bfactor()
ave_bfactor = np.mean(bfact)
# plt.plot(ave_x, ave_y, '*', color = cmap(float(ave_bfactor)/100), markersize=10)
# plt.arrow(ave_x, ave_y, vector[0], vector[1], length_includes_head=True,head_width=0.08, head_length=0.00002)
# plt.arrow(ave_x, ave_y, vector[0]/2, vector[1]/2, color = cmap(float(ave_bfactor)/100), width=0.1)
for plane, angles in views:
    ax[plane].quiver(ave_x, ave_y, ave_z, 
                        unit_vector[0], unit_vector[1], unit_vector[2], color=cmap(float(ave_bfactor)/100))
    ax[plane].scatter(ave_x, ave_y, ave_z, marker='*',color=cmap(float(ave_bfactor)/100), s=100)

    # Set limits
    ax[plane].set_xlim3d([-1.5, 1.2])
    ax[plane].set_ylim3d([-4.5, 1.2])
    ax[plane].set_zlim3d([-10, 2])

    # ax[plane].autoscale(enable=False)
    # ax.set_box_aspect((1, 1, 1))

    # Add labels and title
    ax[plane].set_xlabel('X axis')
    ax[plane].set_ylabel('Y axis')
    ax[plane].set_zlabel('Z axis')
    # ax[plane].set_title('3D Arrow Plot')
    ax[plane].view_init(elev=angles[0], azim=angles[1])

# # # Adjust the view angle if needed
# ax.view_init(elev=90, azim=-90)
# # plt.tight_layout()
# plt.show()

    
ax['XY'].set_zticklabels([])
ax['XY'].set_zlabel('')
ax['XZ'].set_yticklabels([])
ax['XZ'].set_ylabel('')
ax['YZ'].set_xticklabels([])
ax['YZ'].set_xlabel('')
# ax.view_init(elev=0, azim=0)
plt.show()
# %%
