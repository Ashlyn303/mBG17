#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

# Image settings
size = 25
plt.rc('axes', titlesize=size)
plt.rc('axes', labelsize=size)
plt.rc('xtick', labelsize=size)
plt.rc('ytick', labelsize=size)
plt.rc('legend', fontsize=size)
plt.rc('figure', titlesize=size)
plt.rc('xtick.major', width=3)
plt.rc('ytick.major', width=3)
plt.rc('xtick.major', size=8)
plt.rc('ytick.major', size=8)
plt.rc('xtick.minor', width=1.5)
plt.rc('ytick.minor', width=1.5)
plt.rc('xtick.minor', size=4)
plt.rc('ytick.minor', size=4)
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

def identify_outliers(df, columns, n_std=3):
    """Identify outliers using standard deviation method"""
    outliers_dict = {}
    all_outlier_indices = set()
    
    for col in columns:
        mean = df[col].mean()
        std = df[col].std()
        outlier_indices = df[
            (df[col] < mean - n_std * std) | 
            (df[col] > mean + n_std * std)
        ].index
        outliers_dict[col] = df.loc[outlier_indices]
        all_outlier_indices.update(outlier_indices)
    
    return outliers_dict, list(all_outlier_indices)

def create_metric_plots(df, df_no_outliers, output_folder, outliers_dict):
    """Create plots for each metric, both with and without outliers"""
    for has_outliers, data in [('with', df), ('without', df_no_outliers)]:
        # Create figure 1: Energy and SASA metrics
        fig1 = plt.figure(figsize=(25, 5))
        gs1 = fig1.add_gridspec(1, 3, wspace=0.4)
        axes1 = [fig1.add_subplot(gs1[0, i]) for i in range(3)]
        
        # Create figure 2: H-bond metrics
        fig2 = plt.figure(figsize=(25, 5))
        gs2 = fig2.add_gridspec(1, 3, wspace=0.4)
        axes2 = [fig2.add_subplot(gs2[0, i]) for i in range(3)]
        
        colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
        cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
        
        # Define metrics for each plot
        metrics1 = [
            ('dG_separated', 'dG_separated'),
            ('inverse_dSASA', '100/dSASA'),
            ('dG_separated/dSASAx100', 'dG_separated/dSASAx100')
        ]
        
        metrics2 = [
            ('sc_value', 'sc_value'),
            ('hbonds_int', 'hbonds_int'),
            ('hbond_E_fraction', 'hbond_E_fraction')
        ]
        
        def plot_metric(ax, data, col, label):
            # Set axis limits based on data
            ax.set_xlim(30, 90)  # AF2 pLDDT range
            
            if col == 'hbonds_int':
                gridsize = 20
                y_min, y_max = -5, 18
                extent = (30, 90, y_min, y_max)
                hb = ax.hexbin(data['plddt'], data[col],
                             gridsize=gridsize,
                             cmap=cmap,
                             mincnt=1,
                             bins='log',
                             extent=extent)
                ax.set_ylim(y_min, y_max)
            else:
                hb = ax.hexbin(data['plddt'], data[col],
                             gridsize=20,
                             cmap=cmap,
                             mincnt=1,
                             bins='log')
            
            ax.set_xlabel('AF2 pLDDT')
            ax.set_ylabel(label)
            ax.set_xlim([25, 100])
            ax.grid(True, linestyle='--', alpha=0.3)
            
            # Add trend line
            z = np.polyfit(data['plddt'], data[col], 1)
            p = np.poly1d(z)
            ax.plot(data['plddt'], p(data['plddt']), "w-", alpha=0.8, linewidth=4)
            
            # Add correlation coefficient
            corr = data['plddt'].corr(data[col])
            ax.text(0.68, 0.9, f'r = {corr:.2f}',
                   transform=ax.transAxes,
                   bbox=dict(facecolor='white', alpha=0.8),
                   fontsize=size*0.7)
            
            # Make plot square
            ax.set_box_aspect(1)
            
            # Add colorbar with matching height
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.01)
            cb = plt.colorbar(hb, cax=cax)
            cb.set_label('$log_{10}$N [Count]')
            cb.ax.tick_params(width=3, length=8, labelsize=size*0.8)
        
        # Plot and save first group
        for ax, (col, label) in zip(axes1, metrics1):
            plot_metric(ax, data, col, label)
        
        fig1.suptitle(f'Energy and SASA Metrics vs AF2 pLDDT ({has_outliers} outliers)',
                     y=1.05)
        fig1.tight_layout()
        fig1.savefig(os.path.join(output_folder, f'energy_sasa_metrics_{has_outliers}_outliers.png'),
                    dpi=300, bbox_inches='tight')
        fig1.savefig(os.path.join(output_folder, f'energy_sasa_metrics_{has_outliers}_outliers.svg'),
                    format='svg', bbox_inches='tight')
        
        # Plot and save second group
        for ax, (col, label) in zip(axes2, metrics2):
            plot_metric(ax, data, col, label)
        
        fig2.suptitle(f'H-bond Metrics vs AF2 pLDDT ({has_outliers} outliers)',
                     y=1.05)
        fig2.tight_layout()
        fig2.savefig(os.path.join(output_folder, f'hbond_metrics_{has_outliers}_outliers.png'),
                    dpi=300, bbox_inches='tight')
        fig2.savefig(os.path.join(output_folder, f'hbond_metrics_{has_outliers}_outliers.svg'),
                    format='svg', bbox_inches='tight')
        plt.show(fig1)
        plt.show(fig2)
        plt.close(fig1)
        plt.close(fig2)

def main():
    # Define paths and load processed data
    
    dfs = []
    
    output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_old/out.mBG17_comb_library_LIB1_001_rosetta'
    df1 = pd.read_csv(os.path.join(output_folder, 'processed_data.csv'))
    dfs.append(df1)
    
    output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_old/out.mBG17_comb_library_LIB0_rosetta'
    df2 = pd.read_csv(os.path.join(output_folder, 'processed_data.csv'))
    dfs.append(df2)

    output_folder = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_old/out.mBG17_comb_library_LIB2_finenet_001_rosetta'
    df3 = pd.read_csv(os.path.join(output_folder, 'processed_data.csv'))
    dfs.append(df3)

    df = pd.concat(dfs, ignore_index=True)
    
    # Define columns for plotting
    columns_to_plot = [
        'sc_value',
        'dG_separated',  
        'dG_separated/dSASAx100',
        'hbonds_int',
        'hbond_E_fraction',
        'inverse_dSASA',
        'hbond_dG_separated'
    ]

    # Identify outliers
    outliers_dict, outlier_indices = identify_outliers(df, columns_to_plot, n_std=3)
    
    # Create DataFrame without outliers
    df_no_outliers = df.drop(outlier_indices)

    # Create plots
    create_metric_plots(df, df_no_outliers, output_folder, outliers_dict)

if __name__ == "__main__":
    main()
#%%