#%%
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import logomaker
from pathlib import Path
import re
import numpy as np

def normalize_plddt(df):
    """
    Normalizes pLDDT columns to 0-1 range if they appear to be 0-100.
    """
    plddt_cols = [c for c in df.columns if 'pLDDT' in c]
    for col in plddt_cols:
        # Check if any value is > 1.0
        if df[col].max() > 1.0:
            df[col] = df[col] / 100.0
    return df

def plot_scatter(df, x_col, y_col, output_path, title=None, hue=None, style=None, markers=None):
    """Generates a scatter plot."""
    plt.figure(figsize=(8, 6))
    
    # Check if hue/style columns exist
    kwargs = {}
    if hue and hue in df.columns:
        kwargs['hue'] = hue
    if style and style in df.columns:
        kwargs['style'] = style
    if markers:
        kwargs['markers'] = markers
        
    # Reduced size (s=15) and alpha (0.5) to handle dense data
    ax = sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.5, s=15, **kwargs)
    
    # Make markers hollow (not solid) as requested
    for collection in ax.collections:
        # Get current face colors (which come from hue)
        original_colors = collection.get_facecolors()
        if len(original_colors) > 0:
            collection.set_edgecolors(original_colors)
            collection.set_facecolors('none')
            # Thinner lines for clarity
            collection.set_linewidth(0.8)
    if len(df) > 1:
        corr = df[[x_col, y_col]].corr().iloc[0, 1]
    else:
        corr = 0.0
    
    if title:
        plt.title(f"{title} (r: {corr:.2f})")
    else:
        plt.title(f"{x_col} vs {y_col} (r: {corr:.2f})")
        
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()
    plt.close()
    print(f"Saved scatter plot to {output_path}")

def plot_logo(sequences, output_path, title="Sequence Logo"):
    """Generates a sequence logo from a list of sequences."""
    if not sequences:
        print("No sequences provided for logo.")
        return

    # Check lengths
    lengths = [len(s) for s in sequences]
    if len(set(lengths)) > 1:
        print(f"Warning: Sequences have varying lengths ({min(lengths)} to {max(lengths)}). Logo might be messy.")
        # We can pad with gaps or just align left? Logomaker handles matrices.
        # Let's align left by converting to matrix.
        # Create a dataframe of characters
        max_len = max(lengths)
        processed_seqs = [s.ljust(max_len, '-') for s in sequences]
    else:
        processed_seqs = sequences
        
    try:
        # Create counts matrix
        # logomaker.alignment_to_matrix requires list of strings
        counts_df = logomaker.alignment_to_matrix(processed_seqs)
        
        plt.figure(figsize=(min(len(counts_df) * 0.5, 20), 4))
        logo = logomaker.Logo(counts_df, color_scheme='skylign_protein')
        logo.style_spines(visible=False)
        logo.style_spines(spines=['left', 'bottom'], visible=True)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.show()
        plt.close()
        print(f"Saved sequence logo to {output_path}")
        
    except Exception as e:
        print(f"Error generating logo: {e}")

def plot_threshold_scatter(df, x_col, y_col, output_path, ipsae_d0dom_thresh, iptm_thresh, title):
    """Generates a scatter plot with threshold quadrants and labels."""
    plt.figure(figsize=(10, 8))
    
    # Custom markers for groups
    # Custom markers for groups
    hue_col = "Method" if "Method" in df.columns else None
    
    ax = sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, style=hue_col, 
                         markers=CUSTOM_MARKERS, alpha=0.5, s=25)
    
    # Add Threshold Lines
    plt.axvline(x=ipsae_d0dom_thresh, color='red', linestyle='--', alpha=0.6, label=f'x={ipsae_d0dom_thresh}')
    plt.axhline(y=iptm_thresh, color='red', linestyle='--', alpha=0.6, label=f'y={iptm_thresh}')
    
    # Annotate Quadrants
    x_max, y_max = df[x_col].max(), df[y_col].max()
    x_min, y_min = df[x_col].min(), df[y_col].min()
    
    # Quadrant 1: Top Right (Success)
    plt.text(ipsae_d0dom_thresh + 0.05, iptm_thresh + 0.05, "SUCCESS:\nHigh confidence\nstable binder", 
             fontsize=10, fontweight='bold', color='darkgreen', bbox=dict(facecolor='white', alpha=0.5))
    
    # Quadrant 2: Bottom Right (Geometric Candidate)
    plt.text(ipsae_d0dom_thresh + 0.05, iptm_thresh - 0.1, "DOCKING ONLY:\nGood fit, but\nlow global stability", 
             fontsize=10, color='orange')
    
    # Quadrant 3: Top Left (Folded Non-Binder)
    plt.text(ipsae_d0dom_thresh - 0.25, iptm_thresh + 0.05, "MISFIT:\nStable peptide,\nwrong pocket", 
             fontsize=10, color='blue')
    
    # Quadrant 4: Bottom Left (Failure)
    plt.text(ipsae_d0dom_thresh - 0.25, iptm_thresh - 0.1, "FAILURE:\nPoor folding\n& binding", 
             fontsize=10, color='red')

    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()
    plt.close()

import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors

def plot_outliers(df, x_col, y_col, output_path, title, hue_col=None, style_col=None, sigma_threshold=2.0):
    """
    Plots data with outliers highlighted based on Linear Regression residuals.
    Outliers are defined as points with residuals > sigma_threshold * std_dev.
    Non-outliers are grey. Returns the DataFrame of outliers.
    """
    # Clean data for regression (drop NaNs in x or y)
    reg_df = df.dropna(subset=[x_col, y_col]).copy()
    
    if len(reg_df) < 2:
        print(f"Not enough data for regression in {title}")
        return pd.DataFrame()

    # Linear Regression
    x = reg_df[x_col].values
    y = reg_df[y_col].values
    slope, intercept = np.polyfit(x, y, 1)
    
    # Calculate Residuals
    y_pred = slope * x + intercept
    residuals = y - y_pred
    std_resid = np.std(residuals)
    z_scores = residuals / std_resid
    
    # Identify outliers
    reg_df['Residual'] = residuals
    reg_df['Z_Score'] = z_scores
    reg_df['Outlier_Reason'] = ''
    
    outlier_mask = np.abs(z_scores) > sigma_threshold
    
    outliers = reg_df[outlier_mask].copy()
    inliers = reg_df[~outlier_mask].copy()
    
    outliers['Outlier_Reason'] = outliers['Z_Score'].apply(lambda z: f"Residual Z-score: {z:.2f}")

    plt.figure(figsize=(10, 8))
    
    # Plot Inliers (Grey)
    sns.scatterplot(data=inliers, x=x_col, y=y_col, color='lightgrey', 
                    alpha=0.3, s=20, label='Inliers', marker='o', edgecolor='none')
                    
    # Plot Outliers (Colored by Method)
    if not outliers.empty:
        # Re-merge outliers with original df if needed to get all columns, but we copied reg_df which works
        sns.scatterplot(data=outliers, x=x_col, y=y_col, hue=hue_col, style=style_col,
                        markers=CUSTOM_MARKERS, s=40, alpha=0.9, edgecolor='black', linewidth=0.5)
    
    # Plot Regression Line
    x_range = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_range + intercept
    plt.plot(x_range, y_line, color='black', linestyle='--', alpha=0.7, label=f"Fit: y={slope:.2f}x+{intercept:.2f}")
    
    # Add +/- sigma bands (optional visualization)
    # plt.plot(x_range, y_line + sigma_threshold*std_resid, color='red', linestyle=':', alpha=0.3)
    # plt.plot(x_range, y_line - sigma_threshold*std_resid, color='red', linestyle=':', alpha=0.3)

    if title:
        plt.title(f"{title} (Regression Outliers > {sigma_threshold}σ)")
    else:
        plt.title(f"{x_col} vs {y_col} (Regression Outliers)")
        
    plt.grid(True, alpha=0.2)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()
    plt.close()
    
    return outliers

def plot_final_binder_assessment(df, output_path, ipsae_d0dom_thresh, iptm_thresh, plddt_thresh, title):
    """
    Generates a scatter plot of iPTM vs ipSAE_d0dom with a pLDDT color bar
    and labeled classification zones. Differentiates methods by shape.
    """
    plt.figure(figsize=(12, 9))
    
    # 1. Setup the Diverging Color Bar (Centered at pLDDT 0.7)
    # norm = mcolors.TwoSlopeNorm(vmin=iptm_thresh, vcenter=plddt_thresh, vmax=1.0)
    norm = mcolors.TwoSlopeNorm(vmin=0.4, vcenter=0.7, vmax=1.0)
    # cmap = 'RdYlGn'
    cmap = 'jet'
    
    # 2. Scatter Plot with Method differentiation
    # Define preferred markers
    
    method_col = "Method"
    if method_col in df.columns:
        methods = df[method_col].unique()
        print(f"Plotting with distinct markers for methods: {methods}")
        
        # Plot each method separately to assign label and marker
        for i, method in enumerate(methods):
            subset = df[df[method_col] == method]
            marker = CUSTOM_MARKERS[i % len(CUSTOM_MARKERS)]
            
            sc = plt.scatter(subset['ipSAE_d0dom'], subset['Complex_iPTM'], 
                             c=subset['Mean_Peptide_pLDDT'], 
                             cmap=cmap, norm=norm, alpha=0.6, s=60, 
                             edgecolor='black', linewidth=0.5,
                              marker=marker, label=method) # specific marker
    else:
        # Fallback if no Method column
        sc = plt.scatter(df['ipSAE_d0dom'], df['Complex_iPTM'], 
                         c=df['Mean_Peptide_pLDDT'], 
                         cmap=cmap, norm=norm, alpha=0.6, s=40, 
                         edgecolor='grey', linewidth=0.3)

    # 3. Add Color Bar
    cbar = plt.colorbar(sc)
    cbar.set_label(f'Mean Peptide chai1 pLDDT', fontsize=12)
    # cbar.ax.axhline(plddt_thresh, color='black', lw=2) 
    
    # 4. Add Method Legend (if methods exist)
    from matplotlib.lines import Line2D
    if method_col in df.columns:
        # Create custom legend markers (hollow/black edge) that don't pick up the color map
        legend_elements = []
        for i, method in enumerate(methods):
            m = CUSTOM_MARKERS[i % len(CUSTOM_MARKERS)]
            legend_elements.append(Line2D([0], [0], marker=m, color='w', label=method,
                                          markerfacecolor='none', markeredgecolor='black', markersize=8))
        
        plt.legend(handles=legend_elements, title="Method", fontsize=10, 
                   loc='upper left', frameon=True, fancybox=True, framealpha=0.8)

    # 5. Add Threshold Lines
    plt.axvline(x=ipsae_d0dom_thresh, color='red', linestyle='--', alpha=0.6)
    plt.axhline(y=iptm_thresh, color='red', linestyle='--', alpha=0.6)
    
    # 6. Classification Annotations
    # Zone 1: SUCCESS
    plt.text(0.6, 0.63, "SUCCESS", 
             fontsize=12, fontweight='bold', color='darkgreen', 
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='green'))
    
    # # Zone 2.2: DOCKING ONLY
    # plt.text(ipsae_d0dom_thresh + 0.05, 0.27, "DOCKING ONLY\nGreat fit,\nbut overall binding energy\nmay be weak/unstable", 
    #          fontsize=9, color='orange', fontweight='bold',
    #          bbox=dict(facecolor='white', alpha=0.9, edgecolor='orange'))
    
    # Zone 3: MISFIT 
    plt.text(0.15, 0.62, "MISFIT\nWrong pocket.", 
             fontsize=12, color='blue', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='blue'))
    # Zone 4: FAILURE
    plt.text(0.15, 0.3, "FAILURE\nPoor binding affinity.", 
             fontsize=12, color='red', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='red'))
    
    plt.xlabel('ipSAE_d0dom (Binding Confidence)', fontsize=12)
    plt.ylabel('Complex Stability (iPTM)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()
    plt.close()

    # --- Second Plot: Mean Peptide chai1 pLDDT vs ipSAE_d0dom (Colored by Complex_iPTM) ---
    output_path_2 = output_path.parent / f"{output_path.stem}_plddt_vs_ipsae_colored_by_iptm{output_path.suffix}"
    
    plt.figure(figsize=(12, 9))
    
    # 1. Setup Color Bar for iPTM (0.4 threshold)
    norm_iptm = mcolors.TwoSlopeNorm(vmin=0.2, vcenter=iptm_thresh, vmax=0.8) # Adjust range as needed
    cmap = 'jet'
    
    # 2. Scatter Plot
    if method_col in df.columns:
        for i, method in enumerate(methods):
            subset = df[df[method_col] == method]
            marker = CUSTOM_MARKERS[i % len(CUSTOM_MARKERS)]
            
            sc = plt.scatter(subset['ipSAE_d0dom'], subset['Mean_Peptide_pLDDT'], 
                             c=subset['Complex_iPTM'], 
                             cmap=cmap, norm=norm_iptm, alpha=0.6, s=60, 
                             edgecolor='black', linewidth=0.5,
                             marker=marker, label=method)
    else:
        sc = plt.scatter(df['ipSAE_d0dom'], df['Mean_Peptide_pLDDT'], 
                         c=df['Complex_iPTM'], 
                         cmap=cmap, norm=norm_iptm, alpha=0.6, s=40, 
                         edgecolor='grey', linewidth=0.3)

    # 3. Add Color Bar
    cbar = plt.colorbar(sc)
    cbar.set_label(f'Complex Stability (iPTM)', fontsize=12)
    cbar.ax.axhline(iptm_thresh, color='black', lw=2)


    # 4. Legend
    if method_col in df.columns:
        plt.legend(handles=legend_elements, title="Method", fontsize=10, 
                   loc='upper left', frameon=True, fancybox=True, framealpha=0.8)

    # 5. Threshold Lines
    plt.axvline(x=ipsae_d0dom_thresh, color='red', linestyle='--', alpha=0.6)
    plt.axhline(y=plddt_thresh, color='red', linestyle='--', alpha=0.6)

    # 6. Annotations (Recalculated for this view)
    # X=ipSAE, Y=pLDDT. Quadrants are defined by x=ipsae_thresh, y=plddt_thresh
    
    # Zone 1: SUCCESS (High Confidence, High Stability/pLDDT)
    plt.text(0.62, 0.76, "SUCCESS\nHigh confidence\nstable binder", 
             fontsize=12, fontweight='bold', color='darkgreen', 
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='green'))

    # Zone 2: DOCKING ONLY
    plt.text(0.60, 0.66, "DOCKING ONLY\nGreat fit,\nbut overall binding\nenergy may be\nweak/unstable", 
             fontsize=12, color='orange', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='orange'))
    
             
    # Zone 3: MISFIT (Low Confidence, High pLDDT)
    plt.text(0.17, 0.85, "MISFIT\nStable peptide,\nwrong pocket", 
             fontsize=12, color='blue', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='blue'))

    # Zone 4: FAILURE (Low Confidence, Low pLDDT)
    plt.text(0.22, 0.5, "FAILURE", 
             fontsize=12, color='red', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='red'))

    plt.xlabel('ipSAE_d0dom (Binding Confidence)', fontsize=12)
    plt.ylabel('Mean Peptide chai1 pLDDT', fontsize=12)
    plt.title(f"{title} (Colored by iPTM)", fontsize=14)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path_2, dpi=300)
    plt.show()
    plt.close()
    print(f"Saved second assessment plot to {output_path_2}")




def print_threshold_counts(df, group_col):
    """Prints number of designs with pLDDT >= 0.5, 0.6, 0.7, 0.8, 0.9 per group."""
    print(f"\n--- Threshold Counts for {group_col} ---")
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    
    if 'Mean_Peptide_pLDDT' not in df.columns:
        print("Error: Mean_Peptide_pLDDT column not found.")
        return

    # Filter out NaN values to ensure accurate counting
    valid_df = df.dropna(subset=['Mean_Peptide_pLDDT'])
    
    unique_categories = df[group_col].unique()
    for category in unique_categories:
        cat_df = valid_df[valid_df[group_col] == category]
        total_in_cat = len(cat_df)
        counts = []
        for t in thresholds:
            count = (cat_df['Mean_Peptide_pLDDT'] >= t).sum()
            percentage = (count / total_in_cat * 100) if total_in_cat > 0 else 0
            counts.append(f">={int(t*100)}: {count} ({percentage:.1f}%)")
        print(f"{category} (Total: {total_in_cat}): " + ", ".join(counts))

def classify_row(row, ipsae_thresh, iptm_thresh, plddt_thresh):
    """Classifies a row into one of 8 categories based on thresholds."""
    try:
        ipsae = float(row.get('ipSAE_d0dom', -1))
        
        # Use Complex_iPTM if available, otherwise iPTM
        if 'Complex_iPTM' in row:
            iptm = float(row['Complex_iPTM'])
        elif 'ipTM_af' in row:
            iptm = float(row['ipTM_af'])
        else:
            iptm = float(row.get('iPTM', -1))
        
        # Use Mean_Peptide_pLDDT if available (created in process_all_combined)
        # Fallback to Mean_pLDDT_A logic if not found (for legacy/single logic support)
        if 'Mean_Peptide_pLDDT' in row:
            plddt = float(row['Mean_Peptide_pLDDT'])
        else:
            plddt_col = f"Mean_pLDDT_{CHAIN_ID_A}"
            plddt = float(row.get(plddt_col, -1))
    except (ValueError, TypeError):
        return "ERROR"

    high_ipsae = ipsae >= ipsae_thresh
    high_iptm = iptm >= iptm_thresh
    high_plddt = plddt >= plddt_thresh
    
    if high_ipsae and high_iptm:
        return "SUCCESS" if high_plddt else "INDUCED FIT"
    elif high_ipsae and not high_iptm: 
        return "GEOMETRIC LEAD" if high_plddt else "DOCKING NOISE"
    elif not high_ipsae and high_iptm: 
        return "MISFIT" if high_plddt else "GLOBAL ARTIFACT"
    else: 
        return "STIFF FLOATER" if high_plddt else "FAILURE"

# --- CONFIGURATION ---

BATCH_CONFIG = []
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run1_plain/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run1_plain/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run2_hotspots/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run2_hotspots/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run3_CDRs/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run3_CDRs/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/chai/bindcraft_100_CDRs/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/chai/bindcraft_100_CDRs/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run1/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run1/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run2/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run2/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run3/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run3/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run4/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run4/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run3_plain/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run3_plain/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run1_hotspots/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run1_hotspots/plots"
#     },
#     {
#         "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run2_CDRs/chai_output.csv",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run2_CDRs/plots"
#     }
# ]

# GROUP_CONFIG = [
#     {
#         "group_name": "Boltzgen",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/combined_plots",
#         "datasets": [
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run1_plain_1000/chai_output.csv", "label": "No hotspots" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run2_hotspots_1000/chai_output.csv", "label": "Hotspots" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_boltzgen_snowflake/chai/boltzgen_run3_CDRs_1000/chai_output.csv", "label": "CDRs" },
#         ]
#     },
#     {
#         "group_name": "ProteinHunter",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/combined_plots",
#         "datasets": [
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run1/chai_output.csv", "label": "No hotspots, X=50" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run2/chai_output.csv", "label": "No hotspots, X=100" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run3/chai_output.csv", "label": "Hotspots, X=100" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_proteinhunter_snowflake/mBG17_AC/chai/proteinhunter_run4/chai_output.csv", "label": "CDRs, X=100" },
#         ]
#     },
#     {
#         "group_name": "BindCraft",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/chai/combined_plots",
#         "datasets": [
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/chai/bindcraft_100_plain/chai_output.csv", "label": "No hotspots" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/chai/bindcraft_100_hotspots/chai_output.csv", "label": "Hotspots" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_bindcraft_berg/chai/bindcraft_100_CDRs/chai_output.csv", "label": "CDRs" }
#         ]
#     },
#     {
#         "group_name": "RFD3+MPNN+RF3",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/combined_plots",
#         "datasets": [
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run3_plain/chai_output.csv", "label": "No hotspots" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run1_hotspots/chai_output.csv", "label": "Hotspots" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_rfd3_berg/chai/rfd3_mpnn_rf3_run2_CDRs/chai_output.csv", "label": "CDRs" }
#         ]
#     }
# ]

# GROUP_CONFIG = [
#     {
#         "group_name": "BB10 RFD3+MPNN+AF2",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/combined_plots",
#         "datasets": [
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-1/ipsae_output.csv", "label": "BB10-1" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-2/ipsae_output.csv", "label": "BB10-2" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-3/ipsae_output.csv", "label": "BB10-3" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-4/ipsae_output.csv", "label": "BB10-4" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/AF2_IPSAE/BB10-5/ipsae_output.csv", "label": "BB10-5" }
#         ]
#     },
#     {
#         "group_name": "BB10 Mutations",
#         "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/IPSAE/combined_plots",
#         "datasets": [
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/ipsae_10_10_output.csv", "label": "BB10f" },
#             { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/ipsae_10_10_output.csv", "label": "BB10f2" }
#         ]
#     }
# ]

GROUP_CONFIG = [
    {
        "group_name": "BBWT",
        "output_dir": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/IPSAE/combined_plots",
        "datasets": [
            { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/ipsae_10_10_output_191.csv", "label": "BBWT" },
            { "csv": "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/ipsae_10_10_output_192_16436.csv", "label": "BBWT2" }
        ]
    }
]


# Column suffixes in the CSV (Must match PDB Chain IDs, e.g. "A", "B")
CHAIN_ID_A = "A"
CHAIN_ID_B = "B"

# Labels for plotting
CHAIN_LABEL_A = "designed peptide" 
CHAIN_LABEL_B = "mBG17 scFv"

LOGO_CUTOFF = 0.7

# Labels for plotting
CHAIN_LABEL_A = "designed peptide" 
CHAIN_LABEL_B = "mBG17 scFv"

CUSTOM_MARKERS = ['s', 'o', 'P', '^', 'v', 'D', '*']

LOGO_CUTOFF = 0.7

# Default output directory for grand combined plots
GRAND_OUTPUT_DIR = Path("/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/combined_all_methods")

# Outlier Detection Threshold (Standard Deviations from Regression Line)
# Decrease to 1.5 or 1.0 to be "less strict" (pick more outliers)
# Increase to 2.5 or 3.0 to be "more strict" (pick fewer outliers)
OUTLIER_SIGMA_THRESHOLD = 2.5

# Top Percentile Threshold for CSV Export (0.75 = Top 25/75th Percentile)
# Set to 0.90 for Top 10%, 0.50 for Top 50%, etc.
TOP_PERCENTILE_THRESHOLD = 0.25
# ---------------------

def get_label(row):
    """Determine label based on chains and type."""
    t = row.get('Type', '')
    c1 = row.get('Chn1', '')
    c2 = row.get('Chn2', '')
    
    if t == 'max':
        return 'Max'
    elif t == 'asym':
        if c1 == CHAIN_ID_A and c2 == CHAIN_ID_B:
            return f'{CHAIN_ID_A}->{CHAIN_ID_B}'
        elif c1 == CHAIN_ID_B and c2 == CHAIN_ID_A:
            return f'{CHAIN_ID_B}->{CHAIN_ID_A}'
        else:
            return f'{c1}->{c2}'
    return 'Other'

def process_dataset(csv_path_str, output_dir_path):
    output_dir = Path(output_dir_path)
    csv_path = Path(csv_path_str)
    
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        
    print(f"\n--- Processing {csv_path} ---\nOutput: {output_dir}")

    if csv_path.exists():
        try:
            full_df = pd.read_csv(csv_path)
            full_df = normalize_plddt(full_df)
        except Exception as e:
            print(f"Error reading {csv_path}: {e}")
            return
    else:
            print(f"Warning: {csv_path} does not exist.")
            return

    print(f"Loaded {len(full_df)} rows.")
    
    # Filter for interesting Chain Pair if likely
    if 'Chn1' in full_df.columns and 'Chn2' in full_df.columns:
        # User defined chain ID A and B
        c1 = CHAIN_ID_A
        c2 = CHAIN_ID_B
        
        # Look for rows where (Chn1==c1 & Chn2==c2) OR (Chn1==c2 & Chn2==c1)
        mask = ((full_df['Chn1'] == c1) & (full_df['Chn2'] == c2)) | \
               ((full_df['Chn1'] == c2) & (full_df['Chn2'] == c1))
               
        filtered_df = full_df[mask].copy()
        
        if filtered_df.empty:
            print(f"Warning: No rows found for Chain {c1} vs Chain {c2}. Using all data.")
            filtered_df = full_df
        else:
            print(f"Filtered to {len(filtered_df)} rows for {c1}-{c2} interaction.")
    else:
        filtered_df = full_df

    # Add Label Column depending on availability of Type/Chn1/Chn2
    if {'Type', 'Chn1', 'Chn2'}.issubset(filtered_df.columns):
        filtered_df['PlotLabel'] = filtered_df.apply(get_label, axis=1)
        dataset_hue = 'PlotLabel'
        dataset_style = 'PlotLabel'
        print("Distinct labels found:", filtered_df['PlotLabel'].unique())
    else:
        print("Warning: Missing columns for labeling (Type, Chn1, Chn2). Plotting without differentiation.")
        dataset_hue = None
        dataset_style = None

    # Create subfolders
    dir_all = output_dir / "all_data"
    dir_ab = output_dir / "chain_A_to_B_only"
    
    for d in [dir_all, dir_ab]:
        if not d.exists():
            d.mkdir(parents=True)

    # Define plot configs: (output_dir, filter_func, title_suffix)
    plot_configs = [
        (dir_all, lambda df: df, " (All Data)"),
        (dir_ab, lambda df: df[df['PlotLabel'] == f'{CHAIN_ID_A}->{CHAIN_ID_B}'], " (A->B Only)")
    ]

    for out_dir, filter_func, suffix in plot_configs:
        print(f"Generating plots in {out_dir}...")
        current_df = filter_func(filtered_df)
        
        if current_df.empty:
            print(f"No data for {out_dir.name}. Skipping.")
            continue
            
        # Determine hue/style
        if 'PlotLabel' in current_df.columns and list(out_dir.glob("*all_data*")): 
             # Only use hue for "all data" or if multiple labels exist
             if len(current_df['PlotLabel'].unique()) > 1:
                 hue, style = 'PlotLabel', 'PlotLabel'
             else:
                 hue, style = None, None
        else:
             # Logic simplifies: use hue if column exists and we are not strictly filtering to one type
             # Actually, simpler: always try to use hue if column exists, seaborn handles single category fine.
             hue = 'PlotLabel' if 'PlotLabel' in current_df.columns else None
             style = 'PlotLabel' if 'PlotLabel' in current_df.columns else None

        # 1. Chain A pLDDT vs ipSAE
        plddt_col = f"Mean_pLDDT_{CHAIN_ID_A}"
        if plddt_col in current_df.columns and "ipSAE" in current_df.columns:
            plot_scatter(current_df, plddt_col, "ipSAE", out_dir / "plddt_vs_ipsae.png", 
                        title=f"{CHAIN_LABEL_A} pLDDT vs ipSAE{suffix}", hue=hue, style=style)
            
        # 2. ipTM vs ipSAE_d0dom
        if "iPTM" in current_df.columns and "ipSAE_d0dom" in current_df.columns:
            plot_scatter(current_df, "iPTM", "ipSAE_d0dom", out_dir / "iptm_vs_ipsae_d0dom.png", 
                        hue=hue, style=style, title=f"iPTM vs ipSAE_d0dom{suffix}")

        # 3. Chain A pLDDT vs ipTM
        if plddt_col in current_df.columns and "iPTM" in current_df.columns:
            plot_scatter(current_df, plddt_col, "iPTM", out_dir / "plddt_vs_iptm.png",
                        title=f"{CHAIN_LABEL_A} pLDDT vs iPTM{suffix}", hue=hue, style=style)

        # 4. Chai Aggregate Score vs ipSAE_d0dom
        if "AggregateScore" in current_df.columns and "ipSAE_d0dom" in current_df.columns:
            plot_scatter(current_df, "AggregateScore", "ipSAE_d0dom", out_dir / "agg_score_vs_ipsae_d0dom.png",
                        hue=hue, style=style, title=f"Aggregate Score vs ipSAE_d0dom{suffix}")

        # 5. Chain A pLDDT vs ipSAE_d0dom
        if plddt_col in current_df.columns and "ipSAE_d0dom" in current_df.columns:
            plot_scatter(current_df, plddt_col, "ipSAE_d0dom", out_dir / "plddt_vs_ipsae_d0dom.png",
                        title=f"{CHAIN_LABEL_A} pLDDT vs ipSAE_d0dom{suffix}", hue=hue, style=style)

        # 6. ipSAE vs ipSAE_d0dom
        if "ipSAE" in current_df.columns and "ipSAE_d0dom" in current_df.columns:
            plot_scatter(current_df, "ipSAE", "ipSAE_d0dom", out_dir / "ipsae_vs_ipsae_d0dom.png",
                        hue=hue, style=style, title=f"ipSAE vs ipSAE_d0dom{suffix}")

        # 7. ipSAE vs ipSAE_d0chn
        if "ipSAE" in current_df.columns and "ipSAE_d0chn" in current_df.columns:
            plot_scatter(current_df, "ipSAE", "ipSAE_d0chn", out_dir / "ipsae_vs_ipsae_d0chn.png",
                        hue=hue, style=style, title=f"ipSAE vs ipSAE_d0chn{suffix}")
    
    # Sequence Logo (Calculated once using Max rows from filtered_df, saved to root output dir or both?)
    # User likely wants logo based on best available data. A->B vs Max shouldn't change sequence choice much if consistent.
    # Let's save logo to both if applicable, or just root.
    # User request was specifically about "plots". Logo is a plot.
    
    # Use 'Max' rows for standard logo generation
    logo_df = filtered_df
    if 'Type' in filtered_df.columns:
            max_rows = filtered_df[filtered_df['Type'] == 'max']
            if not max_rows.empty:
                logo_df = max_rows
    
    seq_col = f"Sequence_{CHAIN_ID_A}"
    if seq_col in logo_df.columns and "ipSAE" in logo_df.columns:
        high_score_df = logo_df[logo_df["ipSAE"] > LOGO_CUTOFF]
        print(f"Found {len(high_score_df)} unique model sequences with ipSAE (max) > {LOGO_CUTOFF}")
        
        if not high_score_df.empty:
            sequences = high_score_df[seq_col].tolist()
            # Save to both folders for convenience
            for d in [dir_all, dir_ab]:
                plot_logo(sequences, d / "sequence_logo.png", 
                        title=f"Sequence Logo ({CHAIN_LABEL_A}, ipSAE_max > {LOGO_CUTOFF})")
    else:
        print(f"Skipping logo: columns {seq_col} or ipSAE missing.")

def process_group(group_config):
    group_name = group_config.get("group_name", "Group")
    output_dir = Path(group_config["output_dir"])
    datasets = group_config["datasets"]

    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        
    print(f"\n--- Processing Group: {group_name} ---\nOutput: {output_dir}")
    
    combined_dfs = []
    
    for ds in datasets:
        csv_path = Path(ds["csv"])
        label = ds["label"]
        
        if not csv_path.exists():
            print(f"Warning: {csv_path} does not exist. Skipping.")
            continue
            
        try:
            df = pd.read_csv(csv_path)
            df = normalize_plddt(df)
            # Add label column
            df['Dataset'] = label
            combined_dfs.append(df)
        except Exception as e:
            print(f"Error reading {csv_path}: {e}")
            
    if not combined_dfs:
        print("No valid data for this group.")
        return

    full_df = pd.concat(combined_dfs, ignore_index=True)
    print(f"Loaded {len(full_df)} total rows from {len(combined_dfs)} datasets.")

    # Apply Label logic to identify A->B rows
    if 'Chn1' in full_df.columns and 'Chn2' in full_df.columns and 'Type' in full_df.columns:
        full_df['PlotLabel'] = full_df.apply(get_label, axis=1)
    else:
        print("Missing columns for PlotLabel logic.")
        return


    # Filter for A->B rows (Default) or B->A (BindCraft/BB10 Mutations)
    is_special_method = any(m in group_name for m in ["BindCraft", "BB10 RFD3+MPNN+AF2", "BB10 Mutations", "BBWT"])
    
    if is_special_method:
        target_label = f'{CHAIN_ID_B}->{CHAIN_ID_A}'
        plddt_col = f"Mean_pLDDT_{CHAIN_ID_B}"
    if is_special_method:
        target_label = f'{CHAIN_ID_B}->{CHAIN_ID_A}'
        plddt_col = f"Mean_pLDDT_{CHAIN_ID_B}"
        print(f"Group '{group_name}' identified as special. Filtering for {target_label} and using {plddt_col}.")
    else:
        target_label = f'{CHAIN_ID_A}->{CHAIN_ID_B}'
        plddt_col = f"Mean_pLDDT_{CHAIN_ID_A}"
        
    ab_df = full_df[full_df['PlotLabel'] == target_label].copy()
    
    if ab_df.empty:
        print(f"No {target_label} data found in group.")
        return
        
    print(f"Filtered to {len(ab_df)} rows for {target_label} interaction.")

    # Standardize output columns for plotting
    ab_df['Mean_Peptide_pLDDT'] = ab_df[plddt_col]
    
    # Robustly Construct Complex_iPTM from ipTM_af and iPTM
    # Handle mixed datasets within the group
    pct_col_group = 'ipTM_af' if 'ipTM_af' in ab_df.columns else None
    
    
    if pct_col_group and 'iPTM' in ab_df.columns:
        # Robustly combine: replace 0s in ipTM_af with NaN so iPTM can fill them
        # This handles cases where ipTM_af exists but is 0 for some rows (e.g. from mixed sources)
        ab_df['Complex_iPTM'] = ab_df['ipTM_af'].replace(0, np.nan).combine_first(ab_df['iPTM'])
    elif pct_col_group:
         ab_df['Complex_iPTM'] = ab_df[pct_col_group]
    elif 'iPTM' in ab_df.columns:
         ab_df['Complex_iPTM'] = ab_df['iPTM']
    else:
         # Should not happen if data is valid, but good fallback
         ab_df['Complex_iPTM'] = np.nan

    # Plot Scatter plots comparing Datasets (hue='Dataset')
    
    # 1. pLDDT vs ipSAE
    if "Mean_Peptide_pLDDT" in ab_df.columns and "ipSAE" in ab_df.columns:
        plot_scatter(ab_df, "Mean_Peptide_pLDDT", "ipSAE", output_dir / "plddt_vs_ipsae_comparison.png", 
                     title=f"Mean Peptide chai1 pLDDT vs ipSAE ({group_name})", hue="Dataset")

    # 2. iPTM vs ipSAE
    if "Complex_iPTM" in ab_df.columns and "ipSAE" in ab_df.columns:
        plot_scatter(ab_df, "Complex_iPTM", "ipSAE", output_dir / "iptm_vs_ipsae_comparison.png",
                     title=f"Complex Stability (iPTM) vs ipSAE ({group_name})", hue="Dataset")

    # 5. pLDDT vs ipSAE_d0dom
    if "Mean_Peptide_pLDDT" in ab_df.columns and "ipSAE_d0dom" in ab_df.columns:
        plot_scatter(ab_df, "Mean_Peptide_pLDDT", "ipSAE_d0dom", output_dir / "plddt_vs_ipsae_d0dom_comparison.png",
                     title=f"Mean Peptide chai1 pLDDT vs ipSAE_d0dom ({group_name})", hue="Dataset")
    
    # Print threshold counts for the group
    print_threshold_counts(ab_df, "Dataset")

    # 6. ipSAE vs ipSAE_d0dom
    if "ipSAE" in ab_df.columns and "ipSAE_d0dom" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE", "ipSAE_d0dom", output_dir / "ipsae_vs_ipsae_d0dom_comparison.png",
                     title=f"ipSAE vs ipSAE_d0dom ({group_name})", hue="Dataset")

    # 7. ipSAE vs ipSAE_d0chn
    if "ipSAE" in ab_df.columns and "ipSAE_d0chn" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE", "ipSAE_d0chn", output_dir / "ipsae_vs_ipsae_d0chn_comparison.png",
                     title=f"ipSAE vs ipSAE_d0chn ({group_name})", hue="Dataset")

def process_all_combined():
    """Combines ALL groups into one giant plot."""
    if not GROUP_CONFIG:
        return

    output_dir = GRAND_OUTPUT_DIR
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        
    print(f"\n--- Processing GRAND COMBINED Plot ---\nOutput: {output_dir}")
    
    combined_dfs = []
    
    for g_config in GROUP_CONFIG:
        group_name = g_config.get("group_name", "Group")
        datasets = g_config["datasets"]
        
        for ds in datasets:
            csv_path = Path(ds["csv"])
            label = ds["label"]
            
            if not csv_path.exists():
                continue
                
            try:
                df = pd.read_csv(csv_path)
                df = normalize_plddt(df)
                df['Dataset'] = label
                df['Method'] = group_name  # This will be the style (Shape)
                combined_dfs.append(df)
            except Exception as e:
                print(f"Error reading {csv_path}: {e}")
                
    if not combined_dfs:
        print("No valid data for grand combined plot.")
        return

    full_df = pd.concat(combined_dfs, ignore_index=True)
    # Shuffle the data so that large datasets don't completely hide smaller ones underneath
    full_df = full_df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Loaded {len(full_df)} total rows from all groups.")

    # Apply Label logic
    if 'Chn1' in full_df.columns and 'Chn2' in full_df.columns and 'Type' in full_df.columns:
        full_df['PlotLabel'] = full_df.apply(get_label, axis=1)
    else:
        print("Missing columns for PlotLabel logic.")
        return

    # Filter for appropriate interaction direction based on Method
    # Default: A->B. BindCraft & BB10 Mutations & BBWT: B->A.
    target_label_default = f'{CHAIN_ID_A}->{CHAIN_ID_B}'
    target_label_special = f'{CHAIN_ID_B}->{CHAIN_ID_A}'
    
    # We need to keep rows where (Method == Special AND Label == B->A) OR (Method != Special AND Label == A->B)
    special_methods = ["BindCraft", "BB10 RFD3+MPNN+AF2", "BB10 Mutations", "BBWT"]
    special_pattern = '|'.join(re.escape(m) for m in special_methods)
    special_mask = full_df['Method'].str.contains(special_pattern, case=False, na=False)
    
    mask = (
        (special_mask & (full_df['PlotLabel'] == target_label_special)) |
        (~special_mask & (full_df['PlotLabel'] == target_label_default))
    )
    
    ab_df = full_df[mask].copy()
    
    if ab_df.empty:
        print(f"No valid interaction data found (A->B or Special B->A).")
        return
        
    print(f"Filtered to {len(ab_df)} rows for analysis (Special Methods: B->A, Others: A->B).")

    # Dynamic pLDDT Column Creation
    # BindCraft (B->A) -> Use Mean_pLDDT_B
    # Others (A->B) -> Use Mean_pLDDT_A
    import numpy as np
    
    # Ensure columns exist (fill with NaN if missing to avoid errors, though they should be there)
    col_a = f"Mean_pLDDT_{CHAIN_ID_A}"
    col_b = f"Mean_pLDDT_{CHAIN_ID_B}"
    
    if col_a not in ab_df.columns: ab_df[col_a] = np.nan
    if col_b not in ab_df.columns: ab_df[col_b] = np.nan

    # Logic: If interaction is B->A, use B-chain pLDDT, else A-chain.
    # This ensures consistency for all special methods (BindCraft, BB10 RFD3+MPNN+AF2, BB10 Mutations, BBWT).
    ab_df['Mean_Peptide_pLDDT'] = np.where(
        ab_df['PlotLabel'] == target_label_special,
        ab_df[col_b],
        ab_df[col_a]
    )
    
    # Handle ipTM selection logic
    # Prioritize ipTM_af if available in the dataframe (for mixed datasets, use combine_first or similar logic if needed)
    # Since we concatenated, we might have both columns with NaNs where they don't apply.
    pct_col = 'ipTM_af' if 'ipTM_af' in ab_df.columns else None
    
    if pct_col and 'iPTM' in ab_df.columns:
        # Robustly combine: replace 0s in ipTM_af with NaN so iPTM can fill them
        ab_df['Complex_iPTM'] = ab_df['ipTM_af'].replace(0, np.nan).combine_first(ab_df['iPTM'])
    elif pct_col:
         ab_df['Complex_iPTM'] = ab_df[pct_col]
    elif 'iPTM' in ab_df.columns:
         ab_df['Complex_iPTM'] = ab_df['iPTM']
    else:
         ab_df['Complex_iPTM'] = np.nan

    # Plot Scatter with Hue=Method (Group Name), Style=Method (Group Name)
    # User requested: "different shape with different colors for different method"
    # "same shape and same color for the different csv within the same method"
    # Also requested to change x/+ to triangle.
    hue_col = "Method"
    style_col = "Method"
    
    # Define preferred markers (Circle, Square, Triangle Up, Diamond, Triangle Down, Pentagon, Star)

    # 1. ipSAE_d0dom vs pLDDT
    if "ipSAE_d0dom" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE_d0dom", "Mean_Peptide_pLDDT", output_dir / "ipsae_d0dom_vs_plddt_grand.png", 
                     title=f"ipSAE_d0dom vs Mean Peptide chai1 pLDDT (All Methods)", hue=hue_col, style=style_col, markers=CUSTOM_MARKERS)

    # --- Add Normalized 'Sequence' Column ---
    def get_sequence(row):
        method = row.get('Method', '')
        # Special methods use Sequence_B (B->A), others use Sequence_A (A->B)
        if any(m in method for m in ["BindCraft", "BB10 RFD3+MPNN+AF2", "BB10 Mutations", "BBWT"]):
             return row.get('Sequence_B', '')
        return row.get('Sequence_A', '')
    
    ab_df['Sequence'] = ab_df.apply(get_sequence, axis=1)
    # ----------------------------------------

    # 2. ipSAE_d0dom vs iPTM
    if "ipSAE_d0dom" in ab_df.columns and "Complex_iPTM" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE_d0dom", "Complex_iPTM", output_dir / "iptm_vs_ipsae_d0dom_grand.png",
                     title=f"ipSAE_d0dom vs Complex Stability (iPTM) (All Methods)", hue=hue_col, style=style_col, markers=CUSTOM_MARKERS)

    # 1. ipSAE vs pLDDT
    if "ipSAE" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE", "Mean_Peptide_pLDDT", output_dir / "ipsae_vs_plddt_grand.png", 
                     title=f"ipSAE vs Mean Peptide chai1 pLDDT (All Methods)", hue=hue_col, style=style_col, markers=CUSTOM_MARKERS)

    # 2. ipSAE vs iPTM
    if "ipSAE" in ab_df.columns and "Complex_iPTM" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE", "Complex_iPTM", output_dir / "iptm_vs_ipsae_grand.png",
                     title=f"ipSAE vs Complex Stability (iPTM) (All Methods)", hue=hue_col, style=style_col, markers=CUSTOM_MARKERS)
    

    # 3. ipSAE_d0dom vs ipSAE
    if "ipSAE_d0dom" in ab_df.columns and "ipSAE" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE_d0dom", "ipSAE", output_dir / "ipsae_d0dom_vs_ipsae_grand.png",
                     title=f"ipSAE_d0dom vs ipSAE (All Methods)", hue=hue_col, style=style_col, markers=CUSTOM_MARKERS)

    # 4. ipSAE_d0dom vs ipSAE_d0chn
    if "ipSAE_d0dom" in ab_df.columns and "ipSAE_d0chn" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE_d0dom", "ipSAE_d0chn", output_dir / "ipsae_d0dom_vs_ipsae_d0chn_grand.png",
                     title=f"ipSAE_d0dom vs ipSAE_d0chn (All Methods)", hue=hue_col, style=style_col, markers=CUSTOM_MARKERS)

    # 5. ipSAE vs ipSAE_d0chn
    if "ipSAE" in ab_df.columns and "ipSAE_d0chn" in ab_df.columns:
        plot_scatter(ab_df, "ipSAE", "ipSAE_d0chn", output_dir / "ipsae_vs_ipsae_d0chn_grand.png",
                     title=f"ipSAE vs ipSAE_d0chn (All Methods)", hue=hue_col, style=style_col, markers=CUSTOM_MARKERS)
    
    ipsae_d0dom_thresh = 0.5
    iptm_thresh = 0.4
    plddt_thresh = 0.75

    # 0. Apply Classification and Save CSV
    print("Classifying aggregated data...")
    # Update classify_row to use the new column logic (pass it directly or update function to read it)
    # We will update classify_row signature below or just inline the logic here as the function is simple.
    # Actually, simplest is to pass the pLDDT value explicitly if we modify classify_row, 
    # OR we just rely on `Mean_Peptide_pLDDT` being in the row and update `classify_row` to look for it.
    
    ab_df['Classification'] = ab_df.apply(lambda row: classify_row(row, ipsae_d0dom_thresh, iptm_thresh, plddt_thresh), axis=1)
    
    # Map Classification to Rank (1-8)
    rank_map = {
        "SUCCESS": 1,
        "INDUCED FIT": 2,
        "GEOMETRIC LEAD": 3,
        "DOCKING NOISE": 4,
        "MISFIT": 5,
        "GLOBAL ARTIFACT": 6,
        "STIFF FLOATER": 7,
        "FAILURE": 8
    }
    ab_df['Rank'] = ab_df['Classification'].map(rank_map)

    csv_output_path = GRAND_OUTPUT_DIR / "combined_binder_assessment_classified.csv"
    try:
        ab_df.to_csv(csv_output_path, index=False)
        print(f"Saved classified aggregated data to {csv_output_path}")
    except Exception as e:
        print(f"Error saving classified CSV: {e}")

    # 1. iPTM vs ipSAE_d0dom (Thresholds: x=0.5, y=0.4)
    plot_threshold_scatter(ab_df, "ipSAE_d0dom", "Complex_iPTM", 
                        GRAND_OUTPUT_DIR / "iptm_vs_ipsae_d0dom_quadrants.png", 
                        ipsae_d0dom_thresh, iptm_thresh, "Complex Stability (iPTM) vs ipSAE_d0dom Quadrant Analysis")

    # Outlier Plot 1
    outliers_1 = plot_outliers(ab_df, "ipSAE_d0dom", "Complex_iPTM", 
                               GRAND_OUTPUT_DIR / "iptm_vs_ipsae_d0dom_outliers.png",
                               "Outliers: iPTM vs ipSAE_d0dom", hue_col="Method", style_col="Method",
                               sigma_threshold=OUTLIER_SIGMA_THRESHOLD)
    if not outliers_1.empty:
        outliers_1['Source_Plot'] = 'iPTM vs ipSAE_d0dom'

    # 2. Mean Peptide chai1 pLDDT vs ipSAE_d0dom (Thresholds: x=0.5, y=0.75)
    plot_threshold_scatter(ab_df, "ipSAE_d0dom", "Mean_Peptide_pLDDT", 
                        GRAND_OUTPUT_DIR / "plddt_vs_ipsae_d0dom_quadrants.png", 
                        ipsae_d0dom_thresh, plddt_thresh, "Mean Peptide chai1 pLDDT vs ipSAE_d0dom Quadrant Analysis")
    
    # Outlier Plot 2
    outliers_2 = plot_outliers(ab_df, "ipSAE_d0dom", "Mean_Peptide_pLDDT",
                               GRAND_OUTPUT_DIR / "plddt_vs_ipsae_d0dom_outliers.png",
                               "Outliers: pLDDT vs ipSAE_d0dom", hue_col="Method", style_col="Method",
                               sigma_threshold=OUTLIER_SIGMA_THRESHOLD)
    if not outliers_2.empty:
        outliers_2['Source_Plot'] = 'pLDDT vs ipSAE_d0dom'
    
    # Save Combined Outliers CSV
    all_outliers = pd.concat([outliers_1, outliers_2]).drop_duplicates().reset_index(drop=True)
    outlier_csv_path = GRAND_OUTPUT_DIR / "combined_outliers.csv"
    try:
        all_outliers.to_csv(outlier_csv_path, index=False)
        print(f"Saved {len(all_outliers)} unique outlier rows to {outlier_csv_path}")
    except Exception as e:
        print(f"Error saving outlier CSV: {e}")

    # Print threshold counts for grand combined
    print_threshold_counts(ab_df, "Method")

    # Example Execution
    plot_final_binder_assessment(ab_df, GRAND_OUTPUT_DIR / "final_binder_classification.png",
                                 ipsae_d0dom_thresh, iptm_thresh, plddt_thresh,
                                 "Binder Assessment: Stability vs Confidence")
def generate_top_percentile_csv():
    """
    Generates a CSV containing entries in the top 25% (>= 75th percentile) 
    of pLDDT for EACH dataset (Category) within EACH method.
    """
    if not GROUP_CONFIG:
        return

    print("\n--- Generating Top 75th Percentile CSV ---")
    output_dir = GRAND_OUTPUT_DIR
    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    all_top_entries = []

    for g_config in GROUP_CONFIG:
        group_name = g_config.get("group_name", "Group")
        datasets = g_config["datasets"]
        
        # Determine column names based on group type
        is_special_method = any(m in group_name for m in ["BindCraft", "BB10 RFD3+MPNN+AF2", "BB10 Mutations", "BBWT"])
        
        if is_special_method:
            target_label = f'{CHAIN_ID_B}->{CHAIN_ID_A}'
            plddt_col_name = f"Mean_pLDDT_{CHAIN_ID_B}"
            seq_col_name = "Sequence_B"
        else:
            target_label = f'{CHAIN_ID_A}->{CHAIN_ID_B}'
            plddt_col_name = f"Mean_pLDDT_{CHAIN_ID_A}"
            seq_col_name = "Sequence_A"

        for ds in datasets:
            csv_path = Path(ds["csv"])
            label = ds["label"]
            
            if not csv_path.exists():
                continue
                
            try:
                df = pd.read_csv(csv_path)
                df = normalize_plddt(df)
                
                # Apply Label logic to identify correct interaction rows
                if 'Chn1' in df.columns and 'Chn2' in df.columns and 'Type' in df.columns:
                    df['PlotLabel'] = df.apply(get_label, axis=1)
                    # Filter for target label
                    df = df[df['PlotLabel'] == target_label].copy()
                
                if df.empty:
                    print(f"Skipping {label}: No matching interaction data ({target_label})")
                    continue
                
                # Check for pLDDT column
                if plddt_col_name not in df.columns:
                    print(f"Skipping {label}: Column {plddt_col_name} not found.")
                    continue
                
                # Normalize just in case (already called, but ensure data is float)
                scores = pd.to_numeric(df[plddt_col_name], errors='coerce').dropna()
                
                if scores.empty:
                    print(f"Skipping {label}: No valid scores in {plddt_col_name}.")
                    continue
                    
                # Calculate Percentile (Top X% boundary)
                # TOP_PERCENTILE_THRESHOLD is defined in config section (default 0.75)
                threshold = scores.quantile(TOP_PERCENTILE_THRESHOLD)
                
                # Filter rows
                top_df = df[df[plddt_col_name] >= threshold].copy()
                
                # Assign Normalized 'Sequence' Column
                if seq_col_name in top_df.columns:
                     top_df['Sequence'] = top_df[seq_col_name]
                else:
                     top_df['Sequence'] = "" # Should not happen if data is correct
                
                # Add Metadata
                top_df['Method'] = group_name
                top_df['Dataset'] = label
                top_df['Percentile_Threshold_Used'] = threshold
                top_df['Logic'] = f">= {int(TOP_PERCENTILE_THRESHOLD*100)}th Percentile (Top {int((1-TOP_PERCENTILE_THRESHOLD)*100)}%)"
                
                print(f"Dataset: {label} | Threshold ({int(TOP_PERCENTILE_THRESHOLD*100)}th%): {threshold:.4f} | Selected: {len(top_df)}/{len(df)}")
                
                all_top_entries.append(top_df)
                
            except Exception as e:
                print(f"Error processing {label} for percentile csv: {e}")

    if all_top_entries:
        combined_top_df = pd.concat(all_top_entries, ignore_index=True)
        out_csv = output_dir / "combined_top_75th_percentile.csv"
        combined_top_df.to_csv(out_csv, index=False)
        print(f"Saved {len(combined_top_df)} top-tier entries to {out_csv}")
    else:
        print("No entries gathered for top percentile CSV.")

def main():
    # Process individual batches
    if BATCH_CONFIG:
        print("Processing individual batches...")
        for config in BATCH_CONFIG:
            process_dataset(config["csv"], config["output_dir"])

    # Process groups
    if GROUP_CONFIG:
        print("\nProcessing groups...")
        for g_config in GROUP_CONFIG:
            process_group(g_config)
            
        # Process Grand Combined
        process_all_combined()
        
        # Generate Top Percentile CSV
        generate_top_percentile_csv()

if __name__ == "__main__":
    main()
#%%