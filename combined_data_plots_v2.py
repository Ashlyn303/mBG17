#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

# Set up plotting parameters
size = 25
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
mpl.rcParams['figure.figsize'] = 12, 5  # Increased width to accommodate two subplots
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

def grey_cmap():
    """Create a very light grey to black colormap"""
    from matplotlib.colors import LinearSegmentedColormap
    
    # Much lighter starting point
    colors = ['#F8F8F8', '#F0F0F0', '#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#404040', '#000000']
    #          97% bright  94% bright  (your current starting point becomes the 3rd color)
    
    custom_cmap = LinearSegmentedColormap.from_list("very_light_grey_to_black", colors, N=1000)
    return custom_cmap

# ======= USER CONFIGURATION SECTION =======
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet'  # Set to None to use same directory as input file
PLDDT_COLUMN = 'pLDDT'
# Analysis settings
THRESHOLD = 75  # pLDDT threshold for percentage calculation
SAVE_CSV = True  # Whether to save statistics as CSV
DISPLAY_PLOT = True  # Whether to display the plot window

# Plot settings
PLOT_WIDTH = 10  # Width of plot in inches
PLOT_HEIGHT = 6  # Height of plot in inches
PLOT_DPI = 300  # Resolution of saved plot
CUSTOM_TITLE = None  # Set to a string for custom plot title, or None for default

# Additional settings
# Set custom output prefix or None to use input filename
OUTPUT_PREFIX = None  # Example: 'my_analysis_'

# ======= END OF USER CONFIGURATION =======

def analyze_plddt(csv_file, plddt_column=PLDDT_COLUMN, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                  threshold=THRESHOLD, plot_width=PLOT_WIDTH, plot_height=PLOT_HEIGHT, 
                  dpi=PLOT_DPI, save_csv=SAVE_CSV, custom_title=CUSTOM_TITLE, filter_positive_dG=True):
    """
    Analyze pLDDT values from a CSV file with configurable options
    
    Parameters:
    csv_file (str): Path to the CSV file
    plddt_column (str): Name of the pLDDT column in the CSV
    output_dir (str): Directory to save outputs (default: same as input file)
    output_prefix (str): Prefix for output files (default: input filename without extension)
    threshold (float): Threshold value for pLDDT calculations
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    save_csv (bool): Whether to save analysis results as CSV
    custom_title (str): Custom title for the plot
    
    Returns:
    tuple: (dictionary of statistics, DataFrame with the data)
    """
    print(f"Processing file: {csv_file}")
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        print(f"Successfully read CSV with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return None, None
    
    # Check if pLDDT column exists
    if plddt_column not in df.columns:
        print(f"Column '{plddt_column}' not found in the CSV file.")
        print(f"Available columns: {', '.join(df.columns)}")
        return None, None
    
    # In analyze_plddt(), add before analysis:
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        print(f"dG filtering applied: {original_count} → {len(df)} data points")
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Calculate percentage of pLDDT values over threshold
    values_over_threshold = df[df[plddt_column] >= threshold][plddt_column].count()
    total_values = df[plddt_column].count()
    percentage_over_threshold = (values_over_threshold / total_values) * 100 if total_values > 0 else 0
    
    # Create distribution plot
    plt.figure(figsize=(plot_width, plot_height))
    
    # Create a histogram with KDE
    ax = sns.histplot(df[plddt_column].dropna(), kde=True, color='dodgerblue', label=f'pLDDT Distribution')
    
    # Add a vertical line at pLDDT threshold
    plt.axvline(x=threshold, color='red', linestyle='--')
    
    # Add text annotation for percentage over threshold
    plt.text(0.53, 0.75, f'{percentage_over_threshold:.2f}% values ≥ {threshold}', 
             transform=plt.gca().transAxes, fontsize=25,
             bbox=dict(facecolor='white', alpha=0.8))
    
    # Customize the plot
    plot_title = custom_title if custom_title else f'Distribution of {plddt_column} Values'
    # plt.title(plot_title, fontsize=14)
    # plt.xlim(0,100)
    plt.xlabel(f'{plddt_column} Score', fontsize=25)
    plt.ylabel('Frequency', fontsize=25)
    
    ax.tick_params(
    direction='in',
    width=2.0,         
    length=6)
    
    plt.legend(loc='upper right')
    plt.grid(alpha=0.3)
    
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_plddt_distribution.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    plt.show()
    # Calculate statistics
    stats = {
        'Min': df[plddt_column].min(),
        'Max': df[plddt_column].max(),
        'Mean': df[plddt_column].mean(),
        'Median': df[plddt_column].median(),
        f'% over {threshold}': percentage_over_threshold
    }
    
    # Calculate percentage in different quality bands
    bands = [
        ('Very high', df[df[plddt_column] >= 90][plddt_column].count()),
        ('High', df[(df[plddt_column] >= 70) & (df[plddt_column] < 90)][plddt_column].count()),
        ('Medium', df[(df[plddt_column] >= 50) & (df[plddt_column] < 70)][plddt_column].count()),
        ('Low', df[df[plddt_column] < 50][plddt_column].count())
    ]
    
    for label, count in bands:
        stats[f'{label} confidence'] = (count / total_values) * 100 if total_values > 0 else 0
    
    # Save statistics to CSV if requested
    if save_csv:
        stats_df = pd.DataFrame([stats])
        stats_file = os.path.join(output_dir, f"{output_prefix}_plddt_stats.csv")
        stats_df.to_csv(stats_file, index=False)
        print(f"Statistics saved as {stats_file}")
    
    # Print statistics to console
    print_stats(stats, plddt_column)
    
    # Return the statistics and dataframe
    return stats, df

def print_stats(stats, column_name):
    """Print nicely formatted statistics"""
    print(f"\nSummary Statistics for {column_name}:")
    print(f"Min: {stats['Min']:.2f}")
    print(f"Max: {stats['Max']:.2f}")
    print(f"Mean: {stats['Mean']:.2f}")
    print(f"Median: {stats['Median']:.2f}")
    threshold_key = [k for k in stats.keys() if k.startswith('% over')][0]
    print(f"{threshold_key}: {stats[threshold_key]:.2f}%")
    
    print("\nQuality Distribution:")
    print(f"Very high confidence (pLDDT >= 90): {stats['Very high confidence']:.2f}%")
    print(f"High confidence (70 <= pLDDT < 90): {stats['High confidence']:.2f}%")
    print(f"Medium confidence (50 <= pLDDT < 70): {stats['Medium confidence']:.2f}%")
    print(f"Low confidence (pLDDT < 50): {stats['Low confidence']:.2f}%")

def create_xy_subplots(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                    plddt_column=PLDDT_COLUMN, threshold=THRESHOLD, 
                    plot_width=20, plot_height=8, dpi=PLOT_DPI,
                    overlay_image_path=None, image_alpha=0.3, 
                    image_extent=None, filter_positive_dG=True):
    """
    Create two subplots for each CSV file:
    1. First subplot: data points with pLDDT > threshold
    2. Second subplot: data points with pLDDT < threshold
    Both subplots will have the same size with a single colorbar on the right.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    threshold (float): Threshold value for pLDDT filtering (default: 75)
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    overlay_image_path (str): Path to svg image file to use as overlay on top of data (optional)
    image_alpha (float): Transparency level for overlay image (0.0-1.0, default: 0.3)
    image_extent (list): [left, right, bottom, top] coordinates for image placement
                        If None, uses current axis limits [-10, 30, -30, 10]
    
    Returns:
    None
    """
    print(f"Creating X-Y coordinate subplots for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    required_columns = [plddt_column, 'ave_x', 'ave_y', 'Name']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        return
    
    # In analyze_plddt(), add before analysis:
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        print(f"dG filtering applied: {original_count} → {len(df)} data points")
    
    # Load overlay image if provided
    overlay_img = None
    if overlay_image_path and os.path.exists(overlay_image_path):
        try:
            from PIL import Image
            overlay_img = Image.open(overlay_image_path)
            print(f"Loaded overlay image: {overlay_image_path}")
            print(f"Image size: {overlay_img.size}")
        except ImportError:
            print("PIL (Pillow) not available. Install with: pip install Pillow")
            print("Proceeding without overlay image.")
        except Exception as e:
            print(f"Error loading overlay image: {e}")
            print("Proceeding without overlay image.")
    elif overlay_image_path:
        print(f"Overlay image not found: {overlay_image_path}")
        print("Proceeding without overlay image.")
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Extract mBG17 references before filtering by pLDDT
    # Look for exact match to "mBG17" only, not names that contain mBG17
    ref_points = df[df['Name'] == 'mBG17'].copy()
    
    # Create a new dataframe without the reference points
    non_ref_df = df[df['Name'] != 'mBG17'].copy()
    
    # Filter data based on pLDDT threshold
    high_quality = non_ref_df[non_ref_df[plddt_column] >= threshold].copy()
    low_quality = non_ref_df[non_ref_df[plddt_column] < threshold].copy()
    
    print(f"Points with pLDDT >= {threshold}: {len(high_quality)}")
    print(f"Points with pLDDT < {threshold}: {len(low_quality)}")
    print(f"Reference points: {len(ref_points)}")
    
    # Create figure with two subplots and space for colorbar
    fig = plt.figure(figsize=(plot_width, plot_height))
    
    # Create a gridspec layout with two columns and a small space for colorbar
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05])
    
    # Create the two subplots
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cbar_ax = fig.add_subplot(gs[0, 2])
    
    # Set the same color scale (0-100) for both plots
    norm = mpl.colors.Normalize(vmin=0, vmax=100)
    
    # Create a ScalarMappable with the colormap for the colorbar
    sm = plt.cm.ScalarMappable(cmap='jet', norm=norm)
    sm.set_array([])
    
    # Set axis limits first (before adding background image)
    for ax in [ax1, ax2]:
        ax.set_xlim(-10, 30)
        ax.set_ylim(-30, 10)
    
    # Add overlay image to both subplots if available
    if overlay_img is not None:
        # Set default extent if not provided
        if image_extent is None:
            image_extent = [-10, 30, -30, 10]  # [left, right, bottom, top]
        
        print(f"Adding overlay image with extent: {image_extent}, alpha: {image_alpha}")
        
        # Add overlay image to both subplots
        for ax in [ax1, ax2]:
            ax.imshow(overlay_img, 
                     extent=image_extent,
                     alpha=image_alpha, 
                     aspect='auto',
                     zorder=15)  # Put image on top (highest z-order)
    
    # Plot 1: High quality (pLDDT > threshold)
    if not high_quality.empty:
        ax1.scatter(
            high_quality['ave_x'], 
            high_quality['ave_y'],
            c=high_quality[plddt_column], 
            cmap='jet',
            norm=norm,
            s=80,
            alpha=0.7,
            edgecolors='black',
            linewidths=0.5,
            zorder=5  # Ensure data points are above background
        )
    else:
        print(f"Warning: No high-quality points (pLDDT > {threshold}) found in {file_name}")
    
    # Plot 2: Low quality (pLDDT < threshold)
    if not low_quality.empty:
        ax2.scatter(
            low_quality['ave_x'], 
            low_quality['ave_y'],
            c=low_quality[plddt_column], 
            cmap='jet',
            norm=norm,
            s=80,
            alpha=0.7,
            edgecolors='black',
            linewidths=0.5,
            zorder=5  # Ensure data points are above background
        )
    else:
        print(f"Warning: No low-quality points (pLDDT <= {threshold}) found in {file_name}")
    
    # Add a single colorbar on the right
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(f'{plddt_column} Score')
    
    # Add reference points as magenta stars
    if not ref_points.empty:
        print(f"Adding {len(ref_points)} mBG17 reference points as magenta stars")
        # Add to first subplot (high quality)
        ax1.scatter(
            ref_points['ave_x'],
            ref_points['ave_y'],
            marker='*',
            s=600,  # Larger size for visibility
            color='magenta',
            edgecolors='black',
            linewidths=1.5,
            label='mBG17 Reference',
            zorder=10  # Ensure reference points are on top
        )
        
        # Add to second subplot (low quality)
        ax2.scatter(
            ref_points['ave_x'],
            ref_points['ave_y'],
            marker='*',
            s=600,  # Larger size for visibility
            color='magenta',
            edgecolors='black',
            linewidths=1.5,
            label='mBG17 Reference',
            zorder=10  # Ensure reference points are on top
        )
    else:
        print(f"No reference points with Name exactly equal to 'mBG17' found in {file_name}")
    
    # Set titles and labels
    ax1.set_title(f'pLDDT ≥ {threshold}')
    ax2.set_title(f'pLDDT < {threshold}')
    
    for ax in [ax1, ax2]:
        ax.set_xlabel('Ave. X Coordinates')
        ax.set_ylabel('Ave. Y Coordinates')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right')
        ax.tick_params(
            direction='in',
            width=2.0,         
            length=6)
    
    # Add the filename as a suptitle
    # plt.suptitle(f"File: {os.path.basename(csv_file)}", fontsize=14)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_xy_subplots.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Function to calculate WT recovery and create a plot comparing with pLDDT
def create_wt_recovery_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                            plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                            filter_positive_dG=True, wt_sequence="DDFSKQLQQS", sequence_column="sequence"):
    """
    Create a plot comparing pLDDT with WT recovery percentage.
    WT recovery is calculated by comparing each sequence to the reference WT sequence.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    wt_sequence (str): Reference wild-type sequence for recovery calculation
    sequence_column (str): Name of the column containing sequences in the CSV
    
    Returns:
    None
    """
    print(f"Creating pLDDT vs WT Recovery plot for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    required_columns = [plddt_column, sequence_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print("Please ensure your CSV contains both pLDDT and sequence columns.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
        
        # Add filter indication to output prefix
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Function to calculate WT recovery percentage for a single sequence
    def calculate_wt_recovery(seq, wt_seq):
        if pd.isna(seq) or len(seq) != len(wt_seq):
            return np.nan
        
        matches = sum(s1 == s2 for s1, s2 in zip(seq, wt_seq))
        return (matches / len(wt_seq)) * 100
    
    # Calculate WT recovery for each sequence
    print(f"Calculating WT recovery against reference: {wt_sequence}")
    df['wt_recovery'] = df[sequence_column].apply(lambda x: calculate_wt_recovery(x, wt_sequence))
    
    # Count valid sequences
    valid_seq_count = df['wt_recovery'].notna().sum()
    print(f"Found {valid_seq_count} valid sequences for WT recovery calculation")
    
    if valid_seq_count == 0:
        print("No valid sequences found for WT recovery calculation.")
        return
    
    # Print some statistics
    print(f"Mean WT recovery: {df['wt_recovery'].mean():.2f}%")
    print(f"Median WT recovery: {df['wt_recovery'].median():.2f}%")
    print(f"Min WT recovery: {df['wt_recovery'].min():.2f}%")
    print(f"Max WT recovery: {df['wt_recovery'].max():.2f}%")
    
    # Create a figure with a single plot
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    # colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    # colors = ['#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#606060', '#404040', '#202020', '#000000']
  
    from matplotlib.colors import LinearSegmentedColormap
    # custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    custom_cmap = grey_cmap()
    
    # Drop NaN values
    plot_data = df[[plddt_column, 'wt_recovery']].dropna()
    
    # Calculate correlation coefficient
    r = plot_data[plddt_column].corr(plot_data['wt_recovery'])
    
    # Create hexbin plot
    hexbin = ax.hexbin(
        plot_data[plddt_column], 
        plot_data['wt_recovery'],
        gridsize=12, 
        cmap=custom_cmap,
        bins='log',  # Logarithmic binning for better visualization
        mincnt=1
    )
    
    # Add correlation value in a box
    ax.text(
        0.95, 0.95, 
        f"r = {r:.2f}", 
        transform=ax.transAxes,
        horizontalalignment='right',
        verticalalignment='top',
        bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
        fontsize=25
    )
    
    # Add a best fit line (in white)
    if len(plot_data) > 1:  # Need at least 2 points for polyfit
        z = np.polyfit(plot_data[plddt_column], plot_data['wt_recovery'], 1)
        p = np.poly1d(z)
        x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    # Set labels
    ax.set_xlabel("AF2 pLDDT", fontsize=25)
    ax.set_ylabel("WT Recovery (%)", fontsize=25)
    
    # Set x-axis and y-axis limits
    ax.set_xlim(25, 100)
    ax.set_ylim(-5, 100)  # Recovery is a percentage
    
    # Add grid
    ax.grid(alpha=0.3)
    
    ax.tick_params(
    direction='in',
    width=2.0,         
    length=6)
    
    # Add a colorbar
    cbar = fig.colorbar(hexbin, ax=ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Add WT sequence reference
    fig.text(0.5, 0.02, f"WT Sequence: {wt_sequence}", ha='center', fontsize=25,
             bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'))
    
    # Set a tight layout
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    # Add the filename as a suptitle
    filter_text = " (dG_separated ≤ 0 only)" if filter_positive_dG else ""
    # plt.suptitle(f"pLDDT vs WT Recovery{filter_text}", fontsize=16)
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_wt_recovery.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)
    
    # Return the modified dataframe with wt_recovery column
    return df

# Function to create a plot comparing pLDDT with Property Matches percentage
def create_property_matches_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                               plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                               filter_positive_dG=True, property_column="Property_Matches"):
    """
    Create a plot comparing pLDDT with Property Matches percentage.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    property_column (str): Name of the column containing property matches in the CSV
    
    Returns:
    None
    """
    print(f"Creating pLDDT vs Property Matches plot for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    required_columns = [plddt_column, property_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print("Please ensure your CSV contains both pLDDT and Property_Matches columns.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
        
        # Add filter indication to output prefix
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Ensure property matches are converted to percentage format
    # In this case, Property_Matches are values from 0-10 that need to be converted to 0-100%
    property_values = df[property_column].dropna()
    
    # Convert from 0-10 scale to 0-100% scale
    print(f"Converting {property_column} from 0-10 scale to percentage (0-100%)")
    df[f'{property_column}_percent'] = df[property_column] * 10  # Multiply by 10 to convert from 0-10 to 0-100%
    plot_column = f'{property_column}_percent'
    
    print(f"Original {property_column} range: {property_values.min():.1f} to {property_values.max():.1f}")
    print(f"Converted percentage range: {df[plot_column].min():.1f}% to {df[plot_column].max():.1f}%")
    
    # Print some statistics
    print(f"Mean Property Matches: {df[plot_column].mean():.2f}%")
    print(f"Median Property Matches: {df[plot_column].median():.2f}%")
    print(f"Min Property Matches: {df[plot_column].min():.2f}%")
    print(f"Max Property Matches: {df[plot_column].max():.2f}%")
    
    # Create a figure with a single plot
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    # colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    # colors = ['#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#606060', '#404040', '#202020', '#000000']
  
    from matplotlib.colors import LinearSegmentedColormap
    # custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    custom_cmap = grey_cmap()
    
    # Drop NaN values
    plot_data = df[[plddt_column, plot_column]].dropna()
    
    # Calculate correlation coefficient
    r = plot_data[plddt_column].corr(plot_data[plot_column])
    
    # Create hexbin plot
    hexbin = ax.hexbin(
        plot_data[plddt_column], 
        plot_data[plot_column],
        gridsize=12, 
        cmap=custom_cmap,
        bins='log',  # Logarithmic binning for better visualization
        mincnt=1
    )
    
    # Add correlation value in a box
    ax.text(
        0.95, 0.95, 
        f"r = {r:.2f}", 
        transform=ax.transAxes,
        horizontalalignment='right',
        verticalalignment='top',
        bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
        fontsize=25
    )
    
    # Add a best fit line (in white)
    if len(plot_data) > 1:  # Need at least 2 points for polyfit
        z = np.polyfit(plot_data[plddt_column], plot_data[plot_column], 1)
        p = np.poly1d(z)
        x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    # Set labels
    ax.set_xlabel("AF2 pLDDT", fontsize=25)
    ax.set_ylabel("Property Matches (%)", fontsize=25)
    
    # Set x-axis limits
    ax.set_xlim(25, 100)
    ax.set_ylim(-5, 100)  # Property matches as percentage
    
    # Add grid
    ax.grid(alpha=0.3)
    
    ax.tick_params(
        direction='in',
        width=2.0,         
        length=6
    )
    
    # Add a colorbar
    cbar = fig.colorbar(hexbin, ax=ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Set a tight layout
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_property_matches.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Function to create a plot comparing pLDDT with Blosum62 scores
def create_blosum62_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                        plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                        filter_positive_dG=True, blosum62_column="Blosum62"):
    """
    Create a plot comparing pLDDT with Blosum62 scores.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    blosum62_column (str): Name of the column containing Blosum62 scores in the CSV
    
    Returns:
    None
    """
    print(f"Creating pLDDT vs Blosum62 Scores plot for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    required_columns = [plddt_column, blosum62_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print(f"Please ensure your CSV contains both {plddt_column} and {blosum62_column} columns.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
        
        # Add filter indication to output prefix
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Print some statistics about the Blosum62 scores
    blosum_values = df[blosum62_column].dropna()
    
    print(f"Blosum62 Statistics:")
    print(f"Mean Blosum62 Score: {blosum_values.mean():.2f}")
    print(f"Median Blosum62 Score: {blosum_values.median():.2f}")
    print(f"Min Blosum62 Score: {blosum_values.min():.2f}")
    print(f"Max Blosum62 Score: {blosum_values.max():.2f}")
    
    # Create a figure with a single plot
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    # colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    # colors = ['#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#606060', '#404040', '#202020', '#000000']
  
    from matplotlib.colors import LinearSegmentedColormap
    # custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    custom_cmap = grey_cmap()
    
    # Drop NaN values
    plot_data = df[[plddt_column, blosum62_column]].dropna()
    
    if len(plot_data) == 0:
        print(f"No valid data for Blosum62 vs pLDDT plot")
        return
    
    # Calculate correlation coefficient
    r = plot_data[plddt_column].corr(plot_data[blosum62_column])
    
    # Create hexbin plot
    hexbin = ax.hexbin(
        plot_data[plddt_column], 
        plot_data[blosum62_column],
        gridsize=12, 
        cmap=custom_cmap,
        bins='log',  # Logarithmic binning for better visualization
        mincnt=1
    )
    
    # Add correlation value in a box
    ax.text(
        0.95, 0.95, 
        f"r = {r:.2f}", 
        transform=ax.transAxes,
        horizontalalignment='right',
        verticalalignment='top',
        bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
        fontsize=25
    )
    
    # Add a best fit line (in white)
    if len(plot_data) > 1:  # Need at least 2 points for polyfit
        z = np.polyfit(plot_data[plddt_column], plot_data[blosum62_column], 1)
        p = np.poly1d(z)
        x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    # Set labels
    ax.set_xlabel("AF2 pLDDT", fontsize=25)
    ax.set_ylabel("Blosum62 Score", fontsize=25)
    
    # Set x-axis limits
    ax.set_xlim(25, 100)
    
    # Add grid
    ax.grid(alpha=0.3)
    
    ax.tick_params(
        direction='in',
        width=2.0,         
        length=6
    )
    
    # Add a colorbar
    cbar = fig.colorbar(hexbin, ax=ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Set a tight layout
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_blosum62.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)
    
# Function to create a plot comparing pLDDT with Percentage Helix
def create_percentage_helix_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                                 plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                                 filter_positive_dG=True, helix_column="percentage_helix"):
    """
    Create a plot comparing pLDDT with Percentage Helix.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    helix_column (str): Name of the column containing percentage helix in the CSV
    
    Returns:
    None
    """
    print(f"Creating pLDDT vs Percentage Helix plot for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    required_columns = [plddt_column, helix_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print(f"Please ensure your CSV contains both {plddt_column} and {helix_column} columns.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
        
        # Add filter indication to output prefix
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Print some statistics about the percentage helix
    helix_values = df[helix_column].dropna()
    
    print(f"Percentage Helix Statistics:")
    print(f"Mean Percentage Helix: {helix_values.mean():.2f}%")
    print(f"Median Percentage Helix: {helix_values.median():.2f}%")
    print(f"Min Percentage Helix: {helix_values.min():.2f}%")
    print(f"Max Percentage Helix: {helix_values.max():.2f}%")
    
    # Create a figure with a single plot
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    # colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    # colors = ['#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#606060', '#404040', '#202020', '#000000']
  
    from matplotlib.colors import LinearSegmentedColormap
    # custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    custom_cmap = grey_cmap()
    
    # Drop NaN values
    plot_data = df[[plddt_column, helix_column]].dropna()
    
    if len(plot_data) == 0:
        print(f"No valid data for Percentage Helix vs pLDDT plot")
        return
    
    # Calculate correlation coefficient
    r = plot_data[plddt_column].corr(plot_data[helix_column])
    
    # Create hexbin plot
    hexbin = ax.hexbin(
        plot_data[plddt_column], 
        plot_data[helix_column],
        gridsize=12, 
        cmap=custom_cmap,
        bins='log',  # Logarithmic binning for better visualization
        mincnt=1
    )
    
    # Add correlation value in a box
    ax.text(
        0.95, 0.95, 
        f"r = {r:.2f}", 
        transform=ax.transAxes,
        horizontalalignment='right',
        verticalalignment='top',
        bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
        fontsize=25
    )
    
    # Add a best fit line (in white)
    if len(plot_data) > 1:  # Need at least 2 points for polyfit
        z = np.polyfit(plot_data[plddt_column], plot_data[helix_column], 1)
        p = np.poly1d(z)
        x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    # Set labels
    ax.set_xlabel("AF2 pLDDT", fontsize=25)
    ax.set_ylabel("Percentage Helix (%)", fontsize=25)
    
    # Set x-axis limits
    ax.set_xlim(25, 100)
    ax.set_ylim(-5, 100)  # Assuming percentage helix is 0-100%
    
    # Add grid
    ax.grid(alpha=0.3)
    
    ax.tick_params(
        direction='in',
        width=2.0,         
        length=6
    )
    
    # Add a colorbar
    cbar = fig.colorbar(hexbin, ax=ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Set a tight layout
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_percentage_helix.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)


def create_helix_turns_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                            plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                            filter_positive_dG=True, helix_column="percentage_helix", sequence_length=10):
    """
    Create a plot comparing pLDDT with Number of Helix Turns.
    Calculates the number of helix turns from percentage_helix and sequence length.
    A helix turn is approximately 3.6 amino acids, so we calculate integer number of complete turns.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    helix_column (str): Name of the column containing percentage helix in the CSV
    sequence_length (int): Length of the protein sequence (default: 10 for 10aa peptides)
    
    Returns:
    None
    """
    print(f"Creating pLDDT vs Number of Helix Turns plot for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if required columns exist
    required_columns = [plddt_column, helix_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print(f"Please ensure your CSV contains both {plddt_column} and {helix_column} columns.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
        
        # Add filter indication to output prefix
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Calculate number of helix turns from percentage helix
    # Formula: (percentage_helix / 100) * sequence_length / 3.6, then take integer part
    print(f"Calculating helix turns from {helix_column} using sequence length {sequence_length}")
    print(f"Formula: floor((percentage_helix / 100) * {sequence_length} / 3.6)")
    
    def calculate_helix_turns(helix_percentage):
        if pd.isna(helix_percentage):
            return np.nan
        helix_residues = (helix_percentage / 100) * sequence_length
        helix_turns = round(helix_residues / 3.6, 1)  # Integer number of complete turns
        return helix_turns
    
    df['calculated_helix_turns'] = df[helix_column].apply(calculate_helix_turns)
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Print some statistics about the calculated number of helix turns
    helix_turns_values = df['calculated_helix_turns'].dropna()
    
    print(f"Calculated Number of Helix Turns Statistics:")
    print(f"Mean Number of Helix Turns: {helix_turns_values.mean():.2f}")
    print(f"Median Number of Helix Turns: {helix_turns_values.median():.2f}")
    print(f"Min Number of Helix Turns: {helix_turns_values.min():.0f}")
    print(f"Max Number of Helix Turns: {helix_turns_values.max():.0f}")
    print(f"Unique values: {sorted(helix_turns_values.unique())}")
    
    # Print distribution of helix turns
    turns_distribution = helix_turns_values.value_counts().sort_index()
    print(f"Distribution of helix turns:")
    for turns, count in turns_distribution.items():
        percentage = (count / len(helix_turns_values)) * 100
        print(f"  {turns:.0f} turns: {count} sequences ({percentage:.1f}%)")
    
    # Create a figure with a single plot
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = grey_cmap()
    
    # Drop NaN values
    plot_data = df[[plddt_column, 'calculated_helix_turns']].dropna()
    
    if len(plot_data) == 0:
        print(f"No valid data for Number of Helix Turns vs pLDDT plot")
        return
    
    # Calculate correlation coefficient
    r = plot_data[plddt_column].corr(plot_data['calculated_helix_turns'])
    
    # Create hexbin plot
    hexbin = ax.hexbin(
        plot_data[plddt_column], 
        plot_data['calculated_helix_turns'],
        gridsize=12, 
        cmap=custom_cmap,
        bins='log',  # Logarithmic binning for better visualization
        mincnt=1
    )
    
    # Add correlation value in a box
    ax.text(
        0.95, 0.95, 
        f"r = {r:.2f}", 
        transform=ax.transAxes,
        horizontalalignment='right',
        verticalalignment='top',
        bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
        fontsize=25
    )
    
    # Add a best fit line (in white)
    if len(plot_data) > 1:  # Need at least 2 points for polyfit
        z = np.polyfit(plot_data[plddt_column], plot_data['calculated_helix_turns'], 1)
        p = np.poly1d(z)
        x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    # Set labels
    ax.set_xlabel("AF2 pLDDT", fontsize=25)
    ax.set_ylabel("Number of Helix Turns", fontsize=25)
    
    # Set x-axis limits
    ax.set_xlim(25, 100)
    
    # Set y-axis limits based on data range (integer values)
    y_min = plot_data['calculated_helix_turns'].min()
    y_max = plot_data['calculated_helix_turns'].max()
    ax.set_ylim(-0.5, y_max + 0.5)
    
    # Set y-axis ticks to integer values only
    y_ticks = list(range(int(y_min), int(y_max) + 1))
    ax.set_yticks(y_ticks)
    
    # Add grid
    ax.grid(alpha=0.3)
    
    ax.tick_params(
        direction='in',
        width=2.0,         
        length=6
    )
    
    # Add a colorbar
    cbar = fig.colorbar(hexbin, ax=ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Set a tight layout
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_helix_turns.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)


def create_comparative_helix_turns_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                                       plddt_column=PLDDT_COLUMN, plot_width=15, plot_height=8, dpi=PLOT_DPI,
                                       filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                                       sequence_column="sequence", helix_column="percentage_helix",
                                       sequence_length=10, naive_csv_files=None):
    """
    Create a comparative plot showing pLDDT vs Number of Helix Turns for Near WT and Naive groups.
    Calculates the number of helix turns from percentage_helix and sequence length with decimal precision.
    A helix turn is approximately 3.6 amino acids, showing values with one decimal place.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    wt_sequence (str): Reference wild-type sequence for recovery calculation
    sequence_column (str): Name of the column containing sequences in the CSV
    helix_column (str): Name of the column containing percentage helix in the CSV
    sequence_length (int): Length of the protein sequence (default: 10 for 10aa peptides)
    naive_csv_files (list): List of paths to naive CSV files for comparison
    
    Returns:
    None
    """
    print(f"Creating comparative pLDDT vs Number of Helix Turns plot for file: {csv_file}")
    
    # Default naive CSV files if not provided
    if naive_csv_files is None:
        naive_csv_files = [
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
        ]
    
    # Close any existing plots
    plt.close('all')
    
    # Function to calculate helix turns (WITH DECIMALS)
    def calculate_helix_turns(helix_percentage):
        if pd.isna(helix_percentage):
            return np.nan
        helix_residues = (helix_percentage / 100) * sequence_length
        helix_turns = round(helix_residues / 3.6, 1)  # Round to 1 decimal place
        return helix_turns
    
    # Read the main CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check required columns
    required_columns = [plddt_column, sequence_column, helix_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        return
    
    # Apply dG filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Calculate helix turns for main dataset
    print(f"Calculating helix turns from {helix_column} using sequence length {sequence_length}")
    print(f"Formula: round((percentage_helix / 100) * {sequence_length} / 3.6, 1)")
    df['calculated_helix_turns'] = df[helix_column].apply(calculate_helix_turns)
    
    # Set up output directory
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Calculate WT recovery
    def calculate_wt_recovery(seq, wt_seq):
        if pd.isna(seq) or len(seq) != len(wt_seq):
            return np.nan
        matches = sum(s1 == s2 for s1, s2 in zip(seq, wt_seq))
        return (matches / len(wt_seq)) * 100
    
    df['wt_recovery'] = df[sequence_column].apply(lambda x: calculate_wt_recovery(x, wt_sequence))
    
    # Define Near WT group
    near_wt_mask = (df['wt_recovery'] >= 60) & (df[helix_column] >= 60)
    near_wt_group = df[near_wt_mask].copy()
    Y = len(near_wt_group)
    
    print(f"Near WT group: {Y} samples")
    
    # Load and process naive data
    naive_data_list = []
    for naive_file in naive_csv_files:
        if os.path.exists(naive_file):
            try:
                naive_df = pd.read_csv(naive_file)
                naive_data_list.append(naive_df)
                print(f"Loaded naive file: {os.path.basename(naive_file)} with {len(naive_df)} rows")
            except Exception as e:
                print(f"Error loading {naive_file}: {e}")
    
    if not naive_data_list:
        print("No naive files could be loaded!")
        return
    
    combined_naive = pd.concat(naive_data_list, ignore_index=True)
    
    if filter_positive_dG and 'dG_separated' in combined_naive.columns:
        combined_naive = combined_naive[combined_naive['dG_separated'] <= 0].copy()
    
    # Calculate helix turns for naive data
    if helix_column in combined_naive.columns:
        combined_naive['calculated_helix_turns'] = combined_naive[helix_column].apply(calculate_helix_turns)
    
    if sequence_column in combined_naive.columns:
        combined_naive['wt_recovery'] = combined_naive[sequence_column].apply(
            lambda x: calculate_wt_recovery(x, wt_sequence)
        )
    
    if helix_column in combined_naive.columns:
        naive_exclude_mask = (combined_naive['wt_recovery'] >= 60) & (combined_naive[helix_column] >= 60)
        naive_pool = combined_naive[~naive_exclude_mask].copy()
    else:
        naive_pool = combined_naive.copy()
    
    # Sample Y samples from naive pool
    if len(naive_pool) >= Y:
        naive_group = naive_pool.sample(n=Y, random_state=42).copy()
    else:
        naive_group = naive_pool.copy()
        print(f"Warning: Only {len(naive_pool)} naive samples available, using all of them")
    
    print(f"Naive group sampled: {len(naive_group)} samples")
    
    # Create comparative plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = grey_cmap()
    
    # Plot 1: Near WT group
    if len(near_wt_group) > 0:
        plot_data_1 = near_wt_group[[plddt_column, 'calculated_helix_turns']].dropna()
        if len(plot_data_1) > 0:
            r1 = plot_data_1[plddt_column].corr(plot_data_1['calculated_helix_turns'])
            
            hexbin1 = ax1.hexbin(
                plot_data_1[plddt_column], 
                plot_data_1['calculated_helix_turns'],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            ax1.text(0.95, 0.95, f"r = {r1:.2f}\nn = {len(plot_data_1)}", 
                    transform=ax1.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            if len(plot_data_1) > 1:
                z = np.polyfit(plot_data_1[plddt_column], plot_data_1['calculated_helix_turns'], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_1[plddt_column].min(), plot_data_1[plddt_column].max(), 100)
                ax1.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    ax1.set_title('Near WT Group\n(WT recovery ≥ 60% & Helical ≥ 60%)', fontsize=25)
    ax1.set_xlabel('AF2 pLDDT', fontsize=25)
    ax1.set_ylabel('Number of Helix Turns', fontsize=25)
    ax1.set_xlim(25, 100)
    ax1.grid(alpha=0.3)
    ax1.tick_params(direction='in', width=2.0, length=6)
    
    # Plot 2: Naive group
    if len(naive_group) > 0 and 'calculated_helix_turns' in naive_group.columns:
        plot_data_2 = naive_group[[plddt_column, 'calculated_helix_turns']].dropna()
        if len(plot_data_2) > 0:
            r2 = plot_data_2[plddt_column].corr(plot_data_2['calculated_helix_turns'])
            
            hexbin2 = ax2.hexbin(
                plot_data_2[plddt_column], 
                plot_data_2['calculated_helix_turns'],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            ax2.text(0.95, 0.95, f"r = {r2:.2f}\nn = {len(plot_data_2)}", 
                    transform=ax2.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            if len(plot_data_2) > 1:
                z = np.polyfit(plot_data_2[plddt_column], plot_data_2['calculated_helix_turns'], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_2[plddt_column].min(), plot_data_2[plddt_column].max(), 100)
                ax2.plot(x_range, p(x_range), 'w-', linewidth=3)
        else:
            ax2.text(0.5, 0.5, 'No valid Helix Turns data\nfor Naive group', 
                    transform=ax2.transAxes, ha='center', va='center',
                    fontsize=16, bbox=dict(facecolor='white', alpha=0.7))
    
    ax2.set_title('Naive Group\n(Random sampling from initial designs)', fontsize=25)
    ax2.set_xlabel('AF2 pLDDT', fontsize=25)
    ax2.set_ylabel('Number of Helix Turns', fontsize=25)
    ax2.set_xlim(25, 100)
    ax2.grid(alpha=0.3)
    ax2.tick_params(direction='in', width=2.0, length=6)
    
    # Set consistent y-axis limits for both plots (decimal values)
    all_turns = []
    if 'plot_data_1' in locals() and len(plot_data_1) > 0:
        all_turns.extend(plot_data_1['calculated_helix_turns'].tolist())
    if 'plot_data_2' in locals() and len(plot_data_2) > 0:
        all_turns.extend(plot_data_2['calculated_helix_turns'].tolist())
    
    if all_turns:
        y_min = min(all_turns)
        y_max = max(all_turns)
        y_padding = (y_max - y_min) * 0.05  # 5% padding
        y_lim_min = max(0, y_min - y_padding)
        y_lim_max = y_max + y_padding
        
        ax1.set_ylim(y_lim_min, y_lim_max)
        ax2.set_ylim(y_lim_min, y_lim_max)
        
        # Set decimal ticks at 0.5 intervals
        y_tick_min = max(0, int(y_min * 2) / 2)  # Round down to nearest 0.5
        y_tick_max = int((y_max + 0.5) * 2) / 2  # Round up to nearest 0.5
        y_ticks = np.arange(y_tick_min, y_tick_max + 0.1, 0.5)  # 0.5 intervals
        
        # Apply to both plots
        for ax in [ax1, ax2]:
            ax.set_yticks(y_ticks)
            ax.set_yticklabels([f'{tick:.1f}' for tick in y_ticks])
    
    # Add individual colorbars for each subplot
    if 'hexbin1' in locals():
        cbar1 = fig.colorbar(hexbin1, ax=ax1, shrink=0.8)
        cbar1.set_label('$log_{10}N$ [count]', fontsize=20)
    
    if 'hexbin2' in locals():
        cbar2 = fig.colorbar(hexbin2, ax=ax2, shrink=0.8)
        cbar2.set_label('$log_{10}N$ [count]', fontsize=20)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_comparative_helix_turns.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Comparative Helix Turns plot saved as {plot_file}")
    
    if DISPLAY_PLOT:
        plt.show()
    
    plt.close(fig)
    
    
    
    

def process_single_file(file_path, filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                       sequence_column="sequence", property_column="Property_Matches",
                       blosum62_column="Blosum62", overlay_image_path=None,
                       image_alpha=0.3, image_extent=None):

    """Process a single CSV file with complete analysis
    
    Parameters:
    file_path (str): Path to the CSV file
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    wt_sequence (str): Reference wild-type sequence for recovery calculation
    sequence_column (str): Name of the column containing sequences in the CSV
    property_column (str): Name of the column containing property matches in the CSV
    blosum62_column (str): Name of the column containing Blosum62 scores in the CSV
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return False
    
    print(f"\n{'='*50}")
    print(f"PROCESSING FILE: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    # Run the pLDDT distribution analysis
    stats, _ = analyze_plddt(file_path, )
    
    if stats is None:
        print(f"Error: Failed to analyze {file_path}")
        return False
    
    # Create the XY coordinate subplots (updated call)
    create_xy_subplots(file_path, 
                      overlay_image_path=overlay_image_path,
                      image_alpha=image_alpha,
                      image_extent=image_extent, 
                      filter_positive_dG=filter_positive_dG)
    
    # Create the WT recovery plot
    try:
        create_wt_recovery_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            wt_sequence=wt_sequence,
            sequence_column=sequence_column
        )
    except Exception as e:
        print(f"Error creating WT recovery plot: {e}")
        import traceback
        traceback.print_exc()
        print("This may be because the sequence column is not present in your CSV.")
        print("Make sure your CSV contains a column with protein sequences.")
    
    # Create the Property Matches plot
    try:
        create_property_matches_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            property_column=property_column
        )
    except Exception as e:
        print(f"Error creating Property Matches plot: {e}")
        import traceback
        traceback.print_exc()
        print("This may be because the Property_Matches column is not present in your CSV.")
        print("Make sure your CSV contains a column with property match data.")
    
    # Create the new Blosum62 plot
    try:
        create_blosum62_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            blosum62_column=blosum62_column
        )
    except Exception as e:
        print(f"Error creating Blosum62 plot: {e}")
        import traceback
        traceback.print_exc()
        print("This may be because the Blosum62 column is not present in your CSV.")
        print("Make sure your CSV contains a column with Blosum62 scores.")
    
    print(f"\n{'='*50}")
    print(f"FINISHED PROCESSING: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    # Create the new Percentage Helix plot
    try:
        create_percentage_helix_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            helix_column="percentage_helix"
        )
    except Exception as e:
        print(f"Error creating Percentage Helix plot: {e}")
        import traceback
        traceback.print_exc()
        print("This may be because the percentage_helix column is not present in your CSV.")
        print("Make sure your CSV contains a column with percentage helix data.")
        
    return True

import pandas as pd
import os
import glob

# ======= MULTI-FILE COMBINATION CONFIGURATION =======
# Choose your file combination mode:

# Option 1: Combine all CSV files from the commented paths in your script
COMBINE_ALL_COMMENTED_FILES = True

# Option 2: Combine all CSV files in a directory
COMBINE_DIRECTORY = False
DIRECTORY_PATH = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17'  # Change this to your directory
RECURSIVE_SEARCH = True  # Set to True to search subdirectories

# Option 3: Combine a custom list of files
COMBINE_CUSTOM_LIST = False
CUSTOM_FILE_LIST = [
    '/path/to/file1.csv',
    '/path/to/file2.csv',
    '/path/to/file3.csv'
]

# Output settings for combined data
COMBINED_OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/combined_analysis'  # Where to save combined file and plots
COMBINED_FILE_NAME = 'all_data_combined.csv'  # Name for the combined CSV file
ADD_SOURCE_COLUMN = True  # Add a column indicating which file each row came from
SOURCE_COLUMN_NAME = 'source_file'  # Name for the source file column

# ======= END OF COMBINATION CONFIGURATION =======

def get_all_csv_files_from_script():
    """Extract all the CSV file paths that are commented out in your script"""
    csv_files = [
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
        # # # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0_SeqAlign/all_files/mBG17_BB1_LIB1_seqalign_combined_data.csv',
        # # # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/all_files/mBG17_BB1_LIB1_mmalign_combined_data.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/all_files/mBG17_BB1_deduplicated_LIB1_mmalign_combined_data_10368.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/all_files/mBG17_BB1_deduplicated_LIB1_seqalign_combined_data_3888.csv',
        
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv',
        
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet/BB3_finenet_combined_data_1330.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet2/BB3_finenet2_combined_data_950.csv'
        
        '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB4/all_files_finenet2/mBG17_BB4_finenet2_combined_data.csv'

    ]
    return csv_files

def find_csv_files_in_directory(directory_path, recursive=True):
    """Find all CSV files in a directory"""
    if recursive:
        pattern = os.path.join(directory_path, '**', '*.csv')
        csv_files = glob.glob(pattern, recursive=True)
    else:
        pattern = os.path.join(directory_path, '*.csv')
        csv_files = glob.glob(pattern)
    
    return csv_files

def combine_csv_files(file_list, output_dir, output_filename, add_source_column=True, source_column_name='source_file'):
    """
    Combine multiple CSV files into one dataset
    
    Parameters:
    file_list (list): List of CSV file paths to combine
    output_dir (str): Directory to save the combined file
    output_filename (str): Name for the combined CSV file
    add_source_column (bool): Whether to add a column indicating source file
    source_column_name (str): Name for the source file column
    
    Returns:
    tuple: (combined_dataframe, combined_file_path, combination_stats)
    """
    
    print(f"Starting CSV combination process...")
    print(f"Files to combine: {len(file_list)}")
    
    # Filter out files that don't exist
    existing_files = [f for f in file_list if os.path.exists(f)]
    missing_files = [f for f in file_list if not os.path.exists(f)]
    
    if missing_files:
        print(f"Warning: The following files were not found and will be skipped:")
        for file in missing_files:
            print(f"  - {os.path.basename(file)}")
        print()
    
    if not existing_files:
        print("Error: No valid files found to combine!")
        return None, None, None
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    combined_data = []
    combination_stats = {}
    
    print("Reading and combining files...")
    
    for i, file_path in enumerate(existing_files, 1):
        try:
            print(f"  Processing {i}/{len(existing_files)}: {os.path.basename(file_path)}")
            
            # Read the CSV file
            df = pd.read_csv(file_path)
            original_rows = len(df)
            
            # Add source file information if requested
            if add_source_column:
                df[source_column_name] = os.path.basename(file_path)
            
            # Store stats for this file
            file_stats = {
                'rows': original_rows,
                'columns': len(df.columns),
                'file_path': file_path
            }
            
            # Add file-specific stats if pLDDT column exists
            if 'pLDDT' in df.columns:
                file_stats['pLDDT_mean'] = df['pLDDT'].mean()
                file_stats['pLDDT_median'] = df['pLDDT'].median()
                file_stats['high_quality_count'] = (df['pLDDT'] >= 80).sum()
                file_stats['high_quality_percent'] = (df['pLDDT'] >= 80).sum() / len(df) * 100
            
            combination_stats[os.path.basename(file_path)] = file_stats
            combined_data.append(df)
            
            print(f"    ✓ Added {original_rows:,} rows, {len(df.columns)} columns")
            
        except Exception as e:
            print(f"    ✗ Error reading {os.path.basename(file_path)}: {str(e)}")
            continue
    
    if not combined_data:
        print("Error: No data could be read from any files!")
        return None, None, None
    
    # Combine all dataframes
    print("\nCombining dataframes...")
    try:
        combined_df = pd.concat(combined_data, ignore_index=True, sort=False)
        print(f"✓ Successfully combined data!")
        print(f"  Total rows: {len(combined_df):,}")
        print(f"  Total columns: {len(combined_df.columns)}")
        
        # Check for missing values in key columns
        if 'pLDDT' in combined_df.columns:
            missing_plddt = combined_df['pLDDT'].isna().sum()
            print(f"  Missing pLDDT values: {missing_plddt}")
        
        # Save the combined file
        combined_file_path = os.path.join(output_dir, output_filename)
        combined_df.to_csv(combined_file_path, index=False)
        print(f"✓ Combined data saved as: {combined_file_path}")
        
        # Print summary statistics
        print(f"\nCombination Summary:")
        print(f"{'File':<40} {'Rows':<10} {'Cols':<6} {'pLDDT Mean':<12} {'High Quality %':<15}")
        print("-" * 85)
        
        total_rows = 0
        for filename, stats in combination_stats.items():
            total_rows += stats['rows']
            plddt_mean = f"{stats.get('pLDDT_mean', 0):.2f}" if 'pLDDT_mean' in stats else "N/A"
            high_qual_pct = f"{stats.get('high_quality_percent', 0):.1f}%" if 'high_quality_percent' in stats else "N/A"
            
            print(f"{filename:<40} {stats['rows']:<10,} {stats['columns']:<6} {plddt_mean:<12} {high_qual_pct:<15}")
        
        print("-" * 85)
        print(f"{'TOTAL':<40} {total_rows:<10,} {'':<6} {'':<12} {'':<15}")
        
        return combined_df, combined_file_path, combination_stats
        
    except Exception as e:
        print(f"Error combining dataframes: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None

def analyze_combined_data(combined_file_path, filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                         sequence_column="sequence", property_column="Property_Matches",
                         blosum62_column="Blosum62", overlay_image_path=None,
                         image_alpha=0.3, image_extent=None):
    """
    Run the complete analysis on the combined dataset
    
    Parameters:
    combined_file_path (str): Path to the combined CSV file
    All other parameters: Same as process_single_file function
    """
    
    print(f"\n{'='*60}")
    print(f"ANALYZING COMBINED DATASET")
    print(f"{'='*60}")
    print(f"File: {os.path.basename(combined_file_path)}")
    print(f"Filter positive dG: {filter_positive_dG}")
    print()
    
    # Use the existing process_single_file function on the combined data
    success = process_single_file(
        combined_file_path,
        filter_positive_dG=filter_positive_dG,
        wt_sequence=wt_sequence,
        sequence_column=sequence_column,
        property_column=property_column,
        blosum62_column=blosum62_column,
        overlay_image_path=overlay_image_path,
        image_alpha=image_alpha,
        image_extent=image_extent
    )
    
    if success:
        print(f"\n✓ Successfully analyzed combined dataset!")
        print(f"All plots and statistics saved in: {os.path.dirname(combined_file_path)}")
    else:
        print(f"\n✗ Failed to analyze combined dataset!")
    
    return success

# def create_source_comparison_plots(combined_file_path, source_column_name='source_file', 
#                                  plddt_column='pLDDT', output_dir=None):
#     """
#     Create additional plots comparing data from different source files
#     """
#     if output_dir is None:
#         output_dir = os.path.dirname(combined_file_path)
    
#     try:
#         df = pd.read_csv(combined_file_path)
        
#         if source_column_name not in df.columns:
#             print(f"Warning: Source column '{source_column_name}' not found. Skipping comparison plots.")
#             return
        
#         if  'dG_separated' in df.columns:
#             original_count = len(df)
#             df = df[df['dG_separated'] < 0].copy()
#             print(f"dG filtering applied: {original_count} → {len(df)} data points")
        
#         print(f"\nCreating source file comparison plots...")
        
#         # Create a comparison of pLDDT distributions by source file
#         plt.figure(figsize=(12, 8))
        
#         # Get unique source files
#         source_files = df[source_column_name].unique()
#         colors = plt.cm.Set3(np.linspace(0, 1, len(source_files)))
        
#         for i, source in enumerate(source_files):
#             source_data = df[df[source_column_name] == source][plddt_column].dropna()
#             plt.hist(source_data, bins=30, alpha=0.7, label=source, color=colors[i])
        
#         plt.xlabel('pLDDT Score', fontsize=14)
#         plt.ylabel('Frequency', fontsize=14)
#         plt.title('pLDDT Distribution by Source File', fontsize=16)
#         plt.legend()
#         plt.grid(alpha=0.3)
        
#         comparison_plot_path = os.path.join(output_dir, 'source_file_comparison.svg')
#         plt.savefig(comparison_plot_path, format='svg', dpi=300, bbox_inches='tight')
#         plt.show()
        
#         print(f"✓ Source comparison plot saved as: {comparison_plot_path}")
        
#         # Print statistics by source file
#         print(f"\nStatistics by Source File:")
#         print(f"{'Source File':<50} {'Count':<8} {'Mean pLDDT':<12} {'Median pLDDT':<14} {'pLDDT ≥ 80 %':<15}")
#         print("-" * 100)
        
#         for source in source_files:
#             source_data = df[df[source_column_name] == source]
#             plddt_data = source_data[plddt_column].dropna()
            
#             if len(plddt_data) > 0:
#                 mean_plddt = plddt_data.mean()
#                 median_plddt = plddt_data.median()
#                 high_qual_pct = (plddt_data >= 80).sum() / len(plddt_data) * 100
                
#                 print(f"{source:<50} {len(source_data):<8,} {mean_plddt:<12.2f} {median_plddt:<14.2f} {high_qual_pct:<15.1f}%")
        
#     except Exception as e:
#         print(f"Error creating source comparison plots: {str(e)}")
#         import traceback
#         traceback.print_exc()

def create_source_comparison_plots(combined_file_path, source_column_name='source_file',
                                   plddt_column='pLDDT', output_dir=None, filter_positive_dG=True):
    """
    Create additional plots comparing data from different source files
    
    Parameters:
    combined_file_path (str): Path to the combined CSV file
    source_column_name (str): Name of the column containing source file info
    plddt_column (str): Name of the pLDDT column
    output_dir (str): Output directory for plots
    filter_positive_dG (bool): Whether to filter out positive dG_separated values
    """
    if output_dir is None:
        output_dir = os.path.dirname(combined_file_path)
    
    try:
        df = pd.read_csv(combined_file_path)
        print(f"Loaded data: {len(df):,} total data points")
        
        if source_column_name not in df.columns:
            print(f"Warning: Source column '{source_column_name}' not found. Skipping comparison plots.")
            return
        
        # Apply dG filter if requested and column exists
        if filter_positive_dG and 'dG_separated' in df.columns:
            original_count = len(df)
            
            # Check how many positive dG values exist
            positive_dG_count = (df['dG_separated'] > 0).sum()
            print(f"Found {positive_dG_count:,} positive dG_separated values ({positive_dG_count/original_count*100:.1f}%)")
            
            # Apply filter
            df = df[df['dG_separated'] < 0].copy()
            filtered_count = len(df)
            
            print(f"dG filtering applied: {original_count:,} → {filtered_count:,} data points")
            print(f"Removed {original_count - filtered_count:,} positive dG values")
            
            # Verify filter worked
            remaining_positive = (df['dG_separated'] > 0).sum()
            if remaining_positive > 0:
                print(f"WARNING: Still have {remaining_positive} positive dG values after filtering!")
            else:
                print("✓ dG filter successful: no positive dG values remaining")
        
        elif filter_positive_dG and 'dG_separated' not in df.columns:
            print("Warning: dG filtering requested but 'dG_separated' column not found")
        
        elif not filter_positive_dG:
            print("dG filtering disabled")
        
        print(f"\nCreating source file comparison plots...")
        
        # Create a comparison of pLDDT distributions by source file
        plt.figure(figsize=(12, 8))
        
        # Get unique source files
        source_files = df[source_column_name].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(source_files)))
        
        for i, source in enumerate(source_files):
            source_data = df[df[source_column_name] == source][plddt_column].dropna()
            plt.hist(source_data, bins=30, alpha=0.7, label=source, color=colors[i])
        
        plt.xlabel('pLDDT Score', fontsize=14)
        plt.ylabel('Frequency', fontsize=14)
        
        # Update title to reflect filtering
        title = 'pLDDT Distribution by Source File'
        if filter_positive_dG and 'dG_separated' in df.columns:
            title += ' (dG_separated ≤ 0 only)'
        plt.title(title, fontsize=16)
        
        plt.legend()
        plt.grid(alpha=0.3)
        
        comparison_plot_path = os.path.join(output_dir, 'source_file_comparison.svg')
        plt.savefig(comparison_plot_path, format='svg', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ Source comparison plot saved as: {comparison_plot_path}")
        
        # Print statistics by source file
        print(f"\nStatistics by Source File:")
        if filter_positive_dG and 'dG_separated' in df.columns:
            print("(After dG filtering: only dG_separated ≤ 0)")
        
        print(f"{'Source File':<50} {'Count':<8} {'Mean pLDDT':<12} {'Median pLDDT':<14} {'pLDDT ≥ 80 %':<15}")
        print("-" * 100)
        
        for source in source_files:
            source_data = df[df[source_column_name] == source]
            plddt_data = source_data[plddt_column].dropna()
            
            if len(plddt_data) > 0:
                mean_plddt = plddt_data.mean()
                median_plddt = plddt_data.median()
                high_qual_pct = (plddt_data >= 80).sum() / len(plddt_data) * 100
                print(f"{source:<50} {len(source_data):<8,} {mean_plddt:<12.2f} {median_plddt:<14.2f} {high_qual_pct:<15.1f}%")
            else:
                print(f"{source:<50} {len(source_data):<8,} {'N/A':<12} {'N/A':<14} {'N/A':<15}")
        
        # Additional summary statistics
        print(f"\nOverall Summary:")
        print(f"Total data points after filtering: {len(df):,}")
        print(f"Number of source files: {len(source_files)}")
        if filter_positive_dG and 'dG_separated' in df.columns:
            print(f"dG range: {df['dG_separated'].min():.2f} to {df['dG_separated'].max():.2f}")
        
    except Exception as e:
        print(f"Error creating source comparison plots: {str(e)}")
        import traceback
        traceback.print_exc()

# Example usage with explicit control over dG filtering:
# create_source_comparison_plots(combined_file_path, filter_positive_dG=True)  # With dG filtering
# create_source_comparison_plots(combined_file_path, filter_positive_dG=True) # Without dG filtering

# Modified main execution block for combined analysis
def run_combined_analysis():
    """Main function to run the combined CSV analysis"""
    
    # Define processing parameters (same as before)
    FILTER_POSITIVE_dG = True
    WT_SEQUENCE = "DDFSKQLQQS"
    SEQUENCE_COLUMN = "sequence"
    # PLDDT_COLUMN = 'pLDDT' 
    PROPERTY_COLUMN = "Property_Matches"
    BLOSUM62_COLUMN = "Blosum62"
    OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/mBG17_transparent.svg'
    IMAGE_ALPHA = 1.0
    IMAGE_EXTENT = [-18, 22.3, -36.7, 6.3]
    
    # Determine which files to combine
    files_to_combine = []
    
    if COMBINE_ALL_COMMENTED_FILES:
        print("Mode: Combining all commented CSV files from script")
        files_to_combine = get_all_csv_files_from_script()
        
    elif COMBINE_DIRECTORY:
        print(f"Mode: Combining all CSV files in directory: {DIRECTORY_PATH}")
        print(f"Recursive search: {RECURSIVE_SEARCH}")
        if os.path.exists(DIRECTORY_PATH):
            files_to_combine = find_csv_files_in_directory(DIRECTORY_PATH, RECURSIVE_SEARCH)
        else:
            print(f"Error: Directory not found: {DIRECTORY_PATH}")
            return False
            
    elif COMBINE_CUSTOM_LIST:
        print("Mode: Combining custom file list")
        files_to_combine = CUSTOM_FILE_LIST
        
    else:
        print("Error: No combination mode selected!")
        return False
    
    if not files_to_combine:
        print("No files specified for combination!")
        return False
    
    # Step 1: Combine all CSV files
    combined_df, combined_file_path, stats = combine_csv_files(
        files_to_combine,
        COMBINED_OUTPUT_DIR,
        COMBINED_FILE_NAME,
        ADD_SOURCE_COLUMN,
        SOURCE_COLUMN_NAME
    )
    
    if combined_df is None:
        print("Failed to combine CSV files!")
        return False
    
    # Step 2: Analyze the combined dataset
    success = analyze_combined_data(
        combined_file_path,
        filter_positive_dG=FILTER_POSITIVE_dG,
        wt_sequence=WT_SEQUENCE,
        sequence_column=SEQUENCE_COLUMN,
        property_column=PROPERTY_COLUMN,
        blosum62_column=BLOSUM62_COLUMN,
        overlay_image_path=OVERLAY_IMAGE_PATH,
        image_alpha=IMAGE_ALPHA,
        image_extent=IMAGE_EXTENT
    )
    
    # Step 3: Create source file comparison plots (if source column was added)
    if ADD_SOURCE_COLUMN and success:
        create_source_comparison_plots(
            combined_file_path,
            SOURCE_COLUMN_NAME,
            'pLDDT',
            COMBINED_OUTPUT_DIR,
            filter_positive_dG=FILTER_POSITIVE_dG
        )
    
    print(f"\n{'='*60}")
    print(f"COMBINED ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Combined dataset: {combined_file_path}")
    print(f"All outputs saved in: {COMBINED_OUTPUT_DIR}")
    print(f"{'='*60}")
    
    return success

def create_comparative_wt_recovery_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                                      plddt_column=PLDDT_COLUMN, plot_width=15, plot_height=8, dpi=PLOT_DPI,
                                      filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                                      sequence_column="sequence", helix_column="percentage_helix",
                                      naive_csv_files=None):
    """
    Create a comparative plot showing pLDDT vs WT Recovery for Near WT and Naive groups.
    
    Parameters:
    csv_file (str): Path to the main CSV file (combined data)
    naive_csv_files (list): List of paths to naive CSV files for sampling
    Other parameters: Same as original function
    """
    print(f"Creating comparative pLDDT vs WT Recovery plot for file: {csv_file}")
    
    # Default naive CSV files if not provided
    if naive_csv_files is None:
        naive_csv_files = [
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
        ]
    
    # Close any existing plots
    plt.close('all')
    
    # Read the main CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check required columns
    required_columns = [plddt_column, sequence_column, helix_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        return
    
    # Apply dG filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Set up output directory
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Calculate WT recovery
    def calculate_wt_recovery(seq, wt_seq):
        if pd.isna(seq) or len(seq) != len(wt_seq):
            return np.nan
        matches = sum(s1 == s2 for s1, s2 in zip(seq, wt_seq))
        return (matches / len(wt_seq)) * 100
    
    df['wt_recovery'] = df[sequence_column].apply(lambda x: calculate_wt_recovery(x, wt_sequence))
    
    # Define Near WT group: WT recovery >= 60% AND Helical % >= 60%
    near_wt_mask = (df['wt_recovery'] >= 60) & (df[helix_column] >= 60)
    near_wt_group = df[near_wt_mask].copy()
    Y = len(near_wt_group)
    
    print(f"Near WT group (WT recovery >= 60% AND Helical >= 60%): {Y} samples")
    
    # Load and combine naive CSV files
    naive_data_list = []
    for naive_file in naive_csv_files:
        if os.path.exists(naive_file):
            try:
                naive_df = pd.read_csv(naive_file)
                naive_data_list.append(naive_df)
                print(f"Loaded naive file: {os.path.basename(naive_file)} with {len(naive_df)} rows")
            except Exception as e:
                print(f"Error loading {naive_file}: {e}")
    
    if not naive_data_list:
        print("No naive files could be loaded!")
        return
    
    # Combine naive data
    combined_naive = pd.concat(naive_data_list, ignore_index=True)
    
    # Apply same filters to naive data
    if filter_positive_dG and 'dG_separated' in combined_naive.columns:
        combined_naive = combined_naive[combined_naive['dG_separated'] <= 0].copy()
    
    # Calculate WT recovery for naive data
    if sequence_column in combined_naive.columns:
        combined_naive['wt_recovery'] = combined_naive[sequence_column].apply(
            lambda x: calculate_wt_recovery(x, wt_sequence)
        )
    
    # Exclude Near WT samples from naive pool
    if helix_column in combined_naive.columns:
        naive_exclude_mask = (combined_naive['wt_recovery'] >= 60) & (combined_naive[helix_column] >= 60)
        naive_pool = combined_naive[~naive_exclude_mask].copy()
    else:
        naive_pool = combined_naive.copy()
    
    print(f"Naive pool after excluding Near WT samples: {len(naive_pool)} samples")
    
    # Sample Y samples from naive pool
    if len(naive_pool) >= Y:
        naive_group = naive_pool.sample(n=Y, random_state=42).copy()
    else:
        naive_group = naive_pool.copy()
        print(f"Warning: Only {len(naive_pool)} naive samples available, using all of them")
    
    print(f"Naive group sampled: {len(naive_group)} samples")
    
    # Create comparative plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    # colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    # colors = ['#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#606060', '#404040', '#202020', '#000000']
  
    from matplotlib.colors import LinearSegmentedColormap
    # custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    custom_cmap = grey_cmap()
    
    # Plot 1: Near WT group
    if len(near_wt_group) > 0:
        plot_data_1 = near_wt_group[[plddt_column, 'wt_recovery']].dropna()
        if len(plot_data_1) > 0:
            r1 = plot_data_1[plddt_column].corr(plot_data_1['wt_recovery'])
            
            hexbin1 = ax1.hexbin(
                plot_data_1[plddt_column], 
                plot_data_1['wt_recovery'],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            # Add correlation and sample size
            ax1.text(0.95, 0.95, f"r = {r1:.2f}\nn = {len(plot_data_1)}", 
                    transform=ax1.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            # Add best fit line
            if len(plot_data_1) > 1:
                z = np.polyfit(plot_data_1[plddt_column], plot_data_1['wt_recovery'], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_1[plddt_column].min(), plot_data_1[plddt_column].max(), 100)
                ax1.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    ax1.set_title('Near WT Group\n(WT recovery ≥ 60% & Helical ≥ 60%)', fontsize=25)
    ax1.set_xlabel('AF2 pLDDT', fontsize=25)
    ax1.set_ylabel('WT Recovery (%)', fontsize=25)
    ax1.set_xlim(25, 100)
    ax1.set_ylim(0, 100)
    ax1.grid(alpha=0.3)
    ax1.tick_params(direction='in', width=2.0, length=6)
    
    # Plot 2: Naive group
    if len(naive_group) > 0:
        plot_data_2 = naive_group[[plddt_column, 'wt_recovery']].dropna()
        if len(plot_data_2) > 0:
            r2 = plot_data_2[plddt_column].corr(plot_data_2['wt_recovery'])
            
            hexbin2 = ax2.hexbin(
                plot_data_2[plddt_column], 
                plot_data_2['wt_recovery'],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            # Add correlation and sample size
            ax2.text(0.95, 0.95, f"r = {r2:.2f}\nn = {len(plot_data_2)}", 
                    transform=ax2.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            # Add best fit line
            if len(plot_data_2) > 1:
                z = np.polyfit(plot_data_2[plddt_column], plot_data_2['wt_recovery'], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_2[plddt_column].min(), plot_data_2[plddt_column].max(), 100)
                ax2.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    ax2.set_title('Naive Group\n(Random sampling from initial designs)', fontsize=25)
    ax2.set_xlabel('AF2 pLDDT', fontsize=25)
    ax2.set_ylabel('WT Recovery (%)', fontsize=25)
    ax2.set_xlim(25, 100)
    ax2.set_ylim(0, 100)
    ax2.grid(alpha=0.3)
    ax2.tick_params(direction='in', width=2.0, length=6)
    
    # Add individual colorbars for each subplot
    if 'hexbin1' in locals():
        cbar1 = fig.colorbar(hexbin1, ax=ax1, shrink=0.8)
        cbar1.set_label('$log_{10}N$ [count]', fontsize=20)
    
    if 'hexbin2' in locals():
        cbar2 = fig.colorbar(hexbin2, ax=ax2, shrink=0.8)
        cbar2.set_label('$log_{10}N$ [count]', fontsize=20)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_comparative_wt_recovery.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Comparative WT recovery plot saved as {plot_file}")
    
    if DISPLAY_PLOT:
        plt.show()
    
    plt.close(fig)

def create_comparative_blosum62_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                                   plddt_column=PLDDT_COLUMN, plot_width=15, plot_height=8, dpi=PLOT_DPI,
                                   filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                                   sequence_column="sequence", helix_column="percentage_helix",
                                   blosum62_column="Blosum62", naive_csv_files=None):
    """
    Create a comparative plot showing pLDDT vs Blosum62 for Near WT and Naive groups.
    """
    print(f"Creating comparative pLDDT vs Blosum62 plot for file: {csv_file}")
    
    # Default naive CSV files if not provided
    if naive_csv_files is None:
        naive_csv_files = [
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
        ]
    
    # Close any existing plots
    plt.close('all')
    
    # Read the main CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check required columns
    required_columns = [plddt_column, sequence_column, helix_column, blosum62_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        return
    
    # Apply dG filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Set up output directory
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Calculate WT recovery
    def calculate_wt_recovery(seq, wt_seq):
        if pd.isna(seq) or len(seq) != len(wt_seq):
            return np.nan
        matches = sum(s1 == s2 for s1, s2 in zip(seq, wt_seq))
        return (matches / len(wt_seq)) * 100
    
    df['wt_recovery'] = df[sequence_column].apply(lambda x: calculate_wt_recovery(x, wt_sequence))
    
    # Define Near WT group
    near_wt_mask = (df['wt_recovery'] >= 60) & (df[helix_column] >= 60)
    near_wt_group = df[near_wt_mask].copy()
    Y = len(near_wt_group)
    
    print(f"Near WT group: {Y} samples")
    
    # Load and process naive data (same as previous function)
    naive_data_list = []
    for naive_file in naive_csv_files:
        if os.path.exists(naive_file):
            try:
                naive_df = pd.read_csv(naive_file)
                naive_data_list.append(naive_df)
                print(f"Loaded naive file: {os.path.basename(naive_file)} with {len(naive_df)} rows")
            except Exception as e:
                print(f"Error loading {naive_file}: {e}")
    
    if not naive_data_list:
        print("No naive files could be loaded!")
        return
    
    combined_naive = pd.concat(naive_data_list, ignore_index=True)
    
    if filter_positive_dG and 'dG_separated' in combined_naive.columns:
        combined_naive = combined_naive[combined_naive['dG_separated'] <= 0].copy()
    
    if sequence_column in combined_naive.columns:
        combined_naive['wt_recovery'] = combined_naive[sequence_column].apply(
            lambda x: calculate_wt_recovery(x, wt_sequence)
        )
    
    if helix_column in combined_naive.columns:
        naive_exclude_mask = (combined_naive['wt_recovery'] >= 60) & (combined_naive[helix_column] >= 60)
        naive_pool = combined_naive[~naive_exclude_mask].copy()
    else:
        naive_pool = combined_naive.copy()
    
    # Sample Y samples from naive pool
    if len(naive_pool) >= Y:
        naive_group = naive_pool.sample(n=Y, random_state=42).copy()
    else:
        naive_group = naive_pool.copy()
        print(f"Warning: Only {len(naive_pool)} naive samples available, using all of them")
    
    print(f"Naive group sampled: {len(naive_group)} samples")
    
    # Create comparative plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    # colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    # colors = ['#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#606060', '#404040', '#202020', '#000000']
  
    from matplotlib.colors import LinearSegmentedColormap
    # custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    custom_cmap = grey_cmap()
    
    # Plot 1: Near WT group
    if len(near_wt_group) > 0:
        plot_data_1 = near_wt_group[[plddt_column, blosum62_column]].dropna()
        if len(plot_data_1) > 0:
            r1 = plot_data_1[plddt_column].corr(plot_data_1[blosum62_column])
            
            hexbin1 = ax1.hexbin(
                plot_data_1[plddt_column], 
                plot_data_1[blosum62_column],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            ax1.text(0.95, 0.95, f"r = {r1:.2f}\nn = {len(plot_data_1)}", 
                    transform=ax1.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            if len(plot_data_1) > 1:
                z = np.polyfit(plot_data_1[plddt_column], plot_data_1[blosum62_column], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_1[plddt_column].min(), plot_data_1[plddt_column].max(), 100)
                ax1.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    ax1.set_title('Near WT Group\n(WT recovery ≥ 60% & Helical ≥ 60%)', fontsize=25)
    ax1.set_xlabel('AF2 pLDDT', fontsize=25)
    ax1.set_ylabel('Blosum62 Score', fontsize=25)
    ax1.set_xlim(25, 100)
    ax1.grid(alpha=0.3)
    ax1.tick_params(direction='in', width=2.0, length=6)
    
    # Plot 2: Naive group
    if len(naive_group) > 0 and blosum62_column in naive_group.columns:
        plot_data_2 = naive_group[[plddt_column, blosum62_column]].dropna()
        if len(plot_data_2) > 0:
            r2 = plot_data_2[plddt_column].corr(plot_data_2[blosum62_column])
            
            hexbin2 = ax2.hexbin(
                plot_data_2[plddt_column], 
                plot_data_2[blosum62_column],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            ax2.text(0.95, 0.95, f"r = {r2:.2f}\nn = {len(plot_data_2)}", 
                    transform=ax2.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            if len(plot_data_2) > 1:
                z = np.polyfit(plot_data_2[plddt_column], plot_data_2[blosum62_column], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_2[plddt_column].min(), plot_data_2[plddt_column].max(), 100)
                ax2.plot(x_range, p(x_range), 'w-', linewidth=3)
        else:
            ax2.text(0.5, 0.5, 'No valid Blosum62 data\nfor Naive group', 
                    transform=ax2.transAxes, ha='center', va='center',
                    fontsize=16, bbox=dict(facecolor='white', alpha=0.7))
    
    ax2.set_title('Naive Group\n(Random sampling from initial designs)', fontsize=25)
    ax2.set_xlabel('AF2 pLDDT', fontsize=25)
    ax2.set_ylabel('Blosum62 Score', fontsize=25)
    ax2.set_xlim(25, 100)
    ax2.grid(alpha=0.3)
    ax2.tick_params(direction='in', width=2.0, length=6)
    
    # Add individual colorbars for each subplot
    if 'hexbin1' in locals():
        cbar1 = fig.colorbar(hexbin1, ax=ax1, shrink=0.8)
        cbar1.set_label('$log_{10}N$ [count]', fontsize=20)
    
    if 'hexbin2' in locals():
        cbar2 = fig.colorbar(hexbin2, ax=ax2, shrink=0.8)
        cbar2.set_label('$log_{10}N$ [count]', fontsize=20)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_comparative_blosum62.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Comparative Blosum62 plot saved as {plot_file}")
    
    if DISPLAY_PLOT:
        plt.show()
    
    plt.close(fig)

def create_comparative_percentage_helix_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                                            plddt_column=PLDDT_COLUMN, plot_width=15, plot_height=8, dpi=PLOT_DPI,
                                            filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                                            sequence_column="sequence", helix_column="percentage_helix",
                                            naive_csv_files=None):
    """
    Create a comparative plot showing pLDDT vs Percentage Helix for Near WT and Naive groups.
    """
    print(f"Creating comparative pLDDT vs Percentage Helix plot for file: {csv_file}")
    
    # Default naive CSV files if not provided
    if naive_csv_files is None:
        naive_csv_files = [
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
            '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
        ]
    
    # Close any existing plots
    plt.close('all')
    
    # Read the main CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check required columns
    required_columns = [plddt_column, sequence_column, helix_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        return
    
    # Apply dG filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] < 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Set up output directory
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Calculate WT recovery
    def calculate_wt_recovery(seq, wt_seq):
        if pd.isna(seq) or len(seq) != len(wt_seq):
            return np.nan
        matches = sum(s1 == s2 for s1, s2 in zip(seq, wt_seq))
        return (matches / len(wt_seq)) * 100
    
    df['wt_recovery'] = df[sequence_column].apply(lambda x: calculate_wt_recovery(x, wt_sequence))
    
    # Define Near WT group
    near_wt_mask = (df['wt_recovery'] >= 60) & (df[helix_column] >= 60)
    near_wt_group = df[near_wt_mask].copy()
    Y = len(near_wt_group)
    
    print(f"Near WT group: {Y} samples")
    
    # Load and process naive data (same as previous functions)
    naive_data_list = []
    for naive_file in naive_csv_files:
        if os.path.exists(naive_file):
            try:
                naive_df = pd.read_csv(naive_file)
                naive_data_list.append(naive_df)
                print(f"Loaded naive file: {os.path.basename(naive_file)} with {len(naive_df)} rows")
            except Exception as e:
                print(f"Error loading {naive_file}: {e}")
    
    if not naive_data_list:
        print("No naive files could be loaded!")
        return
    
    combined_naive = pd.concat(naive_data_list, ignore_index=True)
    
    if filter_positive_dG and 'dG_separated' in combined_naive.columns:
        combined_naive = combined_naive[combined_naive['dG_separated'] <= 0].copy()
    
    if sequence_column in combined_naive.columns:
        combined_naive['wt_recovery'] = combined_naive[sequence_column].apply(
            lambda x: calculate_wt_recovery(x, wt_sequence)
        )
    
    if helix_column in combined_naive.columns:
        naive_exclude_mask = (combined_naive['wt_recovery'] >= 60) & (combined_naive[helix_column] >= 60)
        naive_pool = combined_naive[~naive_exclude_mask].copy()
    else:
        naive_pool = combined_naive.copy()
    
    # Sample Y samples from naive pool
    if len(naive_pool) >= Y:
        naive_group = naive_pool.sample(n=Y, random_state=42).copy()
    else:
        naive_group = naive_pool.copy()
        print(f"Warning: Only {len(naive_pool)} naive samples available, using all of them")
    
    print(f"Naive group sampled: {len(naive_group)} samples")
    
    # Create comparative plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    # colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    # colors = ['#E0E0E0', '#C0C0C0', '#A0A0A0', '#808080', '#606060', '#404040', '#202020', '#000000']
  
    from matplotlib.colors import LinearSegmentedColormap
    # custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    custom_cmap = grey_cmap()
    
    # Plot 1: Near WT group
    if len(near_wt_group) > 0:
        plot_data_1 = near_wt_group[[plddt_column, helix_column]].dropna()
        if len(plot_data_1) > 0:
            r1 = plot_data_1[plddt_column].corr(plot_data_1[helix_column])
            
            hexbin1 = ax1.hexbin(
                plot_data_1[plddt_column], 
                plot_data_1[helix_column],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            ax1.text(0.95, 0.95, f"r = {r1:.2f}\nn = {len(plot_data_1)}", 
                    transform=ax1.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            if len(plot_data_1) > 1:
                z = np.polyfit(plot_data_1[plddt_column], plot_data_1[helix_column], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_1[plddt_column].min(), plot_data_1[plddt_column].max(), 100)
                ax1.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    ax1.set_title('Near WT Group\n(WT recovery ≥ 60% & Helical ≥ 60%)', fontsize=25)
    ax1.set_xlabel('AF2 pLDDT', fontsize=25)
    ax1.set_ylabel('Percentage Helix (%)', fontsize=25)
    ax1.set_xlim(25, 100)
    ax1.set_ylim(0, 100)
    ax1.grid(alpha=0.3)
    ax1.tick_params(direction='in', width=2.0, length=6)
    
    # Plot 2: Naive group
    if len(naive_group) > 0 and helix_column in naive_group.columns:
        plot_data_2 = naive_group[[plddt_column, helix_column]].dropna()
        if len(plot_data_2) > 0:
            r2 = plot_data_2[plddt_column].corr(plot_data_2[helix_column])
            
            hexbin2 = ax2.hexbin(
                plot_data_2[plddt_column], 
                plot_data_2[helix_column],
                gridsize=12, 
                cmap=custom_cmap,
                bins='log',
                mincnt=1
            )
            
            ax2.text(0.95, 0.95, f"r = {r2:.2f}\nn = {len(plot_data_2)}", 
                    transform=ax2.transAxes, ha='right', va='top',
                    bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'),
                    fontsize=20)
            
            if len(plot_data_2) > 1:
                z = np.polyfit(plot_data_2[plddt_column], plot_data_2[helix_column], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data_2[plddt_column].min(), plot_data_2[plddt_column].max(), 100)
                ax2.plot(x_range, p(x_range), 'w-', linewidth=3)
        else:
            ax2.text(0.5, 0.5, 'No valid Helix data\nfor Naive group', 
                    transform=ax2.transAxes, ha='center', va='center',
                    fontsize=16, bbox=dict(facecolor='white', alpha=0.7))
    
    ax2.set_title('Naive Group\n(Random sampling from initial designs)', fontsize=25)
    ax2.set_xlabel('AF2 pLDDT', fontsize=25)
    ax2.set_ylabel('Percentage Helix (%)', fontsize=25)
    ax2.set_xlim(25, 100)
    ax2.set_ylim(0, 100)
    ax2.grid(alpha=0.3)
    ax2.tick_params(direction='in', width=2.0, length=6)
    
    # Add individual colorbars for each subplot
    if 'hexbin1' in locals():
        cbar1 = fig.colorbar(hexbin1, ax=ax1, shrink=0.8)
        cbar1.set_label('$log_{10}N$ [count]', fontsize=20)
    
    if 'hexbin2' in locals():
        cbar2 = fig.colorbar(hexbin2, ax=ax2, shrink=0.8)
        cbar2.set_label('$log_{10}N$ [count]', fontsize=20)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_comparative_percentage_helix.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Comparative Percentage Helix plot saved as {plot_file}")
    
    if DISPLAY_PLOT:
        plt.show()
    
    plt.close(fig)

# Modified process_single_file function to include comparative plots
def process_single_file_with_comparisons(file_path, filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                                       sequence_column="sequence", property_column="Property_Matches",
                                       blosum62_column="Blosum62", helix_column="percentage_helix",
                                       overlay_image_path=None, image_alpha=0.3, image_extent=None,
                                       naive_csv_files=None):
    """
    Process a single CSV file with complete analysis including comparative plots
    
    Parameters:
    file_path (str): Path to the CSV file
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    wt_sequence (str): Reference wild-type sequence for recovery calculation
    sequence_column (str): Name of the column containing sequences in the CSV
    property_column (str): Name of the column containing property matches in the CSV
    blosum62_column (str): Name of the column containing Blosum62 scores in the CSV
    helix_column (str): Name of the column containing percentage helix in the CSV
    naive_csv_files (list): List of paths to naive CSV files for comparison
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return False
    
    print(f"\n{'='*50}")
    print(f"PROCESSING FILE: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    # Run the pLDDT distribution analysis
    stats, _ = analyze_plddt(file_path)
    
    if stats is None:
        print(f"Error: Failed to analyze {file_path}")
        return False
    
    # Create the XY coordinate subplots
    create_xy_subplots(file_path, 
                      overlay_image_path=overlay_image_path,
                      image_alpha=image_alpha,
                      image_extent=image_extent)
    
    # Create the original individual plots
    try:
        create_wt_recovery_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            wt_sequence=wt_sequence,
            sequence_column=sequence_column
        )
    except Exception as e:
        print(f"Error creating WT recovery plot: {e}")
    
    try:
        create_property_matches_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            property_column=property_column
        )
    except Exception as e:
        print(f"Error creating Property Matches plot: {e}")
    
    try:
        create_blosum62_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            blosum62_column=blosum62_column
        )
    except Exception as e:
        print(f"Error creating Blosum62 plot: {e}")
    
    try:
        create_percentage_helix_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            helix_column=helix_column
        )
    except Exception as e:
        print(f"Error creating Percentage Helix plot: {e}")
    
    # Create the NEW comparative plots
    print(f"\n{'='*30}")
    print(f"CREATING COMPARATIVE PLOTS")
    print(f"{'='*30}\n")
    
    try:
        create_comparative_wt_recovery_plot(
            file_path,
            filter_positive_dG=filter_positive_dG,
            wt_sequence=wt_sequence,
            sequence_column=sequence_column,
            helix_column=helix_column,
            naive_csv_files=naive_csv_files
        )
    except Exception as e:
        print(f"Error creating comparative WT recovery plot: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        create_comparative_blosum62_plot(
            file_path,
            filter_positive_dG=filter_positive_dG,
            wt_sequence=wt_sequence,
            sequence_column=sequence_column,
            helix_column=helix_column,
            blosum62_column=blosum62_column,
            naive_csv_files=naive_csv_files
        )
    except Exception as e:
        print(f"Error creating comparative Blosum62 plot: {e}")
        import traceback
        traceback.print_exc()
    
    # try:
    #     create_comparative_percentage_helix_plot(
    #         file_path,
    #         filter_positive_dG=filter_positive_dG,
    #         wt_sequence=wt_sequence,
    #         sequence_column=sequence_column,
    #         helix_column=helix_column,
    #         naive_csv_files=naive_csv_files
    #     )
    # except Exception as e:
    #     print(f"Error creating comparative Percentage Helix plot: {e}")
    #     import traceback
    #     traceback.print_exc()
    
    try:
        create_comparative_helix_turns_plot(
            csv_file=file_path,  # or just file_path if using positionally
            filter_positive_dG=filter_positive_dG,
            wt_sequence=wt_sequence,
            sequence_column=sequence_column,
            helix_column="percentage_helix",
            sequence_length=10,
            naive_csv_files=naive_csv_files
        )
    except Exception as e:
        print(f"Error creating comparative Helix Turns plot: {e}")
        
    
    # ADD THIS after create_comparative_percentage_helix_plot():
    try:
        create_comparative_helix_turns_plot(
            file_path,
            filter_positive_dG=filter_positive_dG,
            wt_sequence=wt_sequence,
            sequence_column=sequence_column,
            helix_column=helix_column,
            helix_turns_column="helix_turns",  # Adjust column name as needed
            naive_csv_files=naive_csv_files
        )
    except Exception as e:
        print(f"Error creating comparative Helix Turns plot: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*50}")
    print(f"FINISHED PROCESSING: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    return True

# Modified run_combined_analysis function to use the new comparative plots
def run_combined_analysis_with_comparisons():
    """Main function to run the combined CSV analysis with comparative plots"""
    
    # Define processing parameters
    FILTER_POSITIVE_dG = True
    WT_SEQUENCE = "DDFSKQLQQS"
    SEQUENCE_COLUMN = "sequence"
    PROPERTY_COLUMN = "Property_Matches"
    BLOSUM62_COLUMN = "Blosum62"
    HELICE_COLUMN = "percentage_helix"
    OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/mBG17_transparent.png'
    IMAGE_ALPHA = 1.0
    IMAGE_EXTENT = [-18, 22.3, -36.7, 6.3]
    
    # Define naive CSV files for comparison
    NAIVE_CSV_FILES = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
    ]
    
    # Determine which files to combine
    files_to_combine = []
    
    if COMBINE_ALL_COMMENTED_FILES:
        print("Mode: Combining all commented CSV files from script")
        files_to_combine = get_all_csv_files_from_script()
        
    elif COMBINE_DIRECTORY:
        print(f"Mode: Combining all CSV files in directory: {DIRECTORY_PATH}")
        print(f"Recursive search: {RECURSIVE_SEARCH}")
        if os.path.exists(DIRECTORY_PATH):
            files_to_combine = find_csv_files_in_directory(DIRECTORY_PATH, RECURSIVE_SEARCH)
        else:
            print(f"Error: Directory not found: {DIRECTORY_PATH}")
            return False
            
    elif COMBINE_CUSTOM_LIST:
        print("Mode: Combining custom file list")
        files_to_combine = CUSTOM_FILE_LIST
        
    else:
        print("Error: No combination mode selected!")
        return False
    
    if not files_to_combine:
        print("No files specified for combination!")
        return False
    
    # Step 1: Combine all CSV files
    combined_df, combined_file_path, stats = combine_csv_files(
        files_to_combine,
        COMBINED_OUTPUT_DIR,
        COMBINED_FILE_NAME,
        ADD_SOURCE_COLUMN,
        SOURCE_COLUMN_NAME
    )
    
    if combined_df is None:
        print("Failed to combine CSV files!")
        return False
    
    # Step 2: Analyze the combined dataset with comparative plots
    success = process_single_file_with_comparisons(
        combined_file_path,
        filter_positive_dG=FILTER_POSITIVE_dG,
        wt_sequence=WT_SEQUENCE,
        sequence_column=SEQUENCE_COLUMN,
        property_column=PROPERTY_COLUMN,
        blosum62_column=BLOSUM62_COLUMN,
        helix_column=HELICE_COLUMN,
        overlay_image_path=OVERLAY_IMAGE_PATH,
        image_alpha=IMAGE_ALPHA,
        image_extent=IMAGE_EXTENT,
        naive_csv_files=NAIVE_CSV_FILES
    )
    

    
    # Step 3: Create source file comparison plots (if source column was added)
    if ADD_SOURCE_COLUMN and success:
        create_source_comparison_plots(
            combined_file_path,
            SOURCE_COLUMN_NAME,
            'pLDDT',
            COMBINED_OUTPUT_DIR,
            filter_positive_dG=FILTER_POSITIVE_dG
        )
    
    print(f"\n{'='*60}")
    print(f"COMBINED ANALYSIS WITH COMPARISONS COMPLETE")
    print(f"{'='*60}")
    print(f"Combined dataset: {combined_file_path}")
    print(f"All outputs saved in: {COMBINED_OUTPUT_DIR}")
    print(f"Comparative plots created showing Near WT vs Naive groups")
    print(f"{'='*60}")
    
    return success

# Complete print_usage_summary function
def print_usage_summary():
    """Print a summary of how to use the new comparative plotting functions"""
    print("""
=== COMPARATIVE PLOTTING FUNCTIONS USAGE ===

The following new functions create side-by-side comparison plots:

1. create_comparative_wt_recovery_plot()
2. create_comparative_blosum62_plot() 
3. create_comparative_percentage_helix_plot()

Each function creates TWO subplots:
- Left: Near WT group (WT recovery ≥ 60% AND Helical ≥ 60%)
- Right: Naive group (Random sampling from initial designs, excluding Near WT)

The Naive group is sampled from these three files:
- mBG17_BB1_combined_data.csv
- mBG17_BB2_combined_data.csv  
- mBG17_BB3_combined_data.csv

Key features:
- Sample size Y is determined by the Near WT group size
- Same number of samples (Y) are randomly selected from the Naive pool
- Near WT samples are excluded from the Naive pool to avoid overlap
- Each plot shows correlation coefficient and sample size
- Consistent visual styling with hexbin plots and trend lines

To run the complete analysis with comparative plots:
1. Use run_combined_analysis_with_comparisons() instead of run_combined_analysis()
2. Or call process_single_file_with_comparisons() for individual files

The comparative plots will be saved with these suffixes:
- *_comparative_wt_recovery.svg
- *_comparative_blosum62.svg
- *_comparative_percentage_helix.svg
""")

# # Update the main execution block
# if __name__ == "__main__":
#     # Print usage summary
#     print_usage_summary()
    
#     # Choose which analysis to run:
    
#     # Option 1: Run the combined analysis WITH comparative plots (RECOMMENDED)
#     print("Running combined analysis with comparative plots...")
#     run_combined_analysis_with_comparisons()
    
#     # Option 2: Run the original combined analysis without comparative plots
#     # print("Running original combined analysis...")
#     # run_combined_analysis()
    
#     print("\nAnalysis complete! Check the output directory for all plots including:")
#     print("- Original individual plots")
#     print("- New comparative plots showing Near WT vs Naive groups")
#     print("- Source file comparison plots")

def create_amino_acid_position_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                                   sequence_column="sequence", plot_width=12, plot_height=8, dpi=PLOT_DPI,
                                   filter_positive_dG=True, expected_length=10):
    """
    Create a stacked bar chart showing amino acid frequency at each position in the sequences.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    sequence_column (str): Name of the column containing sequences in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    expected_length (int): Expected length of sequences (default: 10)
    
    Returns:
    None
    """
    print(f"Creating amino acid position analysis plot for file: {csv_file}")
    
    # Close any existing plots to ensure clean state
    plt.close('all')
    
    # Read the CSV file
    try:
        df = pd.read_csv(csv_file)
        file_name = os.path.basename(csv_file)
        print(f"Successfully read CSV {file_name} with {len(df)} rows")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    # Check if sequence column exists
    if sequence_column not in df.columns:
        print(f"Missing required column: {sequence_column}")
        print(f"Available columns: {', '.join(df.columns)}")
        return
    
    # Apply the dG_separated filter if requested
    # if filter_positive_dG and 'dG_separated' in df.columns:
    #     original_count = len(df)
    #     df = df[df['dG_separated'] < 0].copy()
    #     filtered_count = len(df)
    #     print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
    #     output_prefix = f"{output_prefix}_dG_filtered"
    
    # IMPORTANT: Filter data to keep only sequences with pLDDT ≥ 90
    original_count_plddt = len(df)
    df = df[df['pLDDT'] >= 90].copy()
    filtered_count_plddt = len(df)
    print(f"Filtered to keep only pLDDT ≥ 90: {original_count_plddt} → {filtered_count_plddt} sequences")
    
    if filtered_count_plddt == 0:
        print(f"No sequences found with pLDDT ≥ 90!")
        return
    
    # Add pLDDT filter indication to output prefix
    output_prefix = f"{output_prefix}_plddt90plus"
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Filter out invalid sequences and extract valid ones
    valid_sequences = []
    for seq in df[sequence_column].dropna():
        if isinstance(seq, str) and len(seq) == expected_length:
            # Check if sequence contains only valid amino acids
            valid_aas = set('ACDEFGHIKLMNPQRSTVWY')
            if all(aa in valid_aas for aa in seq.upper()):
                valid_sequences.append(seq.upper())
    
    if not valid_sequences:
        print(f"No valid {expected_length}-amino acid sequences found in the data!")
        return
    
    print(f"Found {len(valid_sequences)} valid {expected_length}aa sequences for analysis")
    
    # Import defaultdict and Counter for amino acid frequency analysis
    from collections import defaultdict, Counter
    
    # 1. Library Sequence Position Analysis - Amino Acid Frequency at Each Position
    position_data = defaultdict(Counter)
    for seq in valid_sequences:
        for pos, aa in enumerate(seq):
            position_data[pos][aa] += 1
    
    # Get all amino acid types present in the data
    aa_types = set()
    for pos_counter in position_data.values():
        aa_types.update(pos_counter.keys())
    aa_types = sorted(list(aa_types))
    
    print(f"Amino acids found in sequences: {', '.join(aa_types)}")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create positions list (1-indexed for display)
    positions = list(range(1, expected_length + 1))
    
    # Create color map for amino acids using Set3 colormap
    colors = plt.cm.Set3(np.linspace(0, 1, len(aa_types)))
    aa_colors = dict(zip(aa_types, colors))
    
    # Create stacked bar chart
    bottom = np.zeros(expected_length)
    
    for aa in aa_types:
        counts = [position_data[pos][aa] for pos in range(expected_length)]
        ax.bar(positions, counts, bottom=bottom, label=aa, 
               color=aa_colors[aa], alpha=0.8, edgecolor='white', linewidth=0.5)
        bottom += counts
    
    # Customize the plot
    ax.set_xlabel('Position', fontsize=25)
    ax.set_ylabel('Count in Library', fontsize=25)
    ax.set_title(f'Amino Acid Distribution Across Positions\n(Library: {len(valid_sequences):,} sequences)', fontsize=25)
    
    # Set x-axis ticks and labels
    ax.set_xticks(positions)
    ax.set_xticklabels([str(i) for i in positions])
    
    # Add legend outside the plot area
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=16)
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3)
    
    # Customize tick parameters
    ax.tick_params(
        direction='in',
        width=2.0,         
        length=6,
        labelsize=20
    )
    
    # Adjust layout to accommodate legend
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_amino_acid_positions.svg")
    plt.savefig(plot_file, format='svg', dpi=dpi, bbox_inches='tight')
    print(f"Amino acid position plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Update the process_single_file function to include the amino acid position plots
def process_single_file_with_aa_analysis(file_path, filter_positive_dG=True, wt_sequence="DDFSKQLQQS", 
                                        sequence_column="sequence", property_column="Property_Matches",
                                        blosum62_column="Blosum62", helix_column="percentage_helix",
                                        overlay_image_path=None, image_alpha=0.3, image_extent=None):
    """
    Process a single CSV file with complete analysis including amino acid position analysis
    
    Parameters:
    file_path (str): Path to the CSV file
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    wt_sequence (str): Reference wild-type sequence for recovery calculation
    sequence_column (str): Name of the column containing sequences in the CSV
    property_column (str): Name of the column containing property matches in the CSV
    blosum62_column (str): Name of the column containing Blosum62 scores in the CSV
    helix_column (str): Name of the column containing percentage helix in the CSV
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return False
    
    print(f"\n{'='*50}")
    print(f"PROCESSING FILE: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    # Run the pLDDT distribution analysis
    stats, _ = analyze_plddt(file_path)
    
    if stats is None:
        print(f"Error: Failed to analyze {file_path}")
        return False
    
    # Create the XY coordinate subplots
    create_xy_subplots(file_path, 
                      overlay_image_path=overlay_image_path,
                      image_alpha=image_alpha,
                      image_extent=image_extent)
    
    # Create the individual plots
    try:
        create_wt_recovery_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            wt_sequence=wt_sequence,
            sequence_column=sequence_column
        )
    except Exception as e:
        print(f"Error creating WT recovery plot: {e}")
    
    try:
        create_property_matches_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            property_column=property_column
        )
    except Exception as e:
        print(f"Error creating Property Matches plot: {e}")
    
    try:
        create_blosum62_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            blosum62_column=blosum62_column
        )
    except Exception as e:
        print(f"Error creating Blosum62 plot: {e}")
    
    try:
        create_percentage_helix_plot(
            file_path, 
            filter_positive_dG=filter_positive_dG,
            helix_column=helix_column
        )
    except Exception as e:
        print(f"Error creating Percentage Helix plot: {e}")
        
    try:
        create_helix_turns_plot(
            csv_file=file_path,  # Make sure to specify the csv_file parameter
            filter_positive_dG=filter_positive_dG,
            helix_column="percentage_helix",  # This should work now
            sequence_length=10
        )
    except Exception as e:
        print(f"Error creating Helix Turns plot: {e}")
        
    # NEW: Create amino acid position analysis plot
    print(f"\n{'='*30}")
    print(f"CREATING AMINO ACID POSITION ANALYSIS")
    print(f"{'='*30}\n")
    
    try:
        create_amino_acid_position_plot(
            file_path,
            filter_positive_dG=filter_positive_dG,
            sequence_column=sequence_column
        )
    except Exception as e:
        print(f"Error creating amino acid position plot: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*50}")
    print(f"FINISHED PROCESSING: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    return True

# Update the combined analysis function to include amino acid analysis
def run_combined_analysis_with_aa_analysis():
    """Main function to run the combined CSV analysis with amino acid position analysis"""
    
    # Define processing parameters
    FILTER_POSITIVE_dG = True
    WT_SEQUENCE = "DDFSKQLQQS"
    SEQUENCE_COLUMN = "sequence"
    PROPERTY_COLUMN = "Property_Matches"
    BLOSUM62_COLUMN = "Blosum62"
    HELICE_COLUMN = "percentage_helix"
    OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/mBG17_transparent.png'
    IMAGE_ALPHA = 1.0
    IMAGE_EXTENT = [-18, 22.3, -36.7, 6.3]
    
    # Determine which files to combine (using the same logic as before)
    files_to_combine = []
    
    if COMBINE_ALL_COMMENTED_FILES:
        print("Mode: Combining all commented CSV files from script")
        files_to_combine = get_all_csv_files_from_script()
        
    elif COMBINE_DIRECTORY:
        print(f"Mode: Combining all CSV files in directory: {DIRECTORY_PATH}")
        print(f"Recursive search: {RECURSIVE_SEARCH}")
        if os.path.exists(DIRECTORY_PATH):
            files_to_combine = find_csv_files_in_directory(DIRECTORY_PATH, RECURSIVE_SEARCH)
        else:
            print(f"Error: Directory not found: {DIRECTORY_PATH}")
            return False
            
    elif COMBINE_CUSTOM_LIST:
        print("Mode: Combining custom file list")
        files_to_combine = CUSTOM_FILE_LIST
        
    else:
        print("Error: No combination mode selected!")
        return False
    
    if not files_to_combine:
        print("No files specified for combination!")
        return False
    
    # Step 1: Combine all CSV files
    combined_df, combined_file_path, stats = combine_csv_files(
        files_to_combine,
        COMBINED_OUTPUT_DIR,
        COMBINED_FILE_NAME,
        ADD_SOURCE_COLUMN,
        SOURCE_COLUMN_NAME
    )
    
    if combined_df is None:
        print("Failed to combine CSV files!")
        return False
    
    # Step 2: Analyze the combined dataset with amino acid analysis
    success = process_single_file_with_aa_analysis(
        combined_file_path,
        filter_positive_dG=FILTER_POSITIVE_dG,
        wt_sequence=WT_SEQUENCE,
        sequence_column=SEQUENCE_COLUMN,
        property_column=PROPERTY_COLUMN,
        blosum62_column=BLOSUM62_COLUMN,
        helix_column=HELICE_COLUMN,
        overlay_image_path=OVERLAY_IMAGE_PATH,
        image_alpha=IMAGE_ALPHA,
        image_extent=IMAGE_EXTENT
    )
    
    # Step 3: Create source file comparison plots (if source column was added)
    if ADD_SOURCE_COLUMN and success:
        create_source_comparison_plots(
            combined_file_path,
            SOURCE_COLUMN_NAME,
            'pLDDT',
            COMBINED_OUTPUT_DIR,
            filter_positive_dG=FILTER_POSITIVE_dG
        )
        
    
    
    print(f"\n{'='*60}")
    print(f"COMBINED ANALYSIS WITH AMINO ACID ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Combined dataset: {combined_file_path}")
    print(f"All outputs saved in: {COMBINED_OUTPUT_DIR}")
    print(f"New amino acid position analysis plot created:")
    print(f"  - *_amino_acid_positions.svg (percentage-based stacked bar chart)")
    print(f"{'='*60}")
    
# Updated print_usage_summary function
def print_usage_summary():
    """Print a summary of how to use all the plotting functions"""
    print("""
=== COMPREHENSIVE PLOTTING FUNCTIONS USAGE ===

This script now includes the following analysis and plotting functions:

1. BASIC ANALYSIS:
   - analyze_plddt(): pLDDT distribution analysis
   - create_xy_subplots(): Spatial distribution plots

3. SEQUENCE ANALYSIS:
   - create_wt_recovery_plot(): WT sequence recovery
   - create_property_matches_plot(): Property conservation
   - create_blosum62_plot(): BLOSUM62 similarity scores
   - create_percentage_helix_plot(): Secondary structure analysis

4. NEW: AMINO ACID POSITION ANALYSIS:
   - create_amino_acid_position_plot(): AA percentage at each position (stacked bar chart)

5. COMPARATIVE ANALYSIS:
   - create_comparative_wt_recovery_plot(): Near WT vs Naive groups
   - create_comparative_blosum62_plot(): Near WT vs Naive groups  
   - create_comparative_percentage_helix_plot(): Near WT vs Naive groups

6. COMBINATION UTILITIES:
   - combine_csv_files(): Merge multiple CSV files
   - create_source_comparison_plots(): Compare data sources

MAIN EXECUTION FUNCTIONS:
- run_combined_analysis_with_aa_analysis(): Complete analysis with AA position plots
- process_single_file_with_aa_analysis(): Single file with AA position plots

NEW AMINO ACID POSITION ANALYSIS FEATURES:
- Analyzes 10aa sequences from the 'sequence' column
- Creates a single stacked bar chart showing AA percentage distribution across positions
- Y-axis: Percentage (0-100%), X-axis: Positions (1-10)
- Filters sequences to ensure valid 10aa length and standard amino acids
- Shows most common AA at each position with statistics
- Saves as: *_amino_acid_positions.svg

The amino acid plot follows your requested style with:
- Single stacked bar chart with Set3 colormap
- Y-axis: Percentage (0-100%), X-axis: Position-wise analysis (1-10)
- Legend positioned outside the plot area
- Summary statistics printed to console
- Consistent styling with other plots in the script
""")

# Updated main execution block
if __name__ == "__main__":
    # Print usage summary
    print_usage_summary()
    
    # Choose which analysis to run:
    
    # Option 1: Run the combined analysis WITH amino acid position analysis (RECOMMENDED)
    print("Running combined analysis with amino acid position analysis...")
    run_combined_analysis_with_aa_analysis()
    
    # Option 2: For single file analysis with amino acid plots
    # single_file = '/path/to/your/file.csv'
    # process_single_file_with_aa_analysis(single_file)
    
    print("\nAnalysis complete! Check the output directory for all plots including:")
    print("- Original individual plots")
    print("- Rosetta metric correlation plots")
    print("- Sequence analysis plots")
    print("- NEW: Amino acid position analysis plot")
    print("- Source file comparison plots")



#%%
