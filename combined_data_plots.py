#%%
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
# from scipy import stats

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

# ======= USER CONFIGURATION SECTION =======
# Edit these variables to customize the script

INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files/mBG17_BB1_combined_data.csv'
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/all_files'  # Set to None to use same directory as input file

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/af_reprediction_pdbs_2000_all_files/mBG17_BB1_af_repredict_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/ProteinMPNN4_2000designs_10aa_06032024/af_reprediction_pdbs_2000_all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0_SeqAlign/all_files/mBG17_BB1_LIB1_seqalign_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6144_AF2_001_LIB1_from_2000_LIB0_SeqAlign/all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/all_files/mBG17_BB1_LIB1_mmalign_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/6912_AF2_001_LIB1_from_2000_LIB0_MMalign/all_files'

# INPUT_FILE ='/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/all_files/mBG17_BB1_deduplicated_LIB1_mmalign_combined_data_10368.csv'
# OUTPUT_DIR ='/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB1/10368_AF2_001_LIB1_from_2000_deDuplicateLIB0_MMalign/all_files'

# INPUT_FILE ='/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/all_files/mBG17_BB1_deduplicated_LIB1_seqalign_combined_data_3888.csv'
# OUTPUT_DIR ='/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB1/3888_AF2_001_LIB1_from_2000_deDuplicateLIB0_SeqAlign/all_files'


# INPUT_FILE ='/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files'  # Set to None to use same directory as input file

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet'  # Set to None to use same directory as input file

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet/BB3_finenet_combined_data_1330.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet2/BB3_finenet2_combined_data_950.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet2'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files/mBG17_BB4_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/af_reprediction_pdbs_2000_all_files/mBG17_BB4_af_repredict_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/af_reprediction_pdbs_2000_all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB5/all_files/mBG17_BB5_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB5/all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB6/all_files/mBG17_BB6_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB6/all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB7/all_files/mBG17_BB7_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB7/all_files'

# INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-1//all_files/mBG17_BB9-1_combined_data.csv'
# OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB9/mBG17_BB9-1/all_files'

INPUT_FILE = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1//all_files/mBG17_BB10-1_combined_data.csv'
OUTPUT_DIR = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files'

# # Set to None to use same directory as input file, or specify a path
# Column containing pLDDT values
PLDDT_COLUMN = 'pLDDT'  # Change this to match your CSV column name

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

def analyze_plddt_with_bootstrap(csv_file, plddt_column='pLDDT', output_dir=None, output_prefix=None, 
                                threshold=THRESHOLD, plot_width=10, plot_height=6, 
                                dpi=300, save_csv=True, custom_title=None,
                                n_bootstrap=1000, confidence_level=0.95):
    """
    Analyze pLDDT values from a CSV file with bootstrapping for confidence intervals
    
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
    n_bootstrap (int): Number of bootstrap samples
    confidence_level (float): Confidence level for bootstrap intervals (e.g., 0.95 for 95%)
    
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
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Remove NaN values for analysis
    plddt_values = df[plddt_column].dropna()
    
    if len(plddt_values) == 0:
        print("No valid pLDDT values found in the dataset.")
        return None, None
    
    # Calculate basic statistics
    values_over_threshold = (plddt_values >= threshold).sum()
    total_values = len(plddt_values)
    percentage_over_threshold = (values_over_threshold / total_values) * 100
    
    mean_plddt = plddt_values.mean()
    median_plddt = plddt_values.median()
    
    # Bootstrap analysis for percentage over threshold
    print(f"Performing bootstrap analysis with {n_bootstrap} samples...")
    
    def bootstrap_percentage(data, threshold, n_samples=n_bootstrap):
        """Bootstrap sampling to get confidence interval for percentage over threshold"""
        bootstrap_percentages = []
        n_data = len(data)
        
        for _ in range(n_samples):
            # Resample with replacement
            bootstrap_sample = np.random.choice(data, size=n_data, replace=True)
            # Calculate percentage over threshold for this sample
            pct = (bootstrap_sample >= threshold).sum() / n_data * 100
            bootstrap_percentages.append(pct)
        
        return np.array(bootstrap_percentages)
    
    # Perform bootstrap
    bootstrap_percentages = bootstrap_percentage(plddt_values.values, threshold)
    
    # Calculate confidence intervals
    alpha = 1 - confidence_level
    lower_ci = np.percentile(bootstrap_percentages, 100 * alpha/2)
    upper_ci = np.percentile(bootstrap_percentages, 100 * (1 - alpha/2))
    
    print(f"Bootstrap results for % ≥ {threshold}:")
    print(f"  Original: {percentage_over_threshold:.2f}%")
    print(f"  Bootstrap mean: {bootstrap_percentages.mean():.2f}%")
    print(f"  {confidence_level*100:.0f}% CI: [{lower_ci:.2f}%, {upper_ci:.2f}%]")
    
    # Create distribution plot
    plt.figure(figsize=(plot_width, plot_height))
    
    # Create a histogram with KDE
    ax = sns.histplot(plddt_values, kde=True, color='dodgerblue', label=f'pLDDT Distribution')
    
    # Add vertical lines for mean and median
    plt.axvline(x=mean_plddt, color='red', linestyle='-', linewidth=2, label=f'Mean: {mean_plddt:.1f}')
    plt.axvline(x=median_plddt, color='orange', linestyle='-', linewidth=2, label=f'Median: {median_plddt:.1f}')
    
    # Add a vertical line at pLDDT threshold
    plt.axvline(x=threshold, color='purple', linestyle='--', linewidth=2, label=f'Threshold: {threshold}')
    
    # Add text annotation for percentage over threshold with bootstrap CI
    # text_content = (f'{percentage_over_threshold:.2f}% values ≥ {threshold}\n'
    #                f'Bootstrap {confidence_level*100:.0f}% CI:\n'
    #                f'[{lower_ci:.2f}%, {upper_ci:.2f}%]')
    
    text_content = (f'{percentage_over_threshold:.2f}% values ≥ {threshold}\n'
                   f'Bootstrap {confidence_level*100:.0f}% CI:')
    
    plt.text(0.63, 0.56, text_content, 
             transform=plt.gca().transAxes, fontsize=20,
             bbox=dict(facecolor='white', alpha=0.8),
             verticalalignment='top')
    
    # Customize the plot
    plot_title = custom_title if custom_title else f'Distribution of {plddt_column} Values'
    plt.xlabel(f'{plddt_column} Score', fontsize=25)
    plt.ylabel('Frequency', fontsize=25)
    
    ax.tick_params(
        direction='in',
        width=2.0,         
        length=6)
    
    plt.legend(loc='upper right', fontsize=20)
    plt.grid(alpha=0.3)
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_plddt_distribution_bootstrap.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    plt.show()
    
    # Calculate statistics including bootstrap results
    stats = {
        'Min': plddt_values.min(),
        'Max': plddt_values.max(),
        'Mean': mean_plddt,
        'Median': median_plddt,
        'Std': plddt_values.std(),
        f'% over {threshold}': percentage_over_threshold,
        f'Bootstrap_mean_% over {threshold}': bootstrap_percentages.mean(),
        f'Bootstrap_CI_lower_{confidence_level*100:.0f}%': lower_ci,
        f'Bootstrap_CI_upper_{confidence_level*100:.0f}%': upper_ci,
        'Bootstrap_samples': n_bootstrap,
        'Confidence_level': confidence_level
    }
    
    # Calculate percentage in different quality bands with bootstrap
    bands = [
        ('Very high', 90),
        ('High', 70),
        ('Medium', 50)
    ]
    
    for label, band_threshold in bands:
        # Original percentage
        count = (plddt_values >= band_threshold).sum()
        pct = (count / total_values) * 100
        stats[f'{label} confidence'] = pct
        
        # Bootstrap for this band
        if label == 'Very high':  # Only do bootstrap for very high confidence as example
            bootstrap_band = bootstrap_percentage(plddt_values.values, band_threshold)
            band_lower_ci = np.percentile(bootstrap_band, 100 * alpha/2)
            band_upper_ci = np.percentile(bootstrap_band, 100 * (1 - alpha/2))
            
            stats[f'{label} confidence_bootstrap_mean'] = bootstrap_band.mean()
            stats[f'{label} confidence_CI_lower'] = band_lower_ci
            stats[f'{label} confidence_CI_upper'] = band_upper_ci
    
    # Calculate low confidence
    low_count = (plddt_values < 50).sum()
    stats['Low confidence'] = (low_count / total_values) * 100
    
    # Save statistics to CSV if requested
    if save_csv:
        stats_df = pd.DataFrame([stats])
        stats_file = os.path.join(output_dir, f"{output_prefix}_plddt_stats_bootstrap.csv")
        stats_df.to_csv(stats_file, index=False)
        print(f"Statistics saved as {stats_file}")
        
        # Also save bootstrap samples for further analysis
        bootstrap_df = pd.DataFrame({
            f'bootstrap_pct_over_{threshold}': bootstrap_percentages
        })
        bootstrap_file = os.path.join(output_dir, f"{output_prefix}_bootstrap_samples.csv")
        bootstrap_df.to_csv(bootstrap_file, index=False)
        print(f"Bootstrap samples saved as {bootstrap_file}")
    
    # Print statistics to console
    print_stats_with_bootstrap(stats, plddt_column, threshold, confidence_level)
    
    # Return the statistics and dataframe
    return stats, df

def print_stats_with_bootstrap(stats, column_name, threshold, confidence_level):
    """Print nicely formatted statistics including bootstrap results"""
    print(f"\nSummary Statistics for {column_name}:")
    print(f"Min: {stats['Min']:.2f}")
    print(f"Max: {stats['Max']:.2f}")
    print(f"Mean: {stats['Mean']:.2f}")
    print(f"Median: {stats['Median']:.2f}")
    print(f"Std: {stats['Std']:.2f}")
    
    print(f"\nThreshold Analysis (≥ {threshold}):")
    print(f"Original percentage: {stats[f'% over {threshold}']:.2f}%")
    print(f"Bootstrap mean: {stats[f'Bootstrap_mean_% over {threshold}']:.2f}%")
    print(f"Bootstrap {confidence_level*100:.0f}% CI: [{stats[f'Bootstrap_CI_lower_{confidence_level*100:.0f}%']:.2f}%, {stats[f'Bootstrap_CI_upper_{confidence_level*100:.0f}%']:.2f}%]")
    
    print("\nQuality Distribution:")
    print(f"Very high confidence (pLDDT >= 90): {stats['Very high confidence']:.2f}%")
    if 'Very high confidence_bootstrap_mean' in stats:
        print(f"  Bootstrap mean: {stats['Very high confidence_bootstrap_mean']:.2f}%")
        print(f"  Bootstrap CI: [{stats['Very high confidence_CI_lower']:.2f}%, {stats['Very high confidence_CI_upper']:.2f}%]")
    
    print(f"High confidence (70 <= pLDDT < 90): {stats['High confidence']:.2f}%")
    print(f"Medium confidence (50 <= pLDDT < 70): {stats['Medium confidence']:.2f}%")
    print(f"Low confidence (pLDDT < 50): {stats['Low confidence']:.2f}%")

# Example usage function that can replace the original analyze_plddt function
def enhanced_analyze_plddt(csv_file, plddt_column='pLDDT', output_dir=None, output_prefix=None, 
                          threshold=THRESHOLD, plot_width=10, plot_height=6, 
                          dpi=300, save_csv=True, custom_title=None,
                          n_bootstrap=1000, confidence_level=0.95):
    """
    Enhanced version of analyze_plddt with bootstrap analysis and mean/median on plot
    This function can be used as a drop-in replacement for the original analyze_plddt function
    """
    return analyze_plddt_with_bootstrap(
        csv_file=csv_file,
        plddt_column=plddt_column,
        output_dir=output_dir,
        output_prefix=output_prefix,
        threshold=threshold,
        plot_width=plot_width,
        plot_height=plot_height,
        dpi=dpi,
        save_csv=save_csv,
        custom_title=custom_title,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level
    )

def create_xy_subplots(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                    plddt_column=PLDDT_COLUMN, threshold=THRESHOLD, 
                    plot_width=20, plot_height=8, dpi=PLOT_DPI,
                    overlay_image_path=None, image_alpha=0.3, 
                    image_extent=None):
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
    overlay_image_path (str): Path to PNG image file to use as overlay on top of data (optional)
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
    plot_file = os.path.join(output_dir, f"{output_prefix}_xy_subplots.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

def create_rosetta_correlation_plots(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                              plddt_column=PLDDT_COLUMN, plot_width=20, plot_height=12, dpi=PLOT_DPI,
                              filter_positive_dG=False):  # New parameter
    """
    Create a 2x3 subplot figure of hexbin plots comparing pLDDT with various Rosetta metrics.
    Each subplot shows the correlation between pLDDT and a Rosetta metric with a fitted line.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    
    Returns:
    None
    """
    print(f"Creating Rosetta metric correlation plots for file: {csv_file}")
    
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
    required_columns = [plddt_column, 'dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']
    
    # Check which columns are missing
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print("Please ensure your CSV contains all required Rosetta metrics.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG:
        original_count = len(df)
        df = df[df['dG_separated'] <= 0].copy()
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
    
    # Define the metrics to plot
    plot_metrics = [
        ('dG_separated', 'dG_separated'),
        ('dSASA_int', 'dSASA'),
        ('dG_separated/dSASAx100', 'dG_separatedx100\n  dSASA'),
        ('sc_value', 'sc_value'),
        ('hbonds_int', 'hbonds_int'),
        ('hbond_E_fraction', 'hbond_E_fraction')
    ]
    
    # Create figure with 2x3 subplots and space for colorbar
    fig, axes = plt.subplots(2, 3, figsize=(plot_width, plot_height), sharey=False)
    fig.subplots_adjust(right=0.9)  # Make room for colorbar
    
    # Flatten the axes for easier iteration
    axes_flat = axes.flatten()
    
    # Create a colormap for density
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)

    
    # For each metric, create a hexbin plot in the corresponding subplot
    for i, (metric_col, metric_title) in enumerate(plot_metrics):
        ax = axes_flat[i]
        
        # Drop NaN values
        plot_data = df[[plddt_column, metric_col]].dropna()
        
        if len(plot_data) == 0:
            print(f"Warning: No valid data for {metric_col} plot")
            continue
        
        # Calculate correlation coefficient
        r = plot_data[plddt_column].corr(plot_data[metric_col])
        
        # Create hexbin plot
        hexbin = ax.hexbin(
            plot_data[plddt_column], 
            plot_data[metric_col],
            gridsize=12, 
            cmap=custom_cmap,
            bins='log',  # Logarithmic binning for better visualization
            mincnt=1
        )
        
        # Add a title with the metric name
        ax.set_title(metric_title, fontsize=25)
        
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
            z = np.polyfit(plot_data[plddt_column], plot_data[metric_col], 1)
            p = np.poly1d(z)
            x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
            ax.plot(x_range, p(x_range), 'w-', linewidth=5)
        
        # Set labels
        ax.set_xlabel("AF2 pLDDT", fontsize=25)
        
        # Only show y-label for the leftmost plots to avoid redundancy
        if i % 3 == 0:
            ax.set_ylabel(metric_title, fontsize=25)
        
        # Set x-axis limits
        ax.set_xlim(0, 100)
        if metric_col == 'hbonds_int':
            ax.set_ylim(-5, 20)
        
        # Add grid
        ax.grid(alpha=0.3)
        ax.tick_params(
        direction='in',
        width=2.0,         
        length=6)
    
    # Add a common colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
    cbar = fig.colorbar(hexbin, cax=cbar_ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Set a tight layout for the subplots
    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust rect to accommodate colorbar
    
    # Add the filename as a suptitle
    filter_text = " (dG_separated ≤ 0 only)" if filter_positive_dG else ""
    # plt.suptitle(f"Rosetta Metrics vs AF2 pLDDT{filter_text}", fontsize=16)
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_rosetta_metrics.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Modified function to create combined metric with physical interpretability
def create_combined_rosetta_metric(df, plddt_column='pLDDT'):
    """
    Create a combined Rosetta metric that combines dG_separated, sc_value, hbonds_int, and dSASA
    to maximize correlation with AF2 pLDDT while maintaining physical interpretability.
    
    Parameters:
    df (DataFrame): DataFrame containing the Rosetta metrics
    plddt_column (str): Name of the pLDDT column in the CSV
    
    Returns:
    DataFrame: Original DataFrame with new 'combined_score' column added
    """
    print("Creating combined Rosetta metric with physical interpretability...")
    
    # Check if required columns exist
    required_columns = ['dG_separated', 'sc_value', 'hbonds_int', 'dSASA_int']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Missing required columns for combined metric: {', '.join(missing_columns)}")
        return df
    
    # Create a copy of the dataframe
    df_with_combined = df.copy()
    
    # Calculate hydrogen bond density (hbonds per unit surface area)
    # This represents how efficiently the structure forms hydrogen bonds
    
    df_with_combined['hbond_density'] = df_with_combined['hbonds_int'] / df_with_combined['dSASA_int']
    # Normalize each metric to 0-1 range for equal weighting in combined score
    metrics_to_normalize = {
        # For dG_separated, lower (more negative) values are better, use negative of normalized values
        'dG_separated': {'better': 'lower', 'weight': 0.4, 'description': 'Binding energy between chains (thermodynamic stability)'},
        # For sc_value (side chain packing), higher values are better
        'sc_value': {'better': 'higher', 'weight': 0.25, 'description': 'Quality of side-chain packing (structural complementarity)'},
        # For hbonds_int (internal hydrogen bonds), higher values are better
        'hbonds_int': {'better': 'higher', 'weight': 0.2, 'description': 'Number of internal hydrogen bonds (structural stability)'},
        # For dSASA (buried surface area), higher values might be better
        'dSASA_int': {'better': 'higher', 'weight': 0.15, 'description': 'Buried surface area (extent of interface)'}
    }

    # Perform normalization
    for metric, info in metrics_to_normalize.items():
        norm_col = f"{metric}_norm"
        df_with_combined[norm_col] = df_with_combined[metric]
        
        # Skip normalization if all values are the same
        if df_with_combined[metric].max() == df_with_combined[metric].min():
            continue
            
        if info['better'] == 'lower':
            # For metrics where lower values are better, negate the normalized value
            df_with_combined[norm_col] = -(df_with_combined[metric] - df_with_combined[metric].min()) / (df_with_combined[metric].max() - df_with_combined[metric].min())
        else:
            # For metrics where higher values are better
            df_with_combined[norm_col] = (df_with_combined[metric] - df_with_combined[metric].min()) / (df_with_combined[metric].max() - df_with_combined[metric].min())
    # Create physically interpretable combined score
    df_with_combined['combined_score'] = (
        metrics_to_normalize['dG_separated']['weight'] * df_with_combined['dG_separated_norm'] + 
        metrics_to_normalize['sc_value']['weight'] * df_with_combined['sc_value_norm'] + 
        metrics_to_normalize['hbonds_int']['weight'] * df_with_combined['hbonds_int_norm'] + 
        metrics_to_normalize['dSASA_int']['weight'] * df_with_combined['dSASA_int_norm']
    )
    # Store the formula for reference
    formula = (
        f"{metrics_to_normalize['dG_separated']['weight']} × dG_separated_norm + "
        f"{metrics_to_normalize['sc_value']['weight']} × sc_value_norm + "
        f"{metrics_to_normalize['hbonds_int']['weight']} × hbonds_int_norm + "
        f"{metrics_to_normalize['dSASA_int']['weight']} × dSASA_int_norm"
    )
    
    # Add formula as a column for reference
    df_with_combined['combined_score_formula'] = formula
    
    # Calculate correlation with pLDDT
    corr = df_with_combined[plddt_column].corr(df_with_combined['combined_score'])
    print(f"Correlation of physically interpretable combined metric with {plddt_column}: {corr:.4f}")
    
    # Print physical interpretation of the combined score
    print("\nPhysical interpretation of the combined score:")
    for metric, info in metrics_to_normalize.items():
        print(f"{metric} ({info['weight']*100:.0f}% weight): {info['description']}")
    
    print("\nThe combined score balances:")
    print("- Thermodynamic stability (dG_separated)")
    print("- Structural quality (sc_value, hbonds_int)")
    print("- Interface geometry (dSASA)")
    print("\nEach component represents a different physical aspect of protein structure quality,")
    print("avoiding redundancy while capturing the key determinants of well-folded proteins.")
    
    return df_with_combined

# New function to create a plot of the combined metric
def create_combined_metric_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                              plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                              filter_positive_dG=False):
    """
    Create a single plot comparing pLDDT with the combined Rosetta metric.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    
    Returns:
    None
    """
    print(f"Creating Combined Metric correlation plot for file: {csv_file}")
    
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
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG:
        original_count = len(df)
        df = df[df['dG_separated'] <= 0].copy()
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
    
    # Create the combined metric
    df_with_combined = create_combined_rosetta_metric(df, plddt_column)
    
    # Create a figure with a single plot
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create a colormap for density - same as in other plots
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
    # Drop NaN values
    plot_data = df_with_combined[[plddt_column, 'combined_score']].dropna()
    
    if len(plot_data) == 0:
        print(f"Warning: No valid data for combined score plot")
        return
    
    # Calculate correlation coefficient
    r = plot_data[plddt_column].corr(plot_data['combined_score'])
    
    # Create hexbin plot
    hexbin = ax.hexbin(
        plot_data[plddt_column], 
        plot_data['combined_score'],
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
        z = np.polyfit(plot_data[plddt_column], plot_data['combined_score'], 1)
        p = np.poly1d(z)
        x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    # Set labels
    ax.set_xlabel("AF2 pLDDT", fontsize=25)
    ax.set_ylabel("Combined Score", fontsize=25)
    
    # Set x-axis limits
    ax.set_xlim(0, 100)
    
    ax.tick_params(
    direction='in',
    width=2.0,         
    length=6)
    
    # Add grid
    ax.grid(alpha=0.3)
    
    # Add a colorbar
    cbar = fig.colorbar(hexbin, ax=ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Add a formula and weights explanation - get from the dataframe
    if 'combined_score_formula' in df_with_combined.columns:
        formula_text = df_with_combined['combined_score_formula'].iloc[0]
    else:
        formula_text = (
            "Combined Score = 0.5 × dG_separated_norm + "
            "0.25 × sc_value_norm + 0.25 × hbonds_int_norm"
        )
    
    fig.text(0.5, 0.02, formula_text, ha='center', fontsize=16,
             bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'))
    
    # Set a tight layout
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    # Add the filename as a suptitle
    filter_text = " (dG_separated ≤ 0 only)" if filter_positive_dG else ""
    # plt.suptitle(f"Combined Rosetta Metric vs AF2 pLDDT{filter_text}", fontsize=16)
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_combined_metric.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Function to create 7-panel plot (original 6 + combined)
def create_all_metrics_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                          plddt_column=PLDDT_COLUMN, plot_width=20, plot_height=16, dpi=PLOT_DPI,
                          filter_positive_dG=False):
    """
    Create a 3x3 subplot figure (with one blank panel) comparing pLDDT with various Rosetta metrics
    and the combined metric.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    
    Returns:
    None
    """
    print(f"Creating All Metrics correlation plots for file: {csv_file}")
    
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
    required_columns = [plddt_column, 'dG_separated', 'dSASA_int', 'sc_value', 'hbonds_int', 'hbond_E_fraction']
    
    # Check which columns are missing
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print("Please ensure your CSV contains all required Rosetta metrics.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG:
        original_count = len(df)
        df = df[df['dG_separated'] <= 0].copy()
        filtered_count = len(df)
        print(f"Filtered out {original_count - filtered_count} data points with dG_separated > 0")
        print(f"Remaining data points: {filtered_count}")
        
        # Add filter indication to output prefix
        output_prefix = f"{output_prefix}_dG_filtered"
    
    # Create the combined metric
    df = create_combined_rosetta_metric(df, plddt_column)
    
    # Set up output directory and prefix
    if output_dir is None:
        output_dir = os.path.dirname(csv_file) or '.'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
        
    if output_prefix is None:
        output_prefix = os.path.splitext(os.path.basename(csv_file))[0]
    
    # Define the metrics to plot (including combined)
    plot_metrics = [
        ('dG_separated', 'dG_separated'),
        ('dSASA_int', 'dSASA'),
        ('dG_separated/dSASAx100', 'dG_separatedx100\n  dSASA'),
        ('sc_value', 'sc_value'),
        ('hbonds_int', 'hbonds_int'),
        ('hbond_E_fraction', 'hbond_E_fraction'),
        ('combined_score', 'Combined\nScore')
    ]
    
    # Create a 3x3 grid for 7 plots (with 2 empty cells)
    fig, axes = plt.subplots(3, 3, figsize=(plot_width, plot_height))
    fig.subplots_adjust(right=0.9)  # Make room for colorbar
    
    # Flatten the axes for easier iteration
    axes_flat = axes.flatten()
    
    # Hide the extra subplots (8th and 9th)
    axes_flat[7].set_visible(False)
    axes_flat[8].set_visible(False)
    
    # Create a colormap for density
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
    # For each metric, create a hexbin plot in the corresponding subplot
    for i, (metric_col, metric_title) in enumerate(plot_metrics):
        ax = axes_flat[i]
        
        # For metrics that need calculation
        # if metric_col == '100/dSASA':
        #     df['100/dSASA'] = 100 / df['dSASA']
        #     metric_col = '100/dSASA'
        # elif metric_col == 'dG_separated/dSASA*100':
        #     df['dG_separated/dSASA*100'] = df['dG_separated'] / df['dSASA'] * 100
        #     metric_col = 'dG_separated/dSASA*100'
        
        # Drop NaN values
        plot_data = df[[plddt_column, metric_col]].dropna()
        
        if len(plot_data) == 0:
            print(f"Warning: No valid data for {metric_col} plot")
            continue
        
        # Calculate correlation coefficient
        r = plot_data[plddt_column].corr(plot_data[metric_col])
        
        # Create hexbin plot
        hexbin = ax.hexbin(
            plot_data[plddt_column], 
            plot_data[metric_col],
            gridsize=12, 
            cmap=custom_cmap,
            bins='log',  # Logarithmic binning for better visualization
            mincnt=1
        )
        
        # Add a title with the metric name
        ax.set_title(metric_title, fontsize=16)
        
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
            z = np.polyfit(plot_data[plddt_column], plot_data[metric_col], 1)
            p = np.poly1d(z)
            x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
            ax.plot(x_range, p(x_range), 'w-', linewidth=3)
        
        # Set labels
        ax.set_xlabel("AF2 pLDDT", fontsize=25)
        
        # Only show y-label for the leftmost plots to avoid redundancy
        if i % 3 == 0:
            ax.set_ylabel(metric_title, fontsize=25)
        
        # Set x-axis limits
        ax.set_xlim(0, 100)
        
        # Add grid
        ax.grid(alpha=0.3)
        
        ax.tick_params(
        direction='in',
        width=2.0,         
        length=6)
        
        # Make the combined score plot stand out
        if metric_col == 'combined_score':
            # Add a colored box around the combined score plot
            for spine in ax.spines.values():
                spine.set_linewidth(3)
                spine.set_color('blue')
            
            # Make the background slightly different
            ax.set_facecolor('#f0f0ff')
    
    # Add a common colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
    cbar = fig.colorbar(hexbin, cax=cbar_ax)
    cbar.set_label('$log_{10}N$ [count]', fontsize=25)
    
    # Add formula for combined metric
    formula_text = (
        "Combined Score = 0.5 × dG_separated_norm + "
        "0.25 × sc_value_norm + 0.25 × hbonds_int_norm"
    )
    
    fig.text(0.5, 0.02, formula_text, ha='center', fontsize=25,
             bbox=dict(facecolor='white', alpha=0.7, boxstyle='round'))
    
    # Set a tight layout for the subplots
    plt.tight_layout(rect=[0, 0.05, 0.9, 0.98])  # Adjust rect to accommodate colorbar and title
    
    # Add the filename as a suptitle
    filter_text = " (dG_separated ≤ 0 only)" if filter_positive_dG else ""
    # plt.suptitle(f"Rosetta Metrics vs AF2 pLDDT{filter_text}", fontsize=18)
    
    # Save the plot
    plot_file = os.path.join(output_dir, f"{output_prefix}_all_metrics.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Function to calculate WT recovery and create a plot comparing with pLDDT
def create_wt_recovery_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                            plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                            filter_positive_dG=False, wt_sequence="DDFSKQLQQS", sequence_column="sequence"):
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
        df = df[df['dG_separated'] <= 0].copy()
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
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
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
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)  # Recovery is a percentage
    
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
    plot_file = os.path.join(output_dir, f"{output_prefix}_wt_recovery.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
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
                               filter_positive_dG=False, property_column="Property_Matches"):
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
        df = df[df['dG_separated'] <= 0].copy()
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
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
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
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)  # Property matches as percentage
    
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
    plot_file = os.path.join(output_dir, f"{output_prefix}_property_matches.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Function to create a plot comparing pLDDT with Blosum62 scores
def create_blosum62_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                        plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                        filter_positive_dG=False, blosum62_column="Blosum62"):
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
        df = df[df['dG_separated'] <= 0].copy()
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
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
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
    ax.set_xlim(0, 100)
    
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
    plot_file = os.path.join(output_dir, f"{output_prefix}_blosum62.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)
    
# Function to create a plot comparing pLDDT with Percentage Helice
def create_percentage_helice_plot(csv_file, output_dir=OUTPUT_DIR, output_prefix=OUTPUT_PREFIX, 
                                 plddt_column=PLDDT_COLUMN, plot_width=10, plot_height=8, dpi=PLOT_DPI,
                                 filter_positive_dG=False, helice_column="percentage_helice"):
    """
    Create a plot comparing pLDDT with Percentage Helice.
    
    Parameters:
    csv_file (str): Path to the CSV file
    output_dir (str): Directory to save outputs
    output_prefix (str): Prefix for output files
    plddt_column (str): Name of the pLDDT column in the CSV
    plot_width, plot_height (int): Dimensions of the plot in inches
    dpi (int): Resolution of the saved plot
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    helice_column (str): Name of the column containing percentage helice in the CSV
    
    Returns:
    None
    """
    print(f"Creating pLDDT vs Percentage Helice plot for file: {csv_file}")
    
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
    required_columns = [plddt_column, helice_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Missing required columns: {', '.join(missing_columns)}")
        print(f"Available columns: {', '.join(df.columns)}")
        print(f"Please ensure your CSV contains both {plddt_column} and {helice_column} columns.")
        return
    
    # Apply the dG_separated filter if requested
    if filter_positive_dG and 'dG_separated' in df.columns:
        original_count = len(df)
        df = df[df['dG_separated'] <= 0].copy()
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
    
    # Print some statistics about the percentage helice
    helice_values = df[helice_column].dropna()
    
    print(f"Percentage Helice Statistics:")
    print(f"Mean Percentage Helice: {helice_values.mean():.2f}%")
    print(f"Median Percentage Helice: {helice_values.median():.2f}%")
    print(f"Min Percentage Helice: {helice_values.min():.2f}%")
    print(f"Max Percentage Helice: {helice_values.max():.2f}%")
    
    # Create a figure with a single plot
    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    
    # Create a colormap for density
    colors = ['#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000']
    from matplotlib.colors import LinearSegmentedColormap
    custom_cmap = LinearSegmentedColormap.from_list("custom", colors, N=1000)
    
    # Drop NaN values
    plot_data = df[[plddt_column, helice_column]].dropna()
    
    if len(plot_data) == 0:
        print(f"No valid data for Percentage Helice vs pLDDT plot")
        return
    
    # Calculate correlation coefficient
    r = plot_data[plddt_column].corr(plot_data[helice_column])
    
    # Create hexbin plot
    hexbin = ax.hexbin(
        plot_data[plddt_column], 
        plot_data[helice_column],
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
        z = np.polyfit(plot_data[plddt_column], plot_data[helice_column], 1)
        p = np.poly1d(z)
        x_range = np.linspace(plot_data[plddt_column].min(), plot_data[plddt_column].max(), 100)
        ax.plot(x_range, p(x_range), 'w-', linewidth=3)
    
    # Set labels
    ax.set_xlabel("AF2 pLDDT", fontsize=25)
    ax.set_ylabel("Percentage Helice (%)", fontsize=25)
    
    # Set x-axis limits
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)  # Assuming percentage helice is 0-100%
    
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
    plot_file = os.path.join(output_dir, f"{output_prefix}_percentage_helice.png")
    plt.savefig(plot_file, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved as {plot_file}")
    
    # Display plot if requested
    if DISPLAY_PLOT:
        plt.show()
    
    # Close the figure to free memory
    plt.close(fig)

# Update the process_single_file function to include the Blosum62 plot
# def process_single_file(file_path, filter_positive_dG=False, wt_sequence="DDFSKQLQQS", 
#                        sequence_column="sequence", property_column="Property_Matches",
#                        blosum62_column="Blosum62"):
# def process_single_file(file_path, filter_positive_dG=False, wt_sequence="DDFSKQLQQS", 
#                        sequence_column="sequence", property_column="Property_Matches",
#                        blosum62_column="Blosum62", overlay_image_path=None,
#                        image_alpha=0.3, image_extent=None):

#     """Process a single CSV file with complete analysis
    
#     Parameters:
#     file_path (str): Path to the CSV file
#     filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
#     wt_sequence (str): Reference wild-type sequence for recovery calculation
#     sequence_column (str): Name of the column containing sequences in the CSV
#     property_column (str): Name of the column containing property matches in the CSV
#     blosum62_column (str): Name of the column containing Blosum62 scores in the CSV
#     """
#     if not os.path.exists(file_path):
#         print(f"Error: File not found: {file_path}")
#         return False
    
#     print(f"\n{'='*50}")
#     print(f"PROCESSING FILE: {os.path.basename(file_path)}")
#     print(f"{'='*50}\n")
    
#     # Run the pLDDT distribution analysis
#     stats, _ = analyze_plddt(file_path)
    
#     if stats is None:
#         print(f"Error: Failed to analyze {file_path}")
#         return False
    
#     # Create the XY coordinate subplots (updated call)
#     create_xy_subplots(file_path, 
#                       overlay_image_path=overlay_image_path,
#                       image_alpha=image_alpha,
#                       image_extent=image_extent)
    
#     # Create the Rosetta metric correlation plots
#     try:
#         # Original plots
#         create_rosetta_correlation_plots(file_path, filter_positive_dG=filter_positive_dG)
        
#         # New combined metric plot
#         create_combined_metric_plot(file_path, filter_positive_dG=filter_positive_dG)
        
#         # All metrics in one plot (including combined)
#         create_all_metrics_plot(file_path, filter_positive_dG=filter_positive_dG)
        
#     except Exception as e:
#         print(f"Error creating Rosetta metric plots: {e}")
#         import traceback
#         traceback.print_exc()
#         print("This may be because the required Rosetta metrics are not present in your CSV.")
#         print("The script will continue with other analyses.")
    
#     # Create the WT recovery plot
#     try:
#         create_wt_recovery_plot(
#             file_path, 
#             filter_positive_dG=filter_positive_dG,
#             wt_sequence=wt_sequence,
#             sequence_column=sequence_column
#         )
#     except Exception as e:
#         print(f"Error creating WT recovery plot: {e}")
#         import traceback
#         traceback.print_exc()
#         print("This may be because the sequence column is not present in your CSV.")
#         print("Make sure your CSV contains a column with protein sequences.")
    
#     # Create the Property Matches plot
#     try:
#         create_property_matches_plot(
#             file_path, 
#             filter_positive_dG=filter_positive_dG,
#             property_column=property_column
#         )
#     except Exception as e:
#         print(f"Error creating Property Matches plot: {e}")
#         import traceback
#         traceback.print_exc()
#         print("This may be because the Property_Matches column is not present in your CSV.")
#         print("Make sure your CSV contains a column with property match data.")
    
#     # Create the new Blosum62 plot
#     try:
#         create_blosum62_plot(
#             file_path, 
#             filter_positive_dG=filter_positive_dG,
#             blosum62_column=blosum62_column
#         )
#     except Exception as e:
#         print(f"Error creating Blosum62 plot: {e}")
#         import traceback
#         traceback.print_exc()
#         print("This may be because the Blosum62 column is not present in your CSV.")
#         print("Make sure your CSV contains a column with Blosum62 scores.")
    
#     print(f"\n{'='*50}")
#     print(f"FINISHED PROCESSING: {os.path.basename(file_path)}")
#     print(f"{'='*50}\n")
    
#     # Create the new Percentage Helice plot
#     try:
#         create_percentage_helice_plot(
#             file_path, 
#             filter_positive_dG=filter_positive_dG,
#             helice_column="percentage_helice"
#         )
#     except Exception as e:
#         print(f"Error creating Percentage Helice plot: {e}")
#         import traceback
#         traceback.print_exc()
#         print("This may be because the percentage_helice column is not present in your CSV.")
#         print("Make sure your CSV contains a column with percentage helice data.")
        
#     return True

def process_single_file(file_path, filter_positive_dG=False, wt_sequence="DDFSKQLQQS", 
                                sequence_column="sequence", property_column="Property_Matches",
                                blosum62_column="Blosum62", overlay_image_path=None,
                                image_alpha=0.3, image_extent=None,
                                n_bootstrap=1000, confidence_level=0.95):
    """Process a single CSV file with enhanced pLDDT analysis including bootstrapping
    
    Parameters:
    file_path (str): Path to the CSV file
    filter_positive_dG (bool): Whether to filter out data points with dG_separated > 0
    wt_sequence (str): Reference wild-type sequence for recovery calculation
    sequence_column (str): Name of the column containing sequences in the CSV
    property_column (str): Name of the column containing property matches in the CSV
    blosum62_column (str): Name of the column containing Blosum62 scores in the CSV
    overlay_image_path (str): Path to overlay image for XY plots
    image_alpha (float): Transparency of overlay image
    image_extent (list): Coordinates for image placement
    n_bootstrap (int): Number of bootstrap samples for confidence intervals
    confidence_level (float): Confidence level for bootstrap analysis
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return False
    
    print(f"\n{'='*50}")
    print(f"PROCESSING FILE: {os.path.basename(file_path)}")
    print(f"{'='*50}\n")
    
    # Run the ENHANCED pLDDT distribution analysis with bootstrapping
    stats, _ = enhanced_analyze_plddt(
        file_path,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level
    )
    
    if stats is None:
        print(f"Error: Failed to analyze {file_path}")
        return False
    
    # Continue with the rest of your analysis...
    # (All other function calls remain the same)
    
    # Create the XY coordinate subplots
    create_xy_subplots(file_path, 
                      overlay_image_path=overlay_image_path,
                      image_alpha=image_alpha,
                      image_extent=image_extent)
    
    # Create the Rosetta metric correlation plots
    try:
        create_rosetta_correlation_plots(file_path, filter_positive_dG=filter_positive_dG)
        create_combined_metric_plot(file_path, filter_positive_dG=filter_positive_dG)
        create_all_metrics_plot(file_path, filter_positive_dG=filter_positive_dG)
    except Exception as e:
        print(f"Error creating Rosetta metric plots: {e}")
    
    # Continue with other analyses...
    # (Rest of the function remains the same)
    
    return True

if __name__ == "__main__":
    # Check if input file is specified
    if not INPUT_FILE or INPUT_FILE == '/path/to/your/file.csv':
        print("ERROR: Please specify the INPUT_FILE path in the configuration section.")
        print("Example: INPUT_FILE = '/Users/username/data/my_file.csv'")
    else:
        # Define whether to filter out positive dG_separated values
        FILTER_POSITIVE_dG = True  # Set to True to enable filtering
        
        # Define WT sequence for recovery calculation
        WT_SEQUENCE = "DDFSKQLQQS"  # The 10-amino acid WT sequence to compare against
        
        # Define column names (change these to match your CSV)
        SEQUENCE_COLUMN = "sequence"  # The column containing protein sequences
        PROPERTY_COLUMN = "Property_Matches"  # The column containing property matches
        BLOSUM62_COLUMN = "Blosum62"  # The column containing Blosum62 scores
        
        OVERLAY_IMAGE_PATH = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB2/mBG17_transparent.png'  # Set to path of your PNG file, e.g., '/path/to/your/image.png'
        IMAGE_ALPHA = 1.0  # Transparency level (0.0 = fully transparent, 1.0 = fully opaque)
        IMAGE_EXTENT = [-18, 22.3, -36.7, 6.3]  # [left, right, bottom, top] coordinates, or None for default [-10, 30, -30, 10]

        
        # Process the single specified file
        process_single_file(
            INPUT_FILE, 
            filter_positive_dG=FILTER_POSITIVE_dG,
            wt_sequence=WT_SEQUENCE,
            sequence_column=SEQUENCE_COLUMN,
            property_column=PROPERTY_COLUMN,
            blosum62_column=BLOSUM62_COLUMN,
            overlay_image_path=OVERLAY_IMAGE_PATH,
            image_alpha=IMAGE_ALPHA, 
            image_extent=IMAGE_EXTENT
        )
        
        stats, _ = enhanced_analyze_plddt(
        INPUT_FILE,
        n_bootstrap=1000,        # Number of bootstrap samples
        confidence_level=0.95    # 95% confidence intervals
    )
#%%