#%%
#!/usr/bin/env python3
"""
RFdiffusion Trajectory Analysis Script
Analyzes backbone positions of chain B across multiple trajectory files
and creates a comparison video between hotspot and no-hotspot settings.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
import glob
from tqdm import tqdm
from mpl_toolkits.mplot3d import Axes3D

# Configuration
no_hotspot_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB9/trajs"
hotspot_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/trajs"
output_folder = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/mdtraj_comparison_analysis"

def create_output_directory(output_dir):
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Output directory created: {output_dir}")

def load_trajectory_files(folder_path, pattern="*.pdb"):
    """Load all trajectory files from folder"""
    folder = Path(folder_path)
    files = list(folder.glob(pattern))
    print(f"Found {len(files)} trajectory files")
    return sorted(files)

def load_rfdiffusion_trajectory(pdb_file):
    """Load RFdiffusion trajectory handling variable atom counts - focus on chain B backbone
    NOTE: RFdiffusion stores frames in reverse order, so we flip them"""
    try:
        with open(pdb_file, 'r') as f:
            lines = f.readlines()
        
        models = []
        current_model = []
        
        for line in lines:
            if line.startswith('MODEL'):
                current_model = []
            elif line.startswith('ENDMDL'):
                if current_model:
                    models.append(current_model)
                current_model = []
            elif line.startswith('ATOM'):
                # Extract chain B backbone atoms (CA, C, N, O)
                atom_name = line[12:16].strip()
                chain_id = line[21:22].strip()
                
                # Look for chain B backbone atoms first
                if chain_id == 'B' and atom_name in ['CA', 'C', 'N', 'O']:
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    current_model.append([x, y, z])
                # Fallback to any backbone atoms if no chain B found
                elif not any('B' in model_line for model_line in lines if model_line.startswith('ATOM')) and atom_name in ['CA', 'C', 'N', 'O']:
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip()) 
                    z = float(line[46:54].strip())
                    current_model.append([x, y, z])
        
        # Add the last model if no ENDMDL
        if current_model:
            models.append(current_model)
        
        if not models:
            return None
        
        # Convert to numpy arrays and ensure consistent dimensions
        coords = []
        for model in models:
            if len(model) > 0:
                model_coords = np.array(model)
                coords.append(model_coords)
        
        if not coords:
            return None
        
        # Use minimum atom count for consistency
        min_atoms = min(len(coord) for coord in coords)
        coords_array = np.array([coord[:min_atoms] for coord in coords])
        
        # FLIP THE ORDER: RFdiffusion stores final→initial, we want initial→final
        coords_array = np.flip(coords_array, axis=0)
        
        return coords_array
        
    except Exception as e:
        print(f"Error processing {pdb_file}: {str(e)}")
        return None

def calculate_center_of_mass(coords):
    """Calculate center of mass for each frame"""
    return np.mean(coords, axis=1)

def analyze_trajectory_dataset(folder_path, dataset_name, max_files=1250):
    """Analyze a complete dataset of trajectories"""
    files = load_trajectory_files(folder_path)
    
    if max_files:
        files = files[:max_files]
    
    dataset_results = {
        'name': dataset_name,
        'trajectories': [],
        'all_com_trajectories': [],
        'n_frames': 0
    }
    
    all_com_trajectories = []
    
    print(f"Processing {dataset_name} trajectories...")
    for file in tqdm(files, desc=f"Loading {dataset_name}"):
        coords = load_rfdiffusion_trajectory(file)
        if coords is not None and len(coords) > 0:
            com_trajectory = calculate_center_of_mass(coords)
            
            trajectory_data = {
                'filename': file.name,
                'com_trajectory': com_trajectory,
                'n_frames': len(com_trajectory),
                'n_atoms': coords.shape[1]
            }
            
            dataset_results['trajectories'].append(trajectory_data)
            all_com_trajectories.append(com_trajectory)
    
    if all_com_trajectories:
        # Find minimum frame count for consistency
        min_frames = min(len(traj) for traj in all_com_trajectories)
        
        # Standardize all trajectories to same frame count
        standardized_trajectories = []
        for traj in all_com_trajectories:
            standardized_trajectories.append(traj[:min_frames])
        
        dataset_results['all_com_trajectories'] = np.array(standardized_trajectories)  # Shape: (n_traj, n_frames, 3)
        dataset_results['n_frames'] = min_frames
        
        print(f"{dataset_name}: Successfully processed {len(standardized_trajectories)} trajectories")
        print(f"Each trajectory has {min_frames} frames")
    
    return dataset_results

def create_trajectory_progression_animation(no_hotspot_data, hotspot_data, output_dir):
    """Create animation showing 1250 trajectories progressing through 50 frames each"""
    
    if not no_hotspot_data['all_com_trajectories'].size or not hotspot_data['all_com_trajectories'].size:
        print("Cannot create animation: missing trajectory data")
        return
    
    no_hotspot_trajs = no_hotspot_data['all_com_trajectories']  # Shape: (n_traj, n_frames, 3)
    hotspot_trajs = hotspot_data['all_com_trajectories']
    
    # Use consistent dimensions
    n_trajectories = min(len(no_hotspot_trajs), len(hotspot_trajs))
    n_frames = min(no_hotspot_data['n_frames'], hotspot_data['n_frames'])
    
    # Trim to consistent size
    no_hotspot_trajs = no_hotspot_trajs[:n_trajectories, :n_frames, :]
    hotspot_trajs = hotspot_trajs[:n_trajectories, :n_frames, :]
    
    print(f"Creating animation with {n_trajectories} trajectories, each with {n_frames} frames")
    
    # Set up the figure
    fig = plt.figure(figsize=(20, 15))
    
    # Create subplot layout (2x2 grid)
    ax1 = fig.add_subplot(221, projection='3d')  # 3D view
    ax2 = fig.add_subplot(222)                   # XY projection
    ax3 = fig.add_subplot(223)                   # XZ projection  
    ax4 = fig.add_subplot(224)                   # YZ projection
    
    # Calculate bounds across all data
    all_coords = np.concatenate([no_hotspot_trajs.reshape(-1, 3), hotspot_trajs.reshape(-1, 3)])
    margin = 3.0
    x_min, x_max = all_coords[:, 0].min() - margin, all_coords[:, 0].max() + margin
    y_min, y_max = all_coords[:, 1].min() - margin, all_coords[:, 1].max() + margin
    z_min, z_max = all_coords[:, 2].min() - margin, all_coords[:, 2].max() + margin
    
    print(f"Animation bounds: X=[{x_min:.1f}, {x_max:.1f}], Y=[{y_min:.1f}, {y_max:.1f}], Z=[{z_min:.1f}, {z_max:.1f}]")
    
    def animate(frame):
        print(f"Rendering frame {frame + 1}/{n_frames}", end='\r')
        
        # Clear all axes
        ax1.cla()
        ax2.cla() 
        ax3.cla()
        ax4.cla()
        
        # Set up axes with consistent limits and styling
        ax1.set_xlim(x_min, x_max)
        ax1.set_ylim(y_min, y_max)
        ax1.set_zlim(z_min, z_max)
        ax1.set_xlabel('X (Å)', fontsize=11)
        ax1.set_ylabel('Y (Å)', fontsize=11)
        ax1.set_zlabel('Z (Å)', fontsize=11)
        ax1.set_title('3D View', fontsize=12)
        
        for ax, xlabel, ylabel, title in [
            (ax2, 'X (Å)', 'Y (Å)', 'XY Projection'),
            (ax3, 'X (Å)', 'Z (Å)', 'XZ Projection'),
            (ax4, 'Y (Å)', 'Z (Å)', 'YZ Projection')
        ]:
            if ax == ax2:
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)
            elif ax == ax3:
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(z_min, z_max)
            else:  # ax4
                ax.set_xlim(y_min, y_max)
                ax.set_ylim(z_min, z_max)
            
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_title(title, fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
        
        # Get data for current frame - each trajectory is one point
        no_hotspot_frame = no_hotspot_trajs[:, frame, :]  # Shape: (n_traj, 3)
        hotspot_frame = hotspot_trajs[:, frame, :]        # Shape: (n_traj, 3)
        
        # Plot 3D scatter
        scatter1 = ax1.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 1], no_hotspot_frame[:, 2],
                              c='blue', alpha=0.7, s=25, 
                              label=f'No Hotspot ({n_trajectories} trajs)',
                              edgecolors='darkblue', linewidths=0.3)
        scatter2 = ax1.scatter(hotspot_frame[:, 0], hotspot_frame[:, 1], hotspot_frame[:, 2],
                              c='red', alpha=0.7, s=25,
                              label=f'Hotspot ({n_trajectories} trajs)',
                              edgecolors='darkred', linewidths=0.3)
        
        # Plot 2D projections
        ax2.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 1],
                   c='blue', alpha=0.7, s=20, label='No Hotspot',
                   edgecolors='darkblue', linewidths=0.3)
        ax2.scatter(hotspot_frame[:, 0], hotspot_frame[:, 1], 
                   c='red', alpha=0.7, s=20, label='Hotspot',
                   edgecolors='darkred', linewidths=0.3)
        
        ax3.scatter(no_hotspot_frame[:, 0], no_hotspot_frame[:, 2],
                   c='blue', alpha=0.7, s=20, label='No Hotspot',
                   edgecolors='darkblue', linewidths=0.3)
        ax3.scatter(hotspot_frame[:, 0], hotspot_frame[:, 2],
                   c='red', alpha=0.7, s=20, label='Hotspot', 
                   edgecolors='darkred', linewidths=0.3)
        
        ax4.scatter(no_hotspot_frame[:, 1], no_hotspot_frame[:, 2],
                   c='blue', alpha=0.7, s=20, label='No Hotspot',
                   edgecolors='darkblue', linewidths=0.3)
        ax4.scatter(hotspot_frame[:, 1], hotspot_frame[:, 2],
                   c='red', alpha=0.7, s=20, label='Hotspot',
                   edgecolors='darkred', linewidths=0.3)
        
        # Calculate frame statistics
        distances = np.sqrt(np.sum((no_hotspot_frame - hotspot_frame)**2, axis=1))
        frame_rmsd = np.sqrt(np.mean(distances**2))
        frame_variance_no_hotspot = np.sum(np.var(no_hotspot_frame, axis=0))
        frame_variance_hotspot = np.sum(np.var(hotspot_frame, axis=0))
        
        # Add legends
        ax1.legend(loc='upper right', fontsize=10)
        for ax in [ax2, ax3, ax4]:
            ax.legend(fontsize=9)
        
        # Slowly rotate 3D view
        ax1.view_init(elev=20 + 5*np.sin(frame*0.1), azim=frame * 1.5)
            
        # Set comprehensive title with corrected temporal description
        progress_percent = (frame + 1) / n_frames * 100
        fig.suptitle(f'RFdiffusion Diffusion Process - Step {frame + 1:02d}/{n_frames:02d} ({progress_percent:.1f}%)\n' +
                    f'{n_trajectories} trajectories per condition | From noise → final structure\n' +
                    f'RMSD: {frame_rmsd:.2f} Å | Variance - No Hotspot: {frame_variance_no_hotspot:.1f}, Hotspot: {frame_variance_hotspot:.1f}',
                    fontsize=13, y=0.95)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.85)
    
    
    # Create animation
    print(f"\nCreating {n_frames} frame animation...")
    print("This will show each frame for 400ms...")
    
    anim = animation.FuncAnimation(fig, animate, frames=n_frames, 
                                  interval=400, blit=False, repeat=True)
    
    # Save as MP4
    output_path = os.path.join(output_dir, 'trajectory_progression.mp4')
    print(f"\nSaving animation to {output_path}")
    
    try:
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=5, metadata=dict(artist='RFdiffusion Analysis'), bitrate=4000)
        anim.save(output_path, writer=writer)
        print(f"\nTrajectory progression animation saved successfully!")
        print(f"Animation duration: ~{n_frames/5:.1f} seconds at 5 fps")
    except Exception as e:
        print(f"Error saving animation: {e}")
        print("Trying to save individual frames...")
        
        # Fallback: save frames as images
        frame_dir = os.path.join(output_dir, 'animation_frames')
        os.makedirs(frame_dir, exist_ok=True)
        
        for i in range(min(10, n_frames)):
            animate(i)
            plt.savefig(os.path.join(frame_dir, f'frame_{i:03d}.png'), dpi=150, bbox_inches='tight')
        
        print(f"Saved first 10 frames as images in {frame_dir}")
    
    plt.close()

def create_static_comparison(no_hotspot_data, hotspot_data, output_dir):
    """Create static comparison plots using final frame data"""
    
    if not no_hotspot_data['all_com_trajectories'].size or not hotspot_data['all_com_trajectories'].size:
        print("Cannot create static plots: missing data")
        return
    
    # Get final frame data for all trajectories
    no_hotspot_final = no_hotspot_data['all_com_trajectories'][:, -1, :]  # Last frame of each trajectory
    hotspot_final = hotspot_data['all_com_trajectories'][:, -1, :]
    
    fig = plt.figure(figsize=(15, 5))
    
    # 3D plot
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(no_hotspot_final[:, 0], no_hotspot_final[:, 1], no_hotspot_final[:, 2],
               c='blue', alpha=0.6, s=20, label='No Hotspot (Final Positions)')
    ax1.scatter(hotspot_final[:, 0], hotspot_final[:, 1], hotspot_final[:, 2],
               c='red', alpha=0.6, s=20, label='Hotspot (Final Positions)')
    ax1.set_xlabel('X (Å)')
    ax1.set_ylabel('Y (Å)')
    ax1.set_zlabel('Z (Å)')
    ax1.set_title('3D Final Positions Comparison')
    ax1.legend()
    
    # 2D projections
    ax2 = fig.add_subplot(132)
    ax2.scatter(no_hotspot_final[:, 0], no_hotspot_final[:, 1],
               c='blue', alpha=0.6, s=20, label='No Hotspot')
    ax2.scatter(hotspot_final[:, 0], hotspot_final[:, 1],
               c='red', alpha=0.6, s=20, label='Hotspot')
    ax2.set_xlabel('X (Å)')
    ax2.set_ylabel('Y (Å)')
    ax2.set_title('XY Projection')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = fig.add_subplot(133)
    ax3.scatter(no_hotspot_final[:, 0], no_hotspot_final[:, 2],
               c='blue', alpha=0.6, s=20, label='No Hotspot')
    ax3.scatter(hotspot_final[:, 0], hotspot_final[:, 2],
               c='red', alpha=0.6, s=20, label='Hotspot')
    ax3.set_xlabel('X (Å)')
    ax3.set_ylabel('Z (Å)')
    ax3.set_title('XZ Projection')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'final_positions_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Static comparison plot saved")

def generate_analysis_summary(no_hotspot_data, hotspot_data, output_dir):
    """Generate comprehensive analysis summary"""
    
    report_path = os.path.join(output_dir, 'trajectory_analysis_summary.txt')
    
    with open(report_path, 'w') as f:
        f.write("RFdiffusion Trajectory Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write("NOTE: Frames have been reordered from RFdiffusion's reverse storage\n")
        f.write("Frame 1 = Initial noise, Final frame = Generated structure\n\n")
        
        f.write(f"Analysis Date: {os.popen('date').read().strip()}\n\n")
        
        # ... [rest of summary code stays the same] ...
        
        if no_hotspot_data['all_com_trajectories'].size and hotspot_data['all_com_trajectories'].size:
            # Initial frame analysis (was final in file, now first after flip)
            no_hotspot_initial = no_hotspot_data['all_com_trajectories'][:, 0, :]  # Now truly initial
            hotspot_initial = hotspot_data['all_com_trajectories'][:, 0, :]
            
            # Final frame analysis (was first in file, now last after flip)
            no_hotspot_final = no_hotspot_data['all_com_trajectories'][:, -1, :]  # Now truly final
            hotspot_final = hotspot_data['all_com_trajectories'][:, -1, :]
            
            f.write("DIFFUSION PROCESS ANALYSIS:\n")
            f.write("Initial State (noise):\n")
            f.write(f"  No Hotspot variance: {np.sum(np.var(no_hotspot_initial, axis=0)):.2f} Å²\n")
            f.write(f"  Hotspot variance: {np.sum(np.var(hotspot_initial, axis=0)):.2f} Å²\n\n")
            
            f.write("Final State (generated structure):\n")
            no_hotspot_centroid = np.mean(no_hotspot_final, axis=0)
            hotspot_centroid = np.mean(hotspot_final, axis=0)
            f.write(f"  No Hotspot centroid: ({no_hotspot_centroid[0]:.2f}, {no_hotspot_centroid[1]:.2f}, {no_hotspot_centroid[2]:.2f}) Å\n")
            f.write(f"  Hotspot centroid: ({hotspot_centroid[0]:.2f}, {hotspot_centroid[1]:.2f}, {hotspot_centroid[2]:.2f}) Å\n")
            
            # RMSD calculation between final structures
            distances = np.sqrt(np.sum((no_hotspot_final - hotspot_final)**2, axis=1))
            rmsd = np.sqrt(np.mean(distances**2))
            f.write(f"  Final structure RMSD: {rmsd:.2f} Å\n")
            
            # Convergence analysis
            no_hotspot_final_var = np.sum(np.var(no_hotspot_final, axis=0))
            hotspot_final_var = np.sum(np.var(hotspot_final, axis=0))
            f.write(f"  No Hotspot final variance: {no_hotspot_final_var:.2f} Å²\n")
            f.write(f"  Hotspot final variance: {hotspot_final_var:.2f} Å²\n")
            f.write(f"  Variance ratio (Hotspot/No Hotspot): {hotspot_final_var/no_hotspot_final_var:.3f}\n")
    
    print(f"Analysis summary saved to {report_path}")

def main():
    """Main analysis function"""
    
    print("Starting RFdiffusion Trajectory Progression Analysis...")
    print("=" * 60)
    
    # Create output directory
    create_output_directory(output_folder)
    
    # Process both datasets
    print("\n1. Processing No Hotspot trajectories...")
    no_hotspot_data = analyze_trajectory_dataset(no_hotspot_folder, "No Hotspot")
    
    print("\n2. Processing Hotspot trajectories...")
    hotspot_data = analyze_trajectory_dataset(hotspot_folder, "Hotspot")
    
    if not no_hotspot_data['trajectories'] or not hotspot_data['trajectories']:
        print("Error: One or both datasets are empty!")
        return
    
    # Create visualizations
    print("\n3. Creating static comparison plots...")
    create_static_comparison(no_hotspot_data, hotspot_data, output_folder)
    
    print("\n4. Creating trajectory progression animation...")
    create_trajectory_progression_animation(no_hotspot_data, hotspot_data, output_folder)
    
    print("\n5. Generating analysis summary...")
    generate_analysis_summary(no_hotspot_data, hotspot_data, output_folder)
    
    print(f"\nAnalysis complete! Results saved to: {output_folder}")
    print("\nGenerated files:")
    print("  - final_positions_comparison.png (static comparison)")
    print("  - trajectory_progression.mp4 (frame-by-frame animation)")
    print("  - trajectory_analysis_summary.txt (analysis summary)")

if __name__ == "__main__":
    main()
#%%