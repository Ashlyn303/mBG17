#%%
#!/usr/bin/env python3
"""
Spatially-Aligned Sequence Logos
Aligns peptides by 3D structure before creating sequence logos
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser
from collections import defaultdict, Counter
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import warnings
warnings.filterwarnings('ignore')

# Try UMAP import
UMAP_AVAILABLE = False
try:
    from umap import UMAP as UMAPReducer
    UMAP_AVAILABLE = True
    print("✅ UMAP successfully imported!")
except ImportError:
    print("⚠️  UMAP not available, using t-SNE")

class SpatialAlignment:
    """Class to handle 3D structural alignment of peptides"""
    
    def __init__(self):
        pass
    
    def procrustes_alignment(self, coords1, coords2):
        """
        Align coords2 to coords1 using Procrustes analysis
        Returns aligned coords2 and RMSD
        """
        # Center both coordinate sets
        centroid1 = np.mean(coords1, axis=0)
        centroid2 = np.mean(coords2, axis=0)
        
        coords1_centered = coords1 - centroid1
        coords2_centered = coords2 - centroid2
        
        # Calculate optimal rotation matrix using SVD
        H = coords2_centered.T @ coords1_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # Ensure proper rotation (det(R) = 1)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        
        # Apply transformation
        coords2_aligned = (coords2_centered @ R.T) + centroid1
        
        # Calculate RMSD
        rmsd = np.sqrt(np.mean(np.sum((coords1 - coords2_aligned)**2, axis=1)))
        
        return coords2_aligned, rmsd
    
    def find_optimal_alignment_order(self, reference_coords, target_coords):
        """
        Find optimal order to align target peptide to reference
        This handles cases where peptides might be 'flipped' or have different ordering
        """
        n_residues = len(reference_coords)
        
        # Try normal order
        aligned_coords_normal, rmsd_normal = self.procrustes_alignment(reference_coords, target_coords)
        
        # Try reversed order
        target_coords_reversed = target_coords[::-1]
        aligned_coords_reversed, rmsd_reversed = self.procrustes_alignment(reference_coords, target_coords_reversed)
        
        # Return best alignment
        if rmsd_normal <= rmsd_reversed:
            return aligned_coords_normal, list(range(n_residues)), rmsd_normal
        else:
            return aligned_coords_reversed, list(range(n_residues-1, -1, -1)), rmsd_reversed
    
    def align_cluster_sequences(self, cluster_data):
        """
        Align all sequences in a cluster to the first (representative) sequence
        Returns aligned sequences and their 3D positions
        """
        if len(cluster_data) < 2:
            # Only one sequence, no alignment needed
            return [(item['sequence'], item['coords'], list(range(10))) for item in cluster_data]
        
        # Use first sequence as reference
        reference = cluster_data[0]
        reference_coords = reference['coords']
        reference_sequence = reference['sequence']
        
        aligned_data = [(reference_sequence, reference_coords, list(range(10)))]
        
        print(f"      Aligning {len(cluster_data)-1} sequences to reference...")
        
        for item in cluster_data[1:]:
            target_coords = item['coords']
            target_sequence = item['sequence']
            
            # Find optimal alignment
            aligned_coords, residue_order, rmsd = self.find_optimal_alignment_order(
                reference_coords, target_coords
            )
            
            # Reorder sequence according to alignment
            aligned_sequence = ''.join(target_sequence[i] for i in residue_order)
            
            aligned_data.append((aligned_sequence, aligned_coords, residue_order))
        
        return aligned_data

class SpatialSequenceLogoGenerator:
    """Enhanced sequence logo generator with spatial awareness"""
    
    def __init__(self):
        # Amino acid colors (based on biochemical properties)
        self.aa_colors = {
            # Hydrophobic (blue shades)
            'A': '#1f77b4', 'I': '#1f77b4', 'L': '#1f77b4', 'M': '#1f77b4', 
            'F': '#9467bd', 'W': '#9467bd', 'Y': '#9467bd', 'V': '#1f77b4',
            # Polar (green shades)
            'N': '#2ca02c', 'Q': '#2ca02c', 'S': '#2ca02c', 'T': '#2ca02c',
            # Charged positive (red shades)  
            'R': '#d62728', 'K': '#d62728', 'H': '#ff7f0e',
            # Charged negative (orange shades)
            'D': '#ff7f0e', 'E': '#ff7f0e',
            # Special (other colors)
            'C': '#e377c2', 'G': '#7f7f7f', 'P': '#bcbd22'
        }
    
    def calculate_information_content(self, sequences, position):
        """Calculate information content at a position"""
        aa_counts = Counter(seq[position] for seq in sequences)
        total = len(sequences)
        
        # Calculate entropy
        entropy = 0
        for count in aa_counts.values():
            if count > 0:
                p = count / total
                entropy -= p * np.log2(p)
        
        # Information content = log2(20) - entropy
        max_entropy = np.log2(20)
        info_content = max_entropy - entropy
        
        return info_content, aa_counts
    
    def create_spatial_logo(self, aligned_sequences, avg_coordinates, title="Spatial Sequence Logo", ax=None):
        """Create sequence logo with spatial position information"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 5))
        
        if len(aligned_sequences) < 2:
            ax.text(0.5, 0.5, f"Too few sequences\n({len(aligned_sequences)})", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title)
            return ax
        
        sequence_length = len(aligned_sequences[0])
        max_height = 0
        
        # For each position
        for pos in range(sequence_length):
            info_content, aa_counts = self.calculate_information_content(aligned_sequences, pos)
            total_seqs = len(aligned_sequences)
            
            # Sort amino acids by frequency
            sorted_aas = sorted(aa_counts.items(), key=lambda x: x[1])
            
            current_height = 0
            max_height = max(max_height, info_content)
            
            # Draw each amino acid letter
            for aa, count in sorted_aas:
                if count > 0:
                    frequency = count / total_seqs
                    letter_height = info_content * frequency
                    
                    if letter_height > 0.05:  # Only show if significant
                        ax.text(pos + 0.5, current_height + letter_height/2, aa,
                               fontsize=max(8, min(20, letter_height * 8)),
                               ha='center', va='center',
                               color=self.aa_colors.get(aa, 'black'),
                               fontweight='bold')
                    
                    current_height += letter_height
        
        # Format the plot
        ax.set_xlim(0, sequence_length)
        ax.set_ylim(0, max(2.0, max_height * 1.1))
        ax.set_xlabel('Spatial Position (aligned by 3D structure)')
        ax.set_ylabel('Information Content (bits)')
        ax.set_title(title)
        ax.set_xticks(range(1, sequence_length + 1))
        ax.grid(True, alpha=0.3)
        
        # Add spatial information as text
        if avg_coordinates is not None:
            # Show average coordinates for first few positions
            coord_text = "Avg coordinates (Å):\n"
            for i in range(min(3, len(avg_coordinates))):
                coord = avg_coordinates[i]
                coord_text += f"Pos{i+1}: ({coord[0]:.1f}, {coord[1]:.1f}, {coord[2]:.1f})\n"
            
            ax.text(0.02, 0.98, coord_text, transform=ax.transAxes, 
                   fontsize=8, verticalalignment='top',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.7))
        
        return ax

class PeptideAnalyzerWithSpatialAlignment:
    def __init__(self, pdb_folder, max_files=None):
        self.pdb_folder = pdb_folder
        self.max_files = max_files
        self.peptide_sequences = {}
        self.peptide_coords = {}
        self.spatial_aligner = SpatialAlignment()
        self.logo_generator = SpatialSequenceLogoGenerator()
        
        # Amino acid conversion
        self.aa_convert = {
            'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
            'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
            'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
            'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
        }
        
        self.blosum_distances = self._create_distance_matrix()
    
    def _create_distance_matrix(self):
        """Create simplified amino acid distance matrix"""
        amino_acids = list(self.aa_convert.values())
        
        groups = {
            'hydrophobic': set('AILMFPWV'),
            'polar': set('NQST'),
            'charged_pos': set('RK'),
            'charged_neg': set('DE'),
            'aromatic': set('FYW'),
            'small': set('AGS'),
            'special': set('CPH')
        }
        
        distances = {}
        for aa1 in amino_acids:
            distances[aa1] = {}
            for aa2 in amino_acids:
                if aa1 == aa2:
                    distances[aa1][aa2] = 0.0
                else:
                    shared_groups = sum(1 for group_aas in groups.values() 
                                      if aa1 in group_aas and aa2 in group_aas)
                    distances[aa1][aa2] = 0.3 if shared_groups > 0 else 1.0
        
        return distances
    
    def extract_sequences(self):
        """Extract peptide sequences from PDB files"""
        parser = PDBParser(QUIET=True)
        pdb_files = [f for f in os.listdir(self.pdb_folder) if f.endswith('.pdb')]
        
        if self.max_files:
            pdb_files = pdb_files[:self.max_files]
        
        print(f"🔍 Processing {len(pdb_files)} PDB files...")
        
        successful = 0
        for i, pdb_file in enumerate(pdb_files):
            if i % 200 == 0:
                print(f"   📁 Processed {i}/{len(pdb_files)} files...")
            
            try:
                structure = parser.get_structure('design', os.path.join(self.pdb_folder, pdb_file))
                
                for model in structure:
                    if 'B' in model:
                        sequence = ""
                        coords = []
                        
                        for residue in model['B']:
                            if residue.has_id('CA'):
                                resname = residue.get_resname()
                                aa_code = self.aa_convert.get(resname, 'X')
                                
                                if aa_code != 'X':
                                    sequence += aa_code
                                    coords.append(residue['CA'].get_coord())
                        
                        if len(sequence) == 10:
                            name = pdb_file.replace('.pdb', '')
                            self.peptide_sequences[name] = sequence
                            self.peptide_coords[name] = np.array(coords)
                            successful += 1
                        break
            except:
                continue
        
        print(f"✅ Extracted {successful} valid 10-mer peptide sequences")
        return successful > 0
    
    def calculate_distances(self, metric='blosum'):
        """Calculate pairwise sequence distances"""
        sequences = list(self.peptide_sequences.values())
        n = len(sequences)
        
        print(f"🧮 Calculating {metric} distances for {n} sequences...")
        
        distance_matrix = np.zeros((n, n))
        
        for i in range(n):
            if i % 200 == 0:
                print(f"   🧮 Progress: {i}/{n}")
            
            for j in range(i, n):
                if metric == 'hamming':
                    dist = sum(a != b for a, b in zip(sequences[i], sequences[j])) / 10.0
                else:  # blosum
                    dist = sum(self.blosum_distances[a][b] for a, b in zip(sequences[i], sequences[j])) / 10.0
                
                distance_matrix[i, j] = distance_matrix[j, i] = dist
        
        return distance_matrix
    
    def reduce_dimensions(self, distance_matrix):
        """Reduce dimensions using UMAP or t-SNE"""
        n_samples = len(self.peptide_sequences)
        
        if UMAP_AVAILABLE:
            print("🎯 Running UMAP...")
            try:
                reducer = UMAPReducer(
                    n_neighbors=min(15, n_samples // 10),
                    min_dist=0.1,
                    metric='precomputed',
                    random_state=42
                )
                embedding = reducer.fit_transform(distance_matrix)
                print("✅ UMAP completed!")
                return embedding, "UMAP"
            except Exception as e:
                print(f"❌ UMAP failed: {e}")
                print("🔄 Falling back to t-SNE...")
        
        print("🎯 Running t-SNE...")
        perplexity = min(30, max(5, n_samples // 4))
        
        reducer = TSNE(
            n_components=2,
            metric='precomputed',
            init='random',
            random_state=42,
            perplexity=perplexity,
            n_iter=1000
        )
        embedding = reducer.fit_transform(distance_matrix)
        print("✅ t-SNE completed!")
        return embedding, "t-SNE"
    
    def cluster_sequences(self, embedding):
        """Cluster sequences using DBSCAN"""
        eps = np.std(embedding) * 0.3
        clusterer = DBSCAN(eps=eps, min_samples=5)
        labels = clusterer.fit_predict(embedding)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = sum(1 for l in labels if l == -1)
        
        print(f"🎯 Clustering: {n_clusters} clusters, {n_noise} noise points")
        return labels
    
    def analyze_clusters_with_spatial_alignment(self, labels):
        """Analyze clusters with 3D structural alignment"""
        sequences = list(self.peptide_sequences.values())
        names = list(self.peptide_sequences.keys())
        
        print("🔄 Performing spatial alignment within clusters...")
        
        clusters = defaultdict(list)
        for i, label in enumerate(labels):
            if label != -1:
                clusters[label].append({
                    'name': names[i],
                    'sequence': sequences[i],
                    'coords': self.peptide_coords[names[i]]
                })
        
        analysis = {}
        for cluster_id, items in clusters.items():
            print(f"   🧪 Processing cluster {cluster_id} ({len(items)} sequences)...")
            
            # Perform spatial alignment within cluster
            aligned_data = self.spatial_aligner.align_cluster_sequences(items)
            
            # Extract aligned sequences and coordinates
            aligned_sequences = [data[0] for data in aligned_data]
            aligned_coords = [data[1] for data in aligned_data]
            
            # Calculate average coordinates for each position
            avg_coords = np.mean(aligned_coords, axis=0)
            
            # Position frequencies (now spatially aligned)
            pos_freqs = []
            for pos in range(10):
                pos_aas = [seq[pos] for seq in aligned_sequences]
                aa_counts = Counter(pos_aas)
                total = len(pos_aas)
                pos_freqs.append({aa: count/total for aa, count in aa_counts.items()})
            
            analysis[cluster_id] = {
                'size': len(items),
                'original_sequences': [item['sequence'] for item in items],
                'aligned_sequences': aligned_sequences,
                'position_frequencies': pos_freqs,
                'avg_coordinates': avg_coords,
                'original_names': [item['name'] for item in items]
            }
        
        return analysis
    
    def create_spatial_sequence_logos(self, analysis, max_clusters=6):
        """Create spatially-aligned sequence logos"""
        if not analysis:
            print("⚠️  No clusters to create logos for")
            return None
        
        # Sort clusters by size
        sorted_clusters = sorted(analysis.items(), key=lambda x: x[1]['size'], reverse=True)
        n_clusters = min(len(sorted_clusters), max_clusters)
        
        # Calculate grid size
        cols = min(3, n_clusters)
        rows = (n_clusters + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        print(f"🎨 Creating spatially-aligned sequence logos for {n_clusters} clusters...")
        
        for i, (cluster_id, data) in enumerate(sorted_clusters[:n_clusters]):
            ax = axes[i] if n_clusters > 1 else axes
            
            aligned_sequences = data['aligned_sequences']
            avg_coordinates = data['avg_coordinates']
            title = f"Cluster {cluster_id} (Spatially Aligned)\n({len(aligned_sequences)} sequences)"
            
            self.logo_generator.create_spatial_logo(
                aligned_sequences, avg_coordinates, title, ax
            )
        
        # Hide empty subplots
        for i in range(n_clusters, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Spatially-Aligned Sequence Logos\n(Aligned by 3D structure, not sequence)', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def create_main_plot(self, embedding, labels, analysis, method_name):
        """Create main analysis plot"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Main scatter plot
        ax = axes[0, 0]
        unique_labels = sorted(set(labels))
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            if label == -1:
                ax.scatter(embedding[mask, 0], embedding[mask, 1], 
                          c='lightgray', alpha=0.5, s=15, label=f'Noise ({sum(mask)})')
            else:
                ax.scatter(embedding[mask, 0], embedding[mask, 1], 
                          c=[colors[i]], alpha=0.7, s=25, label=f'C{label} ({sum(mask)})')
                
                centroid = embedding[mask].mean(axis=0)
                ax.annotate(f'C{label}', centroid, fontsize=9, fontweight='bold')
        
        ax.set_title(f'{method_name} Clustering\n{len(self.peptide_sequences)} peptides')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        # Other plots remain the same...
        # [Previous plotting code for cluster sizes, diversity, heatmap]
        
        # Cluster sizes
        ax = axes[0, 1]
        if analysis:
            sizes = [data['size'] for data in analysis.values()]
            cluster_ids = list(analysis.keys())
            ax.bar(cluster_ids, sizes)
            ax.set_title('Cluster Sizes')
            ax.set_xlabel('Cluster ID')
            ax.set_ylabel('Sequences')
        
        # Position diversity
        ax = axes[1, 0]
        all_seqs = list(self.peptide_sequences.values())
        diversity = []
        for pos in range(10):
            pos_aas = [seq[pos] for seq in all_seqs]
            diversity.append(len(set(pos_aas)))
        
        ax.bar(range(1, 11), diversity)
        ax.set_title('AA Diversity by Position')
        ax.set_xlabel('Position')
        ax.set_ylabel('Unique AAs')
        
        # AA frequency heatmap
        ax = axes[1, 1]
        aa_list = sorted(self.aa_convert.values())
        freq_matrix = np.zeros((20, 10))
        
        for pos in range(10):
            pos_aas = [seq[pos] for seq in all_seqs]
            aa_counts = Counter(pos_aas)
            total = len(pos_aas)
            
            for i, aa in enumerate(aa_list):
                freq_matrix[i, pos] = aa_counts.get(aa, 0) / total
        
        im = ax.imshow(freq_matrix, cmap='YlOrRd', aspect='auto')
        ax.set_title('AA Frequency Heatmap')
        ax.set_xlabel('Position')
        ax.set_ylabel('Amino Acid')
        ax.set_yticks(range(20))
        ax.set_yticklabels(aa_list)
        ax.set_xticks(range(10))
        ax.set_xticklabels(range(1, 11))
        plt.colorbar(im, ax=ax)
        
        plt.tight_layout()
        return fig
    
    def print_results(self, analysis):
        """Print detailed results"""
        print("\n" + "="*60)
        print("🔬 SPATIALLY-ALIGNED CLUSTER ANALYSIS")
        print("="*60)
        
        sorted_clusters = sorted(analysis.items(), key=lambda x: x[1]['size'], reverse=True)
        
        for cluster_id, data in sorted_clusters:
            print(f"\n🧪 CLUSTER {cluster_id} ({data['size']} sequences)")
            print("   🔄 Sequences aligned by 3D structure")
            
            # Conserved positions (after spatial alignment)
            conserved = []
            for pos in range(10):
                pos_freq = data['position_frequencies'][pos]
                if pos_freq:
                    most_common = max(pos_freq.items(), key=lambda x: x[1])
                    if most_common[1] >= 0.5:
                        avg_coord = data['avg_coordinates'][pos]
                        conserved.append(f"Pos {pos+1}: {most_common[0]} ({most_common[1]*100:.0f}%) at ({avg_coord[0]:.1f}, {avg_coord[1]:.1f}, {avg_coord[2]:.1f})")
            
            if conserved:
                print("   🎯 Conserved positions (with avg coordinates):")
                for c in conserved:
                    print(f"      {c}")
            else:
                print("   ⚪ No highly conserved positions after spatial alignment")
            
            # Example sequences (show both original and aligned)
            print("   📝 Example aligned sequences:")
            for i, (orig_seq, aligned_seq) in enumerate(zip(data['original_sequences'][:3], data['aligned_sequences'][:3])):
                if orig_seq != aligned_seq:
                    print(f"      {orig_seq} → {aligned_seq} (reordered)")
                else:
                    print(f"      {aligned_seq}")
            if data['size'] > 3:
                print(f"      ... +{data['size']-3} more")
    
    def run_analysis(self, test_mode=True, distance_metric='blosum', max_logo_clusters=10):
        """Run complete analysis with spatial alignment"""
        print("🧬 PEPTIDE ANALYSIS WITH SPATIAL ALIGNMENT")
        print("="*50)
        
        mode = "TEST (1000 seqs)" if test_mode else "FULL (all seqs)"
        print(f"🔬 Mode: {mode}")
        print(f"📏 Distance metric: {distance_metric}")
        print(f"🎨 Max logo clusters: {max_logo_clusters}")
        print(f"📐 Alignment: 3D structural (not sequence-based)")
        
        if test_mode:
            self.max_files = 1000
        
        # Run pipeline
        if not self.extract_sequences():
            print("❌ Failed to extract sequences")
            return None
        
        distance_matrix = self.calculate_distances(distance_metric)
        embedding, method_name = self.reduce_dimensions(distance_matrix)
        labels = self.cluster_sequences(embedding)
        
        # This is the key difference - spatial alignment within clusters
        analysis = self.analyze_clusters_with_spatial_alignment(labels)
        
        # Create plots
        main_fig = self.create_main_plot(embedding, labels, analysis, method_name)
        logo_fig = self.create_spatial_sequence_logos(analysis, max_logo_clusters)
        
        # Print results
        self.print_results(analysis)
        
        # Save plots
        main_fig.savefig('peptide_main_analysis.png', dpi=300, bbox_inches='tight')
        if logo_fig:
            logo_fig.savefig('spatially_aligned_sequence_logos.png', dpi=300, bbox_inches='tight')
        
        print(f"\n💾 Results saved:")
        print(f"   📊 Main analysis: peptide_main_analysis.png")
        if logo_fig:
            print(f"   🎨 Spatial sequence logos: spatially_aligned_sequence_logos.png")
        
        plt.show()
        
        return {
            'embedding': embedding,
            'labels': labels,
            'analysis': analysis,
            'method': method_name,
            'main_figure': main_fig,
            'logo_figure': logo_fig
        }

# Main execution
if __name__ == "__main__":
    # YOUR PDB FOLDER PATH
    # pdb_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_plddt_90_all_aligned"
    pdb_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB4/AF2_001_2000_aligned"

    
    analyzer = PeptideAnalyzerWithSpatialAlignment(pdb_folder)
    
    print("Choose mode:")
    print("1. Test (1000 sequences)")
    print("2. Full (all sequences)")
    
    choice = input("Enter 1 or 2: ").strip()
    test_mode = (choice == '1')
    
    # Run analysis with spatial alignment
    results = analyzer.run_analysis(
        test_mode=test_mode, 
        distance_metric='blosum',
        max_logo_clusters=10
    )
    
    if results:
        print(f"\n🎉 SUCCESS! Found {len(results['analysis'])} clusters using {results['method']}")
        print("📐 Sequences aligned by 3D structure within each cluster!")
        print("🔍 Check logos to see spatially-meaningful amino acid preferences!")
    else:
        print("❌ Analysis failed")