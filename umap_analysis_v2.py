#%%
#!/usr/bin/env python3
"""
Enhanced Spatially-Aligned Sequence Logos
Comprehensive analysis with alignment quality, biological interpretation, and design rules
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
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.stats import entropy
import seaborn as sns
import pandas as pd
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
        Returns aligned sequences, their 3D positions, and RMSD values
        """
        if len(cluster_data) < 2:
            # Only one sequence, no alignment needed
            return [(item['sequence'], item['coords'], list(range(10)), 0.0) for item in cluster_data]
        
        # Use first sequence as reference
        reference = cluster_data[0]
        reference_coords = reference['coords']
        reference_sequence = reference['sequence']
        
        aligned_data = [(reference_sequence, reference_coords, list(range(10)), 0.0)]
        rmsds = [0.0]
        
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
            
            aligned_data.append((aligned_sequence, aligned_coords, residue_order, rmsd))
            rmsds.append(rmsd)
        
        return aligned_data

class BiologicalAnalyzer:
    """Class for biological interpretation and functional analysis"""
    
    def __init__(self):
        # Amino acid properties
        self.aa_properties = {
            'hydrophobic': set('AILMFPWV'),
            'polar': set('NQST'),
            'charged_pos': set('RKH'),
            'charged_neg': set('DE'),
            'aromatic': set('FYW'),
            'small': set('AGS'),
            'special': set('CP')
        }
        
        # Surface accessibility tendencies (simplified)
        self.surface_tendency = {
            'R': 0.9, 'K': 0.9, 'D': 0.8, 'E': 0.8, 'N': 0.7, 'Q': 0.7,
            'S': 0.6, 'T': 0.6, 'H': 0.6, 'Y': 0.5, 'W': 0.4, 'F': 0.3,
            'C': 0.3, 'M': 0.2, 'L': 0.2, 'I': 0.2, 'V': 0.2, 'A': 0.4,
            'G': 0.5, 'P': 0.5
        }
    
    def analyze_position_properties(self, sequences, position):
        """Analyze biochemical properties at a specific position"""
        aa_at_pos = [seq[position] for seq in sequences]
        aa_counts = Counter(aa_at_pos)
        total = len(aa_at_pos)
        
        # Calculate property enrichment
        property_scores = {}
        for prop_name, prop_aas in self.aa_properties.items():
            prop_count = sum(aa_counts[aa] for aa in prop_aas if aa in aa_counts)
            property_scores[prop_name] = prop_count / total
        
        # Calculate average surface tendency
        avg_surface = np.mean([self.surface_tendency.get(aa, 0.5) for aa in aa_at_pos])
        
        return property_scores, avg_surface
    
    def identify_binding_motifs(self, sequences, min_conservation=0.6):
        """Identify potential binding motifs based on conservation patterns"""
        motifs = []
        
        for pos in range(len(sequences[0])):
            aa_counts = Counter(seq[pos] for seq in sequences)
            total = len(sequences)
            
            # Find most common amino acid
            most_common_aa, count = aa_counts.most_common(1)[0]
            conservation = count / total
            
            if conservation >= min_conservation:
                prop_scores, surface_tendency = self.analyze_position_properties(sequences, pos)
                
                motifs.append({
                    'position': pos + 1,
                    'amino_acid': most_common_aa,
                    'conservation': conservation,
                    'surface_tendency': surface_tendency,
                    'properties': prop_scores
                })
        
        return motifs
    
    def compare_sequence_vs_spatial_conservation(self, original_sequences, aligned_sequences):
        """Compare conservation before and after spatial alignment"""
        comparison = []
        
        for pos in range(10):
            # Original sequence conservation
            orig_counts = Counter(seq[pos] for seq in original_sequences)
            orig_entropy = entropy(list(orig_counts.values()), base=2)
            
            # Spatially aligned conservation
            aligned_counts = Counter(seq[pos] for seq in aligned_sequences)
            aligned_entropy = entropy(list(aligned_counts.values()), base=2)
            
            # Information gain from spatial alignment
            info_gain = orig_entropy - aligned_entropy
            
            comparison.append({
                'position': pos + 1,
                'original_entropy': orig_entropy,
                'aligned_entropy': aligned_entropy,
                'information_gain': info_gain,
                'spatial_benefit': info_gain > 0.2  # Threshold for significant improvement
            })
        
        return comparison

class SubClusterAnalyzer:
    """Class for hierarchical sub-clustering analysis"""
    
    def __init__(self, distance_metric='blosum'):
        self.distance_metric = distance_metric
        self.blosum_distances = self._create_distance_matrix()
    
    def _create_distance_matrix(self):
        """Create simplified amino acid distance matrix"""
        aa_convert = {
            'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
            'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
            'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
            'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
        }
        
        amino_acids = list(aa_convert.values())
        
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
    
    def analyze_large_cluster(self, sequences, names, max_subclusters=5):
        """Perform hierarchical clustering on a large cluster"""
        if len(sequences) < 10:  # Skip small clusters
            return None
        
        print(f"      🔍 Sub-clustering {len(sequences)} sequences...")
        
        # Calculate distance matrix
        n = len(sequences)
        distance_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i, n):
                if self.distance_metric == 'hamming':
                    dist = sum(a != b for a, b in zip(sequences[i], sequences[j])) / 10.0
                else:  # blosum
                    dist = sum(self.blosum_distances[a][b] for a, b in zip(sequences[i], sequences[j])) / 10.0
                
                distance_matrix[i, j] = distance_matrix[j, i] = dist
        
        # Hierarchical clustering
        linkage_matrix = linkage(distance_matrix, method='ward')
        
        # Determine optimal number of subclusters
        n_subclusters = min(max_subclusters, max(2, len(sequences) // 20))
        subcluster_labels = fcluster(linkage_matrix, n_subclusters, criterion='maxclust')
        
        # Organize results
        subclusters = defaultdict(list)
        for i, label in enumerate(subcluster_labels):
            subclusters[label].append({
                'sequence': sequences[i],
                'name': names[i],
                'index': i
            })
        
        return {
            'subclusters': dict(subclusters),
            'linkage_matrix': linkage_matrix,
            'distance_matrix': distance_matrix,
            'n_subclusters': n_subclusters
        }

class DesignRulesExtractor:
    """Class for extracting peptide design rules"""
    
    def __init__(self):
        pass
    
    def extract_position_rules(self, analysis):
        """Extract design rules for each position across all clusters"""
        position_rules = {}
        
        for pos in range(10):
            position_rules[pos + 1] = {
                'highly_conserved_clusters': [],
                'variable_clusters': [],
                'preferred_properties': Counter(),
                'forbidden_combinations': []
            }
        
        for cluster_id, data in analysis.items():
            sequences = data['aligned_sequences']
            
            for pos in range(10):
                aa_counts = Counter(seq[pos] for seq in sequences)
                total = len(sequences)
                most_common = aa_counts.most_common(1)[0]
                conservation = most_common[1] / total
                
                if conservation >= 0.7:
                    position_rules[pos + 1]['highly_conserved_clusters'].append({
                        'cluster': cluster_id,
                        'amino_acid': most_common[0],
                        'conservation': conservation
                    })
                elif conservation <= 0.3:
                    position_rules[pos + 1]['variable_clusters'].append(cluster_id)
        
        return position_rules
    
    def find_correlated_positions(self, sequences, min_correlation=0.3):
        """Find positions that tend to co-vary"""
        correlations = []
        
        for pos1 in range(10):
            for pos2 in range(pos1 + 1, 10):
                # Create contingency table
                aa_pairs = [(seq[pos1], seq[pos2]) for seq in sequences]
                pair_counts = Counter(aa_pairs)
                
                # Calculate mutual information (simplified)
                pos1_counts = Counter(seq[pos1] for seq in sequences)
                pos2_counts = Counter(seq[pos2] for seq in sequences)
                
                mi = 0
                total = len(sequences)
                
                for (aa1, aa2), count in pair_counts.items():
                    p_joint = count / total
                    p_aa1 = pos1_counts[aa1] / total
                    p_aa2 = pos2_counts[aa2] / total
                    
                    if p_joint > 0 and p_aa1 > 0 and p_aa2 > 0:
                        mi += p_joint * np.log2(p_joint / (p_aa1 * p_aa2))
                
                if mi >= min_correlation:
                    correlations.append({
                        'position1': pos1 + 1,
                        'position2': pos2 + 1,
                        'mutual_information': mi,
                        'top_pairs': pair_counts.most_common(3)
                    })
        
        return sorted(correlations, key=lambda x: x['mutual_information'], reverse=True)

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
        self.bio_analyzer = BiologicalAnalyzer()
        self.subcluster_analyzer = SubClusterAnalyzer()
        self.design_extractor = DesignRulesExtractor()
        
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
    
    def cluster_sequences(self, embedding, eps_multiplier=0.3):
        """Cluster sequences using DBSCAN with adjustable eps"""
        eps = np.std(embedding) * eps_multiplier
        clusterer = DBSCAN(eps=eps, min_samples=5)
        labels = clusterer.fit_predict(embedding)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = sum(1 for l in labels if l == -1)
        
        print(f"🎯 Clustering (eps={eps:.3f}): {n_clusters} clusters, {n_noise} noise points")
        return labels
    
    def analyze_alignment_quality(self, analysis):
        """Analyze the quality of spatial alignments within clusters"""
        print("🔍 Analyzing spatial alignment quality...")
        
        alignment_stats = {}
        
        for cluster_id, data in analysis.items():
            if 'alignment_rmsds' in data and len(data['alignment_rmsds']) > 1:
                rmsds = data['alignment_rmsds']
                
                alignment_stats[cluster_id] = {
                    'avg_rmsd': np.mean(rmsds),
                    'std_rmsd': np.std(rmsds),
                    'max_rmsd': np.max(rmsds),
                    'min_rmsd': np.min(rmsds),
                    'good_alignments': sum(1 for rmsd in rmsds if rmsd < 2.0),  # < 2Å
                    'total_alignments': len(rmsds)
                }
                
                print(f"   Cluster {cluster_id}: Avg RMSD = {alignment_stats[cluster_id]['avg_rmsd']:.2f} Å")
            else:
                alignment_stats[cluster_id] = {'avg_rmsd': 0.0, 'note': 'Single sequence or no alignment data'}
        
        return alignment_stats
    
    def analyze_clusters_with_spatial_alignment(self, labels):
        """Enhanced cluster analysis with comprehensive metrics"""
        sequences = list(self.peptide_sequences.values())
        names = list(self.peptide_sequences.keys())
        
        print("🔄 Performing comprehensive spatial alignment analysis...")
        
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
            
            # Extract aligned sequences, coordinates, and RMSDs
            aligned_sequences = [data[0] for data in aligned_data]
            aligned_coords = [data[1] for data in aligned_data]
            alignment_rmsds = [data[3] for data in aligned_data]
            
            # Calculate average coordinates for each position
            avg_coords = np.mean(aligned_coords, axis=0)
            
            # Original sequences (for comparison)
            original_sequences = [item['sequence'] for item in items]
            
            # Position frequencies (now spatially aligned)
            pos_freqs = []
            for pos in range(10):
                pos_aas = [seq[pos] for seq in aligned_sequences]
                aa_counts = Counter(pos_aas)
                total = len(pos_aas)
                pos_freqs.append({aa: count/total for aa, count in aa_counts.items()})
            
            # Biological analysis
            binding_motifs = self.bio_analyzer.identify_binding_motifs(aligned_sequences)
            seq_vs_spatial = self.bio_analyzer.compare_sequence_vs_spatial_conservation(
                original_sequences, aligned_sequences
            )
            
            # Sub-clustering for large clusters
            subcluster_data = None
            if len(items) >= 50:  # Only sub-cluster large clusters
                subcluster_data = self.subcluster_analyzer.analyze_large_cluster(
                    aligned_sequences, [item['name'] for item in items]
                )
            
            analysis[cluster_id] = {
                'size': len(items),
                'original_sequences': original_sequences,
                'aligned_sequences': aligned_sequences,
                'position_frequencies': pos_freqs,
                'avg_coordinates': avg_coords,
                'original_names': [item['name'] for item in items],
                'alignment_rmsds': alignment_rmsds,
                'binding_motifs': binding_motifs,
                'sequence_vs_spatial_conservation': seq_vs_spatial,
                'subcluster_data': subcluster_data
            }
        
        return analysis
    
    def create_comprehensive_analysis_plots(self, embedding, labels, analysis, method_name, alignment_stats):
        """Create comprehensive analysis plots"""
        fig = plt.figure(figsize=(20, 16))
        
        # Main scatter plot
        ax1 = plt.subplot(3, 4, (1, 2))
        unique_labels = sorted(set(labels))
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            if label == -1:
                ax1.scatter(embedding[mask, 0], embedding[mask, 1], 
                          c='lightgray', alpha=0.5, s=15, label=f'Noise ({sum(mask)})')
            else:
                ax1.scatter(embedding[mask, 0], embedding[mask, 1], 
                          c=[colors[i]], alpha=0.7, s=25, label=f'C{label} ({sum(mask)})')
                
                centroid = embedding[mask].mean(axis=0)
                ax1.annotate(f'C{label}', centroid, fontsize=9, fontweight='bold')
        
        ax1.set_title(f'{method_name} Clustering\n{len(self.peptide_sequences)} peptides')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        # Cluster sizes
        ax2 = plt.subplot(3, 4, 3)
        if analysis:
            sizes = [data['size'] for data in analysis.values()]
            cluster_ids = list(analysis.keys())
            bars = ax2.bar(cluster_ids, sizes)
            ax2.set_title('Cluster Sizes')
            ax2.set_xlabel('Cluster ID')
            ax2.set_ylabel('Sequences')
            
            # Add value labels on bars
            for bar, size in zip(bars, sizes):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                        str(size), ha='center', va='bottom', fontsize=8)
        
        # RMSD quality plot
        ax3 = plt.subplot(3, 4, 4)
        if alignment_stats:
            cluster_ids = []
            avg_rmsds = []
            
            for cluster_id, stats in alignment_stats.items():
                if 'avg_rmsd' in stats and stats['avg_rmsd'] > 0:
                    cluster_ids.append(cluster_id)
                    avg_rmsds.append(stats['avg_rmsd'])
            
            if cluster_ids:
                bars = ax3.bar(cluster_ids, avg_rmsds)
                ax3.set_title('Alignment Quality (RMSD)')
                ax3.set_xlabel('Cluster ID')
                ax3.set_ylabel('Avg RMSD (Å)')
                ax3.axhline(y=2.0, color='red', linestyle='--', alpha=0.7, label='Good threshold')
                ax3.legend()
        
        # Position diversity
        ax4 = plt.subplot(3, 4, 5)
        all_seqs = list(self.peptide_sequences.values())
        diversity = []
        for pos in range(10):
            pos_aas = [seq[pos] for seq in all_seqs]
            diversity.append(len(set(pos_aas)))
        
        ax4.bar(range(1, 11), diversity)
        ax4.set_title('AA Diversity by Position')
        ax4.set_xlabel('Position')
        ax4.set_ylabel('Unique AAs')
        
        # AA frequency heatmap
        ax5 = plt.subplot(3, 4, 6)
        aa_list = sorted(self.aa_convert.values())
        freq_matrix = np.zeros((20, 10))
        
        for pos in range(10):
            pos_aas = [seq[pos] for seq in all_seqs]
            aa_counts = Counter(pos_aas)
            total = len(pos_aas)
            
            for i, aa in enumerate(aa_list):
                freq_matrix[i, pos] = aa_counts.get(aa, 0) / total
        
        im = ax5.imshow(freq_matrix, cmap='YlOrRd', aspect='auto')
        ax5.set_title('AA Frequency Heatmap')
        ax5.set_xlabel('Position')
        ax5.set_ylabel('Amino Acid')
        ax5.set_yticks(range(20))
        ax5.set_yticklabels(aa_list)
        ax5.set_xticks(range(10))
        ax5.set_xticklabels(range(1, 11))
        plt.colorbar(im, ax=ax5, fraction=0.046, pad=0.04)
        
        # Spatial vs Sequence conservation comparison
        ax6 = plt.subplot(3, 4, 7)
        if analysis:
            # Aggregate information gain across clusters
            position_gains = defaultdict(list)
            
            for cluster_data in analysis.values():
                if 'sequence_vs_spatial_conservation' in cluster_data:
                    for pos_data in cluster_data['sequence_vs_spatial_conservation']:
                        position_gains[pos_data['position']].append(pos_data['information_gain'])
            
            positions = sorted(position_gains.keys())
            avg_gains = [np.mean(position_gains[pos]) for pos in positions]
            
            bars = ax6.bar(positions, avg_gains)
            ax6.set_title('Spatial Alignment Benefit')
            ax6.set_xlabel('Position')
            ax6.set_ylabel('Avg Information Gain')
            ax6.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            
            # Color bars based on benefit
            for bar, gain in zip(bars, avg_gains):
                if gain > 0.2:
                    bar.set_color('green')
                elif gain > 0:
                    bar.set_color('orange')
                else:
                    bar.set_color('red')
        
        # Binding motif summary
        ax7 = plt.subplot(3, 4, 8)
        if analysis:
            motif_positions = defaultdict(int)
            
            for cluster_data in analysis.values():
                if 'binding_motifs' in cluster_data:
                    for motif in cluster_data['binding_motifs']:
                        motif_positions[motif['position']] += 1
            
            if motif_positions:
                positions = sorted(motif_positions.keys())
                counts = [motif_positions[pos] for pos in positions]
                
                ax7.bar(positions, counts)
                ax7.set_title('Conserved Motif Positions')
                ax7.set_xlabel('Position')
                ax7.set_ylabel('Number of Clusters')
        
        # Property enrichment heatmap
        ax8 = plt.subplot(3, 4, (9, 10))
        if analysis:
            # Create property enrichment matrix
            properties = ['hydrophobic', 'polar', 'charged_pos', 'charged_neg', 'aromatic', 'small', 'special']
            cluster_ids = sorted(analysis.keys())
            
            prop_matrix = np.zeros((len(properties), len(cluster_ids)))
            
            for j, cluster_id in enumerate(cluster_ids):
                sequences = analysis[cluster_id]['aligned_sequences']
                
                # Calculate average property scores across all positions
                avg_prop_scores = defaultdict(list)
                
                for pos in range(10):
                    prop_scores, _ = self.bio_analyzer.analyze_position_properties(sequences, pos)
                    for prop, score in prop_scores.items():
                        avg_prop_scores[prop].append(score)
                
                for i, prop in enumerate(properties):
                    prop_matrix[i, j] = np.mean(avg_prop_scores.get(prop, [0]))
            
            im = ax8.imshow(prop_matrix, cmap='RdBu_r', aspect='auto', vmin=0, vmax=1)
            ax8.set_title('Property Enrichment by Cluster')
            ax8.set_xlabel('Cluster ID')
            ax8.set_ylabel('Property')
            ax8.set_yticks(range(len(properties)))
            ax8.set_yticklabels(properties)
            ax8.set_xticks(range(len(cluster_ids)))
            ax8.set_xticklabels(cluster_ids)
            plt.colorbar(im, ax=ax8, fraction=0.046, pad=0.04)
        
        # Sub-clustering summary
        ax9 = plt.subplot(3, 4, 11)
        if analysis:
            subcluster_summary = []
            
            for cluster_id, data in analysis.items():
                if data.get('subcluster_data'):
                    n_subclusters = data['subcluster_data']['n_subclusters']
                    subcluster_summary.append((cluster_id, n_subclusters))
            
            if subcluster_summary:
                clusters, n_subs = zip(*subcluster_summary)
                ax9.bar(clusters, n_subs)
                ax9.set_title('Sub-clusters Found')
                ax9.set_xlabel('Large Cluster ID')
                ax9.set_ylabel('Number of Sub-clusters')
        
        # Surface tendency plot
        ax10 = plt.subplot(3, 4, 12)
        if analysis:
            # Calculate average surface tendency by position across clusters
            position_surface = defaultdict(list)
            
            for cluster_data in analysis.values():
                sequences = cluster_data['aligned_sequences']
                
                for pos in range(10):
                    _, surface_tendency = self.bio_analyzer.analyze_position_properties(sequences, pos)
                    position_surface[pos + 1].append(surface_tendency)
            
            positions = sorted(position_surface.keys())
            avg_surface = [np.mean(position_surface[pos]) for pos in positions]
            
            ax10.plot(positions, avg_surface, 'o-', linewidth=2, markersize=6)
            ax10.set_title('Surface Accessibility Tendency')
            ax10.set_xlabel('Position')
            ax10.set_ylabel('Avg Surface Tendency')
            ax10.set_ylim(0, 1)
            ax10.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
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
            avg_rmsd = np.mean(data.get('alignment_rmsds', [0]))
            
            title = f"Cluster {cluster_id} (Spatially Aligned)\n({len(aligned_sequences)} sequences, RMSD: {avg_rmsd:.2f}Å)"
            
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
    
    def create_subcluster_analysis_plots(self, analysis):
        """Create detailed sub-clustering analysis plots"""
        # Find clusters with sub-clustering data
        subclustered = {k: v for k, v in analysis.items() if v.get('subcluster_data')}
        
        if not subclustered:
            print("⚠️  No sub-clustering data available")
            return None
        
        n_plots = len(subclustered)
        cols = min(3, n_plots)
        rows = (n_plots + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
        if n_plots == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        plot_idx = 0
        for cluster_id, data in subclustered.items():
            ax = axes[plot_idx]
            subcluster_data = data['subcluster_data']
            
            # Create dendrogram
            dendrogram(subcluster_data['linkage_matrix'], ax=ax, 
                      truncate_mode='level', p=10, show_leaf_counts=True)
            
            ax.set_title(f'Cluster {cluster_id} Sub-clustering\n'
                        f'{data["size"]} sequences → {subcluster_data["n_subclusters"]} sub-clusters')
            ax.set_xlabel('Sample Index')
            ax.set_ylabel('Distance')
            
            plot_idx += 1
        
        # Hide empty subplots
        for i in range(plot_idx, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Hierarchical Sub-clustering Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def print_comprehensive_results(self, analysis, alignment_stats, design_rules, correlations):
        """Print comprehensive analysis results"""
        print("\n" + "="*80)
        print("🔬 COMPREHENSIVE SPATIALLY-ALIGNED ANALYSIS RESULTS")
        print("="*80)
        
        # Overall statistics
        total_sequences = sum(data['size'] for data in analysis.values())
        avg_cluster_size = np.mean([data['size'] for data in analysis.values()])
        
        print(f"\n📊 OVERALL STATISTICS:")
        print(f"   Total clusters: {len(analysis)}")
        print(f"   Total sequences: {total_sequences}")
        print(f"   Average cluster size: {avg_cluster_size:.1f}")
        
        # Alignment quality summary
        if alignment_stats:
            good_alignments = sum(stats.get('good_alignments', 0) for stats in alignment_stats.values())
            total_alignments = sum(stats.get('total_alignments', 0) for stats in alignment_stats.values())
            
            print(f"\n🎯 ALIGNMENT QUALITY:")
            print(f"   Good alignments (<2Å): {good_alignments}/{total_alignments} ({good_alignments/max(total_alignments,1)*100:.1f}%)")
            
            avg_rmsd_overall = np.mean([stats['avg_rmsd'] for stats in alignment_stats.values() 
                                      if 'avg_rmsd' in stats and stats['avg_rmsd'] > 0])
            print(f"   Overall average RMSD: {avg_rmsd_overall:.2f} Å")
        
        # Detailed cluster analysis
        sorted_clusters = sorted(analysis.items(), key=lambda x: x[1]['size'], reverse=True)
        
        for cluster_id, data in sorted_clusters:
            print(f"\n🧪 CLUSTER {cluster_id} ({data['size']} sequences)")
            
            # Alignment quality
            if cluster_id in alignment_stats:
                stats = alignment_stats[cluster_id]
                if 'avg_rmsd' in stats and stats['avg_rmsd'] > 0:
                    print(f"   🎯 Alignment: {stats['avg_rmsd']:.2f}±{stats.get('std_rmsd', 0):.2f} Å RMSD")
                    print(f"      Good alignments: {stats.get('good_alignments', 0)}/{stats.get('total_alignments', 0)}")
            
            # Binding motifs
            if 'binding_motifs' in data and data['binding_motifs']:
                print("   🔗 Binding motifs:")
                for motif in data['binding_motifs']:
                    coord = data['avg_coordinates'][motif['position']-1]
                    print(f"      Pos {motif['position']}: {motif['amino_acid']} "
                          f"({motif['conservation']*100:.0f}% conserved) "
                          f"at ({coord[0]:.1f}, {coord[1]:.1f}, {coord[2]:.1f})")
            
            # Spatial vs sequence conservation
            if 'sequence_vs_spatial_conservation' in data:
                spatial_benefits = [pos['information_gain'] for pos in data['sequence_vs_spatial_conservation'] 
                                  if pos['spatial_benefit']]
                if spatial_benefits:
                    print(f"   📐 Spatial alignment benefit: {len(spatial_benefits)} positions improved")
                    best_pos = max(data['sequence_vs_spatial_conservation'], 
                                 key=lambda x: x['information_gain'])
                    print(f"      Best improvement: Pos {best_pos['position']} "
                          f"(+{best_pos['information_gain']:.2f} bits)")
            
            # Sub-clustering
            if data.get('subcluster_data'):
                n_subs = data['subcluster_data']['n_subclusters']
                print(f"   🌳 Sub-clusters: {n_subs} distinct groups found")
            
            # Example sequences
            print("   📝 Example aligned sequences:")
            for i, (orig_seq, aligned_seq) in enumerate(zip(data['original_sequences'][:3], 
                                                           data['aligned_sequences'][:3])):
                if orig_seq != aligned_seq:
                    print(f"      {orig_seq} → {aligned_seq} (reordered)")
                else:
                    print(f"      {aligned_seq}")
            if data['size'] > 3:
                print(f"      ... +{data['size']-3} more")
        
        # Design rules summary
        if design_rules:
            print(f"\n🎨 DESIGN RULES SUMMARY:")
            
            # Highly conserved positions across clusters
            conserved_positions = {}
            for pos, rules in design_rules.items():
                if rules['highly_conserved_clusters']:
                    conserved_positions[pos] = len(rules['highly_conserved_clusters'])
            
            if conserved_positions:
                print("   🔒 Most conserved positions:")
                for pos in sorted(conserved_positions.keys(), 
                                key=lambda x: conserved_positions[x], reverse=True)[:5]:
                    print(f"      Position {pos}: conserved in {conserved_positions[pos]} clusters")
        
        # Correlated positions
        if correlations:
            print(f"\n🔗 POSITION CORRELATIONS:")
            print("   Top correlated position pairs:")
            for corr in correlations[:5]:
                print(f"      Pos {corr['position1']}-{corr['position2']}: "
                      f"MI = {corr['mutual_information']:.3f}")
                top_pair = corr['top_pairs'][0]
                print(f"         Most common: {top_pair[0][0]}-{top_pair[0][1]} ({top_pair[1]} times)")
    
    def run_comprehensive_analysis(self, test_mode=True, distance_metric='blosum', 
                                  eps_multiplier=0.3, max_logo_clusters=10):
        """Run complete comprehensive analysis"""
        print("🧬 COMPREHENSIVE PEPTIDE ANALYSIS WITH SPATIAL ALIGNMENT")
        print("="*70)
        
        mode = "TEST (1000 seqs)" if test_mode else "FULL (all seqs)"
        print(f"🔬 Mode: {mode}")
        print(f"📏 Distance metric: {distance_metric}")
        print(f"🎯 Clustering parameter: eps = std * {eps_multiplier}")
        print(f"🎨 Max logo clusters: {max_logo_clusters}")
        print(f"📐 Alignment: 3D structural (not sequence-based)")
        
        if test_mode:
            self.max_files = 1000
        
        # Run basic pipeline
        if not self.extract_sequences():
            print("❌ Failed to extract sequences")
            return None
        
        distance_matrix = self.calculate_distances(distance_metric)
        embedding, method_name = self.reduce_dimensions(distance_matrix)
        labels = self.cluster_sequences(embedding, eps_multiplier)
        
        # Enhanced analysis
        analysis = self.analyze_clusters_with_spatial_alignment(labels)
        alignment_stats = self.analyze_alignment_quality(analysis)
        
        # Extract design rules and correlations
        all_aligned_sequences = []
        for data in analysis.values():
            all_aligned_sequences.extend(data['aligned_sequences'])
        
        design_rules = self.design_extractor.extract_position_rules(analysis)
        correlations = self.design_extractor.find_correlated_positions(all_aligned_sequences)
        
        # Create comprehensive plots
        main_fig = self.create_comprehensive_analysis_plots(
            embedding, labels, analysis, method_name, alignment_stats
        )
        logo_fig = self.create_spatial_sequence_logos(analysis, max_logo_clusters)
        subcluster_fig = self.create_subcluster_analysis_plots(analysis)
        
        # Print comprehensive results
        self.print_comprehensive_results(analysis, alignment_stats, design_rules, correlations)
        
        # Save all plots
        main_fig.savefig('comprehensive_peptide_analysis.png', dpi=300, bbox_inches='tight')
        print(f"\n💾 Results saved:")
        print(f"   📊 Comprehensive analysis: comprehensive_peptide_analysis.png")
        
        if logo_fig:
            logo_fig.savefig('spatially_aligned_sequence_logos.png', dpi=300, bbox_inches='tight')
            print(f"   🎨 Spatial sequence logos: spatially_aligned_sequence_logos.png")
        
        if subcluster_fig:
            subcluster_fig.savefig('subcluster_analysis.png', dpi=300, bbox_inches='tight')
            print(f"   🌳 Sub-cluster analysis: subcluster_analysis.png")
        
        plt.show()
        
        return {
            'embedding': embedding,
            'labels': labels,
            'analysis': analysis,
            'alignment_stats': alignment_stats,
            'design_rules': design_rules,
            'correlations': correlations,
            'method': method_name,
            'main_figure': main_fig,
            'logo_figure': logo_fig,
            'subcluster_figure': subcluster_fig
        }

# Main execution
if __name__ == "__main__":
    # YOUR PDB FOLDER PATH
    pdb_folder = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/AF2_001_plddt_90_all_aligned"
    
    analyzer = PeptideAnalyzerWithSpatialAlignment(pdb_folder)
    
    print("Choose mode:")
    print("1. Test (1000 sequences)")
    print("2. Full (all sequences)")
    
    choice = input("Enter 1 or 2: ").strip()
    test_mode = (choice == '1')
    
    print("\nChoose clustering sensitivity:")
    print("1. Tight clusters (eps=0.25)")
    print("2. Moderate clusters (eps=0.3)")  
    print("3. Loose clusters (eps=0.35)")
    
    eps_choice = input("Enter 1, 2, or 3: ").strip()
    eps_multipliers = {'1': 0.25, '2': 0.3, '3': 0.35}
    eps_multiplier = eps_multipliers.get(eps_choice, 0.3)
    
    # Run comprehensive analysis
    results = analyzer.run_comprehensive_analysis(
        test_mode=test_mode, 
        distance_metric='blosum',
        eps_multiplier=eps_multiplier,
        max_logo_clusters=10
    )
    
    if results:
        print(f"\n🎉 SUCCESS! Comprehensive analysis complete!")
        print(f"   📊 Found {len(results['analysis'])} clusters using {results['method']}")
        print(f"   📐 Spatial alignment quality analyzed")
        print(f"   🎨 Design rules extracted")
        print(f"   🔗 Position correlations identified")
        print(f"   🌳 Sub-clustering performed on large clusters")
        print("\n🔍 Check all plots and printed results for detailed insights!")
    else:
        print("❌ Analysis failed")
#%%