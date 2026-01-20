#%%
#!/usr/bin/env python3
"""
Multi-Dataset Spatially-Aligned Sequence Logos
With per-dataset pLDDT filtering based on experimental workflow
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

class MultiDatasetPeptideAnalyzer:
    def __init__(self, dataset_configs, max_files_per_dataset=None):
        """
        Initialize analyzer for multiple datasets
        
        Args:
            dataset_configs: List of dicts with keys:
                - 'name': Dataset name
                - 'path': Path to PDB folder
                - 'color': Optional color for visualization
                - 'description': Optional description
                - 'min_plddt': Minimum pLDDT threshold for this dataset
            max_files_per_dataset: Maximum files to process per dataset
        """
        self.dataset_configs = dataset_configs
        self.max_files_per_dataset = max_files_per_dataset
        
        # Data storage for all datasets
        self.all_sequences = {}
        self.all_coords = {}
        self.all_plddt = {}
        self.dataset_labels = {}
        
        # Components
        self.spatial_aligner = SpatialAlignment()
        self.logo_generator = SpatialSequenceLogoGenerator()
        self.bio_analyzer = BiologicalAnalyzer()
        
        # Amino acid conversion
        self.aa_convert = {
            'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
            'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
            'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
            'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
        }
        
        self.blosum_distances = self._create_distance_matrix()
        
        # Default colors for datasets
        self.default_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', 
                              '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                              '#bcbd22', '#17becf']
    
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
    
    def extract_sequences_from_all_datasets(self):
        """Extract peptide sequences from all datasets with per-dataset pLDDT filtering"""
        parser = PDBParser(QUIET=True)
        
        print(f"Processing {len(self.dataset_configs)} datasets with per-dataset filtering...")
        
        for i, config in enumerate(self.dataset_configs):
            dataset_name = config['name']
            pdb_folder = config['path']
            min_plddt = config.get('min_plddt', 50)  # Default to 50 if not specified
            
            print(f"\nDataset {i+1}: {dataset_name}")
            print(f"   Path: {pdb_folder}")
            print(f"   pLDDT threshold: >= {min_plddt}")
            
            if not os.path.exists(pdb_folder):
                print(f"   Path does not exist: {pdb_folder}")
                continue
            
            pdb_files = [f for f in os.listdir(pdb_folder) if f.endswith('.pdb')]
            
            if self.max_files_per_dataset:
                pdb_files = pdb_files[:self.max_files_per_dataset]
            
            print(f"   Processing {len(pdb_files)} PDB files...")
            
            dataset_sequences = {}
            dataset_coords = {}
            dataset_plddt = {}
            successful = 0
            filtered_out = 0
            
            for j, pdb_file in enumerate(pdb_files):
                if j % 200 == 0 and j > 0:
                    print(f"      Processed {j}/{len(pdb_files)} files...")
                
                try:
                    pdb_path = os.path.join(pdb_folder, pdb_file)
                    structure = parser.get_structure('design', pdb_path)
                    
                    for model in structure:
                        if 'B' in model:
                            sequence = ""
                            coords = []
                            plddt_scores = []
                            
                            for residue in model['B']:
                                if residue.has_id('CA'):
                                    resname = residue.get_resname()
                                    aa_code = self.aa_convert.get(resname, 'X')
                                    
                                    if aa_code != 'X':
                                        sequence += aa_code
                                        coords.append(residue['CA'].get_coord())
                                        plddt_scores.append(residue['CA'].get_bfactor())
                            
                            if len(sequence) == 10:
                                # Apply dataset-specific pLDDT filter
                                avg_plddt = np.mean(plddt_scores)
                                
                                if avg_plddt >= min_plddt:
                                    seq_id = f"{dataset_name}_{pdb_file.replace('.pdb', '')}"
                                    dataset_sequences[seq_id] = sequence
                                    dataset_coords[seq_id] = np.array(coords)
                                    dataset_plddt[seq_id] = np.array(plddt_scores)
                                    self.dataset_labels[seq_id] = dataset_name
                                    successful += 1
                                else:
                                    filtered_out += 1
                            break
                except:
                    continue
            
            self.all_sequences[dataset_name] = dataset_sequences
            self.all_coords[dataset_name] = dataset_coords
            self.all_plddt[dataset_name] = dataset_plddt
            
            print(f"   Extracted {successful} valid sequences (avg pLDDT >= {min_plddt})")
            print(f"   Filtered out {filtered_out} sequences (avg pLDDT < {min_plddt})")
        
        total_sequences = sum(len(seqs) for seqs in self.all_sequences.values())
        print(f"\nTotal sequences across all datasets: {total_sequences}")
        
        return total_sequences > 0
    
    def get_combined_data(self):
        """Get all sequences, coordinates, and pLDDT scores combined"""
        combined_sequences = {}
        combined_coords = {}
        combined_plddt = {}
        
        for dataset_name in self.all_sequences:
            combined_sequences.update(self.all_sequences[dataset_name])
            combined_coords.update(self.all_coords[dataset_name])
            combined_plddt.update(self.all_plddt[dataset_name])
        
        return combined_sequences, combined_coords, combined_plddt
    
    
    def deduplicate_by_sequence_keep_highest_plddt(self):
        """
        Remove duplicate peptide sequences across all datasets, keeping the entry
        with the highest average pLDDT. Updates self.all_sequences / self.all_coords /
        self.all_plddt and self.dataset_labels in place.

        Returns
        -------
        removed_count : int
            Number of duplicate entries removed.
        kept_count : int
            Number of unique sequences kept.
        """
        combined_sequences, combined_coords, combined_plddt = self.get_combined_data()
        if not combined_sequences:
            return 0, 0

        # 1) For each sequence string, pick the seq_id with the highest avg pLDDT
        best_for_seq = {}  # seq_str -> (best_seq_id, best_avg_plddt)
        for seq_id, seq_str in combined_sequences.items():
            plddt_arr = combined_plddt.get(seq_id, None)
            avg_plddt = float(np.mean(plddt_arr)) if plddt_arr is not None and len(plddt_arr) > 0 else float('-inf')
            if seq_str not in best_for_seq or avg_plddt > best_for_seq[seq_str][1]:
                best_for_seq[seq_str] = (seq_id, avg_plddt)

        # 2) Build set of winners; everything else is a loser
        winners = {best_seq_id for (best_seq_id, _) in best_for_seq.values()}
        losers = [sid for sid in combined_sequences.keys() if sid not in winners]

        # 3) Remove losers from the per-dataset stores + labels
        removed = 0
        for sid in losers:
            dataset_name = self.dataset_labels.get(sid, None)
            if dataset_name is None:
                # If somehow missing, skip safely
                continue

            # Delete from per-dataset dicts if present
            if sid in self.all_sequences.get(dataset_name, {}):
                del self.all_sequences[dataset_name][sid]
            if sid in self.all_coords.get(dataset_name, {}):
                del self.all_coords[dataset_name][sid]
            if sid in self.all_plddt.get(dataset_name, {}):
                del self.all_plddt[dataset_name][sid]
            if sid in self.dataset_labels:
                del self.dataset_labels[sid]

            removed += 1

        kept = len(winners)
        print(f"Deduplication complete: kept {kept} unique sequences, removed {removed} duplicates (kept highest avg pLDDT).")
        return removed, kept

    
    def calculate_distances(self, metric='blosum'):
        """Calculate pairwise sequence distances for all sequences"""
        combined_sequences, _, _ = self.get_combined_data()
        sequences = list(combined_sequences.values())
        n = len(sequences)
        
        print(f"Calculating {metric} distances for {n} sequences across all datasets...")
        
        distance_matrix = np.zeros((n, n))
        
        for i in range(n):
            if i % 500 == 0:
                print(f"   Progress: {i}/{n}")
            
            for j in range(i, n):
                if metric == 'hamming':
                    dist = sum(a != b for a, b in zip(sequences[i], sequences[j])) / 10.0
                else:  # blosum
                    dist = sum(self.blosum_distances[a][b] for a, b in zip(sequences[i], sequences[j])) / 10.0
                
                distance_matrix[i, j] = distance_matrix[j, i] = dist
        
        return distance_matrix
    
    def reduce_dimensions(self, distance_matrix):
        """Reduce dimensions using UMAP or t-SNE"""
        combined_sequences, _, _ = self.get_combined_data()
        n_samples = len(combined_sequences)
        
        if UMAP_AVAILABLE:
            print("Running UMAP...")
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
                print("Falling back to t-SNE...")
        
        print("Running t-SNE...")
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
    
    # def cluster_sequences(self, embedding, eps_multiplier=0.3):
    #     """Cluster sequences using DBSCAN"""
    #     eps = np.std(embedding) * eps_multiplier
    #     clusterer = DBSCAN(eps=eps, min_samples=5)
    #     labels = clusterer.fit_predict(embedding)
        
    #     n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    #     n_noise = sum(1 for l in labels if l == -1)
        
    #     print(f"Clustering (eps={eps:.3f}): {n_clusters} clusters, {n_noise} noise points")
        
    #     return labels
    

    # def cluster_sequences(self, embedding, eps_multiplier=None, min_samples=5, mode="auto"):
    #     """
    #     Cluster sequences with DBSCAN.
    #     mode="auto": pick eps via k-NN elbow + silhouette sweep
    #     mode="fixed": use eps = std(embedding) * eps_multiplier (your original)
    #     Returns: labels
    #     """
    #     from sklearn.cluster import DBSCAN

    #     if mode == "fixed":
    #         if eps_multiplier is None:
    #             eps_multiplier = 0.3
    #         eps = np.std(embedding) * eps_multiplier
    #         clusterer = DBSCAN(eps=eps, min_samples=min_samples)
    #         labels = clusterer.fit_predict(embedding)
    #         n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    #         n_noise = int(np.sum(labels == -1))
    #         print(f"Clustering (fixed eps={eps:.3f}, min_samples={min_samples}): "
    #             f"{n_clusters} clusters, {n_noise} noise points")
    #         return labels

    #     # AUTO mode: pick eps from k-NN elbow + silhouette sweep
    #     picked = _best_eps_by_silhouette(embedding, min_samples=min_samples)
    #     if picked is not None:
    #         labels, eps = picked
    #         n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    #         n_noise = int(np.sum(labels == -1))
    #         print(f"Clustering (auto eps={eps:.3f}, min_samples={min_samples}): "
    #             f"{n_clusters} clusters, {n_noise} noise points")
    #         return labels

    #     # Fallback: single-shot elbow
    #     eps, _ = _suggest_eps_from_knn(embedding, min_samples=min_samples)
    #     labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(embedding)
    #     n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    #     n_noise = int(np.sum(labels == -1))
    #     print(f"Clustering (fallback eps={eps:.3f}, min_samples={min_samples}): "
    #         f"{n_clusters} clusters, {n_noise} noise points")
    #     return labels

    
    def analyze_dataset_composition(self, labels):
        """Analyze how datasets are distributed across clusters"""
        combined_sequences, _, _ = self.get_combined_data()
        seq_ids = list(combined_sequences.keys())
        
        dataset_composition = {}
        cluster_composition = defaultdict(lambda: defaultdict(int))
        
        unique_labels = set(labels)
        for label in unique_labels:
            if label == -1:
                continue
                
            cluster_seq_ids = [seq_ids[i] for i, l in enumerate(labels) if l == label]
            
            dataset_counts = defaultdict(int)
            for seq_id in cluster_seq_ids:
                dataset_name = self.dataset_labels[seq_id]
                dataset_counts[dataset_name] += 1
                cluster_composition[label][dataset_name] += 1
            
            dataset_composition[label] = dict(dataset_counts)
        
        return dataset_composition, dict(cluster_composition)
    
    def analyze_clusters_with_spatial_alignment(self, labels):
        """Enhanced cluster analysis with multi-dataset awareness and pLDDT"""
        combined_sequences, combined_coords, combined_plddt = self.get_combined_data()
        seq_ids = list(combined_sequences.keys())
        
        print("Performing spatial alignment analysis across datasets...")
        
        clusters = defaultdict(list)
        for i, label in enumerate(labels):
            if label != -1:
                seq_id = seq_ids[i]
                clusters[label].append({
                    'name': seq_id,
                    'sequence': combined_sequences[seq_id],
                    'coords': combined_coords[seq_id],
                    'dataset': self.dataset_labels[seq_id],
                    'plddt': combined_plddt.get(seq_id, None)
                })
        
        analysis = {}
        for cluster_id, items in clusters.items():
            print(f"   Processing cluster {cluster_id} ({len(items)} sequences)...")
            
            dataset_counts = defaultdict(int)
            for item in items:
                dataset_counts[item['dataset']] += 1
            
            aligned_data = self.spatial_aligner.align_cluster_sequences(items)
            
            aligned_sequences = [data[0] for data in aligned_data]
            aligned_coords = [data[1] for data in aligned_data]
            alignment_rmsds = [data[3] for data in aligned_data]
            
            avg_coords = np.mean(aligned_coords, axis=0)
            original_sequences = [item['sequence'] for item in items]
            
            cluster_plddts = []
            avg_plddt_per_seq = []
            for item in items:
                if item['plddt'] is not None:
                    cluster_plddts.extend(item['plddt'])
                    avg_plddt_per_seq.append(np.mean(item['plddt']))
            
            plddt_stats = {}
            if cluster_plddts:
                plddt_stats = {
                    'mean': np.mean(cluster_plddts),
                    'std': np.std(cluster_plddts),
                    'min': np.min(cluster_plddts),
                    'max': np.max(cluster_plddts),
                    'median': np.median(cluster_plddts),
                    'per_sequence_avg': avg_plddt_per_seq
                }
            
            pos_freqs = []
            for pos in range(10):
                pos_aas = [seq[pos] for seq in aligned_sequences]
                aa_counts = Counter(pos_aas)
                total = len(pos_aas)
                pos_freqs.append({aa: count/total for aa, count in aa_counts.items()})
            
            binding_motifs = self.bio_analyzer.identify_binding_motifs(aligned_sequences)
            
            analysis[cluster_id] = {
                'size': len(items),
                'original_sequences': original_sequences,
                'aligned_sequences': aligned_sequences,
                'position_frequencies': pos_freqs,
                'avg_coordinates': avg_coords,
                'original_names': [item['name'] for item in items],
                'alignment_rmsds': alignment_rmsds,
                'binding_motifs': binding_motifs,
                'dataset_composition': dict(dataset_counts),
                'plddt_stats': plddt_stats
            }
        
        return analysis
    
    def save_results_to_csv(self, results, output_dir='analysis_output'):
        """Save all analysis results to CSV files"""
        os.makedirs(output_dir, exist_ok=True)
        
        combined_sequences, combined_coords, combined_plddt = self.get_combined_data()
        seq_ids = list(combined_sequences.keys())
        
        # 1. Save embedding and labels
        embedding_df = pd.DataFrame({
            'seq_id': seq_ids,
            'x': results['embedding'][:, 0],
            'y': results['embedding'][:, 1],
            'cluster_label': results['labels'],
            'dataset': [self.dataset_labels[sid] for sid in seq_ids],
            'sequence': [combined_sequences[sid] for sid in seq_ids]
        })
        
        if combined_plddt:
            embedding_df['avg_plddt'] = [
                np.mean(combined_plddt[sid]) if sid in combined_plddt else np.nan 
                for sid in seq_ids
            ]
        
        embedding_df.to_csv(f'{output_dir}/embedding_data.csv', index=False)
        print(f"Saved: {output_dir}/embedding_data.csv")
        
        # 2. Save cluster analysis results
        cluster_rows = []
        for cluster_id, data in results['analysis'].items():
            row = {
                'cluster_id': cluster_id,
                'size': data['size'],
                'avg_rmsd': np.mean(data.get('alignment_rmsds', [0]))
            }
            
            for dataset_name in self.all_sequences.keys():
                row[f'count_{dataset_name}'] = data['dataset_composition'].get(dataset_name, 0)
            
            if 'plddt_stats' in data and data['plddt_stats']:
                row['plddt_mean'] = data['plddt_stats']['mean']
                row['plddt_std'] = data['plddt_stats']['std']
                row['plddt_min'] = data['plddt_stats']['min']
                row['plddt_max'] = data['plddt_stats']['max']
            
            cluster_rows.append(row)
        
        cluster_df = pd.DataFrame(cluster_rows)
        cluster_df.to_csv(f'{output_dir}/cluster_summary.csv', index=False)
        print(f"Saved: {output_dir}/cluster_summary.csv")
        
        # 3. Save sequence logo data
        for cluster_id, data in results['analysis'].items():
            logo_rows = []
            aligned_seqs = data['aligned_sequences']
            
            for pos in range(len(aligned_seqs[0]) if aligned_seqs else 0):
                aa_counts = Counter(seq[pos] for seq in aligned_seqs)
                for aa, count in aa_counts.items():
                    logo_rows.append({
                        'cluster_id': cluster_id,
                        'position': pos + 1,
                        'amino_acid': aa,
                        'count': count,
                        'frequency': count / len(aligned_seqs)
                    })
            
            if logo_rows:
                logo_df = pd.DataFrame(logo_rows)
                logo_df.to_csv(f'{output_dir}/logo_cluster_{cluster_id}.csv', index=False)
        
        print(f"Saved: {output_dir}/logo_cluster_*.csv")
        
        # 4. Save dataset configuration
        config_df = pd.DataFrame(self.dataset_configs)
        config_df.to_csv(f'{output_dir}/dataset_config.csv', index=False)
        print(f"Saved: {output_dir}/dataset_config.csv")
        
        print(f"\nAll data saved to '{output_dir}/' directory")
    
    # Include all the visualization methods from original script...
    # (createMulti_dataset_visualization, create_comparative_sequence_logos, etc.)
    # [These remain the same as your original script]


# Supporting classes (same as original)
class SpatialAlignment:
    def procrustes_alignment(self, coords1, coords2):
        centroid1 = np.mean(coords1, axis=0)
        centroid2 = np.mean(coords2, axis=0)
        coords1_centered = coords1 - centroid1
        coords2_centered = coords2 - centroid2
        H = coords2_centered.T @ coords1_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        coords2_aligned = (coords2_centered @ R.T) + centroid1
        rmsd = np.sqrt(np.mean(np.sum((coords1 - coords2_aligned)**2, axis=1)))
        return coords2_aligned, rmsd
    
    def find_optimal_alignment_order(self, reference_coords, target_coords):
        n_residues = len(reference_coords)
        aligned_coords_normal, rmsd_normal = self.procrustes_alignment(reference_coords, target_coords)
        target_coords_reversed = target_coords[::-1]
        aligned_coords_reversed, rmsd_reversed = self.procrustes_alignment(reference_coords, target_coords_reversed)
        if rmsd_normal <= rmsd_reversed:
            return aligned_coords_normal, list(range(n_residues)), rmsd_normal
        else:
            return aligned_coords_reversed, list(range(n_residues-1, -1, -1)), rmsd_reversed
    
    def align_cluster_sequences(self, cluster_data):
        if len(cluster_data) < 2:
            return [(item['sequence'], item['coords'], list(range(10)), 0.0) for item in cluster_data]
        reference = cluster_data[0]
        reference_coords = reference['coords']
        reference_sequence = reference['sequence']
        aligned_data = [(reference_sequence, reference_coords, list(range(10)), 0.0)]
        for item in cluster_data[1:]:
            target_coords = item['coords']
            target_sequence = item['sequence']
            aligned_coords, residue_order, rmsd = self.find_optimal_alignment_order(reference_coords, target_coords)
            aligned_sequence = ''.join(target_sequence[i] for i in residue_order)
            aligned_data.append((aligned_sequence, aligned_coords, residue_order, rmsd))
        return aligned_data


class BiologicalAnalyzer:
    def __init__(self):
        self.aa_properties = {
            'hydrophobic': set('AILMFPWV'), 'polar': set('NQST'),
            'charged_pos': set('RKH'), 'charged_neg': set('DE'),
            'aromatic': set('FYW'), 'small': set('AGS'), 'special': set('CP')
        }
        self.surface_tendency = {
            'R': 0.9, 'K': 0.9, 'D': 0.8, 'E': 0.8, 'N': 0.7, 'Q': 0.7,
            'S': 0.6, 'T': 0.6, 'H': 0.6, 'Y': 0.5, 'W': 0.4, 'F': 0.3,
            'C': 0.3, 'M': 0.2, 'L': 0.2, 'I': 0.2, 'V': 0.2, 'A': 0.4,
            'G': 0.5, 'P': 0.5
        }
    
    def identify_binding_motifs(self, sequences, min_conservation=0.6):
        motifs = []
        for pos in range(len(sequences[0])):
            aa_counts = Counter(seq[pos] for seq in sequences)
            total = len(sequences)
            most_common_aa, count = aa_counts.most_common(1)[0]
            conservation = count / total
            if conservation >= min_conservation:
                motifs.append({
                    'position': pos + 1, 
                    'amino_acid': most_common_aa,
                    'conservation': conservation
                })
        return motifs


class SpatialSequenceLogoGenerator:
    def __init__(self):
        self.aa_colors = {
            'A': '#1f77b4', 'I': '#1f77b4', 'L': '#1f77b4', 'M': '#1f77b4',
            'F': '#9467bd', 'W': '#9467bd', 'Y': '#9467bd', 'V': '#1f77b4',
            'N': '#2ca02c', 'Q': '#2ca02c', 'S': '#2ca02c', 'T': '#2ca02c',
            'R': '#d62728', 'K': '#d62728', 'H': '#ff7f0e',
            'D': '#ff7f0e', 'E': '#ff7f0e',
            'C': '#e377c2', 'G': '#7f7f7f', 'P': '#bcbd22'
        }
        

# from sklearn.neighbors import NearestNeighbors
# from sklearn.metrics import silhouette_score
# import numpy as np

# def _suggest_eps_from_knn(embedding, min_samples=5, pct_range=(60, 95)):
#     """
#     Suggest eps via the k-NN distance elbow (robust across scales).
#     Uses distances to the k-th neighbor (k = min_samples).
#     Returns (eps_suggested, knn_dists_sorted) for inspection.
#     """
#     k = max(2, min_samples)
#     nbrs = NearestNeighbors(n_neighbors=k).fit(embedding)
#     dists, _ = nbrs.kneighbors(embedding)
#     knn_dists = dists[:, -1]  # distance to k-th neighbor
#     knn_sorted = np.sort(knn_dists)

#     # pick an elbow-ish percentile instead of guessing from std()
#     p_lo, p_hi = pct_range
#     candidates = np.percentile(knn_sorted, np.arange(p_lo, p_hi + 1))
#     # default: median of this band
#     eps_guess = float(np.median(candidates))
#     return eps_guess, knn_sorted

# def _best_eps_by_silhouette(embedding, min_samples=5, pct_grid=range(60, 96, 2)):
#     """
#     Try several eps percentiles; keep the one with best silhouette.
#     (Silhouette ignores noise; if all noise/single cluster, score= -inf.)
#     """
#     best = (-np.inf, None)  # (score, (labels, eps))
#     for p in pct_grid:
#         eps, _ = _suggest_eps_from_knn(embedding, min_samples=min_samples, pct_range=(p, p))
#         from sklearn.cluster import DBSCAN
#         labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(embedding)
#         # silhouette only if >=2 clusters and <N clusters
#         num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
#         if num_clusters >= 2:
#             try:
#                 mask = labels != -1
#                 score = silhouette_score(embedding[mask], labels[mask]) if mask.any() else -np.inf
#             except Exception:
#                 score = -np.inf
#             if score > best[0]:
#                 best = (score, (labels, eps))
#     return best[1]  # (labels, eps) or None

# from sklearn.neighbors import NearestNeighbors
# from sklearn.cluster import DBSCAN
# import numpy as np

# def choose_eps_for_target_clusters(embedding, min_samples=10, target_range=(20,60),
#                                    pct_grid=range(70, 99), metric='euclidean'):
#     """
#     Sweep eps from k-NN distance percentiles; pick the one that yields cluster
#     count within target_range and (secondarily) best silhouette-ish proxy.
#     """
#     k = max(2, min_samples)
#     nbrs = NearestNeighbors(n_neighbors=k, metric=metric).fit(embedding)
#     dists, _ = nbrs.kneighbors(embedding)
#     knn_d = np.sort(dists[:, -1])

#     best = None  # (score, labels, eps, k_clusters)
#     for p in pct_grid:
#         eps = float(np.percentile(knn_d, p))
#         labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(embedding)
#         k_clusters = len(set(labels)) - (1 if -1 in labels else 0)
#         if k_clusters == 0:
#             continue

#         # score proxy: more points assigned (fewer noise) and cluster count within range
#         noise = int(np.sum(labels == -1))
#         assigned = len(labels) - noise
#         in_range = target_range[0] <= k_clusters <= target_range[1]
#         score = (1 if in_range else 0, assigned, -abs((target_range[0]+target_range[1])//2 - k_clusters))

#         if (best is None) or (score > best[0]):
#             best = (score, labels, eps, k_clusters)

#     if best is None:
#         # fallback: pick a mid percentile
#         eps = float(np.percentile(knn_d, 85))
#         labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(embedding)
#         k_clusters = len(set(labels)) - (1 if -1 in labels else 0)
#         print(f"[chooser] fallback eps={eps:.4f}, clusters={k_clusters}")
#         return labels, eps, k_clusters

#     _, labels, eps, k_clusters = best
#     print(f"[chooser] eps={eps:.4f} → clusters={k_clusters}, noise={(labels==-1).sum()}")
#     return labels, eps, k_clusters

from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
import numpy as np

def _kmeans_like_monotone(labels):
    """Return number of clusters (exclude noise)."""
    return len(set(labels)) - (1 if -1 in labels else 0)

def _dbscan_with_eps(embedding, eps, min_samples=12, metric='euclidean'):
    return DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(embedding)

def choose_eps_by_bisect(embedding, target_range=(30,80),
                         min_samples=12, metric='euclidean',
                         pct_low=70, pct_high=99, max_iter=18):
    """
    Pick eps so that DBSCAN yields a cluster count within target_range.
    Uses k-NN distance percentiles for bracket + binary search.
    """
    k = max(2, min_samples)
    nbrs = NearestNeighbors(n_neighbors=k, metric=metric).fit(embedding)
    dists, _ = nbrs.kneighbors(embedding)
    knn_d = np.sort(dists[:, -1])

    lo = float(np.percentile(knn_d, pct_low))
    hi = float(np.percentile(knn_d, pct_high))

    # sanity sweep to ensure bracket produces different K
    labs_lo = _dbscan_with_eps(embedding, lo, min_samples, metric)
    k_lo = _kmeans_like_monotone(labs_lo)
    labs_hi = _dbscan_with_eps(embedding, hi, min_samples, metric)
    k_hi = _kmeans_like_monotone(labs_hi)

    # If both ends are out of range, pick the closer one
    if k_lo < target_range[0] and k_hi < target_range[0]:
        # too few clusters even at small eps → shrink lo further
        return labs_lo, lo, k_lo
    if k_lo > target_range[1] and k_hi > target_range[1]:
        # too many clusters even at large eps → grow hi further
        return labs_hi, hi, k_hi

    # Binary search
    labs_best, eps_best, k_best = (None, None, None)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        labs = _dbscan_with_eps(embedding, mid, min_samples, metric)
        k_mid = _kmeans_like_monotone(labs)

        # track best inside (or closest to) target range
        if (k_best is None or
            (target_range[0] <= k_mid <= target_range[1] and
             (k_best < target_range[0] or k_best > target_range[1])) or
            (abs(k_mid - np.mean(target_range)) < abs(k_best - np.mean(target_range)))):
            labs_best, eps_best, k_best = labs, mid, k_mid

        if k_mid > target_range[1]:
            # too many clusters → increase eps
            lo = mid
        elif k_mid < target_range[0]:
            # too few clusters → decrease eps
            hi = mid
        else:
            # in range; tighten a bit more
            if hi - lo < 1e-6:
                break
            # bias towards center of range
            if k_mid > np.mean(target_range):
                lo = mid
            else:
                hi = mid

    print(f"[bisect] eps={eps_best:.5f} → clusters={k_best}, noise={(labs_best==-1).sum()}")
    return labs_best, eps_best, k_best


def merge_small_clusters(embedding, labels, min_size=50):
    """
    Merge clusters smaller than min_size into nearest large cluster by centroid.
    Noise (-1) stays noise.
    """
    labels = labels.copy()
    cluster_ids = [c for c in set(labels) if c != -1]
    if not cluster_ids:
        return labels

    sizes = {c: int((labels==c).sum()) for c in cluster_ids}
    big = [c for c in cluster_ids if sizes[c] >= min_size]
    small = [c for c in cluster_ids if sizes[c] <  min_size]
    if not big or not small:
        return labels

    centroids = {c: embedding[labels==c].mean(axis=0) for c in cluster_ids}
    big_mat = np.vstack([centroids[c] for c in big])

    for c in small:
        d = np.linalg.norm(big_mat - centroids[c], axis=1)
        winner = big[int(np.argmin(d))]
        labels[labels==c] = winner

    return labels

import numpy as np

def relabel_consecutive(labels, sort_by="size"):
    """
    Map cluster IDs (excluding -1 noise) to 0..K-1 with optional sorting.
    sort_by: "size" (largest first) or "id" (ascending old id).
    Returns new_labels, mapping_dict (old->new)
    """
    labels = np.asarray(labels)
    mask = labels != -1
    uniq = np.unique(labels[mask])

    if sort_by == "size":
        order = sorted(uniq, key=lambda cid: int(np.sum(labels == cid)), reverse=True)
    else:
        order = sorted(uniq)

    mapping = {old: new for new, old in enumerate(order)}
    new_labels = labels.copy()
    for old, new in mapping.items():
        new_labels[labels == old] = new
    # leave noise as -1
    return new_labels, mapping


# Main execution
if __name__ == "__main__":
    # Dataset configuration with per-dataset pLDDT thresholds
    dataset_configs = [
        # Original designs - filter at 75 (matching your selection criteria)
        {'name': 'BB10-1', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/mBG17_BB10-1_pdbs_2000', 
         'color': '#1f77b4', 'description': 'BB10-1', 'min_plddt': 0},
        {'name': 'BB10-2', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/mBG17_BB10-2_pdbs_2000', 
         'color': '#ff7f0e', 'description': 'BB10-2', 'min_plddt': 0},
        {'name': 'BB10-3', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/mBG17_BB10-3_pdbs_2000', 
         'color': '#2ca02c', 'description': 'BB10-3', 'min_plddt': 0},
        {'name': 'BB10-4', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/mBG17_BB10-4_pdbs_2000', 
         'color': '#d62728', 'description': 'BB10-4', 'min_plddt': 0},
        {'name': 'BB10-5', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/mBG17_BB10-5_pdbs_2000', 
         'color': '#9467bd', 'description': 'BB10-5', 'min_plddt': 0},
        
        # First refinement - filter at 75 (these came from >=75 selection)
        {'name': 'BB10f', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/AF2_001_4370', 
         'color': '#8c564b', 'description': 'BB10f', 'min_plddt': 0},
        
        # Second refinement - filter at 90 (these came from >=90 selection)
        {'name': 'BB10f2', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/AF2_001_11020', 
         'color': '#e377c2', 'description': 'BB10f2', 'min_plddt': 0},
        
        # Second refinement - filter at 90 (these came from >=90 selection)
        {'name': 'BBWT', 'path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/AF2_001_16436', 
         'color': '#17becf', 'description': 'BBWT', 'min_plddt': 0}
    ]
    
    analyzer = MultiDatasetPeptideAnalyzer(dataset_configs)
    
    choice = input("Enter 1 for test mode or 2 for full mode: ").strip()
    test_mode = (choice == '1')
    
    # eps_choice = input("Enter 1 for tight, 2 for moderate, or 3 for loose clustering: ").strip()
    # eps_multipliers = {'1': 0.2, '2': 0.3, '3': 0.4}
    # eps_multiplier = eps_multipliers.get(eps_choice, 0.3)
    
    if test_mode:
        analyzer.max_files_per_dataset = 500
    
    # Extract sequences with per-dataset filtering
    if not analyzer.extract_sequences_from_all_datasets():
        print("Failed to extract sequences")
        exit()

    # Deduplicate identical sequences across datasets, keeping the highest-avg pLDDT instance
    removed, kept = analyzer.deduplicate_by_sequence_keep_highest_plddt()

    
    # Run analysis
    distance_matrix = analyzer.calculate_distances('blosum')
    embedding, method_name = analyzer.reduce_dimensions(distance_matrix)
    # labels = analyzer.cluster_sequences(embedding, eps_multiplier)
    # labels = analyzer.cluster_sequences(embedding, eps_multiplier, min_samples=5, mode="fixed")   # (old behavior)
    # labels = analyzer.cluster_sequences(embedding, min_samples=8, mode="auto")  # recommended
    # Aim for, say, 30–80 clusters; bump min_samples to make clusters more substantial
    # labels, eps, k = choose_eps_for_target_clusters(embedding, min_samples=12, target_range=(30,80))
    
    # 1) Aim for 30–80 clusters, make clusters substantive
    labels, eps, k_before = choose_eps_by_bisect(
        embedding,
        target_range=(30, 80),
        min_samples=15,        # bump this if clusters still feel too small
        metric='euclidean',    # or 'precomputed' if you cluster on the distance matrix
        pct_low=70, pct_high=99
    )

    # 2) Optional: collapse tiny clusters
    labels = merge_small_clusters(embedding, labels, min_size=60)
    labels, id_map = relabel_consecutive(labels, sort_by="size")  # <<< add this
    print(f"After relabel: K = {len(set(labels) - {-1})}")

    
    dataset_composition, cluster_composition = analyzer.analyze_dataset_composition(labels)
    analysis = analyzer.analyze_clusters_with_spatial_alignment(labels)
    
    results = {
        'embedding': embedding,
        'labels': labels,
        'analysis': analysis,
        'dataset_composition': dataset_composition,
        'cluster_composition': cluster_composition,
        'method': method_name
    }
    
    # Save results
    analyzer.save_results_to_csv(results, output_dir='/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Umap_analysis_output_plddt_0')
    
    print(f"\nAnalysis complete! Found {len(analysis)} clusters using {method_name}")
#%%