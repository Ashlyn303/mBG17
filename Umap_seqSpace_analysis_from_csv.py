#%%
#!/usr/bin/env python3
"""
Multi-Dataset Sequence UMAP Analysis from CSV Files
Reads sequences from CSV files and performs UMAP/t-SNE clustering
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist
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

class CSVSequenceAnalyzer:
    def __init__(self, dataset_configs, max_sequences_per_dataset=None):
        """
        Initialize analyzer for multiple CSV datasets
        
        Args:
            dataset_configs: List of dicts with keys:
                - 'name': Dataset name
                - 'csv_path': Path to CSV file (string) OR list of CSV paths
                - 'sequence_column': Name of column containing sequences (default: 'Sequence')
                - 'plddt_column': Name of column containing pLDDT values (optional)
                - 'color': Optional color for visualization
                - 'description': Optional description
            max_sequences_per_dataset: Maximum sequences to process per dataset
        """
        self.dataset_configs = dataset_configs
        self.max_sequences_per_dataset = max_sequences_per_dataset
        
        # Data storage for all datasets
        self.all_sequences = {}
        self.dataset_labels = {}
        self.sequence_metadata = {}  # Store additional columns from CSV
        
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
    
    def normalize_sequence(self, seq):
        """Normalize sequence to uppercase and strip whitespace"""
        if pd.isna(seq):
            return ""
        return str(seq).strip().upper()
    
    def extract_sequences_from_csv_files(self):
        """Extract peptide sequences from all CSV datasets"""
        print(f"Processing {len(self.dataset_configs)} CSV datasets...")
        
        for i, config in enumerate(self.dataset_configs):
            dataset_name = config['name']
            csv_paths = config['csv_path']
            seq_column = config.get('sequence_column', 'Sequence')
            
            # Support both single path (string) and multiple paths (list)
            if isinstance(csv_paths, str):
                csv_paths = [csv_paths]
            
            print(f"\nDataset {i+1}: {dataset_name}")
            print(f"   CSV files: {len(csv_paths)}")
            print(f"   Sequence column: {seq_column}")
            
            dataset_sequences = {}
            dataset_metadata = {}
            successful = 0
            
            for csv_idx, csv_path in enumerate(csv_paths):
                if not os.path.exists(csv_path):
                    print(f"   CSV file does not exist: {csv_path}")
                    continue
                
                try:
                    df = pd.read_csv(csv_path)
                    
                    if seq_column not in df.columns:
                        print(f"   Column '{seq_column}' not found in {os.path.basename(csv_path)}")
                        print(f"   Available columns: {list(df.columns)}")
                        continue
                    
                    print(f"   Loading from {os.path.basename(csv_path)}: {len(df)} rows")
                    
                    # Limit sequences if specified
                    if self.max_sequences_per_dataset:
                        remaining = self.max_sequences_per_dataset - successful
                        if remaining <= 0:
                            break
                        df = df.head(remaining)
                    
                    for idx, row in df.iterrows():
                        sequence = self.normalize_sequence(row[seq_column])
                        
                        # Only keep sequences of length 10 (matching original script)
                        if len(sequence) == 10 and sequence.isalpha():
                            seq_id = f"{dataset_name}_{csv_idx}_{idx}"
                            dataset_sequences[seq_id] = sequence
                            self.dataset_labels[seq_id] = dataset_name
                            
                            # Store metadata from other columns
                            metadata = {col: row[col] for col in df.columns if col != seq_column}
                            dataset_metadata[seq_id] = metadata
                            
                            successful += 1
                    
                except Exception as e:
                    print(f"   Error reading {os.path.basename(csv_path)}: {e}")
                    continue
            
            self.all_sequences[dataset_name] = dataset_sequences
            self.sequence_metadata[dataset_name] = dataset_metadata
            
            print(f"   Extracted {successful} valid 10-residue sequences total")
        
        total_sequences = sum(len(seqs) for seqs in self.all_sequences.values())
        print(f"\nTotal sequences across all datasets: {total_sequences}")
        
        return total_sequences > 0
    
    def get_combined_data(self):
        """Get all sequences combined"""
        combined_sequences = {}
        combined_metadata = {}
        
        for dataset_name in self.all_sequences:
            combined_sequences.update(self.all_sequences[dataset_name])
            combined_metadata.update(self.sequence_metadata[dataset_name])
        
        return combined_sequences, combined_metadata
    
    def deduplicate_sequences(self):
        """Remove duplicate sequences, keeping first occurrence"""
        combined_sequences, combined_metadata = self.get_combined_data()
        if not combined_sequences:
            return 0, 0
        
        # Track unique sequences
        seen_sequences = {}
        duplicates_to_remove = []
        
        for seq_id, seq_str in combined_sequences.items():
            if seq_str in seen_sequences:
                duplicates_to_remove.append(seq_id)
            else:
                seen_sequences[seq_str] = seq_id
        
        # Remove duplicates
        removed = 0
        for seq_id in duplicates_to_remove:
            dataset_name = self.dataset_labels.get(seq_id)
            if dataset_name:
                if seq_id in self.all_sequences.get(dataset_name, {}):
                    del self.all_sequences[dataset_name][seq_id]
                if seq_id in self.sequence_metadata.get(dataset_name, {}):
                    del self.sequence_metadata[dataset_name][seq_id]
                if seq_id in self.dataset_labels:
                    del self.dataset_labels[seq_id]
                removed += 1
        
        kept = len(seen_sequences)
        print(f"Deduplication: kept {kept} unique sequences, removed {removed} duplicates")
        return removed, kept
    
    def calculate_distances(self, metric='blosum'):
        """Calculate pairwise sequence distances"""
        combined_sequences, _ = self.get_combined_data()
        sequences = list(combined_sequences.values())
        n = len(sequences)
        
        print(f"Calculating {metric} distances for {n} sequences...")
        
        distance_matrix = np.zeros((n, n))
        
        for i in range(n):
            if i % 500 == 0 and i > 0:
                print(f"   Progress: {i}/{n}")
            
            for j in range(i, n):
                if metric == 'hamming':
                    dist = sum(a != b for a, b in zip(sequences[i], sequences[j])) / 10.0
                else:  # blosum
                    dist = sum(self.blosum_distances[a][b] for a, b in zip(sequences[i], sequences[j])) / 10.0
                
                distance_matrix[i, j] = distance_matrix[j, i] = dist
        
        return distance_matrix
    
    def reduce_dimensions(self, distance_matrix, umap_min_dist=0.1):
        """Reduce dimensions using UMAP or t-SNE
        
        Args:
            distance_matrix: Precomputed distance matrix
            umap_min_dist: UMAP min_dist parameter (lower = tighter clusters)
                          0.0 = very tight, 0.1 = default, 0.5 = loose
        """
        combined_sequences, _ = self.get_combined_data()
        n_samples = len(combined_sequences)
        
        if UMAP_AVAILABLE:
            print(f"Running UMAP (min_dist={umap_min_dist})...")
            try:
                reducer = UMAPReducer(
                    n_neighbors=min(15, n_samples // 10),
                    min_dist=umap_min_dist,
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
    
    def plot_umap_by_cluster(self, results, output_dir='csv_umap_output'):
        """Plot UMAP colored by cluster labels"""
        os.makedirs(output_dir, exist_ok=True)
        
        embedding = results['embedding']
        labels = results['labels']
        
        plt.figure(figsize=(12, 10))
        
        # Plot noise points
        noise_mask = labels == -1
        if noise_mask.any():
            plt.scatter(embedding[noise_mask, 0], embedding[noise_mask, 1],
                       c='lightgray', s=5, alpha=0.3, label='Noise')
        
        # Plot clusters
        unique_labels = sorted(set(labels) - {-1})
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(embedding[mask, 0], embedding[mask, 1],
                       c=[colors[i]], s=10, alpha=0.4, label=f'Cluster {label}')
        
        plt.xlabel(f'{results["method"]} 1', fontsize=12)
        plt.ylabel(f'{results["method"]} 2', fontsize=12)
        plt.title('Sequence Space Clustering', fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/umap_by_cluster.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/umap_by_cluster.png")
    
    def plot_umap_by_dataset(self, results, output_dir='csv_umap_output'):
        """Plot UMAP colored by dataset"""
        os.makedirs(output_dir, exist_ok=True)
        
        combined_sequences, _ = self.get_combined_data()
        seq_ids = list(combined_sequences.keys())
        embedding = results['embedding']
        
        plt.figure(figsize=(12, 10))
        
        dataset_names = list(self.all_sequences.keys())
        colors = self.default_colors[:len(dataset_names)]
        
        for i, dataset_name in enumerate(dataset_names):
            # Get config color if available
            config_color = None
            for config in self.dataset_configs:
                if config['name'] == dataset_name:
                    config_color = config.get('color')
                    break
            
            color = config_color if config_color else colors[i]
            
            mask = np.array([self.dataset_labels[sid] == dataset_name for sid in seq_ids])
            plt.scatter(embedding[mask, 0], embedding[mask, 1],
                       c=color, s=10, alpha=0.4, label=dataset_name)
        
        plt.xlabel(f'{results["method"]} 1', fontsize=12)
        plt.ylabel(f'{results["method"]} 2', fontsize=12)
        plt.title('Sequence Space by Dataset', fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/umap_by_dataset.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/umap_by_dataset.png")
    
    def plot_umap_by_plddt(self, results, output_dir='csv_umap_output'):
        """Plot UMAP colored by pLDDT values"""
        os.makedirs(output_dir, exist_ok=True)
        
        combined_sequences, combined_metadata = self.get_combined_data()
        seq_ids = list(combined_sequences.keys())
        embedding = results['embedding']
        
        # Get pLDDT column names from configs
        plddt_columns = set()
        for config in self.dataset_configs:
            if 'plddt_column' in config:
                plddt_columns.add(config['plddt_column'])
        
        # Extract pLDDT values for all sequences
        plddt_values = []
        for sid in seq_ids:
            metadata = combined_metadata.get(sid, {})
            
            # Try specified pLDDT columns first, then common names
            plddt = None
            for col in plddt_columns:
                if col in metadata:
                    plddt = metadata[col]
                    break
            
            if plddt is None:
                # Fallback to common column names
                plddt = metadata.get('pLDDT') or metadata.get('avg_plddt') or \
                       metadata.get('Mean_Peptide_pLDDT') or metadata.get('mean_plddt')
            
            if plddt is not None and not pd.isna(plddt):
                plddt_values.append(float(plddt))
            else:
                plddt_values.append(np.nan)
        
        plddt_array = np.array(plddt_values)
        
        # Check if we have any valid pLDDT values
        if np.all(np.isnan(plddt_array)):
            print("No pLDDT data found - skipping pLDDT-colored UMAP plot")
            return
        
        plt.figure(figsize=(12, 10))
        
        # Plot points with pLDDT values
        valid_mask = ~np.isnan(plddt_array)
        scatter = plt.scatter(embedding[valid_mask, 0], embedding[valid_mask, 1],
                             c=plddt_array[valid_mask], s=10, alpha=0.5,
                             cmap='viridis', vmin=np.nanmin(plddt_array), vmax=np.nanmax(plddt_array))
        
        # Plot points without pLDDT in gray
        if not valid_mask.all():
            plt.scatter(embedding[~valid_mask, 0], embedding[~valid_mask, 1],
                       c='lightgray', s=5, alpha=0.3, label='No pLDDT')
        
        plt.colorbar(scatter, label='pLDDT')
        plt.xlabel(f'{results["method"]} 1', fontsize=12)
        plt.ylabel(f'{results["method"]} 2', fontsize=12)
        plt.title('Sequence Space Colored by pLDDT', fontsize=14, fontweight='bold')
        if not valid_mask.all():
            plt.legend()
        plt.tight_layout()
        plt.savefig(f'{output_dir}/umap_by_plddt.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/umap_by_plddt.png")
    
    def plot_largest_clusters_sequence_logos(self, results, output_dir='csv_umap_output', top_n=10):
        """Plot sequence logos for top N largest clusters by size"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Sort clusters by size
        sorted_clusters = sorted(results['analysis'].items(), 
                                key=lambda x: x[1]['size'], reverse=True)[:top_n]
        
        if not sorted_clusters:
            print("No clusters found - skipping sequence logo plots")
            return
        
        # Create sequence logos
        n_clusters = len(sorted_clusters)
        fig, axes = plt.subplots(n_clusters, 1, figsize=(14, 3*n_clusters))
        if n_clusters == 1:
            axes = [axes]
        
        aa_colors = {
            'A': '#1f77b4', 'I': '#1f77b4', 'L': '#1f77b4', 'M': '#1f77b4', 'V': '#1f77b4',
            'F': '#9467bd', 'W': '#9467bd', 'Y': '#9467bd',
            'N': '#2ca02c', 'Q': '#2ca02c', 'S': '#2ca02c', 'T': '#2ca02c',
            'R': '#d62728', 'K': '#d62728', 'H': '#ff7f0e',
            'D': '#ff7f0e', 'E': '#ff7f0e',
            'C': '#e377c2', 'G': '#7f7f7f', 'P': '#bcbd22'
        }
        
        for idx, (cluster_id, data) in enumerate(sorted_clusters):
            ax = axes[idx]
            sequences = data['sequences']
            cluster_size = data['size']
            
            # Calculate position frequencies
            for pos in range(10):
                aa_counts = Counter(seq[pos] for seq in sequences)
                total = len(sequences)
                
                # Sort by frequency
                sorted_aas = sorted(aa_counts.items(), key=lambda x: x[1], reverse=True)
                
                y_offset = 0
                for aa, count in sorted_aas:
                    freq = count / total
                    if freq > 0.05:  # Only show if >5%
                        color = aa_colors.get(aa, '#cccccc')
                        ax.bar(pos + 1, freq, bottom=y_offset, color=color, 
                              edgecolor='white', linewidth=0.5)
                        
                        # Add label if significant
                        if freq > 0.15:
                            ax.text(pos + 1, y_offset + freq/2, aa, 
                                   ha='center', va='center', fontsize=10, fontweight='bold')
                        
                        y_offset += freq
            
            ax.set_xlim(0.5, 10.5)
            ax.set_ylim(0, 1)
            ax.set_xlabel('Position', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'Cluster {cluster_id} (n={cluster_size})', 
                        fontsize=12, fontweight='bold')
            ax.set_xticks(range(1, 11))
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/top_{top_n}_largest_clusters_sequence_logos.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/top_{top_n}_largest_clusters_sequence_logos.png")
    
    def plot_top_clusters_sequence_logos(self, results, output_dir='csv_umap_output', top_n=10):
        """Plot sequence logos for top N clusters by average pLDDT"""
        os.makedirs(output_dir, exist_ok=True)
        
        combined_sequences, combined_metadata = self.get_combined_data()
        seq_ids = list(combined_sequences.keys())
        
        # Get pLDDT column names from configs
        plddt_columns = set()
        for config in self.dataset_configs:
            if 'plddt_column' in config:
                plddt_columns.add(config['plddt_column'])
        
        # Calculate average pLDDT per cluster
        cluster_plddt = {}
        for cluster_id, data in results['analysis'].items():
            cluster_seq_ids = [sid for i, sid in enumerate(seq_ids) if results['labels'][i] == cluster_id]
            
            plddt_values = []
            for sid in cluster_seq_ids:
                metadata = combined_metadata.get(sid, {})
                
                # Try specified pLDDT columns first, then common names
                plddt = None
                for col in plddt_columns:
                    if col in metadata:
                        plddt = metadata[col]
                        break
                
                if plddt is None:
                    # Fallback to common column names
                    plddt = metadata.get('pLDDT') or metadata.get('avg_plddt') or \
                           metadata.get('Mean_Peptide_pLDDT') or metadata.get('mean_plddt')
                
                if plddt is not None and not pd.isna(plddt):
                    plddt_values.append(float(plddt))
            
            if plddt_values:
                cluster_plddt[cluster_id] = np.mean(plddt_values)
        
        # Sort clusters by average pLDDT
        sorted_clusters = sorted(cluster_plddt.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        if not sorted_clusters:
            print("No pLDDT data found in metadata - skipping sequence logo plots")
            return
        
        # Create sequence logos
        n_clusters = len(sorted_clusters)
        fig, axes = plt.subplots(n_clusters, 1, figsize=(14, 3*n_clusters))
        if n_clusters == 1:
            axes = [axes]
        
        aa_colors = {
            'A': '#1f77b4', 'I': '#1f77b4', 'L': '#1f77b4', 'M': '#1f77b4', 'V': '#1f77b4',
            'F': '#9467bd', 'W': '#9467bd', 'Y': '#9467bd',
            'N': '#2ca02c', 'Q': '#2ca02c', 'S': '#2ca02c', 'T': '#2ca02c',
            'R': '#d62728', 'K': '#d62728', 'H': '#ff7f0e',
            'D': '#ff7f0e', 'E': '#ff7f0e',
            'C': '#e377c2', 'G': '#7f7f7f', 'P': '#bcbd22'
        }
        
        for idx, (cluster_id, avg_plddt) in enumerate(sorted_clusters):
            ax = axes[idx]
            sequences = results['analysis'][cluster_id]['sequences']
            
            # Calculate position frequencies
            for pos in range(10):
                aa_counts = Counter(seq[pos] for seq in sequences)
                total = len(sequences)
                
                # Sort by frequency
                sorted_aas = sorted(aa_counts.items(), key=lambda x: x[1], reverse=True)
                
                y_offset = 0
                for aa, count in sorted_aas:
                    freq = count / total
                    if freq > 0.05:  # Only show if >5%
                        color = aa_colors.get(aa, '#cccccc')
                        ax.bar(pos + 1, freq, bottom=y_offset, color=color, 
                              edgecolor='white', linewidth=0.5)
                        
                        # Add label if significant
                        if freq > 0.15:
                            ax.text(pos + 1, y_offset + freq/2, aa, 
                                   ha='center', va='center', fontsize=10, fontweight='bold')
                        
                        y_offset += freq
            
            ax.set_xlim(0.5, 10.5)
            ax.set_ylim(0, 1)
            ax.set_xlabel('Position', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'Cluster {cluster_id} (n={len(sequences)}, avg pLDDT={avg_plddt:.2f})', 
                        fontsize=12, fontweight='bold')
            ax.set_xticks(range(1, 11))
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/top_{top_n}_clusters_sequence_logos.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir}/top_{top_n}_clusters_sequence_logos.png")
    
    def save_results_to_csv(self, results, output_dir='csv_umap_output'):
        """Save all analysis results to CSV files"""
        os.makedirs(output_dir, exist_ok=True)
        
        combined_sequences, combined_metadata = self.get_combined_data()
        seq_ids = list(combined_sequences.keys())
        
        # Save embedding and labels
        embedding_data = {
            'seq_id': seq_ids,
            'x': results['embedding'][:, 0],
            'y': results['embedding'][:, 1],
            'cluster_label': results['labels'],
            'dataset': [self.dataset_labels[sid] for sid in seq_ids],
            'sequence': [combined_sequences[sid] for sid in seq_ids]
        }
        
        # Get pLDDT column names from configs
        plddt_columns = set()
        for config in self.dataset_configs:
            if 'plddt_column' in config:
                plddt_columns.add(config['plddt_column'])
        
        # Extract pLDDT values for all sequences
        plddt_values = []
        for sid in seq_ids:
            metadata = combined_metadata.get(sid, {})
            
            # Try specified pLDDT columns first, then common names
            plddt = None
            for col in plddt_columns:
                if col in metadata:
                    plddt = metadata[col]
                    break
            
            if plddt is None:
                # Fallback to common column names
                plddt = metadata.get('pLDDT') or metadata.get('avg_plddt') or \
                       metadata.get('Mean_Peptide_pLDDT') or metadata.get('mean_plddt')
            
            plddt_values.append(plddt if plddt is not None and not pd.isna(plddt) else np.nan)
        
        # Add pLDDT as explicit column
        embedding_data['pLDDT'] = plddt_values
        
        # Add metadata columns
        if combined_metadata:
            first_metadata = next(iter(combined_metadata.values()))
            for col in first_metadata.keys():
                # Skip if already added as pLDDT
                if col not in embedding_data:
                    embedding_data[col] = [combined_metadata[sid].get(col, np.nan) for sid in seq_ids]
        
        embedding_df = pd.DataFrame(embedding_data)
        embedding_df.to_csv(f'{output_dir}/embedding_data.csv', index=False)
        print(f"Saved: {output_dir}/embedding_data.csv")
        
        # Save cluster summary
        cluster_rows = []
        for cluster_id, data in results['analysis'].items():
            row = {
                'cluster_id': cluster_id,
                'size': data['size']
            }
            
            for dataset_name in self.all_sequences.keys():
                row[f'count_{dataset_name}'] = data['dataset_composition'].get(dataset_name, 0)
            
            cluster_rows.append(row)
        
        cluster_df = pd.DataFrame(cluster_rows)
        cluster_df.to_csv(f'{output_dir}/cluster_summary.csv', index=False)
        print(f"Saved: {output_dir}/cluster_summary.csv")
        
        # Save dataset configuration
        config_df = pd.DataFrame(self.dataset_configs)
        config_df.to_csv(f'{output_dir}/dataset_config.csv', index=False)
        print(f"Saved: {output_dir}/dataset_config.csv")
        
        print(f"\nAll data saved to '{output_dir}/' directory")


# Clustering helper functions (from original script)
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

def choose_eps_by_bisect(embedding, target_range=(30,80),
                         min_samples=12, metric='euclidean',
                         pct_low=70, pct_high=99, max_iter=18):
    """Pick eps for DBSCAN to yield cluster count within target_range"""
    k = max(2, min_samples)
    nbrs = NearestNeighbors(n_neighbors=k, metric=metric).fit(embedding)
    dists, _ = nbrs.kneighbors(embedding)
    knn_d = np.sort(dists[:, -1])

    lo = float(np.percentile(knn_d, pct_low))
    hi = float(np.percentile(knn_d, pct_high))

    def _dbscan(eps):
        return DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(embedding)
    
    def _count_clusters(labels):
        return len(set(labels)) - (1 if -1 in labels else 0)

    labs_lo = _dbscan(lo)
    k_lo = _count_clusters(labs_lo)
    labs_hi = _dbscan(hi)
    k_hi = _count_clusters(labs_hi)

    if k_lo < target_range[0] and k_hi < target_range[0]:
        return labs_lo, lo, k_lo
    if k_lo > target_range[1] and k_hi > target_range[1]:
        return labs_hi, hi, k_hi

    labs_best, eps_best, k_best = (None, None, None)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        labs = _dbscan(mid)
        k_mid = _count_clusters(labs)

        if (k_best is None or
            (target_range[0] <= k_mid <= target_range[1] and
             (k_best < target_range[0] or k_best > target_range[1])) or
            (abs(k_mid - np.mean(target_range)) < abs(k_best - np.mean(target_range)))):
            labs_best, eps_best, k_best = labs, mid, k_mid

        if k_mid > target_range[1]:
            lo = mid
        elif k_mid < target_range[0]:
            hi = mid
        else:
            if hi - lo < 1e-6:
                break
            if k_mid > np.mean(target_range):
                lo = mid
            else:
                hi = mid

    print(f"[bisect] eps={eps_best:.5f} → clusters={k_best}, noise={(labs_best==-1).sum()}")
    return labs_best, eps_best, k_best


def merge_small_clusters(embedding, labels, min_size=50):
    """Merge clusters smaller than min_size into nearest large cluster"""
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


def relabel_consecutive(labels, sort_by="size"):
    """Map cluster IDs to 0..K-1 with optional sorting"""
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
    return new_labels, mapping


def analyze_dataset_composition(analyzer, labels):
    """Analyze how datasets are distributed across clusters"""
    combined_sequences, _ = analyzer.get_combined_data()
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
            dataset_name = analyzer.dataset_labels[seq_id]
            dataset_counts[dataset_name] += 1
            cluster_composition[label][dataset_name] += 1
        
        dataset_composition[label] = dict(dataset_counts)
    
    return dataset_composition, dict(cluster_composition)


def analyze_clusters(analyzer, labels):
    """Analyze cluster composition"""
    combined_sequences, _ = analyzer.get_combined_data()
    seq_ids = list(combined_sequences.keys())
    
    print("Analyzing clusters...")
    
    clusters = defaultdict(list)
    for i, label in enumerate(labels):
        if label != -1:
            seq_id = seq_ids[i]
            clusters[label].append({
                'name': seq_id,
                'sequence': combined_sequences[seq_id],
                'dataset': analyzer.dataset_labels[seq_id]
            })
    
    analysis = {}
    for cluster_id, items in clusters.items():
        dataset_counts = defaultdict(int)
        for item in items:
            dataset_counts[item['dataset']] += 1
        
        sequences = [item['sequence'] for item in items]
        
        analysis[cluster_id] = {
            'size': len(items),
            'sequences': sequences,
            'dataset_composition': dict(dataset_counts)
        }
    
    return analysis


# Main execution
if __name__ == "__main__":
    # Dataset configuration - specify CSV files and sequence columns
    # dataset_configs = [
    #     {'name': 'ModelA', 
    #      'csv_path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/linear_regression_analysis/top_k_designs_from_modelA.csv', 
    #      'sequence_column': 'sequence',
    #      'color': '#1f77b4', 
    #      'description': 'Model A Top 10K'}
    # ]

    dataset_configs = [
        {'name': 'All BB10', 
         'csv_path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Final_peptidearray_candidates/peptide_array_library_designs.csv', 
         'sequence_column': 'sequence',
         'color': '#1f77b4', 
         'description': 'BB10 Library'},

        {'name': 'Controls', 
         'csv_path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Final_peptidearray_candidates/peptide_array_library_controls.csv', 
         'sequence_column': 'sequence',
         'color': '#ff7f0e', 
         'description': 'Controls'},

        {'name': 'WTDM', 
         'csv_path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/double_mutant_candidate.csv', 
         'sequence_column': 'sequence',
         'color': '#9467bd', 
         'description': 'WTDM'},

        {'name': 'High pLDDT BB10', 
         'csv_path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/01_plddt_spatial_analysis/BB10_fancyAF2_high_plddt.csv', 
         'sequence_column': 'Sequence',
         'color': '#d62728', 
         'description': 'High pLDDT BB10'},

        {'name': 'ModelA', 
         'csv_path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/linear_regression_analysis/top_k_designs_from_modelA.csv', 
         'sequence_column': 'sequence',
         'plddt_column': 'predicted_pLDDT',
         'color': '#2ca02c', 
         'description': 'Model A Top 10K'},

        {'name': 'Other Methods', 
         'csv_path': '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/new_methods/combined_top_75th_percentile.csv', 
         'sequence_column': 'Sequence',
         'color': '#8c564b', 
         'description': 'Other Methods'},

         {'name': 'Outliers', 
         'csv_path': ['/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/new_methods/combined_outliers.csv',
         '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/BB10/combined_outliers.csv',
         '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_chai_predictions/chai/BBWT/combined_outliers.csv'], 
         'sequence_column': 'Sequence',
         'color': '#e377c2', 
         'description': 'Outliers'},
    ]
    
    analyzer = CSVSequenceAnalyzer(dataset_configs)
    
    # ========== CONFIGURATION ==========
    # UMAP strictness: 0.0 = very tight clusters, 0.1 = default, 0.5 = loose/spread out
    UMAP_MIN_DIST = 0.1
    # ===================================
    
    # Extract sequences from CSV files
    if not analyzer.extract_sequences_from_csv_files():
        print("Failed to extract sequences")
        exit()

    # Deduplicate identical sequences
    removed, kept = analyzer.deduplicate_sequences()
    
    # Run analysis
    distance_matrix = analyzer.calculate_distances('blosum')
    embedding, method_name = analyzer.reduce_dimensions(distance_matrix, umap_min_dist=UMAP_MIN_DIST)
    
    # Clustering
    labels, eps, k_before = choose_eps_by_bisect(
        embedding,
        target_range=(30, 80),
        min_samples=15,
        metric='euclidean',
        pct_low=70, pct_high=99
    )

    # Optional: merge small clusters
    labels = merge_small_clusters(embedding, labels, min_size=60)
    labels, id_map = relabel_consecutive(labels, sort_by="size")
    print(f"After relabel: K = {len(set(labels) - {-1})}")
    
    dataset_composition, cluster_composition = analyze_dataset_composition(analyzer, labels)
    analysis = analyze_clusters(analyzer, labels)
    
    results = {
        'embedding': embedding,
        'labels': labels,
        'analysis': analysis,
        'dataset_composition': dataset_composition,
        'cluster_composition': cluster_composition,
        'method': method_name
    }
    
    # Save results
    output_dir = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/Final_Sequence_PepPerPrint/Umap'
    analyzer.save_results_to_csv(results, output_dir=output_dir)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    analyzer.plot_umap_by_cluster(results, output_dir=output_dir)
    analyzer.plot_umap_by_dataset(results, output_dir=output_dir)
    analyzer.plot_umap_by_plddt(results, output_dir=output_dir)
    analyzer.plot_top_clusters_sequence_logos(results, output_dir=output_dir, top_n=10)
    analyzer.plot_largest_clusters_sequence_logos(results, output_dir=output_dir, top_n=10)
    
    print(f"\nAnalysis complete! Found {len(analysis)} clusters using {method_name}")
#%%