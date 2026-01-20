#%%
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import re

'---Image settings-----'
size = 30
plt.rc('axes', titlesize=size)     # fontsize of the axes title
plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
plt.rc('legend', fontsize=size)    # legend fontsize
plt.rc('figure', titlesize=5)      # fontsize of the figure title
plt.rc('xtick.major', width=3)     # x axis tick width
plt.rc('ytick.major', width=3)     # y axis tick width
plt.rc('xtick.major', size=8)      # x axis tick length
plt.rc('ytick.major', size=8)      # y axis tick length
plt.rc('xtick.minor', width=1.5)   # minor tick width
plt.rc('ytick.minor', width=1.5)   # minor tick width
plt.rc('xtick.minor', size=4)      # minor tick length
plt.rc('ytick.minor', size=4)      # minor tick length
mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

# BLOSUM62 matrix
BLOSUM62 = {
    'A': {'A': 4, 'R': -1, 'N': -2, 'D': -2, 'C': 0, 'Q': -1, 'E': -1, 'G': 0, 'H': -2, 'I': -1, 'L': -1, 'K': -1, 'M': -1, 'F': -2, 'P': -1, 'S': 1, 'T': 0, 'W': -3, 'Y': -2, 'V': 0},
    'R': {'A': -1, 'R': 5, 'N': 0, 'D': -2, 'C': -3, 'Q': 1, 'E': 0, 'G': -2, 'H': 0, 'I': -3, 'L': -2, 'K': 2, 'M': -1, 'F': -3, 'P': -2, 'S': -1, 'T': -1, 'W': -3, 'Y': -2, 'V': -3},
    'N': {'A': -2, 'R': 0, 'N': 6, 'D': 1, 'C': -3, 'Q': 0, 'E': 0, 'G': 0, 'H': 1, 'I': -3, 'L': -3, 'K': 0, 'M': -2, 'F': -3, 'P': -2, 'S': 1, 'T': 0, 'W': -4, 'Y': -2, 'V': -3},
    'D': {'A': -2, 'R': -2, 'N': 1, 'D': 6, 'C': -3, 'Q': 0, 'E': 2, 'G': -1, 'H': -1, 'I': -3, 'L': -4, 'K': -1, 'M': -3, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -4, 'Y': -3, 'V': -3},
    'C': {'A': 0, 'R': -3, 'N': -3, 'D': -3, 'C': 9, 'Q': -3, 'E': -4, 'G': -3, 'H': -3, 'I': -1, 'L': -1, 'K': -3, 'M': -1, 'F': -2, 'P': -3, 'S': -1, 'T': -1, 'W': -2, 'Y': -2, 'V': -1},
    'Q': {'A': -1, 'R': 1, 'N': 0, 'D': 0, 'C': -3, 'Q': 5, 'E': 2, 'G': -2, 'H': 0, 'I': -3, 'L': -2, 'K': 1, 'M': 0, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -2, 'Y': -1, 'V': -2},
    'E': {'A': -1, 'R': 0, 'N': 0, 'D': 2, 'C': -4, 'Q': 2, 'E': 5, 'G': -2, 'H': 0, 'I': -3, 'L': -3, 'K': 1, 'M': -2, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -3, 'Y': -2, 'V': -2},
    'G': {'A': 0, 'R': -2, 'N': 0, 'D': -1, 'C': -3, 'Q': -2, 'E': -2, 'G': 6, 'H': -2, 'I': -4, 'L': -4, 'K': -2, 'M': -3, 'F': -3, 'P': -2, 'S': 0, 'T': -2, 'W': -2, 'Y': -3, 'V': -3},
    'H': {'A': -2, 'R': 0, 'N': 1, 'D': -1, 'C': -3, 'Q': 0, 'E': 0, 'G': -2, 'H': 8, 'I': -3, 'L': -3, 'K': -1, 'M': -2, 'F': -1, 'P': -2, 'S': -1, 'T': -2, 'W': -2, 'Y': 2, 'V': -3},
    'I': {'A': -1, 'R': -3, 'N': -3, 'D': -3, 'C': -1, 'Q': -3, 'E': -3, 'G': -4, 'H': -3, 'I': 4, 'L': 2, 'K': -3, 'M': 1, 'F': 0, 'P': -3, 'S': -2, 'T': -1, 'W': -3, 'Y': -1, 'V': 3},
    'L': {'A': -1, 'R': -2, 'N': -3, 'D': -4, 'C': -1, 'Q': -2, 'E': -3, 'G': -4, 'H': -3, 'I': 2, 'L': 4, 'K': -2, 'M': 2, 'F': 0, 'P': -3, 'S': -2, 'T': -1, 'W': -2, 'Y': -1, 'V': 1},
    'K': {'A': -1, 'R': 2, 'N': 0, 'D': -1, 'C': -3, 'Q': 1, 'E': 1, 'G': -2, 'H': -1, 'I': -3, 'L': -2, 'K': 5, 'M': -1, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -3, 'Y': -2, 'V': -2},
    'M': {'A': -1, 'R': -1, 'N': -2, 'D': -3, 'C': -1, 'Q': 0, 'E': -2, 'G': -3, 'H': -2, 'I': 1, 'L': 2, 'K': -1, 'M': 5, 'F': 0, 'P': -2, 'S': -1, 'T': -1, 'W': -1, 'Y': -1, 'V': 1},
    'F': {'A': -2, 'R': -3, 'N': -3, 'D': -3, 'C': -2, 'Q': -3, 'E': -3, 'G': -3, 'H': -1, 'I': 0, 'L': 0, 'K': -3, 'M': 0, 'F': 6, 'P': -4, 'S': -2, 'T': -2, 'W': 1, 'Y': 3, 'V': -1},
    'P': {'A': -1, 'R': -2, 'N': -2, 'D': -1, 'C': -3, 'Q': -1, 'E': -1, 'G': -2, 'H': -2, 'I': -3, 'L': -3, 'K': -1, 'M': -2, 'F': -4, 'P': 7, 'S': -1, 'T': -1, 'W': -4, 'Y': -3, 'V': -2},
    'S': {'A': 1, 'R': -1, 'N': 1, 'D': 0, 'C': -1, 'Q': 0, 'E': 0, 'G': 0, 'H': -1, 'I': -2, 'L': -2, 'K': 0, 'M': -1, 'F': -2, 'P': -1, 'S': 4, 'T': 1, 'W': -3, 'Y': -2, 'V': -2},
    'T': {'A': 0, 'R': -1, 'N': 0, 'D': -1, 'C': -1, 'Q': -1, 'E': -1, 'G': -2, 'H': -2, 'I': -1, 'L': -1, 'K': -1, 'M': -1, 'F': -2, 'P': -1, 'S': 1, 'T': 5, 'W': -2, 'Y': -2, 'V': 0},
    'W': {'A': -3, 'R': -3, 'N': -4, 'D': -4, 'C': -2, 'Q': -2, 'E': -3, 'G': -2, 'H': -2, 'I': -3, 'L': -2, 'K': -3, 'M': -1, 'F': 1, 'P': -4, 'S': -3, 'T': -2, 'W': 11, 'Y': 2, 'V': -3},
    'Y': {'A': -2, 'R': -2, 'N': -2, 'D': -3, 'C': -2, 'Q': -1, 'E': -2, 'G': -3, 'H': 2, 'I': -1, 'L': -1, 'K': -2, 'M': -1, 'F': 3, 'P': -3, 'S': -2, 'T': -2, 'W': 2, 'Y': 7, 'V': -1},
    'V': {'A': 0, 'R': -3, 'N': -3, 'D': -3, 'C': -1, 'Q': -2, 'E': -2, 'G': -3, 'H': -3, 'I': 3, 'L': 1, 'K': -2, 'M': 1, 'F': -1, 'P': -2, 'S': -2, 'T': 0, 'W': -3, 'Y': -1, 'V': 4}
}   

# class MotifScanner:
#     def __init__(self, sequence, motif):
#         self.sequence = sequence
#         self.motif = motif
#         self.parsed_motif = self.parse_motif(motif)
        
#     def parse_motif(self, motif):
#         """Parse a motif string like '[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]' into a list of sets."""
#         pattern = r'\[(.*?)\]'
#         return [set(match) for match in re.findall(pattern, motif)]
    
#     def calculate_position_score(self, pos, motif_pos):
#         """Calculate score based on whether amino acid matches the motif position."""
#         if not motif_pos or pos not in BLOSUM62:  # Handle invalid amino acids
#             return 0
            
#         # Check if the amino acid is in the allowed set for this position
#         return 1 if pos in motif_pos else 0
        
#     def scan_sequence(self):
#         """Scan the sequence and return scores for each position."""
#         motif_length = len(self.parsed_motif)
#         scores = []
        
#         for i in range(len(self.sequence) - motif_length + 1):
#             position_scores = []
#             for j in range(motif_length):
#                 curr_aa = self.sequence[i + j]
#                 motif_pos = self.parsed_motif[j]
#                 score = self.calculate_position_score(curr_aa, motif_pos)
#                 position_scores.append(score)
            
#             total_score = sum(position_scores)  # Count number of matching positions
#             scores.append({
#                 'position': i + 1,
#                 'score': total_score,
#                 'sequence': self.sequence[i:i + motif_length],
#                 'position_scores': position_scores
#             })
            
#         return scores

#     def plot_results(self, scores, threshold=None):
#         """Plot the scanning results."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         positions = [s['position'] for s in scores]
#         score_values = [s['score'] for s in scores]
        
#         plt.figure(figsize=(12, 6))
#         plt.plot(positions, score_values, label='Match Score')
#         plt.xlabel('Sequence Position')
#         plt.ylabel('Number of Matching Positions')
#         plt.title('Motif Scanning Results')
#         plt.grid(True, alpha=0.3)
        
#         # Find and mark high-scoring regions
#         high_scoring = [(pos, score) for pos, score in zip(positions, score_values) if score > threshold]
#         if high_scoring:
#             high_pos, high_scores = zip(*high_scoring)
#             plt.scatter(high_pos, high_scores, color='red', label=f'Score > {threshold:.1f}')
        
#         plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.5, label='Threshold')
#         plt.legend()
#         plt.tight_layout()
#         plt.show()
#         return plt

#     def print_results_summary(self, scores, threshold=None):
#         """Print a summary of the scanning results."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         top_hits = self.get_top_hits(scores, threshold)
        
#         print(f"\nMotif Scanning Results Summary")
#         print(f"{'='*50}")
#         print(f"Motif pattern: {self.motif}")
#         print(f"Sequence length: {len(self.sequence)}")
#         print(f"Number of positions scanned: {len(scores)}")
#         print(f"\nTop hits (matches > {threshold:.1f}):")
#         print(f"{'Position':^10}{'Matches':^12}{'Sequence':^15}{'Position Matches':^30}")
#         print(f"{'-'*67}")
        
#         for hit in top_hits:
#             pos_scores = ','.join([f"{x:2}" for x in hit['position_scores']])
#             print(f"{hit['position']:^10}{hit['score']:^12.1f}{hit['sequence']:^15} [{pos_scores}]")

#     def get_top_hits(self, scores, threshold=None):
#         """Return detailed information about top-scoring matches."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         top_hits = [s for s in scores if s['score'] > threshold]
#         return sorted(top_hits, key=lambda x: x['score'], reverse=True)

# def main():
#     # Example sequence and motif
#     sequence = ("MSDNGPQNQRNAPRITFGGPSDSTGSNQNGERSGARSKQRRPQGLPNNTASWFTALTQHG"
#                "KEDLKFPRGQGVPINTNSSPDDQIGYYRRATRRIRGGDGKMKDLSPRWYFYYLGTGPEAG"
#                "LPYGANKDGIIWVATEGALNTPKDHIGTRNPANNAAIVLQLPQGTTLPKGFYAEGSRGGS"
#                "QASSRSSSRSRNSSRNSTPGSSRGTSPARMAGNGGDAALALLLLDRLNQLESKMSGKGQQ"
#                "QQGQTVTKKSAAEASKKPRQKRTATKAYNVTQAFGRRGPEQTQGNFGDQELIRQGTDYKH"
#                "WPQIAQFAPSASAFFGMSRIGMEVTPSGTWLTYTGAIKLDDKDPNFKDQVILLNKHIDAY"
#                "KTFPPTEPKKDKKKKADETQALPQRQKKQQTVTLLPAADLDDFSKQLQQSMSSADSTQA")
    
#     motif = "[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]"
    
#     # Create scanner instance
#     scanner = MotifScanner(sequence, motif)
    
#     # Perform scanning
#     scores = scanner.scan_sequence()
    
#     # Print summary of results
#     scanner.print_results_summary(scores)
    
#     # Plot results and save
#     plt = scanner.plot_results(scores)
#     plt.savefig('motif_scan_results.png', dpi=300, bbox_inches='tight')
#     plt.close()


# class MotifScanner:
#     def __init__(self, sequence, motif):
#         self.sequence = sequence
#         self.motif = motif
#         self.parsed_motif = self.parse_motif(motif)
        
#     def parse_motif(self, motif):
#         """Parse a motif string like '[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]' into a list of sets."""
#         pattern = r'\[(.*?)\]'
#         return [set(match) for match in re.findall(pattern, motif)]
    
#     def calculate_position_score(self, pos, motif_pos):
#         """Calculate score with partial credit for similar amino acids."""
#         if not motif_pos or pos not in BLOSUM62:  # Handle invalid amino acids
#             return 0
            
#         if pos in motif_pos:
#             return 1.0  # Full score for exact match
            
#         # Calculate similarity scores with all allowed amino acids
#         similarity_scores = [BLOSUM62[pos].get(allowed, -4) for allowed in motif_pos]
#         max_similarity = max(similarity_scores)
        
#         # Convert BLOSUM62 score to partial credit
#         # BLOSUM62 scores typically range from -4 to +11
#         # We'll convert this to a 0-0.5 scale for partial credit
#         if max_similarity > 0:
#             return 0.5 * (max_similarity / 11)  # Maximum partial credit is 0.5
#         else:
#             return 0  # No credit for negative BLOSUM62 scores
        
#     def scan_sequence(self):
#         """Scan the sequence and return scores for each position."""
#         motif_length = len(self.parsed_motif)
#         scores = []
        
#         for i in range(len(self.sequence) - motif_length + 1):
#             position_scores = []
#             for j in range(motif_length):
#                 curr_aa = self.sequence[i + j]
#                 motif_pos = self.parsed_motif[j]
#                 score = self.calculate_position_score(curr_aa, motif_pos)
#                 position_scores.append(score)
            
#             total_score = sum(position_scores)
#             scores.append({
#                 'position': i + 1,
#                 'score': total_score,
#                 'sequence': self.sequence[i:i + motif_length],
#                 'position_scores': position_scores
#             })
            
#         return scores

#     def plot_results(self, scores, threshold=None):
#         """Plot the scanning results."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         positions = [s['position'] for s in scores]
#         score_values = [s['score'] for s in scores]
        
#         plt.figure(figsize=(12, 6))
#         plt.plot(positions, score_values, label='Match Score')
#         plt.xlabel('Sequence Position')
#         plt.ylabel('Score (1.0 per match, up to 0.5 for similar)')
#         plt.title('Motif Scanning Results with Partial Scoring')
#         plt.grid(True, alpha=0.3)
        
#         # Find and mark high-scoring regions
#         high_scoring = [(pos, score) for pos, score in zip(positions, score_values) if score > threshold]
#         if high_scoring:
#             high_pos, high_scores = zip(*high_scoring)
#             plt.scatter(high_pos, high_scores, color='red', label=f'Score > {threshold:.1f}')
        
#         plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.5, label='Threshold')
#         plt.legend()
#         plt.tight_layout()
#         plt.show()
#         return plt

#     def print_results_summary(self, scores, threshold=None):
#         """Print a summary of the scanning results."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         top_hits = self.get_top_hits(scores, threshold)
        
#         print(f"\nMotif Scanning Results Summary")
#         print(f"{'='*60}")
#         print(f"Motif pattern: {self.motif}")
#         print(f"Sequence length: {len(self.sequence)}")
#         print(f"Number of positions scanned: {len(scores)}")
#         print(f"\nScoring system:")
#         print(f"- Exact match: 1.0")
#         print(f"- Similar amino acids: up to 0.5 based on BLOSUM62 similarity")
#         print(f"- Non-similar: 0")
#         print(f"\nTop hits (score > {threshold:.1f}):")
#         print(f"{'Position':^10}{'Score':^12}{'Sequence':^15}{'Position Scores':^40}")
#         print(f"{'-'*77}")
        
#         for hit in top_hits:
#             pos_scores = ','.join([f"{x:.2f}" for x in hit['position_scores']])
#             print(f"{hit['position']:^10}{hit['score']:^12.2f}{hit['sequence']:^15} [{pos_scores}]")

#     def get_top_hits(self, scores, threshold=None):
#         """Return detailed information about top-scoring matches."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         top_hits = [s for s in scores if s['score'] > threshold]
#         return sorted(top_hits, key=lambda x: x['score'], reverse=True)


# class MotifScanner:
#     def __init__(self, sequence, motif):
#         self.sequence = sequence
#         self.motif = motif
#         self.parsed_motif = self.parse_motif(motif)
        
#         # Find min and max BLOSUM62 scores for normalization
#         self.min_blosum = min(min(row.values()) for row in BLOSUM62.values())
#         self.max_blosum = max(max(row.values()) for row in BLOSUM62.values())
#         self.blosum_range = self.max_blosum - self.min_blosum
        
#     def parse_motif(self, motif):
#         """Parse a motif string like '[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]' into a list of sets."""
#         pattern = r'\[(.*?)\]'
#         return [set(match) for match in re.findall(pattern, motif)]
    
#     def normalize_blosum_score(self, score):
#         """Convert BLOSUM62 score to a value between 0 and 1."""
#         return (score - self.min_blosum) / self.blosum_range
        
#     def calculate_position_score(self, pos, motif_pos):
#         """Calculate smooth score based on BLOSUM62 similarity."""
#         if not motif_pos or pos not in BLOSUM62:  # Handle invalid amino acids
#             return 0
            
#         # Calculate similarity scores with all allowed amino acids
#         similarity_scores = [BLOSUM62[pos].get(allowed, self.min_blosum) for allowed in motif_pos]
#         max_similarity = max(similarity_scores)
        
#         # Convert to smooth score between 0 and 1
#         return self.normalize_blosum_score(max_similarity)
        
#     def scan_sequence(self):
#         """Scan the sequence and return scores for each position."""
#         motif_length = len(self.parsed_motif)
#         scores = []
        
#         for i in range(len(self.sequence) - motif_length + 1):
#             position_scores = []
#             sequence_window = self.sequence[i:i + motif_length]
            
#             for j in range(motif_length):
#                 curr_aa = sequence_window[j]
#                 motif_pos = self.parsed_motif[j]
#                 score = self.calculate_position_score(curr_aa, motif_pos)
#                 position_scores.append(score)
            
#             total_score = sum(position_scores)
#             scores.append({
#                 'position': i + 1,
#                 'score': total_score,
#                 'sequence': sequence_window,
#                 'position_scores': position_scores
#             })
            
#         return scores

#     def plot_results(self, scores, threshold=None):
#         """Plot the scanning results."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         positions = [s['position'] for s in scores]
#         score_values = [s['score'] for s in scores]
        
#         plt.figure(figsize=(12, 6))
#         plt.plot(positions, score_values, label='BLOSUM62 Similarity Score')
#         plt.xlabel('Sequence Position')
#         plt.ylabel('Cumulative Similarity Score')
#         plt.title('Motif Scanning Results with Smooth BLOSUM62 Scoring')
#         plt.grid(True, alpha=0.3)
        
#         # Find and mark high-scoring regions
#         high_scoring = [(pos, score) for pos, score in zip(positions, score_values) if score > threshold]
#         if high_scoring:
#             high_pos, high_scores = zip(*high_scoring)
#             plt.scatter(high_pos, high_scores, color='red', label=f'Score > {threshold:.2f}')
        
#         plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.5, label='Threshold')
#         plt.legend()
#         plt.tight_layout()
#         plt.show()
#         return plt

#     def print_results_summary(self, scores, threshold=None):
#         """Print a summary of the scanning results."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         top_hits = self.get_top_hits(scores, threshold)
        
#         print(f"\nMotif Scanning Results Summary")
#         print(f"{'='*60}")
#         print(f"Motif pattern: {self.motif}")
#         print(f"Sequence length: {len(self.sequence)}")
#         print(f"Number of positions scanned: {len(scores)}")
#         print(f"\nScoring system:")
#         print(f"- Scores are normalized BLOSUM62 similarities (0-1 per position)")
#         print(f"- Perfect match in all positions would score {len(self.parsed_motif)}")
#         print(f"\nTop hits (score > {threshold:.2f}):")
#         print(f"{'Position':^10}{'Score':^12}{'Sequence':^15}{'Position Scores':^40}")
#         print(f"{'-'*77}")
        
#         for hit in top_hits:
#             pos_scores = ','.join([f"{x:.2f}" for x in hit['position_scores']])
#             print(f"{hit['position']:^10}{hit['score']:^12.2f}{hit['sequence']:^15} [{pos_scores}]")

#     def get_top_hits(self, scores, threshold=None):
#         """Return detailed information about top-scoring matches."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         top_hits = [s for s in scores if s['score'] > threshold]
#         return sorted(top_hits, key=lambda x: x['score'], reverse=True)


class MotifScanner:
    def __init__(self, sequence, motif):
        self.sequence = sequence
        self.motif = motif
        self.parsed_motif = self.parse_motif(motif)
        
    def parse_motif(self, motif):
        """Parse a motif string like '[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]' into a list of sets."""
        pattern = r'\[(.*?)\]'
        return [set(match) for match in re.findall(pattern, motif)]
    
    def calculate_position_score(self, pos, motif_pos):
        """Calculate score with exact matches = 1 and partial matches based on normalized BLOSUM62."""
        if not motif_pos or pos not in BLOSUM62:  # Handle invalid amino acids
            return 0
            
        # Exact match gets a score of 1
        if pos in motif_pos:
            return 1.0
            
        # For mismatches, calculate similarity using BLOSUM62
        similarity_scores = [BLOSUM62[pos].get(allowed, -4) for allowed in motif_pos]
        max_similarity = max(similarity_scores)
        
        # Convert BLOSUM62 score to a partial score
        # We want positive BLOSUM62 scores to give some credit
        # but ensure it's less than 1 (which is reserved for exact matches)
        if max_similarity > 0:
            # Map positive BLOSUM62 scores (typically 1 to 11) to range 0.1 to 0.5
            return 0.1 + (0.4 * max_similarity / 11)
        else:
            # Negative or zero BLOSUM62 scores get minimal or no credit
            return max(0, 0.1 * (max_similarity + 4) / 4)  # Small positive score for marginally negative matches
        
    def scan_sequence(self):
        """Scan the sequence and return scores for each position."""
        motif_length = len(self.parsed_motif)
        scores = []
        
        for i in range(len(self.sequence) - motif_length + 1):
            position_scores = []
            sequence_window = self.sequence[i:i + motif_length]
            
            for j in range(motif_length):
                curr_aa = sequence_window[j]
                motif_pos = self.parsed_motif[j]
                score = self.calculate_position_score(curr_aa, motif_pos)
                position_scores.append(score)
            
            total_score = sum(position_scores)
            scores.append({
                'position': i + 1,
                'score': total_score,
                'sequence': sequence_window,
                'position_scores': position_scores,
                'matches': sum(1 for s in position_scores if s == 1.0)  # Count exact matches
            })
            
        return scores

    def plot_results(self, scores, threshold=None):
        """Plot the scanning results."""
        if threshold is None:
            # Set threshold to mean + 1 standard deviation of scores by default
            score_values = [s['score'] for s in scores]
            threshold = np.mean(score_values) + np.std(score_values)
            
        positions = [s['position'] for s in scores]
        score_values = [s['score'] for s in scores]
        
        plt.figure(figsize=(12, 6))
        plt.plot(positions, score_values, label='Score')
        plt.xlabel('Sequence Position')
        plt.ylabel('BLOSUM62 Score')
        # plt.title('Motif Scanning Results')
        plt.grid(True, alpha=0.3)
        
        # Find and mark high-scoring regions
        # high_scoring = [(pos, score) for pos, score in zip(positions, score_values) if score > threshold]
        # if high_scoring:
        #     high_pos, high_scores = zip(*high_scoring)
        #     plt.scatter(high_pos, high_scores, color='red', label=f'Score > {threshold:.2f}')
        
        # plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.5, label='Threshold')
        plt.tick_params(direction='in')
        plt.legend()
        plt.tight_layout()
        plt.show()
        return plt

    def print_results_summary(self, scores, threshold=None):
        """Print a summary of the scanning results."""
        if threshold is None:
            # Set threshold to mean + 1 standard deviation of scores by default
            score_values = [s['score'] for s in scores]
            threshold = np.mean(score_values) + np.std(score_values)
            
        top_hits = self.get_top_hits(scores, threshold)
        
        print(f"\nMotif Scanning Results Summary")
        print(f"{'='*70}")
        print(f"Motif pattern: {self.motif}")
        print(f"Sequence length: {len(self.sequence)}")
        print(f"Number of positions scanned: {len(scores)}")
        print(f"\nScoring system:")
        print(f"- Exact match: 1.0")
        print(f"- Positive BLOSUM62 similarity: 0.1 to 0.5")
        print(f"- Negative BLOSUM62 similarity: 0 to 0.1")
        print(f"\nTop hits (score > {threshold:.2f}):")
        print(f"{'Position':^10}{'Score':^12}{'Matches':^10}{'Sequence':^15}{'Position Scores':^40}")
        print(f"{'-'*87}")
        
        for hit in top_hits:
            pos_scores = ','.join([f"{x:.2f}" for x in hit['position_scores']])
            print(f"{hit['position']:^10}{hit['score']:^12.2f}{hit['matches']:^10}{hit['sequence']:^15} [{pos_scores}]")

    def get_top_hits(self, scores, threshold=None):
        """Return detailed information about top-scoring matches."""
        if threshold is None:
            # Set threshold to mean + 1 standard deviation of scores by default
            score_values = [s['score'] for s in scores]
            threshold = np.mean(score_values) + np.std(score_values)
            
        top_hits = [s for s in scores if s['score'] > threshold]
        return sorted(top_hits, key=lambda x: x['score'], reverse=True)

def main():
    # Example sequence and motif
    sequence = ("MSDNGPQNQRNAPRITFGGPSDSTGSNQNGERSGARSKQRRPQGLPNNTASWFTALTQHGKEDLKFPRGQGVPINTNSSPDDQIGYYRRATRRIRGGDGKMKDLSPRWYFYYLGTGPEAGLPYGANKDGIIWVATEGALNTPKDHIGTRNPANNAAIVLQLPQGTTLPKGFYAEGSRGGSQASSRSSSRSRNSSRNSTPGSSRGTSPARMAGNGGDAALALLLLDRLNQLESKMSGKGQQQQGQTVTKKSAAEASKKPRQKRTATKAYNVTQAFGRRGPEQTQGNFGDQELIRQGTDYKHWPQIAQFAPSASAFFGMSRIGMEVTPSGTWLTYTGAIKLDDKDPNFKDQVILLNKHIDAYKTFPPTEPKKDKKKKADETQALPQRQKKQQTVTLLPAADLDDFSKQLQQSMSSADSTQA")
    
    motif = "[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]"
    
    # motif = "[SD][ETL][LEA][AEK][E][ELV][LE][ENKL][KLQA][LE]"
    # motif = "[SD][FR][SN][EKAS][ELD][LV][EQ][KAEN][SH][YD]"
    
    # motif = "[S][FR][SN][EK][EL][L][E][KA][SH][YD]"
    
    # motif = "[SD][EYTF][LEP][EAQ][E][LEVS][LE][EKLN][KQA][LER]"
    # motif = "[VKS][TYS][DPQ][E][LI][LSA][EQRK][AEQD][RY]"
    
    # Create scanner instance
    scanner = MotifScanner(sequence, motif)
    
    # Perform scanning
    scores = scanner.scan_sequence()
    
    # Print summary of results
    scanner.print_results_summary(scores)
    
    # Plot results and save
    plt = scanner.plot_results(scores)
    plt.savefig('motif_scan_results.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()
    
#%%