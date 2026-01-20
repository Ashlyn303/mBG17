# #%%
# import numpy as np
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# import re

# '---Image settings-----'
# size = 30
# plt.rc('axes', titlesize=size)     # fontsize of the axes title
# plt.rc('axes', labelsize=size)     # fontsize of the x and y labels
# plt.rc('xtick', labelsize=size)    # fontsize of the tick labels
# plt.rc('ytick', labelsize=size)    # fontsize of the tick labels
# plt.rc('legend', fontsize=size)    # legend fontsize
# plt.rc('figure', titlesize=5)      # fontsize of the figure title
# plt.rc('xtick.major', width=3)     # x axis tick width
# plt.rc('ytick.major', width=3)     # y axis tick width
# plt.rc('xtick.major', size=8)      # x axis tick length
# plt.rc('ytick.major', size=8)      # y axis tick length
# plt.rc('xtick.minor', width=1.5)   # minor tick width
# plt.rc('ytick.minor', width=1.5)   # minor tick width
# plt.rc('xtick.minor', size=4)      # minor tick length
# plt.rc('ytick.minor', size=4)      # minor tick length
# mpl.rcParams['figure.figsize'] = 4, 5
# mpl.rcParams['axes.linewidth'] = 2
# mpl.rcParams['lines.linewidth'] = 3
# mpl.rcParams['lines.markersize'] = 10

# # BLOSUM62 matrix
# BLOSUM62 = {
#     'A': {'A': 4, 'R': -1, 'N': -2, 'D': -2, 'C': 0, 'Q': -1, 'E': -1, 'G': 0, 'H': -2, 'I': -1, 'L': -1, 'K': -1, 'M': -1, 'F': -2, 'P': -1, 'S': 1, 'T': 0, 'W': -3, 'Y': -2, 'V': 0},
#     'R': {'A': -1, 'R': 5, 'N': 0, 'D': -2, 'C': -3, 'Q': 1, 'E': 0, 'G': -2, 'H': 0, 'I': -3, 'L': -2, 'K': 2, 'M': -1, 'F': -3, 'P': -2, 'S': -1, 'T': -1, 'W': -3, 'Y': -2, 'V': -3},
#     'N': {'A': -2, 'R': 0, 'N': 6, 'D': 1, 'C': -3, 'Q': 0, 'E': 0, 'G': 0, 'H': 1, 'I': -3, 'L': -3, 'K': 0, 'M': -2, 'F': -3, 'P': -2, 'S': 1, 'T': 0, 'W': -4, 'Y': -2, 'V': -3},
#     'D': {'A': -2, 'R': -2, 'N': 1, 'D': 6, 'C': -3, 'Q': 0, 'E': 2, 'G': -1, 'H': -1, 'I': -3, 'L': -4, 'K': -1, 'M': -3, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -4, 'Y': -3, 'V': -3},
#     'C': {'A': 0, 'R': -3, 'N': -3, 'D': -3, 'C': 9, 'Q': -3, 'E': -4, 'G': -3, 'H': -3, 'I': -1, 'L': -1, 'K': -3, 'M': -1, 'F': -2, 'P': -3, 'S': -1, 'T': -1, 'W': -2, 'Y': -2, 'V': -1},
#     'Q': {'A': -1, 'R': 1, 'N': 0, 'D': 0, 'C': -3, 'Q': 5, 'E': 2, 'G': -2, 'H': 0, 'I': -3, 'L': -2, 'K': 1, 'M': 0, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -2, 'Y': -1, 'V': -2},
#     'E': {'A': -1, 'R': 0, 'N': 0, 'D': 2, 'C': -4, 'Q': 2, 'E': 5, 'G': -2, 'H': 0, 'I': -3, 'L': -3, 'K': 1, 'M': -2, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -3, 'Y': -2, 'V': -2},
#     'G': {'A': 0, 'R': -2, 'N': 0, 'D': -1, 'C': -3, 'Q': -2, 'E': -2, 'G': 6, 'H': -2, 'I': -4, 'L': -4, 'K': -2, 'M': -3, 'F': -3, 'P': -2, 'S': 0, 'T': -2, 'W': -2, 'Y': -3, 'V': -3},
#     'H': {'A': -2, 'R': 0, 'N': 1, 'D': -1, 'C': -3, 'Q': 0, 'E': 0, 'G': -2, 'H': 8, 'I': -3, 'L': -3, 'K': -1, 'M': -2, 'F': -1, 'P': -2, 'S': -1, 'T': -2, 'W': -2, 'Y': 2, 'V': -3},
#     'I': {'A': -1, 'R': -3, 'N': -3, 'D': -3, 'C': -1, 'Q': -3, 'E': -3, 'G': -4, 'H': -3, 'I': 4, 'L': 2, 'K': -3, 'M': 1, 'F': 0, 'P': -3, 'S': -2, 'T': -1, 'W': -3, 'Y': -1, 'V': 3},
#     'L': {'A': -1, 'R': -2, 'N': -3, 'D': -4, 'C': -1, 'Q': -2, 'E': -3, 'G': -4, 'H': -3, 'I': 2, 'L': 4, 'K': -2, 'M': 2, 'F': 0, 'P': -3, 'S': -2, 'T': -1, 'W': -2, 'Y': -1, 'V': 1},
#     'K': {'A': -1, 'R': 2, 'N': 0, 'D': -1, 'C': -3, 'Q': 1, 'E': 1, 'G': -2, 'H': -1, 'I': -3, 'L': -2, 'K': 5, 'M': -1, 'F': -3, 'P': -1, 'S': 0, 'T': -1, 'W': -3, 'Y': -2, 'V': -2},
#     'M': {'A': -1, 'R': -1, 'N': -2, 'D': -3, 'C': -1, 'Q': 0, 'E': -2, 'G': -3, 'H': -2, 'I': 1, 'L': 2, 'K': -1, 'M': 5, 'F': 0, 'P': -2, 'S': -1, 'T': -1, 'W': -1, 'Y': -1, 'V': 1},
#     'F': {'A': -2, 'R': -3, 'N': -3, 'D': -3, 'C': -2, 'Q': -3, 'E': -3, 'G': -3, 'H': -1, 'I': 0, 'L': 0, 'K': -3, 'M': 0, 'F': 6, 'P': -4, 'S': -2, 'T': -2, 'W': 1, 'Y': 3, 'V': -1},
#     'P': {'A': -1, 'R': -2, 'N': -2, 'D': -1, 'C': -3, 'Q': -1, 'E': -1, 'G': -2, 'H': -2, 'I': -3, 'L': -3, 'K': -1, 'M': -2, 'F': -4, 'P': 7, 'S': -1, 'T': -1, 'W': -4, 'Y': -3, 'V': -2},
#     'S': {'A': 1, 'R': -1, 'N': 1, 'D': 0, 'C': -1, 'Q': 0, 'E': 0, 'G': 0, 'H': -1, 'I': -2, 'L': -2, 'K': 0, 'M': -1, 'F': -2, 'P': -1, 'S': 4, 'T': 1, 'W': -3, 'Y': -2, 'V': -2},
#     'T': {'A': 0, 'R': -1, 'N': 0, 'D': -1, 'C': -1, 'Q': -1, 'E': -1, 'G': -2, 'H': -2, 'I': -1, 'L': -1, 'K': -1, 'M': -1, 'F': -2, 'P': -1, 'S': 1, 'T': 5, 'W': -2, 'Y': -2, 'V': 0},
#     'W': {'A': -3, 'R': -3, 'N': -4, 'D': -4, 'C': -2, 'Q': -2, 'E': -3, 'G': -2, 'H': -2, 'I': -3, 'L': -2, 'K': -3, 'M': -1, 'F': 1, 'P': -4, 'S': -3, 'T': -2, 'W': 11, 'Y': 2, 'V': -3},
#     'Y': {'A': -2, 'R': -2, 'N': -2, 'D': -3, 'C': -2, 'Q': -1, 'E': -2, 'G': -3, 'H': 2, 'I': -1, 'L': -1, 'K': -2, 'M': -1, 'F': 3, 'P': -3, 'S': -2, 'T': -2, 'W': 2, 'Y': 7, 'V': -1},
#     'V': {'A': 0, 'R': -3, 'N': -3, 'D': -3, 'C': -1, 'Q': -2, 'E': -2, 'G': -3, 'H': -3, 'I': 3, 'L': 1, 'K': -2, 'M': 1, 'F': -1, 'P': -2, 'S': -2, 'T': 0, 'W': -3, 'Y': -1, 'V': 4}
# }   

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
#         """Calculate score with exact matches = 1 and partial matches based on normalized BLOSUM62."""
#         if not motif_pos or pos not in BLOSUM62:  # Handle invalid amino acids
#             return 0
            
#         # Exact match gets a score of 1
#         if pos in motif_pos:
#             return 1.0
            
#         # For mismatches, calculate similarity using BLOSUM62
#         similarity_scores = [BLOSUM62[pos].get(allowed, -4) for allowed in motif_pos]
#         max_similarity = max(similarity_scores)
        
#         # Convert BLOSUM62 score to a partial score
#         # We want positive BLOSUM62 scores to give some credit
#         # but ensure it's less than 1 (which is reserved for exact matches)
#         if max_similarity > 0:
#             # Map positive BLOSUM62 scores (typically 1 to 11) to range 0.1 to 0.5
#             return 0.1 + (0.4 * max_similarity / 11)
#         else:
#             # Negative or zero BLOSUM62 scores get minimal or no credit
#             return max(0, 0.1 * (max_similarity + 4) / 4)  # Small positive score for marginally negative matches
        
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
#                 'position_scores': position_scores,
#                 'matches': sum(1 for s in position_scores if s == 1.0)  # Count exact matches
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
        
#         plt.figure(figsize=(12, 8))
#         plt.plot(positions, score_values, label='Score')
#         plt.xlabel('Sequence Position')
#         plt.ylabel('Normalized BLOSUM62 Score')
#         plt.grid(True, alpha=0.3)
        
#         plt.tick_params(direction='in')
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
#         print(f"{'='*70}")
#         print(f"Motif pattern: {self.motif}")
#         print(f"Sequence length: {len(self.sequence)}")
#         print(f"Number of positions scanned: {len(scores)}")
#         print(f"\nScoring system:")
#         print(f"- Exact match: 1.0")
#         print(f"- Positive BLOSUM62 similarity: 0.1 to 0.5")
#         print(f"- Negative BLOSUM62 similarity: 0 to 0.1")
#         print(f"\nTop hits (score > {threshold:.2f}):")
#         print(f"{'Position':^10}{'Score':^12}{'Matches':^10}{'Sequence':^15}{'Position Scores':^40}")
#         print(f"{'-'*87}")
        
#         for hit in top_hits:
#             pos_scores = ','.join([f"{x:.2f}" for x in hit['position_scores']])
#             print(f"{hit['position']:^10}{hit['score']:^12.2f}{hit['matches']:^10}{hit['sequence']:^15} [{pos_scores}]")

#     def get_top_hits(self, scores, threshold=None):
#         """Return detailed information about top-scoring matches."""
#         if threshold is None:
#             # Set threshold to mean + 1 standard deviation of scores by default
#             score_values = [s['score'] for s in scores]
#             threshold = np.mean(score_values) + np.std(score_values)
            
#         top_hits = [s for s in scores if s['score'] > threshold]
#         return sorted(top_hits, key=lambda x: x['score'], reverse=True)
    
#     def print_top_5_sequences(self, scores):
#         """Print the top 5 sequences with the highest BLOSUM62 scores and compare to reference."""
#         # Get best motif combinations for the top 5 matches
#         best_combinations = self.find_best_motif_combinations(scores, top_n=5, top_combos_per_match=5)
        
#         print("\nTop 5 Sequences with Highest BLOSUM62 Scores")
#         print("=" * 120)
        
#         # Get the top 5 scores
#         top_5 = sorted(scores, key=lambda x: x['score'], reverse=True)[:5]
        
#         for i, (hit, match_combos) in enumerate(zip(top_5, best_combinations), 1):
#             # Calculate position-by-position match with the motif
#             sequence = hit['sequence']
#             position = hit['position']
#             match_percentage = (hit['score'] / len(self.parsed_motif)) * 100
            
#             print(f"\n{i}. Match at Position {position}: {sequence}  (Norm Score: {hit['score']:.2f}, Match: {match_percentage:.1f}%)")
#             print("-" * 100)
            
#             print(f"Top 5 Motif Combinations for {sequence}:")
#             print(f"{'Rank':^6}{'Motif Combination':^20}{'BLOSUM Score':^14}{'Norm Score':^12}")
#             print(f"{'-'*52}")
            
#             # Print the top combinations for this match
#             for j, combo in enumerate(match_combos['top_combinations'], 1):
#                 print(f"{j:^6}{combo['combination']:^20}{combo['total_blosum_score']:^14.2f}{combo['normalized_score']:^12.2f}")
            
#             # Print detailed breakdown for the best combination
#             best_combo = match_combos['top_combinations'][0]
#             print(f"\nBest Combination Breakdown: {best_combo['combination']}")
#             print(f"{'Position':^8}{'Seq AA':^8}{'Motif Options':^15}{'Selected':^10}{'BLOSUM Score':^14}")
#             print(f"{'-'*60}")
            
#             for j in range(len(sequence)):
#                 aa = sequence[j]
#                 motif_options = ''.join(sorted(self.parsed_motif[j]))
#                 selected_option, blosum_score = best_combo['option_details'][j]
                
#                 print(f"{j+1:^8}{aa:^8}{motif_options:^15}{selected_option:^10}{blosum_score:^14}")
            
#             print(f"Total BLOSUM62 Score: {best_combo['total_blosum_score']:.2f}  |  Total Normalized Score: {best_combo['normalized_score']:.2f}")
#             print("")  # Empty line between matches
    
#     def generate_consensus_sequence(self):
#         """Generate a consensus sequence from the motif."""
#         consensus = ""
#         for pos_set in self.parsed_motif:
#             if len(pos_set) == 1:
#                 # If only one amino acid is allowed, use it
#                 consensus += next(iter(pos_set))
#             else:
#                 # Otherwise use the first amino acid alphabetically with an asterisk
#                 consensus += sorted(pos_set)[0] + "*"
#         return consensus
        
#     def find_best_motif_combinations(self, scores, top_n=5, top_combos_per_match=5):
#         """Find the best specific motif combinations that match the reference sequence.
        
#         This method determines which specific amino acid from each position's options
#         in the motif would create the highest-scoring match against the reference sequence.
        
#         Args:
#             scores: List of score dictionaries from scan_sequence
#             top_n: Number of top matches to analyze (default 5)
#             top_combos_per_match: Number of top combinations to generate per match
            
#         Returns:
#             List of dictionaries with best motif combinations for each top match
#         """
#         # Sort all scores by score value in descending order and get top N
#         top_matches = sorted(scores, key=lambda x: x['score'], reverse=True)[:top_n]
#         results = []
        
#         for match in top_matches:
#             sequence = match['sequence']
#             position = match['position']
            
#             # For each position, store all possible options with their scores
#             position_options = []
            
#             for i, aa in enumerate(sequence):
#                 motif_options = self.parsed_motif[i]
#                 option_scores = []
                
#                 # Check each option in this motif position
#                 for option in motif_options:
#                     if option in BLOSUM62 and aa in BLOSUM62:
#                         score = BLOSUM62[aa][option]
#                         option_scores.append((option, score))
                
#                 # Sort options by score (highest first)
#                 option_scores.sort(key=lambda x: x[1], reverse=True)
#                 position_options.append(option_scores)
            
#             # Generate top combinations using a recursive approach
#             top_combinations = self._generate_top_combinations(position_options, sequence, top_combos_per_match)
            
#             # Add the match information and top combinations to results
#             results.append({
#                 'position': position,
#                 'sequence': sequence,
#                 'score': match['score'],  # Normalized score from scan_sequence
#                 'top_combinations': top_combinations,
#                 'position_scores': match['position_scores']  # Normalized position scores
#             })
            
#         return results
        
#     def _generate_top_combinations(self, position_options, sequence, top_n=5):
#         """Generate the top N combinations from position options.
        
#         Args:
#             position_options: List of options and scores for each position
#             sequence: The sequence being matched
#             top_n: Number of top combinations to generate
            
#         Returns:
#             List of dictionaries with combination details
#         """
#         # For smaller motifs, we could generate all combinations and sort,
#         # but for efficiency with larger motifs, we'll use a greedy approach
#         # that prioritizes the highest-scoring options at each position
        
#         # Start with the best option at each position
#         best_combination = ""
#         best_option_details = []
#         total_blosum_score = 0
        
#         for pos_options in position_options:
#             if pos_options:
#                 best_option, best_score = pos_options[0]
#                 best_combination += best_option
#                 best_option_details.append((best_option, best_score))
#                 total_blosum_score += best_score
#             else:
#                 best_combination += 'X'
#                 best_option_details.append(('X', 0))
        
#         combinations = [{
#             'combination': best_combination,
#             'option_details': best_option_details,
#             'total_blosum_score': total_blosum_score,
#             'normalized_score': self._calculate_normalized_score(sequence, best_combination)
#         }]
        
#         # Generate variations by substituting the second-best option at each position
#         for i, pos_options in enumerate(position_options):
#             if len(pos_options) < 2:
#                 continue  # Skip positions with only one option
                
#             # Try substituting each alternative option at this position
#             for j in range(1, min(len(pos_options), 3)):  # Limit to top 3 alternatives per position
#                 alt_option, alt_score = pos_options[j]
                
#                 # Create a new combination with this alternative
#                 new_combination = list(best_combination)
#                 new_combination[i] = alt_option
#                 new_combination = ''.join(new_combination)
                
#                 # Create new option details and calculate new score
#                 new_option_details = best_option_details.copy()
#                 new_total_score = total_blosum_score - new_option_details[i][1] + alt_score
#                 new_option_details[i] = (alt_option, alt_score)
                
#                 combinations.append({
#                     'combination': new_combination,
#                     'option_details': new_option_details,
#                     'total_blosum_score': new_total_score,
#                     'normalized_score': self._calculate_normalized_score(sequence, new_combination)
#                 })
        
#         # Try some combinations of alternatives at multiple positions
#         if len(position_options) > 1:
#             for i in range(len(position_options) - 1):
#                 if len(position_options[i]) < 2:
#                     continue
                    
#                 for j in range(i + 1, len(position_options)):
#                     if len(position_options[j]) < 2:
#                         continue
                        
#                     # Try substituting alternatives at positions i and j
#                     for alt_i_idx in range(1, min(len(position_options[i]), 2)):
#                         for alt_j_idx in range(1, min(len(position_options[j]), 2)):
#                             alt_i, score_i = position_options[i][alt_i_idx]
#                             alt_j, score_j = position_options[j][alt_j_idx]
                            
#                             # Create a new combination
#                             new_combination = list(best_combination)
#                             new_combination[i] = alt_i
#                             new_combination[j] = alt_j
#                             new_combination = ''.join(new_combination)
                            
#                             # Create new option details and calculate new score
#                             new_option_details = best_option_details.copy()
#                             new_total_score = (total_blosum_score 
#                                               - new_option_details[i][1] 
#                                               - new_option_details[j][1] 
#                                               + score_i + score_j)
#                             new_option_details[i] = (alt_i, score_i)
#                             new_option_details[j] = (alt_j, score_j)
                            
#                             combinations.append({
#                                 'combination': new_combination,
#                                 'option_details': new_option_details,
#                                 'total_blosum_score': new_total_score,
#                                 'normalized_score': self._calculate_normalized_score(sequence, new_combination)
#                             })
        
#         # Sort combinations by total score and get top N
#         combinations.sort(key=lambda x: x['total_blosum_score'], reverse=True)
#         return combinations[:top_n]
        
#     def _calculate_normalized_score(self, sequence, motif_combination):
#         """Calculate normalized score for a specific sequence and motif combination.
        
#         Args:
#             sequence: The sequence to match
#             motif_combination: A specific motif combination to compare against
            
#         Returns:
#             Normalized score (0-1 per position)
#         """
#         total_score = 0
#         for i, (seq_aa, motif_aa) in enumerate(zip(sequence, motif_combination)):
#             if seq_aa == motif_aa:
#                 # Exact match
#                 total_score += 1.0
#             elif seq_aa in BLOSUM62 and motif_aa in BLOSUM62:
#                 blosum_score = BLOSUM62[seq_aa][motif_aa]
                
#                 # Convert BLOSUM62 score to normalized score
#                 if blosum_score > 0:
#                     # Map positive BLOSUM62 scores (typically 1 to 11) to range 0.1 to 0.5
#                     total_score += 0.1 + (0.4 * blosum_score / 11)
#                 else:
#                     # Negative or zero BLOSUM62 scores get minimal or no credit
#                     total_score += max(0, 0.1 * (blosum_score + 4) / 4)
        
#         return total_score

# def main():
#     # Example sequence and motif
#     sequence = ("MSDNGPQNQRNAPRITFGGPSDSTGSNQNGERSGARSKQRRPQGLPNNTASWFTALTQHGKEDLKFPRGQGVPINTNSSPDDQIGYYRRATRRIRGGDGKMKDLSPRWYFYYLGTGPEAGLPYGANKDGIIWVATEGALNTPKDHIGTRNPANNAAIVLQLPQGTTLPKGFYAEGSRGGSQASSRSSSRSRNSSRNSTPGSSRGTSPARMAGNGGDAALALLLLDRLNQLESKMSGKGQQQQGQTVTKKSAAEASKKPRQKRTATKAYNVTQAFGRRGPEQTQGNFGDQELIRQGTDYKHWPQIAQFAPSASAFFGMSRIGMEVTPSGTWLTYTGAIKLDDKDPNFKDQVILLNKHIDAYKTFPPTEPKKDKKKKADETQALPQRQKKQQTVTLLPAADLDDFSKQLQQSMSSADSTQA")
    
#     # motif = "[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]"
#     # motif = "[SVK][TSF][DAQ][EQ][E][LEI][LAE][EK][ARQ][RE]"
#     # motif = "[ASRE][ER][LP][LQEA][ENKQ][EA][DILE][TEQ][KVAQ][QRA]"
#     # motif = "[SD][FEL][AR][EQA][E][LE][LE][EKQ][RAQK][LER]"
#     # motif = "[SEDA][RSE][LPF][AQE][ENK][EAL][LEI][EQN][KAQLS][RLQ]"
#     # motif = "[VMYKL][TNS][D][E][EQ][LDECSVA][LYM][EDA][ATNES][R]"
#     # motif = "[VSM][TS][DA][EP][E][LENWY][LRE][EK][AQR][R]"
#     # motif = "[RDT][DE][FRD][AP][NR][NWE][EG][DQ][KT][RH][YD]"
#     motif = "[RD][DE][FRD][AP][NRK][NWE][EG][DQ][KT][RH][YD]"
#     # Create scanner instance
#     scanner = MotifScanner(sequence, motif)
    
#     # Perform scanning
#     scores = scanner.scan_sequence()
    
#     # Print summary of results
#     scanner.print_results_summary(scores)
    
#     # Print top 5 sequences with highest scores and their best motif combinations
#     scanner.print_top_5_sequences(scores)
    
#     # Find the optimal motif combinations across all possible options
#     print("\nSummary of Best Motif Combinations for Each Top Match")
#     print("=" * 80)
    
#     # Create a more user-friendly format to display all possible combinations analyzed
#     motif_options = []
#     for pos_set in scanner.parsed_motif:
#         motif_options.append(''.join(sorted(pos_set)))
    
#     print(f"Motif pattern: {motif}")
#     print(f"Position options: {' '.join(motif_options)}")
    
#     # Get the best combination results
#     best_combinations = scanner.find_best_motif_combinations(scores, top_n=5, top_combos_per_match=5)
    
#     # Create a summary table
#     print("\nTop Motif Combinations for Each Sequence:")
    
#     for i, combo_result in enumerate(best_combinations, 1):
#         sequence = combo_result['sequence']
#         position = combo_result['position']
#         norm_score = combo_result['score']
        
#         print(f"\n{i}. Sequence at position {position}: {sequence} (Norm Score: {norm_score:.2f})")
#         print(f"{'Rank':^6}{'Motif Combination':^20}{'BLOSUM Score':^14}{'Norm Score':^12}")
#         print(f"{'-'*52}")
        
#         for j, combo in enumerate(combo_result['top_combinations'][:5], 1):
#             print(f"{j:^6}{combo['combination']:^20}{combo['total_blosum_score']:^14.2f}{combo['normalized_score']:^12.2f}")
            
#     # Plot results and save
#     plt = scanner.plot_results(scores)
#     plt.savefig('motif_scan_results.png', dpi=300, bbox_inches='tight')
#     plt.close()

# if __name__ == "__main__":
#     main()
# #%%

#%%
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import re
from pathlib import Path
import seaborn as sns
from collections import defaultdict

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

class MotifScanner:
    def __init__(self, sequence, motif, csv_files=None):
        self.sequence = sequence
        self.motif = motif
        self.parsed_motif = self.parse_motif(motif)
        self.csv_files = csv_files or []
        self.csv_data = {}
        self.all_sequences = set()
        
        # Load CSV data if files provided
        if self.csv_files:
            self.load_csv_data()
        
    def load_csv_data(self):
        """Load and combine data from all CSV files."""
        print("Loading CSV data...")
        all_data = []
        
        for csv_file in self.csv_files:
            try:
                print(f"Loading {csv_file}")
                df = pd.read_csv(csv_file)
                
                # Add source file information
                df['source_file'] = Path(csv_file).name
                all_data.append(df)
                
                # Collect unique sequences
                if 'sequence' in df.columns:
                    self.all_sequences.update(df['sequence'].dropna().unique())
                    
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
        
        if all_data:
            self.csv_data = pd.concat(all_data, ignore_index=True)
            print(f"Loaded {len(self.csv_data)} total records from {len(all_data)} files")
            print(f"Found {len(self.all_sequences)} unique sequences in the data")
        else:
            print("No CSV data loaded")
        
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

    def generate_all_motif_combinations(self):
        """Generate all possible sequence combinations from the motif."""
        def generate_combinations(motif_sets):
            if not motif_sets:
                return ['']
            
            first_set = motif_sets[0]
            rest_combinations = generate_combinations(motif_sets[1:])
            
            combinations = []
            for aa in first_set:
                for rest in rest_combinations:
                    combinations.append(aa + rest)
            return combinations
        
        return generate_combinations(self.parsed_motif)

    def analyze_combinatorial_library_matches(self):
        """Analyze which sequences from the combinatorial library exist in the CSV data."""
        if not self.csv_data.empty and 'sequence' in self.csv_data.columns:
            print("\nAnalyzing combinatorial library matches against existing data...")
            
            # Generate all possible combinations from the motif
            all_combinations = self.generate_all_motif_combinations()
            total_combinations = len(all_combinations)
            
            print(f"Total possible combinations in motif: {total_combinations:,}")
            print(f"Motif pattern: {self.motif}")
            print(f"Length of each sequence: {len(all_combinations[0]) if all_combinations else 0}")
            
            # Find matches in existing data
            matches = []
            found_sequences_set = set()
            
            print("Searching for matches in CSV data...")
            for i, combo in enumerate(all_combinations):
                if i % 1000 == 0:  # Progress indicator for large libraries
                    print(f"Checked {i:,}/{total_combinations:,} combinations...")
                
                matching_rows = self.csv_data[self.csv_data['sequence'] == combo]
                if not matching_rows.empty:
                    found_sequences_set.add(combo)
                    matches.append({
                        'sequence': combo,
                        'count': len(matching_rows),
                        'pLDDT_values': matching_rows['pLDDT'].tolist() if 'pLDDT' in matching_rows.columns else [],
                        'source_files': matching_rows['source_file'].tolist(),
                        'data': matching_rows
                    })
            
            found_sequences = len(matches)
            total_found_entries = sum(match['count'] for match in matches)
            
            print(f"\n" + "="*80)
            print(f"COMBINATORIAL LIBRARY COVERAGE ANALYSIS")
            print(f"="*80)
            print(f"Motif pattern: {self.motif}")
            print(f"Total possible combinations in library: {total_combinations:,}")
            print(f"Sequences found in existing data: {found_sequences:,}")
            print(f"Coverage percentage: {found_sequences/total_combinations*100:.2f}%")
            print(f"Total data entries for found sequences: {total_found_entries:,}")
            print(f"Sequences NOT found in data: {total_combinations - found_sequences:,}")
            
            if found_sequences > 0:
                print(f"\nSample of found sequences:")
                for i, match in enumerate(matches[:10]):  # Show first 10 matches
                    print(f"  {i+1:2d}. {match['sequence']} (found {match['count']} times)")
                if len(matches) > 10:
                    print(f"  ... and {len(matches)-10} more sequences")
            else:
                print(f"\nNo sequences from the combinatorial library were found in the CSV data.")
                print(f"This could mean:")
                print(f"  - The motif pattern doesn't match sequences in your data")
                print(f"  - The sequences in CSV files are longer/different format")
                print(f"  - There might be a mismatch in sequence representation")
            
            return matches, all_combinations
        else:
            print("No CSV data available for analysis")
            print(f"CSV data shape: {self.csv_data.shape if hasattr(self, 'csv_data') else 'No data loaded'}")
            print(f"CSV columns: {list(self.csv_data.columns) if hasattr(self, 'csv_data') and not self.csv_data.empty else 'No columns'}")
            return [], []

    def analyze_plddt_distribution(self, matches):
        """Analyze and visualize pLDDT distribution of matched sequences."""
        if not matches:
            print("No matches found for pLDDT analysis")
            return
        
        # Collect all pLDDT values
        all_plddt = []
        for match in matches:
            all_plddt.extend(match['pLDDT_values'])
        
        if not all_plddt:
            print("No pLDDT values found in the data")
            return
        
        # Convert to numpy array for analysis
        plddt_array = np.array(all_plddt)
        
        print(f"\npLDDT Distribution Analysis:")
        print(f"- Total pLDDT values: {len(all_plddt):,}")
        print(f"- Mean pLDDT: {np.mean(plddt_array):.2f}")
        print(f"- Median pLDDT: {np.median(plddt_array):.2f}")
        print(f"- Std Dev pLDDT: {np.std(plddt_array):.2f}")
        print(f"- Min pLDDT: {np.min(plddt_array):.2f}")
        print(f"- Max pLDDT: {np.max(plddt_array):.2f}")
        
        # Create distribution plots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Histogram
        axes[0, 0].hist(plddt_array, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_xlabel('pLDDT')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('pLDDT Distribution (Histogram)')
        axes[0, 0].axvline(np.mean(plddt_array), color='red', linestyle='--', label=f'Mean: {np.mean(plddt_array):.2f}')
        axes[0, 0].axvline(np.median(plddt_array), color='orange', linestyle='--', label=f'Median: {np.median(plddt_array):.2f}')
        axes[0, 0].legend()
        
        # Box plot
        axes[0, 1].boxplot(plddt_array, vert=True)
        axes[0, 1].set_ylabel('pLDDT')
        axes[0, 1].set_title('pLDDT Distribution (Box Plot)')
        
        # Density plot
        axes[1, 0].hist(plddt_array, bins=50, density=True, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].set_xlabel('pLDDT')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].set_title('pLDDT Distribution (Density)')
        
        # Cumulative distribution
        sorted_plddt = np.sort(plddt_array)
        y_vals = np.arange(1, len(sorted_plddt) + 1) / len(sorted_plddt)
        axes[1, 1].plot(sorted_plddt, y_vals, linewidth=2, color='purple')
        axes[1, 1].set_xlabel('pLDDT')
        axes[1, 1].set_ylabel('Cumulative Probability')
        axes[1, 1].set_title('pLDDT Cumulative Distribution')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plddt_distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create summary table for top sequences by pLDDT
        sequence_stats = []
        for match in matches:
            if match['pLDDT_values']:
                plddt_vals = np.array(match['pLDDT_values'])
                sequence_stats.append({
                    'sequence': match['sequence'],
                    'count': match['count'],
                    'mean_pLDDT': np.mean(plddt_vals),
                    'max_pLDDT': np.max(plddt_vals),
                    'min_pLDDT': np.min(plddt_vals),
                    'std_pLDDT': np.std(plddt_vals)
                })
        
        if sequence_stats:
            df_stats = pd.DataFrame(sequence_stats)
            df_stats = df_stats.sort_values('mean_pLDDT', ascending=False)
            
            print(f"\nTop 10 Sequences by Mean pLDDT:")
            print(df_stats.head(10).to_string(index=False, float_format='%.2f'))

    def detailed_match_analysis(self, matches):
        """Provide detailed analysis of matched sequences."""
        if not matches:
            return
        
        print(f"\nDetailed Match Analysis:")
        print(f"{'='*80}")
        
        # Sort by count (frequency) descending
        matches_sorted = sorted(matches, key=lambda x: x['count'], reverse=True)
        
        print(f"\nTop 20 Most Frequent Sequences:")
        print(f"{'Rank':^6}{'Sequence':^15}{'Count':^8}{'Mean pLDDT':^12}{'Files':^30}")
        print(f"{'-'*80}")
        
        for i, match in enumerate(matches_sorted[:20], 1):
            mean_plddt = np.mean(match['pLDDT_values']) if match['pLDDT_values'] else 0
            unique_files = len(set(match['source_files']))
            files_str = f"{unique_files} files"
            
            print(f"{i:^6}{match['sequence']:^15}{match['count']:^8}{mean_plddt:^12.2f}{files_str:^30}")

    def plot_results(self, scores, threshold=None):
        """Plot the scanning results."""
        if threshold is None:
            # Set threshold to mean + 1 standard deviation of scores by default
            score_values = [s['score'] for s in scores]
            threshold = np.mean(score_values) + np.std(score_values)
            
        positions = [s['position'] for s in scores]
        score_values = [s['score'] for s in scores]
        
        plt.figure(figsize=(12, 8))
        plt.plot(positions, score_values, label='Score')
        plt.xlabel('Sequence Position')
        plt.ylabel('Normalized BLOSUM62 Score')
        plt.grid(True, alpha=0.3)
        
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
    
    def print_top_5_sequences(self, scores):
        """Print the top 5 sequences with the highest BLOSUM62 scores and compare to reference."""
        # Get best motif combinations for the top 5 matches
        best_combinations = self.find_best_motif_combinations(scores, top_n=5, top_combos_per_match=5)
        
        print("\nTop 5 Sequences with Highest BLOSUM62 Scores")
        print("=" * 120)
        
        # Get the top 5 scores
        top_5 = sorted(scores, key=lambda x: x['score'], reverse=True)[:5]
        
        for i, (hit, match_combos) in enumerate(zip(top_5, best_combinations), 1):
            # Calculate position-by-position match with the motif
            sequence = hit['sequence']
            position = hit['position']
            match_percentage = (hit['score'] / len(self.parsed_motif)) * 100
            
            print(f"\n{i}. Match at Position {position}: {sequence}  (Norm Score: {hit['score']:.2f}, Match: {match_percentage:.1f}%)")
            print("-" * 100)
            
            print(f"Top 5 Motif Combinations for {sequence}:")
            print(f"{'Rank':^6}{'Motif Combination':^20}{'BLOSUM Score':^14}{'Norm Score':^12}")
            print(f"{'-'*52}")
            
            # Print the top combinations for this match
            for j, combo in enumerate(match_combos['top_combinations'], 1):
                print(f"{j:^6}{combo['combination']:^20}{combo['total_blosum_score']:^14.2f}{combo['normalized_score']:^12.2f}")
            
            # Print detailed breakdown for the best combination
            best_combo = match_combos['top_combinations'][0]
            print(f"\nBest Combination Breakdown: {best_combo['combination']}")
            print(f"{'Position':^8}{'Seq AA':^8}{'Motif Options':^15}{'Selected':^10}{'BLOSUM Score':^14}")
            print(f"{'-'*60}")
            
            for j in range(len(sequence)):
                aa = sequence[j]
                motif_options = ''.join(sorted(self.parsed_motif[j]))
                selected_option, blosum_score = best_combo['option_details'][j]
                
                print(f"{j+1:^8}{aa:^8}{motif_options:^15}{selected_option:^10}{blosum_score:^14}")
            
            print(f"Total BLOSUM62 Score: {best_combo['total_blosum_score']:.2f}  |  Total Normalized Score: {best_combo['normalized_score']:.2f}")
            print("")  # Empty line between matches
    
    def generate_consensus_sequence(self):
        """Generate a consensus sequence from the motif."""
        consensus = ""
        for pos_set in self.parsed_motif:
            if len(pos_set) == 1:
                # If only one amino acid is allowed, use it
                consensus += next(iter(pos_set))
            else:
                # Otherwise use the first amino acid alphabetically with an asterisk
                consensus += sorted(pos_set)[0] + "*"
        return consensus
        
    def find_best_motif_combinations(self, scores, top_n=5, top_combos_per_match=5):
        """Find the best specific motif combinations that match the reference sequence.
        
        This method determines which specific amino acid from each position's options
        in the motif would create the highest-scoring match against the reference sequence.
        
        Args:
            scores: List of score dictionaries from scan_sequence
            top_n: Number of top matches to analyze (default 5)
            top_combos_per_match: Number of top combinations to generate per match
            
        Returns:
            List of dictionaries with best motif combinations for each top match
        """
        # Sort all scores by score value in descending order and get top N
        top_matches = sorted(scores, key=lambda x: x['score'], reverse=True)[:top_n]
        results = []
        
        for match in top_matches:
            sequence = match['sequence']
            position = match['position']
            
            # For each position, store all possible options with their scores
            position_options = []
            
            for i, aa in enumerate(sequence):
                motif_options = self.parsed_motif[i]
                option_scores = []
                
                # Check each option in this motif position
                for option in motif_options:
                    if option in BLOSUM62 and aa in BLOSUM62:
                        score = BLOSUM62[aa][option]
                        option_scores.append((option, score))
                
                # Sort options by score (highest first)
                option_scores.sort(key=lambda x: x[1], reverse=True)
                position_options.append(option_scores)
            
            # Generate top combinations using a recursive approach
            top_combinations = self._generate_top_combinations(position_options, sequence, top_combos_per_match)
            
            # Add the match information and top combinations to results
            results.append({
                'position': position,
                'sequence': sequence,
                'score': match['score'],  # Normalized score from scan_sequence
                'top_combinations': top_combinations,
                'position_scores': match['position_scores']  # Normalized position scores
            })
            
        return results
        
    def _generate_top_combinations(self, position_options, sequence, top_n=5):
        """Generate the top N combinations from position options.
        
        Args:
            position_options: List of options and scores for each position
            sequence: The sequence being matched
            top_n: Number of top combinations to generate
            
        Returns:
            List of dictionaries with combination details
        """
        # For smaller motifs, we could generate all combinations and sort,
        # but for efficiency with larger motifs, we'll use a greedy approach
        # that prioritizes the highest-scoring options at each position
        
        # Start with the best option at each position
        best_combination = ""
        best_option_details = []
        total_blosum_score = 0
        
        for pos_options in position_options:
            if pos_options:
                best_option, best_score = pos_options[0]
                best_combination += best_option
                best_option_details.append((best_option, best_score))
                total_blosum_score += best_score
            else:
                best_combination += 'X'
                best_option_details.append(('X', 0))
        
        combinations = [{
            'combination': best_combination,
            'option_details': best_option_details,
            'total_blosum_score': total_blosum_score,
            'normalized_score': self._calculate_normalized_score(sequence, best_combination)
        }]
        
        # Generate variations by substituting the second-best option at each position
        for i, pos_options in enumerate(position_options):
            if len(pos_options) < 2:
                continue  # Skip positions with only one option
                
            # Try substituting each alternative option at this position
            for j in range(1, min(len(pos_options), 3)):  # Limit to top 3 alternatives per position
                alt_option, alt_score = pos_options[j]
                
                # Create a new combination with this alternative
                new_combination = list(best_combination)
                new_combination[i] = alt_option
                new_combination = ''.join(new_combination)
                
                # Create new option details and calculate new score
                new_option_details = best_option_details.copy()
                new_total_score = total_blosum_score - new_option_details[i][1] + alt_score
                new_option_details[i] = (alt_option, alt_score)
                
                combinations.append({
                    'combination': new_combination,
                    'option_details': new_option_details,
                    'total_blosum_score': new_total_score,
                    'normalized_score': self._calculate_normalized_score(sequence, new_combination)
                })
        
        # Try some combinations of alternatives at multiple positions
        if len(position_options) > 1:
            for i in range(len(position_options) - 1):
                if len(position_options[i]) < 2:
                    continue
                    
                for j in range(i + 1, len(position_options)):
                    if len(position_options[j]) < 2:
                        continue
                        
                    # Try substituting alternatives at positions i and j
                    for alt_i_idx in range(1, min(len(position_options[i]), 2)):
                        for alt_j_idx in range(1, min(len(position_options[j]), 2)):
                            alt_i, score_i = position_options[i][alt_i_idx]
                            alt_j, score_j = position_options[j][alt_j_idx]
                            
                            # Create a new combination
                            new_combination = list(best_combination)
                            new_combination[i] = alt_i
                            new_combination[j] = alt_j
                            new_combination = ''.join(new_combination)
                            
                            # Create new option details and calculate new score
                            new_option_details = best_option_details.copy()
                            new_total_score = (total_blosum_score 
                                              - new_option_details[i][1] 
                                              - new_option_details[j][1] 
                                              + score_i + score_j)
                            new_option_details[i] = (alt_i, score_i)
                            new_option_details[j] = (alt_j, score_j)
                            
                            combinations.append({
                                'combination': new_combination,
                                'option_details': new_option_details,
                                'total_blosum_score': new_total_score,
                                'normalized_score': self._calculate_normalized_score(sequence, new_combination)
                            })
        
        # Sort combinations by total score and get top N
        combinations.sort(key=lambda x: x['total_blosum_score'], reverse=True)
        return combinations[:top_n]
        
    def _calculate_normalized_score(self, sequence, motif_combination):
        """Calculate normalized score for a specific sequence and motif combination.
        
        Args:
            sequence: The sequence to match
            motif_combination: A specific motif combination to compare against
            
        Returns:
            Normalized score (0-1 per position)
        """
        total_score = 0
        for i, (seq_aa, motif_aa) in enumerate(zip(sequence, motif_combination)):
            if seq_aa == motif_aa:
                # Exact match
                total_score += 1.0
            elif seq_aa in BLOSUM62 and motif_aa in BLOSUM62:
                blosum_score = BLOSUM62[seq_aa][motif_aa]
                
                # Convert BLOSUM62 score to normalized score
                if blosum_score > 0:
                    # Map positive BLOSUM62 scores (typically 1 to 11) to range 0.1 to 0.5
                    total_score += 0.1 + (0.4 * blosum_score / 11)
                else:
                    # Negative or zero BLOSUM62 scores get minimal or no credit
                    total_score += max(0, 0.1 * (blosum_score + 4) / 4)
        
        return total_score

def main():
    # Define CSV file paths
    csv_files = [
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files/mBG17_BB2_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet/mBG17_BB2_FineNet_combined_data.csv',
        '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB2/all_files_FineNet2/mBG17_BB2_FineNet2_combined_data_34580.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files/mBG17_BB3_combined_data.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet/BB3_finenet_combined_data_1330.csv',
        # '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB3/all_files_Finenet2/BB3_finenet2_combined_data_950.csv'
    ]
    
    # Example sequence and motif
    sequence = ("MSDNGPQNQRNAPRITFGGPSDSTGSNQNGERSGARSKQRRPQGLPNNTASWFTALTQHGKEDLKFPRGQGVPINTNSSPDDQIGYYRRATRRIRGGDGKMKDLSPRWYFYYLGTGPEAGLPYGANKDGIIWVATEGALNTPKDHIGTRNPANNAAIVLQLPQGTTLPKGFYAEGSRGGSQASSRSSSRSRNSSRNSTPGSSRGTSPARMAGNGGDAALALLLLDRLNQLESKMSGKGQQQQGQTVTKKSAAEASKKPRQKRTATKAYNVTQAFGRRGPEQTQGNFGDQELIRQGTDYKHWPQIAQFAPSASAFFGMSRIGMEVTPSGTWLTYTGAIKLDDKDPNFKDQVILLNKHIDAYKTFPPTEPKKDKKKKADETQALPQRQKKQQTVTLLPAADLDDFSKQLQQSMSSADSTQA")
    
    # motif = "[GSMVF][D][FP][S][K][EQ][L][Q][NA][AS]"
    # motif = "[SVK][TSF][DAQ][EQ][E][LEI][LAE][EK][ARQ][RE]"
    # motif = "[ASRE][ER][LP][LQEA][ENKQ][EA][DILE][TEQ][KVAQ][QRA]"
    # motif = "[SD][FEL][AR][EQA][E][LE][LE][EKQ][RAQK][LER]"
    # motif = "[SEDA][RSE][LPF][AQE][ENK][EAL][LEI][EQN][KAQLS][RLQ]"
    # motif = "[VMYKL][TNS][D][E][EQ][LDECSVA][LYM][EDA][ATNES][R]"
    # motif = "[VSM][TS][DA][EP][E][LENWY][LRE][EK][AQR][R]"
    # motif = "[RDT][DE][FRD][AP][NR][NWE][EG][DQ][KT][RH][YD]"
    # motif = "[RD][DE][FRD][AP][NRK][NWE][EG][DQ][KT][RH][YD]"
    # motif = "[VAIKC][TS][DP][E][EQ][LDEAIC][LY][EAS][AQSENK][R]"
    motif = "[RDE][DER][FDR][PAQ][NRK][NWE][EGF][DQN][KTF][HRK][YDW]"
    
    # Create scanner instance with CSV files
    scanner = MotifScanner(sequence, motif, csv_files)
    
    # Perform scanning
    scores = scanner.scan_sequence()
    
    # Print summary of results
    scanner.print_results_summary(scores)
    
    # Print top 5 sequences with highest scores and their best motif combinations
    scanner.print_top_5_sequences(scores)
    
    # NEW FEATURE: Analyze combinatorial library matches
    print("\n" + "="*100)
    print("COMBINATORIAL LIBRARY ANALYSIS")
    print("="*100)
    
    matches, all_combinations = scanner.analyze_combinatorial_library_matches()
    
    if matches:
        # Analyze pLDDT distribution
        scanner.analyze_plddt_distribution(matches)
        
        # Provide detailed match analysis
        scanner.detailed_match_analysis(matches)
        
        # Print detailed summary of all matches
        if matches:
            print(f"\nDetailed Summary of All Matched Sequences:")
            print(f"{'='*120}")
            print(f"{'Rank':^6}{'Sequence':^15}{'Count':^8}{'Mean pLDDT':^12}{'Std pLDDT':^11}{'Min pLDDT':^10}{'Max pLDDT':^10}{'Files':^8}{'Source Files':^35}")
            print(f"{'-'*120}")
            
            match_summary = []
            for match in matches:
                plddt_vals = match['pLDDT_values']
                match_summary.append({
                    'sequence': match['sequence'],
                    'count': match['count'],
                    'mean_pLDDT': np.mean(plddt_vals) if plddt_vals else None,
                    'std_pLDDT': np.std(plddt_vals) if plddt_vals else None,
                    'min_pLDDT': np.min(plddt_vals) if plddt_vals else None,
                    'max_pLDDT': np.max(plddt_vals) if plddt_vals else None,
                    'unique_files': len(set(match['source_files'])),
                    'file_list': ', '.join(set(match['source_files']))
                })
            
            # Sort by mean pLDDT descending
            match_summary.sort(key=lambda x: x['mean_pLDDT'] if x['mean_pLDDT'] is not None else 0, reverse=True)
            
            for i, match in enumerate(match_summary, 1):
                mean_val = f"{match['mean_pLDDT']:.2f}" if match['mean_pLDDT'] is not None else "N/A"
                std_val = f"{match['std_pLDDT']:.2f}" if match['std_pLDDT'] is not None else "N/A"
                min_val = f"{match['min_pLDDT']:.2f}" if match['min_pLDDT'] is not None else "N/A"
                max_val = f"{match['max_pLDDT']:.2f}" if match['max_pLDDT'] is not None else "N/A"
                
                # Truncate file list if too long
                file_list = match['file_list']
                if len(file_list) > 30:
                    file_list = file_list[:27] + "..."
                
                print(f"{i:^6}{match['sequence']:^15}{match['count']:^8}{mean_val:^12}{std_val:^11}{min_val:^10}{max_val:^10}{match['unique_files']:^8}{file_list:^35}")
            
            print(f"\nSummary statistics printed above (no CSV file created)")
    
    # Find the optimal motif combinations across all possible options
    print("\nSummary of Best Motif Combinations for Each Top Match")
    print("=" * 80)
    
    # Create a more user-friendly format to display all possible combinations analyzed
    motif_options = []
    for pos_set in scanner.parsed_motif:
        motif_options.append(''.join(sorted(pos_set)))
    
    print(f"Motif pattern: {motif}")
    print(f"Position options: {' '.join(motif_options)}")
    
    # Get the best combination results
    best_combinations = scanner.find_best_motif_combinations(scores, top_n=5, top_combos_per_match=5)
    
    # Create a summary table
    print("\nTop Motif Combinations for Each Sequence:")
    
    for i, combo_result in enumerate(best_combinations, 1):
        sequence = combo_result['sequence']
        position = combo_result['position']
        norm_score = combo_result['score']
        
        print(f"\n{i}. Sequence at position {position}: {sequence} (Norm Score: {norm_score:.2f})")
        print(f"{'Rank':^6}{'Motif Combination':^20}{'BLOSUM Score':^14}{'Norm Score':^12}")
        print(f"{'-'*52}")
        
        for j, combo in enumerate(combo_result['top_combinations'][:5], 1):
            print(f"{j:^6}{combo['combination']:^20}{combo['total_blosum_score']:^14.2f}{combo['normalized_score']:^12.2f}")
            
    # Plot results and save
    plt = scanner.plot_results(scores)
    plt.savefig('motif_scan_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nAnalysis complete! Files saved:")
    print(f"- motif_scan_results.png: Motif scanning visualization")
    print(f"- plddt_distribution_analysis.png: pLDDT distribution plots")

if __name__ == "__main__":
    main()
#%%