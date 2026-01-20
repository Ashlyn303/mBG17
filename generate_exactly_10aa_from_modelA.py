#%%
"""
Generate Exactly 10 AA Sequences from Model A (Structure-Aware)

Strategy: For each candidate 10 AA sequence, try all plausible alignment patterns
and score with the best one.

This lets us use Model A's structural knowledge while generating exactly 10 AA sequences.
"""

import numpy as np
import pandas as pd
from collections import Counter
from typing import List, Tuple, Callable


class ModelA_10AA_Generator:
    """
    Generate exactly 10 AA sequences using Model A (which works in alignment space)
    """
    
    def __init__(self, model_scorer: Callable, training_csv: str = None):
        """
        Parameters
        ----------
        model_scorer : callable
            Function that scores an aligned sequence: score = f(aligned_seq_with_gaps)
        training_csv : str, optional
            Path to training CSV to learn alignment patterns
        """
        self.score_aligned = model_scorer
        self.alignment_patterns = None
        self.aa_alphabet = list("ACDEFGHIKLMNPQRSTVWY")
        
        if training_csv:
            self.learn_alignment_patterns(training_csv)
    
    def learn_alignment_patterns(self, csv_path: str, top_n: int = 20):
        """
        Learn common alignment patterns from training data
        
        Extracts patterns like:
        - "-XXXXXXXXXX" (gap at start)
        - "XXXXXXXXXX-" (gap at end)
        - "XX-XXXXXXXX" (gap at position 3)
        etc.
        """
        print(f"Learning alignment patterns from {csv_path}...")
        
        df = pd.read_csv(csv_path)
        alignments = df['Final_Query_Peptide'].tolist()
        
        # Extract patterns (X = amino acid, - = gap)
        patterns = []
        for aln in alignments:
            # Convert to pattern
            pattern = ''.join(['X' if c != '-' else '-' for c in aln])
            
            # Only keep patterns with exactly 10 amino acids
            if pattern.count('X') == 10:
                patterns.append(pattern)
        
        # Count frequencies
        pattern_counts = Counter(patterns)
        top_patterns = pattern_counts.most_common(top_n)
        
        # Store patterns with their frequencies
        self.alignment_patterns = [p for p, count in top_patterns]
        
        print(f"Found {len(self.alignment_patterns)} alignment patterns for 10 AA sequences:")
        for i, pattern in enumerate(self.alignment_patterns[:10], 1):
            count = pattern_counts[pattern]
            freq = count / len(patterns) * 100
            print(f"  {i}. {pattern:<20} ({count} seqs, {freq:.1f}%)")
        
        return self.alignment_patterns
    
    def set_alignment_patterns(self, patterns: List[str]):
        """
        Manually set alignment patterns if you know them
        
        Parameters
        ----------
        patterns : list of str
            List of patterns like ["-XXXXXXXXXX", "XXXXXXXXXX-", etc.]
        """
        self.alignment_patterns = patterns
    
    def _apply_pattern(self, seq_10aa: str, pattern: str) -> str:
        """
        Apply an alignment pattern to a 10 AA sequence
        
        Example:
            seq_10aa = "SLQEDLEALE"
            pattern = "-XXXXXXXXXX"
            result = "-SLQEDLEALE"
        """
        if pattern.count('X') != 10:
            raise ValueError(f"Pattern must have exactly 10 'X's, got {pattern.count('X')}")
        
        if len(seq_10aa) != 10:
            raise ValueError(f"Sequence must be exactly 10 AA, got {len(seq_10aa)}")
        
        result = []
        seq_idx = 0
        
        for char in pattern:
            if char == 'X':
                result.append(seq_10aa[seq_idx])
                seq_idx += 1
            else:  # char == '-'
                result.append('-')
        
        return ''.join(result)
    
    def score_10aa_sequence(self, seq_10aa: str, return_best_pattern: bool = False):
        """
        Score a 10 AA sequence by trying all alignment patterns
        
        Parameters
        ----------
        seq_10aa : str
            10 amino acid sequence (no gaps)
        return_best_pattern : bool
            If True, return (score, pattern). If False, return score only.
        
        Returns
        -------
        score : float
            Best score across all alignment patterns
        pattern : str (optional)
            The pattern that gave the best score
        """
        if len(seq_10aa) != 10:
            raise ValueError(f"Sequence must be exactly 10 AA, got {len(seq_10aa)}")
        
        if '-' in seq_10aa:
            raise ValueError("Input sequence should not contain gaps")
        
        if self.alignment_patterns is None:
            raise ValueError("No alignment patterns set! Call learn_alignment_patterns() or set_alignment_patterns()")
        
        # Try all patterns
        best_score = -np.inf
        best_pattern = None
        
        for pattern in self.alignment_patterns:
            try:
                aligned = self._apply_pattern(seq_10aa, pattern)
                score = self.score_aligned(aligned)
                
                if score > best_score:
                    best_score = score
                    best_pattern = pattern
            except Exception as e:
                # Skip patterns that cause errors
                continue
        
        if return_best_pattern:
            return best_score, best_pattern
        else:
            return best_score
    
    def generate_sequences_monte_carlo(self, 
                                       n_sequences: int = 10000,
                                       n_iterations: int = 100000,
                                       temperature: float = 1.0,
                                       verbose: bool = True) -> List[Tuple[str, float, str]]:
        """
        Generate 10 AA sequences using Monte Carlo optimization
        
        Parameters
        ----------
        n_sequences : int
            Number of unique sequences to return
        n_iterations : int
            Number of Monte Carlo iterations
        temperature : float
            Temperature for acceptance probability (higher = more exploration)
        verbose : bool
            Print progress
        
        Returns
        -------
        results : list of (sequence, score, best_pattern)
            Top sequences with their scores and best alignment patterns
        """
        if verbose:
            print(f"\n{'='*80}")
            print("GENERATING 10 AA SEQUENCES USING MONTE CARLO")
            print(f"{'='*80}")
            print(f"Target: {n_sequences} unique sequences")
            print(f"Iterations: {n_iterations}")
            print(f"Temperature: {temperature}")
        
        # Start with random sequence
        current_seq = ''.join(np.random.choice(self.aa_alphabet, size=10))
        current_score = self.score_10aa_sequence(current_seq)
        
        # Track all discovered sequences
        all_sequences = {current_seq: current_score}
        
        # Monte Carlo loop
        for iteration in range(n_iterations):
            if verbose and (iteration + 1) % 10000 == 0:
                print(f"Iteration {iteration + 1}/{n_iterations}: "
                      f"{len(all_sequences)} unique sequences, "
                      f"best score = {max(all_sequences.values()):.2f}")
            
            # Propose mutation
            pos = np.random.randint(0, 10)
            new_aa = np.random.choice(self.aa_alphabet)
            proposed_seq = current_seq[:pos] + new_aa + current_seq[pos+1:]
            
            # Score proposed sequence
            proposed_score = self.score_10aa_sequence(proposed_seq)
            
            # Metropolis-Hastings acceptance criterion
            if proposed_score > current_score:
                # Always accept better sequences
                accept = True
            else:
                # Accept worse sequences with probability exp(ΔE/T)
                delta = proposed_score - current_score
                prob = np.exp(delta / temperature)
                accept = np.random.random() < prob
            
            if accept:
                current_seq = proposed_seq
                current_score = proposed_score
            
            # Track this sequence (keep best score if duplicate)
            if current_seq not in all_sequences or current_score > all_sequences[current_seq]:
                all_sequences[current_seq] = current_score
        
        if verbose:
            print(f"\nFound {len(all_sequences)} unique sequences")
            print(f"Returning top {min(n_sequences, len(all_sequences))}")
        
        # Sort by score
        sorted_seqs = sorted(all_sequences.items(), key=lambda x: x[1], reverse=True)
        
        # Get best patterns for top sequences
        results = []
        if verbose:
            print("\nDetermining best alignment patterns for top sequences...")
        
        for seq, score in sorted_seqs[:n_sequences]:
            _, best_pattern = self.score_10aa_sequence(seq, return_best_pattern=True)
            results.append((seq, score, best_pattern))
        
        return results
    
    def generate_sequences_greedy(self,
                                  n_sequences: int = 10000,
                                  n_candidates_per_position: int = 100,
                                  verbose: bool = True) -> List[Tuple[str, float, str]]:
        """
        Generate 10 AA sequences using greedy position-by-position optimization
        
        Faster than Monte Carlo but less diverse
        
        Parameters
        ----------
        n_sequences : int
            Number of sequences to return
        n_candidates_per_position : int
            How many candidates to keep at each position
        verbose : bool
            Print progress
        
        Returns
        -------
        results : list of (sequence, score, best_pattern)
        """
        if verbose:
            print(f"\n{'='*80}")
            print("GENERATING 10 AA SEQUENCES USING GREEDY OPTIMIZATION")
            print(f"{'='*80}")
        
        # Start with all possible first amino acids
        candidates = [(aa, self.score_10aa_sequence(aa + "A" * 9))
                     for aa in self.aa_alphabet]
        candidates.sort(key=lambda x: x[1], reverse=True)
        candidates = candidates[:n_candidates_per_position]
        
        # Build sequences position by position
        for pos in range(1, 10):
            if verbose:
                print(f"Optimizing position {pos + 1}/10...")
            
            new_candidates = []
            
            for partial_seq, _ in candidates:
                for aa in self.aa_alphabet:
                    # Complete sequence with A's for now
                    test_seq = partial_seq + aa + "A" * (9 - pos)
                    score = self.score_10aa_sequence(test_seq)
                    new_candidates.append((partial_seq + aa, score))
            
            # Keep top candidates
            new_candidates.sort(key=lambda x: x[1], reverse=True)
            candidates = new_candidates[:n_candidates_per_position]
        
        # Get final scores and patterns
        if verbose:
            print("Final scoring with best alignment patterns...")
        
        results = []
        seen = set()
        
        for seq, _ in candidates:
            if seq not in seen:
                score, pattern = self.score_10aa_sequence(seq, return_best_pattern=True)
                results.append((seq, score, pattern))
                seen.add(seq)
                
                if len(results) >= n_sequences:
                    break
        
        # Sort by score
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:n_sequences]


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def generate_10aa_from_modelA(model_npz_path: str,
                              training_csv_path: str,
                              output_csv_path: str,
                              n_sequences: int = 10000,
                              method: str = 'monte_carlo',
                              **kwargs):
    """
    Main function to generate exactly 10 AA sequences from Model A
    
    Parameters
    ----------
    model_npz_path : str
        Path to Model A NPZ file
    training_csv_path : str
        Path to training CSV with alignment data
    output_csv_path : str
        Where to save results
    n_sequences : int
        Number of sequences to generate
    method : str
        'monte_carlo' or 'greedy'
    **kwargs : dict
        Additional arguments for generation method
    """
    print("="*80)
    print("GENERATING EXACTLY 10 AA SEQUENCES FROM MODEL A")
    print("="*80)
    
    # Step 1: Load Model A
    print("\n[1/4] Loading Model A...")
    model = np.load(model_npz_path, allow_pickle=True)
    U = model["U"]
    edges = model["edges"]
    P_dense = model["P_dense"]
    b = float(model["intercept_rebased"])
    alphabet = [a.decode() if isinstance(a, bytes) else str(a) for a in model["alphabet"]]
    aa2i = {aa: i for i, aa in enumerate(alphabet)}
    
    print(f"Model loaded: {U.shape[0]} positions, {len(alphabet)} amino acids")
    
    # Create scoring function
    def score_aligned(seq_with_gaps: str) -> float:
        """Score an aligned sequence (with gaps)"""
        L = U.shape[0]
        
        # Pad or trim to model length
        if len(seq_with_gaps) < L:
            seq_with_gaps = seq_with_gaps + '-' * (L - len(seq_with_gaps))
        elif len(seq_with_gaps) > L:
            seq_with_gaps = seq_with_gaps[:L]
        
        # Convert to indices
        try:
            idx = [aa2i[a] for a in seq_with_gaps]
        except KeyError as e:
            raise ValueError(f"Unknown amino acid: {e}")
        
        # Calculate score
        score = b
        score += U[np.arange(L), idx].sum()
        for e, (i, j) in enumerate(edges):
            score += P_dense[e, idx[i], idx[j]]
        
        return float(score)
    
    # Step 2: Initialize generator and learn patterns
    print("\n[2/4] Learning alignment patterns from training data...")
    generator = ModelA_10AA_Generator(score_aligned, training_csv_path)
    
    # Step 3: Generate sequences
    print(f"\n[3/4] Generating {n_sequences} sequences using {method}...")
    
    if method == 'monte_carlo':
        results = generator.generate_sequences_monte_carlo(
            n_sequences=n_sequences,
            **kwargs
        )
    elif method == 'greedy':
        results = generator.generate_sequences_greedy(
            n_sequences=n_sequences,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Step 4: Save results
    print(f"\n[4/4] Saving results to {output_csv_path}...")
    df = pd.DataFrame(results, columns=['sequence', 'predicted_pLDDT', 'best_alignment_pattern'])
    df.to_csv(output_csv_path, index=False)
    
    # Summary
    print("\n" + "="*80)
    print("GENERATION COMPLETE")
    print("="*80)
    print(f"Generated {len(df)} unique 10 AA sequences")
    print(f"Score range: {df['predicted_pLDDT'].min():.2f} to {df['predicted_pLDDT'].max():.2f}")
    print(f"\nTop 10 predictions:")
    print(f"{'Sequence':<15} {'pLDDT':<10} {'Best Pattern':<20}")
    print("-" * 50)
    for i, row in df.head(10).iterrows():
        print(f"{row['sequence']:<15} {row['predicted_pLDDT']:>8.2f}   {row['best_alignment_pattern']:<20}")
    
    return df


if __name__ == "__main__":
    # Example usage
    results = generate_10aa_from_modelA(
        model_npz_path="model_A_aligned.npz",
        training_csv_path="usalign_alignment_pLDDT_0_combined_data.csv",
        output_csv_path="/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Final_peptidearray_candidates/top_10k_exactly_10aa.csv",
        n_sequences=10000,
        method='monte_carlo',
        n_iterations=100000,
        temperature=1.0
    )
    
    print(f"\nSaved {len(results)} sequences for synthesis!")