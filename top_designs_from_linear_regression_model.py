#%%
#%%
"""
FIXED BEAM SEARCH - Off-by-one error corrected

THE BUG:
- Initialize beam with single AAs: ['A', 'C', 'D', ...] (length 1)
- Loop 10 times, adding one AA each time
- Result: 1 + 10 = 11 characters!

THE FIX:
- Initialize beam with empty string: ['']
- Loop 10 times, adding one AA each time  
- Result: 0 + 10 = 10 characters ✓

OR

- Initialize beam with single AAs: ['A', 'C', 'D', ...]
- Loop 9 times (not 10!)
- Result: 1 + 9 = 10 characters ✓
"""

import numpy as np
import pandas as pd
from typing import List


def beam_search_fixed(model_npz_path: str,
                     output_csv_path: str,
                     top_k: int = 10000,
                     beam_width: int = 50000,
                     verbose: bool = True):
    """
    CORRECTED beam search - fixes off-by-one error
    """
    
    if verbose:
        print("="*80)
        print("CORRECTED BEAM SEARCH: Finding TRUE Top K")
        print("="*80)
        print(f"Target: {top_k:,} sequences")
        print(f"Beam width: {beam_width:,}")
    
    # Load model
    if verbose:
        print("\n[1/4] Loading model...")
    
    model = np.load(model_npz_path, allow_pickle=True)
    U = model["U"]
    edges = model["edges"]
    P_dense = model["P_dense"]
    b = float(model["intercept_rebased"])
    alphabet = "ACDEFGHIKLMNPQRSTVWY"  # Standard 20 AAs
    aa2i = {aa: i for i, aa in enumerate(alphabet)}
    
    target_length = U.shape[0]
    
    if verbose:
        print(f"Model loaded:")
        print(f"  Target length: {target_length} amino acids")
        print(f"  Alphabet: {len(alphabet)} AAs")
        print(f"  Edges: {len(edges)}")
    
    # Scoring function
    def score_sequence(seq: str) -> float:
        """Score a sequence"""
        if len(seq) != target_length:
            return float('-inf')
        
        try:
            idx = [aa2i[a] for a in seq]
            score = b + U[np.arange(target_length), idx].sum()
            for e, (i, j) in enumerate(edges):
                score += P_dense[e, idx[i], idx[j]]
            return float(score)
        except (KeyError, IndexError):
            return float('-inf')
    
    # Test scoring
    if verbose:
        print("\n[2/4] Testing scoring...")
        test_seq = alphabet[0] * target_length
        test_score = score_sequence(test_seq)
        print(f"  Test: {test_seq} → {test_score:.4f}")
        
        if test_score == float('-inf'):
            raise ValueError("Scoring function failed!")
    
    # Beam search
    if verbose:
        print(f"\n[3/4] Running beam search...")
    
    # FIX: Initialize with empty string
    beam = [('', 0.0)]
    
    # Loop exactly target_length times
    for position in range(target_length):
        if verbose:
            print(f"\n  Position {position + 1}/{target_length}:")
            print(f"    Current beam: {len(beam):,} sequences")
            if beam:
                print(f"    Sample sequence length: {len(beam[0][0])}")
        
        candidates = []
        
        for seq, _ in beam:
            for aa in alphabet:
                new_seq = seq + aa
                
                # Score with padding for pruning
                if len(new_seq) < target_length:
                    padded = new_seq + alphabet[0] * (target_length - len(new_seq))
                    score = score_sequence(padded)
                else:
                    score = score_sequence(new_seq)
                
                candidates.append((new_seq, score))
        
        if verbose:
            print(f"    Generated {len(candidates):,} candidates")
        
        # Keep top beam_width
        candidates.sort(key=lambda x: x[1], reverse=True)
        beam = candidates[:beam_width]
        
        if verbose:
            top_scores = [score for _, score in beam[:3]]
            print(f"    Top 3 scores: {[f'{s:.2f}' for s in top_scores]}")
            print(f"    New sequence length: {len(beam[0][0])}")
            
            # Check for errors
            if top_scores[0] == float('-inf'):
                print(f"\n    ❌ ERROR: Got -inf scores!")
                print(f"    Current sequence: '{beam[0][0]}'")
                print(f"    Length: {len(beam[0][0])} (expected: {position + 1})")
                raise ValueError("Scoring failed - check sequence length")
    
    # Final check
    if verbose:
        print(f"\n[4/4] Final scoring...")
        final_length = len(beam[0][0])
        print(f"  Final sequence length: {final_length}")
        
        if final_length != target_length:
            raise ValueError(f"Wrong length! Got {final_length}, expected {target_length}")
    
    # Re-score complete sequences
    final_sequences = []
    for seq, _ in beam[:top_k]:
        score = score_sequence(seq)
        final_sequences.append((seq, score))
    
    final_sequences.sort(key=lambda x: x[1], reverse=True)
    
    # Create results
    results = pd.DataFrame([
        {'rank': i+1, 'sequence': seq, 'predicted_pLDDT': score}
        for i, (seq, score) in enumerate(final_sequences)
    ])
    
    # Save
    results.to_csv(output_csv_path, index=False)
    
    if verbose:
        print("\n" + "="*80)
        print("BEAM SEARCH COMPLETE")
        print("="*80)
        print(f"\nResults:")
        print(f"  Sequences found: {len(results):,}")
        print(f"  Sequence length: {len(results.iloc[0]['sequence'])} AA ✓")
        print(f"  Score range: {results['predicted_pLDDT'].min():.2f} to {results['predicted_pLDDT'].max():.2f}")
        print(f"\nTop 10 sequences:")
        print(results.head(10).to_string(index=False))
        print(f"\nSaved to: {output_csv_path}")
    
    return results


if __name__ == "__main__":

    model_npz_path = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/linear_regression_analysis/model_A_aligned.npz"
    output_csv_path = "/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/mBG17_BB10/linear_regression_analysis/top_k_designs_from_modelA.csv"
    
    results = beam_search_fixed(
        model_npz_path=model_npz_path,
        output_csv_path=output_csv_path,
        top_k=10000,
        beam_width=50000,
        verbose=True
    )
    
    print(f"\n✅ SUCCESS!")
    print(f"   Generated {len(results):,} sequences")
    print(f"   Each sequence is {len(results.iloc[0]['sequence'])} amino acids ✓")

#%%
