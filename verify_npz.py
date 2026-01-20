"""
Proper NPZ verification that accounts for feature selection
"""
import numpy as np

def verify_npz_sklearn_equivalence(encoder, trainer, npz_path, n_test=100, seed=123):
    """
    Verify that NPZ and sklearn predictions match by properly accounting for:
    1. Feature selection
    2. Position mapping
    3. Coefficient extraction
    """
    
    # Load NPZ
    m = np.load(npz_path, allow_pickle=True)
    U = m["U"]
    edges = m["edges"]
    P = m["P_dense"]
    b_raw = float(m["intercept_raw"])
    b_rebased = float(m["intercept_rebased"])
    alphabet = [a.decode() if isinstance(a,(bytes,bytearray)) else str(a) for a in m["alphabet"]]
    AA2I = {aa:i for i,aa in enumerate(alphabet)}
    
    # Get metadata if available
    metadata = m.get("metadata")
    if metadata is not None:
        metadata = metadata.item()
        has_gap = metadata.get("has_gap", False)
    else:
        has_gap = '-' in AA2I
    
    print(f"\n{'='*80}")
    print(" NPZ vs sklearn Verification ".center(80, "="))
    print(f"{'='*80}")
    print(f"Alphabet: {''.join(alphabet)} ({len(alphabet)} characters)")
    if has_gap:
        print(f"  → Gap character '-' is included")
    print(f"NPZ intercept_raw: {b_raw:.6f}")
    print(f"NPZ intercept_rebased: {b_rebased:.6f}")
    print(f"sklearn intercept: {float(trainer.best_model.intercept_):.6f}")
    print(f"U matrix shape: {U.shape}")
    print(f"Number of edges: {len(edges)}")
    
    # Create scorer function that matches the exporter's logic
    def score_npz_with_raw(seq: str) -> float:
        """Score using raw intercept and deviation-encoded coefficients"""
        assert len(seq) == U.shape[0], f"len(seq)={len(seq)} != L={U.shape[0]}"
        idx = [AA2I[a] for a in seq]
        s = b_raw
        # One-body terms
        for i in range(U.shape[0]):
            s += float(U[i, idx[i]])
        # Two-body terms  
        for e in range(edges.shape[0]):
            i, j = int(edges[e,0]), int(edges[e,1])
            s += float(P[e, idx[i], idx[j]])
        return s
    
    def score_sklearn(seq: str) -> float:
        """Score using sklearn model with feature selector"""
        x = encoder.encode_single(seq)
        x_sel = trainer.feature_selector.transform(x)
        return float(trainer.best_model.predict(x_sel)[0])
    
    # Generate random test sequences
    rng = np.random.default_rng(seed)
    letters = np.array(alphabet)
    L = U.shape[0]
    
    errors = []
    max_abs_err = 0.0
    
    print(f"\nTesting {n_test} random sequences...")
    for i in range(n_test):
        seq = "".join(rng.choice(letters, size=L))
        npz_score = score_npz_with_raw(seq)
        sklearn_score = score_sklearn(seq)
        err = abs(npz_score - sklearn_score)
        errors.append(err)
        max_abs_err = max(max_abs_err, err)
        
        # Show first 3 examples
        if i < 3:
            print(f"  Seq {i+1}: NPZ={npz_score:.4f}, sklearn={sklearn_score:.4f}, |Δ|={err:.6e}")
    
    print(f"\nResults:")
    print(f"  Max |Δ|: {max_abs_err:.3e}")
    print(f"  Mean |Δ|: {np.mean(errors):.3e}")
    print(f"  Median |Δ|: {np.median(errors):.3e}")
    
    if max_abs_err < 1e-6:
        print(f"  ✓ PASS: Predictions match within tolerance")
        return True, max_abs_err
    else:
        print(f"  ✗ FAIL: Predictions don't match")
        print(f"\nDiagnosing the issue...")
        
        # Diagnostic: check if it's a systematic offset
        offsets = [score_sklearn(s) - score_npz_with_raw(s) for s in 
                   ["".join(rng.choice(letters, size=L)) for _ in range(20)]]
        if np.std(offsets) < 0.001:
            print(f"    → Systematic offset detected: {np.mean(offsets):.6f}")
            print(f"    → This suggests an intercept adjustment issue")
        else:
            print(f"    → Variable errors (std={np.std(offsets):.3e})")
            print(f"    → This suggests coefficient mismatch")
        
        # Check reference sequence
        from collections import Counter
        ref_pos_aa = encoder.ref_pos_aa
        ref_seq_chars = []
        for pos in encoder.valid_positions:
            if pos in ref_pos_aa:
                ref_aa = ref_pos_aa[pos]
                # Only add if this AA is in the model's alphabet
                if ref_aa in AA2I:
                    ref_seq_chars.append(ref_aa)
                else:
                    # If reference AA not in alphabet, use first AA from alphabet
                    ref_seq_chars.append(alphabet[0])
            else:
                # If reference not defined, use first AA from alphabet
                ref_seq_chars.append(alphabet[0])
        
        ref_seq = "".join(ref_seq_chars)
        if len(ref_seq) == L:
            print(f"\n    Checking reference sequence: {ref_seq}")
            ref_npz = score_npz_with_raw(ref_seq)
            ref_sklearn = score_sklearn(ref_seq)
            print(f"      NPZ: {ref_npz:.6f}")
            print(f"      sklearn: {ref_sklearn:.6f}")
            print(f"      |Δ|: {abs(ref_npz - ref_sklearn):.6e}")
        
        return False, max_abs_err

# """
# Proper NPZ verification that accounts for feature selection
# """
# import numpy as np

# def verify_npz_sklearn_equivalence(encoder, trainer, npz_path, n_test=100, seed=123):
#     """
#     Verify that NPZ and sklearn predictions match by properly accounting for:
#     1. Feature selection
#     2. Position mapping
#     3. Coefficient extraction
#     """
    
#     # Load NPZ
#     m = np.load(npz_path, allow_pickle=True)
#     U = m["U"]
#     edges = m["edges"]
#     P = m["P_dense"]
#     b_raw = float(m["intercept_raw"])
#     b_rebased = float(m["intercept_rebased"])
#     alphabet = [a.decode() if isinstance(a,(bytes,bytearray)) else str(a) for a in m["alphabet"]]
#     AA2I = {aa:i for i,aa in enumerate(alphabet)}
    
#     print(f"\n{'='*80}")
#     print(" NPZ vs sklearn Verification ".center(80, "="))
#     print(f"{'='*80}")
#     print(f"NPZ intercept_raw: {b_raw:.6f}")
#     print(f"NPZ intercept_rebased: {b_rebased:.6f}")
#     print(f"sklearn intercept: {float(trainer.best_model.intercept_):.6f}")
#     print(f"U matrix shape: {U.shape}")
#     print(f"Number of edges: {len(edges)}")
    
#     # Create scorer function that matches the exporter's logic
#     def score_npz_with_raw(seq: str) -> float:
#         """Score using raw intercept and deviation-encoded coefficients"""
#         assert len(seq) == U.shape[0], f"len(seq)={len(seq)} != L={U.shape[0]}"
#         idx = [AA2I[a] for a in seq]
#         s = b_raw
#         # One-body terms
#         for i in range(U.shape[0]):
#             s += float(U[i, idx[i]])
#         # Two-body terms  
#         for e in range(edges.shape[0]):
#             i, j = int(edges[e,0]), int(edges[e,1])
#             s += float(P[e, idx[i], idx[j]])
#         return s
    
#     def score_sklearn(seq: str) -> float:
#         """Score using sklearn model with feature selector"""
#         x = encoder.encode_single(seq)
#         x_sel = trainer.feature_selector.transform(x)
#         return float(trainer.best_model.predict(x_sel)[0])
    
#     # Generate random test sequences
#     rng = np.random.default_rng(seed)
#     letters = np.array(alphabet)
#     L = U.shape[0]
    
#     errors = []
#     max_abs_err = 0.0
    
#     print(f"\nTesting {n_test} random sequences...")
#     for i in range(n_test):
#         seq = "".join(rng.choice(letters, size=L))
#         npz_score = score_npz_with_raw(seq)
#         sklearn_score = score_sklearn(seq)
#         err = abs(npz_score - sklearn_score)
#         errors.append(err)
#         max_abs_err = max(max_abs_err, err)
        
#         # Show first 3 examples
#         if i < 3:
#             print(f"  Seq {i+1}: NPZ={npz_score:.4f}, sklearn={sklearn_score:.4f}, |Δ|={err:.6e}")
    
#     print(f"\nResults:")
#     print(f"  Max |Δ|: {max_abs_err:.3e}")
#     print(f"  Mean |Δ|: {np.mean(errors):.3e}")
#     print(f"  Median |Δ|: {np.median(errors):.3e}")
    
#     if max_abs_err < 1e-6:
#         print(f"  ✓ PASS: Predictions match within tolerance")
#         return True, max_abs_err
#     else:
#         print(f"  ✗ FAIL: Predictions don't match")
#         print(f"\nDiagnosing the issue...")
        
#         # Diagnostic: check if it's a systematic offset
#         offsets = [score_sklearn(s) - score_npz_with_raw(s) for s in 
#                    ["".join(rng.choice(letters, size=L)) for _ in range(20)]]
#         if np.std(offsets) < 0.001:
#             print(f"    → Systematic offset detected: {np.mean(offsets):.6f}")
#             print(f"    → This suggests an intercept adjustment issue")
#         else:
#             print(f"    → Variable errors (std={np.std(offsets):.3e})")
#             print(f"    → This suggests coefficient mismatch")
        
#         # Check reference sequence
#         from collections import Counter
#         ref_pos_aa = encoder.ref_pos_aa
#         ref_seq_chars = []
#         for pos in encoder.valid_positions:
#             if pos in ref_pos_aa:
#                 ref_seq_chars.append(ref_pos_aa[pos])
#             else:
#                 # If reference not defined, use most common AA at this position
#                 ref_seq_chars.append('A')  # default
        
#         ref_seq = "".join(ref_seq_chars)
#         if len(ref_seq) == L:
#             print(f"\n    Checking reference sequence: {ref_seq}")
#             ref_npz = score_npz_with_raw(ref_seq)
#             ref_sklearn = score_sklearn(ref_seq)
#             print(f"      NPZ: {ref_npz:.6f}")
#             print(f"      sklearn: {ref_sklearn:.6f}")
#             print(f"      |Δ|: {abs(ref_npz - ref_sklearn):.6e}")
        
#         return False, max_abs_err