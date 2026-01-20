"""
Diagnostic script to understand the NPZ vs sklearn prediction mismatch
"""

def diagnose_mismatch(encoder, trainer, npz_path, reference_seq_padded):
    """
    Debug why NPZ and sklearn predictions don't match
    """
    import numpy as np
    
    # Load NPZ
    m = np.load(npz_path, allow_pickle=True)
    U = m["U"]
    edges = m["edges"]
    P = m["P_dense"]
    b_raw = float(m["intercept_raw"])
    b_rebased = float(m["intercept_rebased"])
    alphabet = [a.decode() if isinstance(a,(bytes,bytearray)) else str(a) for a in m["alphabet"]]
    AA2I = {aa:i for i,aa in enumerate(alphabet)}
    
    print("="*80)
    print("DIAGNOSTIC: NPZ vs sklearn mismatch")
    print("="*80)
    
    # Test with reference sequence
    ref_seq = reference_seq_padded
    print(f"\nTesting with reference sequence: {ref_seq}")
    
    # Sklearn prediction
    x_ref = encoder.encode_single(ref_seq)
    x_ref_sel = trainer.feature_selector.transform(x_ref)
    sklearn_pred = float(trainer.best_model.predict(x_ref_sel)[0])
    
    print(f"\nsklearn prediction for reference: {sklearn_pred:.6f}")
    print(f"sklearn intercept: {trainer.best_model.intercept_:.6f}")
    print(f"Reference should encode to ~0, so prediction ≈ intercept")
    
    # NPZ prediction with b_raw
    idx = [AA2I[a] for a in ref_seq]
    npz_score_raw = b_raw + sum(float(U[i, idx[i]]) for i in range(U.shape[0]))
    for e in range(edges.shape[0]):
        i, j = int(edges[e,0]), int(edges[e,1])
        npz_score_raw += float(P[e, idx[i], idx[j]])
    
    print(f"\nNPZ prediction with b_raw: {npz_score_raw:.6f}")
    print(f"NPZ b_raw: {b_raw:.6f}")
    print(f"NPZ b_rebased: {b_rebased:.6f}")
    
    # Check individual terms for reference
    print(f"\nOne-body terms for reference sequence:")
    onebody_sum = 0.0
    for i in range(min(3, U.shape[0])):  # Show first 3 positions
        aa = ref_seq[i]
        coef = float(U[i, AA2I[aa]])
        onebody_sum += coef
        print(f"  pos{i}: {aa} → {coef:.6f}")
    print(f"  Total one-body contribution: {onebody_sum:.6f}")
    
    # Check if we should be using rebased intercept with transformed coefficients
    print(f"\n" + "="*80)
    print("HYPOTHESIS TEST:")
    print("="*80)
    print("The U and P matrices contain deviation-encoded coefficients.")
    print("They should sum to 0 for the reference sequence.")
    print(f"Actual sum for reference: {onebody_sum:.6f}")
    
    if abs(onebody_sum) < 0.01:
        print("✓ Coefficients ARE in deviation encoding (sum ≈ 0)")
        print("  → Use b_raw for scoring (same as sklearn)")
    else:
        print("✗ Coefficients are NOT in pure deviation encoding")
        print("  → There may be a transformation issue in the exporter")
    
    # Test with a non-reference sequence
    print(f"\n" + "="*80)
    print("Testing with non-reference sequence:")
    print("="*80)
    
    # Generate a test sequence different from reference
    test_seq = "A" * len(ref_seq)  # All alanine
    print(f"Test sequence: {test_seq}")
    
    # Sklearn prediction
    x_test = encoder.encode_single(test_seq)
    x_test_sel = trainer.feature_selector.transform(x_test)
    sklearn_test = float(trainer.best_model.predict(x_test_sel)[0])
    
    # NPZ prediction with b_raw
    idx_test = [AA2I[a] for a in test_seq]
    npz_test_raw = b_raw + sum(float(U[i, idx_test[i]]) for i in range(U.shape[0]))
    for e in range(edges.shape[0]):
        i, j = int(edges[e,0]), int(edges[e,1])
        npz_test_raw += float(P[e, idx_test[i], idx_test[j]])
    
    print(f"sklearn prediction: {sklearn_test:.6f}")
    print(f"NPZ prediction (b_raw): {npz_test_raw:.6f}")
    print(f"Difference: {abs(sklearn_test - npz_test_raw):.6e}")
    
    if abs(sklearn_test - npz_test_raw) < 1e-6:
        print("✓ Predictions match! The issue must be elsewhere.")
    else:
        print("✗ Predictions don't match.")
        print("\nLikely causes:")
        print("1. Feature selector may be changing which features are used")
        print("2. Position mapping in exporter may not match encoder's valid_positions")
        print("3. Pair interactions may have ordering issues")
    
    # Check position mapping
    print(f"\n" + "="*80)
    print("Position mapping check:")
    print("="*80)
    print(f"encoder.valid_positions: {encoder.valid_positions[:5]}... (showing first 5)")
    print(f"U matrix shape: {U.shape} (should be {len(encoder.valid_positions)} x 20)")
    
    return {
        'sklearn_ref': sklearn_pred,
        'npz_ref_raw': npz_score_raw,
        'sklearn_test': sklearn_test,
        'npz_test_raw': npz_test_raw,
        'ref_onebody_sum': onebody_sum
    }