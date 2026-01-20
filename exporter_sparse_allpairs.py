# --- exporter_sparse_allpairs.py ---
import numpy as np
import re
from collections import defaultdict

# Full alphabet including gap - will be filtered based on actual usage
FULL_AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY-")

ONE_PAT = re.compile(r"^pos(\d+)_([A-Z\-])$")
TWO_PAT = re.compile(r"^pos(\d+)pos(\d+)_([A-Z\-]{2})$")

def _adjusted_intercept_allpairs(encoder, name_to_coef, base_intercept, aa_set):
    """
    Convert 'deviation' model to absolute additive table model:
    Score = C0' + sum_i U[i,ai] + sum_(i<j) P[(i,j), ai, aj]
    where C0' = base_intercept - sum(coefs of reference indicators).
    
    Parameters
    ----------
    encoder : object
        The feature encoder
    name_to_coef : dict
        Mapping from feature names to coefficients
    base_intercept : float
        Raw intercept from training
    aa_set : set
        Set of amino acids actually used in training
    """
    c_ref = 0.0
    
    # 1-body reference terms
    for pos in encoder.valid_positions:
        ref_aa = encoder.ref_pos_aa[pos]
        if ref_aa in aa_set:
            key = f"pos{pos+1}_{ref_aa}"
            c_ref += name_to_coef.get(key, 0.0)
    
    # 2-body reference terms (all declared pairs in the encoder)
    for (i, j) in encoder.pairs:
        ref_dp = encoder.ref_pair_aa[(i, j)]
        if ref_dp is None:  # a gap at either site
            continue
        # Check if both amino acids in the pair are in our alphabet
        if len(ref_dp) == 2 and ref_dp[0] in aa_set and ref_dp[1] in aa_set:
            key = f"pos{i+1}pos{j+1}_{ref_dp}"
            c_ref += name_to_coef.get(key, 0.0)
    
    return np.float32(base_intercept - c_ref)


def export_sparse_allpairs_npz(encoder, trainer, out_path: str, extra_meta=None):
    """
    Export a 1+2-body linear model with arbitrary (i,j) pairs to .npz.
    Automatically detects which amino acids (including gap "-") are used in training.
    
    Parameters
    ----------
    encoder : object
        The feature encoder with valid_positions, ref_pos_aa, pairs, ref_pair_aa
    trainer : object
        The model trainer with selected_feature_names and best_model
    out_path : str
        Output path for the .npz file
    extra_meta : dict, optional
        Additional metadata to store in the NPZ file (e.g., k, ridge_alpha, timestamp)
    
    Returns
    -------
    dict
        Summary information about the exported model
    """
    feat_names = trainer.selected_feature_names
    coefs = trainer.best_model.coef_.astype(np.float64, copy=False)
    name_to_coef = dict(zip(feat_names, coefs))
    
    # ---- Detect which amino acids are actually used in the training data ----
    aa_set = set()
    
    # Scan one-body features
    for name in feat_names:
        m = ONE_PAT.match(name)
        if m:
            aa = m.group(2)
            aa_set.add(aa)
    
    # Scan two-body features
    for name in feat_names:
        m = TWO_PAT.match(name)
        if m:
            dp = m.group(3)
            if len(dp) == 2:
                aa_set.add(dp[0])
                aa_set.add(dp[1])
    
    # Create alphabet based on what's actually used
    # Keep canonical order for consistency with C++/CUDA code
    AA_ORDER = [aa for aa in FULL_AA_ORDER if aa in aa_set]
    n_aa = len(AA_ORDER)
    AA2I = {aa: i for i, aa in enumerate(AA_ORDER)}
    
    print(f"Detected {n_aa} amino acids in training data: {''.join(AA_ORDER)}")
    if '-' in AA_ORDER:
        print("  → Gap character '-' is included")
    else:
        print("  → No gap character detected (standard 20 amino acids only)")
    
    # ---- Initialize arrays ----
    L = len(encoder.valid_positions)
    U = np.zeros((L, n_aa), dtype=np.float32)
    
    # --- Calculate intercepts ---
    c0_raw = float(trainer.best_model.intercept_)  # as trained
    c0_rebased = _adjusted_intercept_allpairs(encoder, name_to_coef, c0_raw, aa_set)
    
    # ---- Fill U (1-body) ----
    for name, w in name_to_coef.items():
        m = ONE_PAT.match(name)
        if not m:
            continue
        pos1, aa = int(m.group(1)), m.group(2)
        if aa not in AA2I:
            continue
        pos0 = pos1 - 1
        try:
            iL = encoder.valid_positions.index(pos0)
        except ValueError:
            continue
        U[iL, AA2I[aa]] += np.float32(w)
    
    # ---- Fill P (2-body) as dense n_aa x n_aa per edge ----
    edge_to_mat = defaultdict(lambda: np.zeros((n_aa, n_aa), dtype=np.float32))
    for name, w in name_to_coef.items():
        m = TWO_PAT.match(name)
        if not m:
            continue
        i_abs, j_abs = int(m.group(1)) - 1, int(m.group(2)) - 1
        if i_abs > j_abs:
            i_abs, j_abs = j_abs, i_abs
        dp = m.group(3)
        if len(dp) != 2:
            continue
        a, b = dp[0], dp[1]
        if a not in AA2I or b not in AA2I:
            continue
        try:
            iL = encoder.valid_positions.index(i_abs)
            jL = encoder.valid_positions.index(j_abs)
        except ValueError:
            continue
        edge_to_mat[(iL, jL)][AA2I[a], AA2I[b]] += np.float32(w)
    
    if edge_to_mat:
        edges = np.array(sorted(edge_to_mat.keys()), dtype=np.int32)
        P_dense = np.stack([edge_to_mat[tuple(e)] for e in edges], axis=0)
    else:
        edges = np.zeros((0, 2), dtype=np.int32)
        P_dense = np.zeros((0, n_aa, n_aa), dtype=np.float32)
    
    # ---- Prepare metadata dictionary ----
    metadata = {
        "n_aa": n_aa,
        "has_gap": '-' in AA_ORDER,
        "alphabet": ''.join(AA_ORDER),
    }
    if extra_meta is not None:
        metadata.update(extra_meta)
    
    # ---- SAVE: include both intercepts and optional metadata ----
    save_dict = {
        'U': U,
        'edges': edges,
        'P_dense': P_dense,
        'intercept': c0_rebased,  # backward compatibility - points to rebased
        'intercept_rebased': c0_rebased,  # used by score_seq()
        'intercept_raw': c0_raw,  # matches trainer.best_model.intercept_
        'alphabet': np.array(AA_ORDER, dtype="S1"),
        'metadata': metadata,
    }
    
    np.savez(out_path, **save_dict)
    
    result = {
        "U": U.shape,
        "edges": edges.shape,
        "P_dense": P_dense.shape,
        "intercept_rebased": float(c0_rebased),
        "intercept_raw": float(c0_raw),
        "n_aa": n_aa,
        "alphabet": ''.join(AA_ORDER),
        "has_gap": '-' in AA_ORDER,
    }
    
    # Include metadata keys in the return info
    if metadata:
        result["metadata_keys"] = list(metadata.keys())
    
    return result

# # --- exporter_sparse_allpairs.py ---
# import numpy as np
# import re
# from collections import defaultdict

# # Keep this order consistent with your C++/CUDA code
# AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY-")
# AA2I = {aa:i for i,aa in enumerate(AA_ORDER)}

# ONE_PAT = re.compile(r"^pos(\d+)_([A-Z])$")
# TWO_PAT = re.compile(r"^pos(\d+)pos(\d+)_([A-Z]{2})$")

# def _adjusted_intercept_allpairs(encoder, name_to_coef, base_intercept):
#     """
#     Convert 'deviation' model to absolute additive table model:
#     Score = C0' + sum_i U[i,ai] + sum_(i<j) P[(i,j), ai, aj]
#     where C0' = base_intercept - sum(coefs of reference indicators).
#     """
#     c_ref = 0.0
    
#     # 1-body reference terms
#     for pos in encoder.valid_positions:
#         ref_aa = encoder.ref_pos_aa[pos]
#         if ref_aa in AA2I:
#             key = f"pos{pos+1}_{ref_aa}"
#             c_ref += name_to_coef.get(key, 0.0)
    
#     # 2-body reference terms (all declared pairs in the encoder)
#     for (i, j) in encoder.pairs:
#         ref_dp = encoder.ref_pair_aa[(i, j)]
#         if ref_dp is None:  # a gap at either site
#             continue
#         key = f"pos{i+1}pos{j+1}_{ref_dp}"
#         c_ref += name_to_coef.get(key, 0.0)
    
#     return np.float32(base_intercept - c_ref)


# def export_sparse_allpairs_npz(encoder, trainer, out_path: str, extra_meta=None):
#     """
#     Export a 1+2-body linear model with arbitrary (i,j) pairs to .npz:
#     U[L,20], edges[E,2], P_dense[E,20,20], intercept_rebased, intercept_raw, alphabet[20]
    
#     Parameters
#     ----------
#     encoder : object
#         The feature encoder with valid_positions, ref_pos_aa, pairs, ref_pair_aa
#     trainer : object
#         The model trainer with selected_feature_names and best_model
#     out_path : str
#         Output path for the .npz file
#     extra_meta : dict, optional
#         Additional metadata to store in the NPZ file (e.g., k, ridge_alpha, timestamp)
    
#     Returns
#     -------
#     dict
#         Summary information about the exported model
#     """
#     L = len(encoder.valid_positions)
#     U = np.zeros((L, 20), dtype=np.float32)
    
#     feat_names = trainer.selected_feature_names
#     coefs = trainer.best_model.coef_.astype(np.float64, copy=False)
#     name_to_coef = dict(zip(feat_names, coefs))
    
#     # --- NEW: keep both intercepts ---
#     c0_raw = float(trainer.best_model.intercept_)  # as trained (matches training logs)
#     c0_rebased = _adjusted_intercept_allpairs(encoder, name_to_coef, c0_raw)  # used by scorer
    
#     # ---- Fill U (1-body)
#     for name, w in name_to_coef.items():
#         m = ONE_PAT.match(name)
#         if not m:
#             continue
#         pos1, aa = int(m.group(1)), m.group(2)
#         if aa not in AA2I:
#             continue
#         pos0 = pos1 - 1
#         try:
#             iL = encoder.valid_positions.index(pos0)
#         except ValueError:
#             continue
#         U[iL, AA2I[aa]] += np.float32(w)
    
#     # ---- Fill P (2-body) as dense 20x20 per edge
#     edge_to_mat = defaultdict(lambda: np.zeros((20, 20), dtype=np.float32))
#     for name, w in name_to_coef.items():
#         m = TWO_PAT.match(name)
#         if not m:
#             continue
#         i_abs, j_abs = int(m.group(1)) - 1, int(m.group(2)) - 1
#         if i_abs > j_abs:
#             i_abs, j_abs = j_abs, i_abs
#         dp = m.group(3)
#         a, b = dp[0], dp[1]
#         if a not in AA2I or b not in AA2I:
#             continue
#         try:
#             iL = encoder.valid_positions.index(i_abs)
#             jL = encoder.valid_positions.index(j_abs)
#         except ValueError:
#             continue
#         edge_to_mat[(iL, jL)][AA2I[a], AA2I[b]] += np.float32(w)
    
#     if edge_to_mat:
#         edges = np.array(sorted(edge_to_mat.keys()), dtype=np.int32)
#         P_dense = np.stack([edge_to_mat[tuple(e)] for e in edges], axis=0)
#     else:
#         edges = np.zeros((0, 2), dtype=np.int32)
#         P_dense = np.zeros((0, 20, 20), dtype=np.float32)
    
#     # ---- Prepare metadata dictionary ----
#     metadata = {}
#     if extra_meta is not None:
#         metadata.update(extra_meta)
    
#     # ---- SAVE: include both intercepts and optional metadata ----
#     save_dict = {
#         'U': U,
#         'edges': edges,
#         'P_dense': P_dense,
#         'intercept_rebased': c0_rebased,  # used by score_seq()
#         'intercept_raw': c0_raw,  # matches trainer.best_model.intercept_
#         'alphabet': np.array(AA_ORDER, dtype="S1"),
#     }
    
#     # Add metadata if provided
#     if metadata:
#         save_dict['metadata'] = metadata
    
#     np.savez(out_path, **save_dict)
    
#     result = {
#         "U": U.shape,
#         "edges": edges.shape,
#         "P_dense": P_dense.shape,
#         "intercept_rebased": float(c0_rebased),
#         "intercept_raw": float(c0_raw),
#     }
    
#     # Include metadata keys in the return info
#     if metadata:
#         result["metadata_keys"] = list(metadata.keys())
    
#     return result


# # # --- exporter_sparse_allpairs.py ---
# # import numpy as np
# # import re
# # from collections import defaultdict

# # # Keep this order consistent with your C++/CUDA code
# # AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
# # AA2I = {aa:i for i,aa in enumerate(AA_ORDER)}

# # ONE_PAT = re.compile(r"^pos(\d+)_([A-Z])$")
# # TWO_PAT = re.compile(r"^pos(\d+)pos(\d+)_([A-Z]{2})$")

# # def _adjusted_intercept_allpairs(encoder, name_to_coef, base_intercept):
# #     """
# #     Convert 'deviation' model to absolute additive table model:
# #       Score = C0' + sum_i U[i,ai] + sum_(i<j) P[(i,j), ai, aj]
# #     where C0' = base_intercept - sum(coefs of reference indicators).
# #     """
# #     c_ref = 0.0

# #     # 1-body reference terms
# #     for pos in encoder.valid_positions:
# #         ref_aa = encoder.ref_pos_aa[pos]
# #         if ref_aa in AA2I:
# #             key = f"pos{pos+1}_{ref_aa}"
# #             c_ref += name_to_coef.get(key, 0.0)

# #     # 2-body reference terms (all declared pairs in the encoder)
# #     for (i, j) in encoder.pairs:
# #         ref_dp = encoder.ref_pair_aa[(i, j)]
# #         if ref_dp is None:  # a gap at either site
# #             continue
# #         key = f"pos{i+1}pos{j+1}_{ref_dp}"
# #         c_ref += name_to_coef.get(key, 0.0)

# #     return np.float32(base_intercept - c_ref)

# # def export_sparse_allpairs_npz(encoder, trainer, out_path: str):
# #     """
# #     Export a 1+2-body linear model with arbitrary (i,j) pairs to .npz:
# #       U[L,20], edges[E,2], P_dense[E,20,20], intercept_rebased, intercept_raw, alphabet[20]
# #     """
# #     L = len(encoder.valid_positions)
# #     U = np.zeros((L, 20), dtype=np.float32)

# #     feat_names    = trainer.selected_feature_names
# #     coefs         = trainer.best_model.coef_.astype(np.float64, copy=False)
# #     name_to_coef  = dict(zip(feat_names, coefs))

# #     # --- NEW: keep both intercepts ---
# #     c0_raw      = float(trainer.best_model.intercept_)        # as trained (matches training logs)
# #     c0_rebased  = _adjusted_intercept_allpairs(encoder, name_to_coef, c0_raw)  # used by scorer

# #     # ---- Fill U (1-body)
# #     for name, w in name_to_coef.items():
# #         m = ONE_PAT.match(name)
# #         if not m:
# #             continue
# #         pos1, aa = int(m.group(1)), m.group(2)
# #         if aa not in AA2I:
# #             continue
# #         pos0 = pos1 - 1
# #         try:
# #             iL = encoder.valid_positions.index(pos0)
# #         except ValueError:
# #             continue
# #         U[iL, AA2I[aa]] += np.float32(w)

# #     # ---- Fill P (2-body) as dense 20x20 per edge
# #     edge_to_mat = defaultdict(lambda: np.zeros((20, 20), dtype=np.float32))
# #     for name, w in name_to_coef.items():
# #         m = TWO_PAT.match(name)
# #         if not m:
# #             continue
# #         i_abs, j_abs = int(m.group(1)) - 1, int(m.group(2)) - 1
# #         if i_abs > j_abs:
# #             i_abs, j_abs = j_abs, i_abs
# #         dp = m.group(3)
# #         a, b = dp[0], dp[1]
# #         if a not in AA2I or b not in AA2I:
# #             continue
# #         try:
# #             iL = encoder.valid_positions.index(i_abs)
# #             jL = encoder.valid_positions.index(j_abs)
# #         except ValueError:
# #             continue
# #         edge_to_mat[(iL, jL)][AA2I[a], AA2I[b]] += np.float32(w)

# #     if edge_to_mat:
# #         edges   = np.array(sorted(edge_to_mat.keys()), dtype=np.int32)
# #         P_dense = np.stack([edge_to_mat[tuple(e)] for e in edges], axis=0)
# #     else:
# #         edges   = np.zeros((0, 2), dtype=np.int32)
# #         P_dense = np.zeros((0, 20, 20), dtype=np.float32)

# #     # ---- SAVE: include both intercepts (scorer should read 'intercept_rebased') ----
# #     np.savez(
# #         out_path,
# #         U=U,
# #         edges=edges,
# #         P_dense=P_dense,
# #         intercept_rebased=c0_rebased,   # used by score_seq()
# #         intercept_raw=c0_raw,           # matches trainer.best_model.intercept_
# #         alphabet=np.array(AA_ORDER, dtype="S1"),
# #     )
# #     return {
# #         "U": U.shape,
# #         "edges": edges.shape,
# #         "P_dense": P_dense.shape,
# #         "intercept_rebased": float(c0_rebased),
# #         "intercept_raw": float(c0_raw),
# #     }
