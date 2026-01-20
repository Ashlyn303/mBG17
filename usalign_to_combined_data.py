#%%
#!/usr/bin/env python3
"""
merge_structural_columns.py

Usage:
  python merge_structural_columns.py first.csv second.csv -o merged.csv

What it does:
- Matches first.csv['Model'] to second.csv['Name'].
- Copies columns ['pLDDT', 'sequence', 'secondary_structure'] from second.csv.
- Inserts those three columns as columns 2–4 of the first CSV (after its first column).
"""

import argparse
import sys
import pandas as pd

REQUIRED_FIRST = ["Model"]
REQUIRED_SECOND = ["Name", "pLDDT", "sequence", "secondary_structure"]

def die(msg: str, code: int = 1):
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)

def main():
    
    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/usalign_alignment_pLDDT_0_combined_data.csv"

    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/usalign_alignment_pLDDT_0_combined_data.csv"

    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/usalign_alignment_pLDDT_0_combined_data.csv"

    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/usalign_alignment_pLDDT_0_combined_data.csv"


    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/usalign_alignment_pLDDT_0_combined_data.csv"

    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/usalign_alignment_pLDDT_0_combined_data.csv"


    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_760/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_760/mBG17_BB10_finenet2_combined_data.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_760/usalign_alignment_pLDDT_0_combined_data_34580.csv"


    # first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_761-11020/usalign_alignment_pLDDT_0.csv"
    # second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_761-11020/dssp_761-11020.csv"
    # output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files_761-11020/usalign_alignment_pLDDT_0_combined_data.csv"

    first_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/usalign_alignment_pLDDT_0_16436.csv"
    second_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/mBG17_BBWT_combined_data_16436.csv"
    output_csv = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BBWT/all_files/usalign_alignment_pLDDT_0_16436_combined_data.csv"


    # Read CSVs as strings (to avoid unintended type casting), strip header whitespace
    try:
        df1 = pd.read_csv(first_csv, dtype=str)
        df2 = pd.read_csv(second_csv, dtype=str)
    except Exception as e:
        die(f"Failed to read CSVs: {e}")

    df1.columns = df1.columns.str.strip()
    df2.columns = df2.columns.str.strip()

    # Validate required columns
    missing_first = [c for c in REQUIRED_FIRST if c not in df1.columns]
    missing_second = [c for c in REQUIRED_SECOND if c not in df2.columns]
    if missing_first:
        die(f"First CSV is missing required column(s): {missing_first}")
    if missing_second:
        die(f"Second CSV is missing required column(s): {missing_second}")

    # Prepare second CSV: keep only the columns we need, drop duplicate Names (keep first)
    df2_use = df2[REQUIRED_SECOND].copy()

    # Dedupe by Name (keep first occurrence) and warn if duplicates existed
    dup_mask = df2_use["Name"].duplicated(keep="first")
    dup_count = dup_mask.sum()
    if dup_count > 0:
        dups = df2_use.loc[dup_mask, "Name"].unique()
        print(f"[WARN] Found {dup_count} duplicate row(s) in second CSV by 'Name'. "
              f"Keeping the first occurrence for {len(dups)} duplicated key(s).", file=sys.stderr)
        df2_use = df2_use.drop_duplicates(subset=["Name"], keep="first")

    # Merge left (keep all rows from first CSV)
    merged = df1.merge(df2_use, how="left", left_on="Model", right_on="Name")

    # Report unmatched keys
    unmatched = merged["pLDDT"].isna() & merged["sequence"].isna() & merged["secondary_structure"].isna()
    unmatched_count = int(unmatched.sum())
    if unmatched_count > 0:
        sample_unmatched = merged.loc[unmatched, "Model"].dropna().unique()[:10]
        print(f"[WARN] {unmatched_count} row(s) in first CSV had no match in second CSV "
              f"(Model -> Name). Example Model values with no match: {list(sample_unmatched)}",
              file=sys.stderr)

    # Build new column order: insert the three new columns right after the first original column
    original_cols = df1.columns.tolist()
    first_col = original_cols[0]

    # Ensure the new columns exist even when unmatched (pandas merge already did; just in case)
    for col in ["pLDDT", "sequence", "secondary_structure"]:
        if col not in merged.columns:
            merged[col] = pd.NA

    # Desired order: [first_col, pLDDT, sequence, secondary_structure, <rest of original df1 cols (excluding first_col)>, <any extra merge cols>]
    new_cols = [first_col, "pLDDT", "sequence", "secondary_structure"] + [c for c in original_cols if c != first_col]

    # There may be an extra 'Name' column from the merge; drop it from final output
    extra_cols = [c for c in merged.columns if c not in new_cols]
    extra_cols = [c for c in extra_cols if c != "Name"]  # keep 'Name' out of final output
    final_cols = new_cols + extra_cols  # keep any other original columns that weren't accounted for

    # If 'Name' snuck into final_cols, remove it
    final_cols = [c for c in final_cols if c != "Name"]

    merged = merged.reindex(columns=final_cols)

    # Write output
    try:
        merged.to_csv(output_csv, index=False)
    except Exception as e:
        die(f"Failed to write output CSV: {e}")

    print(f"[OK] Wrote merged CSV to: {output_csv}")

if __name__ == "__main__":
    main()
#%%