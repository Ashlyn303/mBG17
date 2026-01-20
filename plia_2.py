#%%
#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
from collections import Counter

# =========================
# CONFIG
# =========================
IN_FOLDER = Path("/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/out.AF2_001_11020")
GLOB_PATTERN = "**/*_binding_interface.csv"

OUTDIR = Path("/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/figs_plia_multi_unified")
OUTDIR.mkdir(parents=True, exist_ok=True)

# Unified plotting style
sns.set_theme(style="white", context="talk")
CMAP = "rocket_r"         # dark = high, light = low
FIGSIZE = (12, 7)
LINEWIDTHS = 0.2
CBAR_LABEL_COUNTS = "# recorded contacts"
CBAR_LABEL_OCC = "# occurrences"
CBAR_LABEL_DIST = "distance (Å)"

# Optional fixed color range for distance maps (helps compare runs)
DIST_VMIN, DIST_VMAX = 2.0, 8.0   # set to None to auto-scale

# Amino acid order & mapping
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_1 = {
    'ALA':'A','VAL':'V','LEU':'L','ILE':'I','MET':'M','PHE':'F','TRP':'W','TYR':'Y',
    'SER':'S','THR':'T','ASN':'N','GLN':'Q','CYS':'C','LYS':'K','ARG':'R','HIS':'H',
    'ASP':'D','GLU':'E','GLY':'G','PRO':'P','SEC':'U','PYL':'O'
}

# =========================
# Helpers
# =========================
def extract_resnum(s: pd.Series) -> pd.Series:
    return s.str.extract(r'(\d+)').astype(float)[0]  # float for safe dropna

def extract_aa3(s: pd.Series) -> pd.Series:
    return s.str.extract(r'([A-Z]{3})(?!.*[A-Z]{3})')[0]

def aa3_to_aa1(aa3: pd.Series) -> pd.Series:
    return aa3.map(AA3_TO_1).fillna('X')

def plot_heatmap(df_matrix: pd.DataFrame, xlabel: str, ylabel: str, title: str,
                 cbar_label: str, outfile: Path, vmin=None, vmax=None):
    plt.figure(figsize=FIGSIZE)
    ax = sns.heatmap(
        df_matrix, cmap=CMAP, vmin=vmin, vmax=vmax,
        cbar_kws={"label": cbar_label}, linewidths=LINEWIDTHS
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=0)
    ax.tick_params(axis='y', rotation=0)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()

# =========================
# Load & combine
# =========================
files = sorted(IN_FOLDER.glob(GLOB_PATTERN))
if not files:
    raise SystemExit(f"No CSV files matched {GLOB_PATTERN} under {IN_FOLDER}")

dfs = []
distance_series_per_file = []  # for distance aggregation
for f in files:
    try:
        df = pd.read_csv(f)
        if not {"residue_1","residue_2"}.issubset(df.columns):
            continue

        df["resA_num"] = extract_resnum(df["residue_1"])
        df["resB_num"] = extract_resnum(df["residue_2"])
        df = df.dropna(subset=["resA_num","resB_num"]).copy()
        df["resA_num"] = df["resA_num"].astype(int)
        df["resB_num"] = df["resB_num"].astype(int)

        aa3 = extract_aa3(df["residue_2"])
        df["pep_AA"] = aa3_to_aa1(aa3)

        # Keep essentials for counts
        dfs.append(df[["resA_num","resB_num","pep_AA"]])

        # If distance exists, compute per-file MIN distance per (B,A)
        if "distance" in df.columns:
            s = (
                df.groupby(["resB_num","resA_num"])["distance"]
                  .min()                      # min within this file
            )
            s.name = f.name
            distance_series_per_file.append(s)

    except Exception as e:
        print(f"[WARN] Skipping {f.name}: {e}")

if not dfs:
    raise SystemExit("No valid interface rows found in any matched CSVs.")

all_df = pd.concat(dfs, ignore_index=True)
print(f"Loaded {len(all_df)} contacts from {len(files)} files.")

# =========================
# Aggregations (counts)
# =========================
# (1) Peptide position (rows) × Antibody position (cols)
counts_pos = (
    all_df.groupby(["resB_num","resA_num"])
          .size()
          .unstack(fill_value=0)
          .sort_index(axis=0)
          .sort_index(axis=1)
)

# (2) Peptide AA (rows = 20) × Antibody position (cols)
counts_aa = (
    all_df.groupby(["pep_AA","resA_num"])
          .size()
          .unstack(fill_value=0)
          .reindex(index=AA_ORDER, fill_value=0)
          .sort_index(axis=1)
)

# (3) Peptide position (rows) × AA (cols = 20) composition
pos_aa_counts = (
    all_df.groupby(["resB_num","pep_AA"])
          .size()
          .unstack(fill_value=0)
          .reindex(columns=AA_ORDER, fill_value=0)
          .sort_index(axis=0)
)

# =========================
# Aggregations (distance)
# =========================
has_distance = len(distance_series_per_file) > 0
if has_distance:
    # Stack per-file series into a table indexed by (resB,resA), columns=file
    dist_stack = pd.concat(distance_series_per_file, axis=1)  # NaNs where a pair missing in a file

    # Mean of per-file MIN distances (ignores NaN) – recommended aggregate
    mean_of_mins = dist_stack.mean(axis=1)
    dist_meanmin_mat = (
        mean_of_mins.unstack()
                    .sort_index(axis=0)
                    .sort_index(axis=1)
    )

    # Also compute a global MIN across all files (saved for reference)
    global_min = dist_stack.min(axis=1)
    dist_globalmin_mat = (
        global_min.unstack()
                  .sort_index(axis=0)
                  .sort_index(axis=1)
    )

    # Save CSVs
    dist_meanmin_mat.to_csv(OUTDIR / "distance_meanOfPerFileMins_pepPos_x_abPos.csv")
    dist_globalmin_mat.to_csv(OUTDIR / "distance_globalMin_pepPos_x_abPos.csv")

# =========================
# Save CSVs (counts)
# =========================
counts_pos.to_csv(OUTDIR / "contact_counts_pepPos_x_abPos.csv")
counts_aa.to_csv(OUTDIR / "contact_counts_pepAA_x_abPos.csv")
pos_aa_counts.to_csv(OUTDIR / "peptide_composition_pos_x_AA.csv")

# =========================
# Plots (peptide always on Y)
# =========================
# Counts: Peptide position × Antibody position
plot_heatmap(
    counts_pos,
    xlabel="Antibody residues (chain A) – positions",
    ylabel="Peptide residues (chain B) – positions",
    title="Peptide position × Antibody position contact counts (aggregated)",
    cbar_label=CBAR_LABEL_COUNTS,
    outfile=OUTDIR / "heatmap_pepPos_x_abPos_counts.png"
)

# Counts: Peptide AA (20) × Antibody position
plot_heatmap(
    counts_aa,
    xlabel="Antibody residues (chain A) – positions",
    ylabel="Peptide amino acid (chain B)",
    title="Peptide AA × Antibody position contact counts (all 20 AA types)",
    cbar_label=CBAR_LABEL_COUNTS,
    outfile=OUTDIR / "heatmap_pepAA_x_abPos_counts.png"
)

# Composition: Peptide position × AA
plot_heatmap(
    pos_aa_counts,
    xlabel="Peptide amino acid (chain B)",
    ylabel="Peptide position",
    title="Peptide AA composition across models",
    cbar_label=CBAR_LABEL_OCC,
    outfile=OUTDIR / "heatmap_pepPos_x_AA_composition.png"
)

# Distance: Peptide position × Antibody position (mean of per-file mins)
if has_distance:
    plot_heatmap(
        dist_meanmin_mat,
        xlabel="Antibody residues (chain A) – positions",
        ylabel="Peptide residues (chain B) – positions",
        title="Peptide × Antibody mean of per-file MIN distances",
        cbar_label=CBAR_LABEL_DIST,
        outfile=OUTDIR / "heatmap_pepPos_x_abPos_distance_meanOfMins.png",
        vmin=DIST_VMIN, vmax=DIST_VMAX
    )
else:
    print("[INFO] No 'distance' column found in any file — distance heatmap skipped.")

print("Done. Outputs written to:", OUTDIR)



#%%
#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path

# ==== CONFIG ====
CSV_PATH = Path("/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/out.AF2_001_11020/001_2174_BB10-2_49_1_R5I_T1A_relaxed_rank_001_alphafold2_multimer_v3_model_4_seed_000_binding_interface.csv")
OUTDIR = Path("/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/PLI_Analyzer/finenet2_11020/figs_plia_single")
OUTDIR.mkdir(exist_ok=True)
# ================

# ---- Load & parse ----
df = pd.read_csv(CSV_PATH)

# Extract residue indices (chain A and chain B)
df["resA_num"] = df["residue_1"].str.extract(r"(\d+)")
df["resB_num"] = df["residue_2"].str.extract(r"(\d+)")
df["resA_num"] = df["resA_num"].astype(int)
df["resB_num"] = df["resB_num"].astype(int)

print(f"Loaded {len(df)} residue–residue contacts")

# ---- 1. Distance histogram ----
plt.figure(figsize=(6,4))
sns.histplot(df["distance"], bins=np.arange(2.0,8.0,0.25), color="steelblue")
plt.xlabel("Inter-residue distance (Å)")
plt.ylabel("Contact count")
plt.title("Distribution of interface contact distances")
plt.tight_layout()
plt.savefig(OUTDIR/"hist_contact_distance.png", dpi=300)
plt.close()

# ---- 2. Per-residue contact counts ----
contacts_A = df.groupby("residue_1")["residue_2"].nunique()
contacts_B = df.groupby("residue_2")["residue_1"].nunique()

plt.figure(figsize=(8,3))
plt.bar(range(len(contacts_A)), contacts_A.values, color="#4C72B0")
plt.xlabel("Residue index (chain A)")
plt.ylabel("# peptide residues contacted")
plt.title("Chain A interface residues")
plt.tight_layout()
plt.savefig(OUTDIR/"bar_contacts_per_residue_A.png", dpi=300)
plt.close()

plt.figure(figsize=(5,3))
plt.bar(range(len(contacts_B)), contacts_B.values, color="#DD8452")
plt.xlabel("Residue index (chain B)")
plt.ylabel("# antibody residues contacted")
plt.title("Chain B (peptide) interface residues")
plt.tight_layout()
plt.savefig(OUTDIR/"bar_contacts_per_residue_B.png", dpi=300)
plt.close()

# ---- 3. Contact map (residue A × residue B) by min distance ----
pivot_min_dist = df.pivot_table(
    index="resA_num", columns="resB_num", values="distance", aggfunc="min"
)
plt.figure(figsize=(8,6))
sns.heatmap(pivot_min_dist, cmap="jet_r", cbar_kws={"label": "distance (Å)"}, linewidths=0.3)
plt.xlabel("Peptide residues (chain B)")
plt.ylabel("Antibody residues (chain A)")
plt.title("Interface contact map (A × B, min distance)")
plt.tight_layout()
plt.savefig(OUTDIR/"heatmap_contact_map_min_distance.png", dpi=300)
plt.close()

# ---- 3b. Chain A × Chain B CONTACT PRESENCE MAP (binary) ----
# 1 if any contact recorded between residue i (A) and j (B)
presence_df = (
    df.assign(contact=1)
      .pivot_table(index="resA_num", columns="resB_num", values="contact", aggfunc="max", fill_value=0)
      .sort_index(axis=0)
      .sort_index(axis=1)
)
plt.figure(figsize=(8,6))
sns.heatmap(presence_df, cmap="Greys", cbar=False, square=False, linewidths=0.2)
plt.xlabel("Peptide residues (chain B)")
plt.ylabel("Antibody residues (chain A)")
plt.title("Chain A × Chain B contact presence (1 = contact)")
plt.tight_layout()
plt.savefig(OUTDIR/"heatmap_contact_presence_AxB.png", dpi=300)
plt.close()

# ---- 3c. Chain A × Chain B CONTACT COUNT MAP (optional) ----
# If your CSV has multiple rows per residue pair (e.g., different interaction types),
# this shows how many contacts were recorded for each pair.
counts_df = (
    df.groupby(["resA_num", "resB_num"])
      .size()
      .unstack(fill_value=0)
      .sort_index(axis=0)
      .sort_index(axis=1)
)
plt.figure(figsize=(8,6))
sns.heatmap(counts_df, cmap="rocket_r", cbar_kws={"label": "# recorded contacts"}, linewidths=0.2)
plt.xlabel("Peptide residues (chain B)")
plt.ylabel("Antibody residues (chain A)")
plt.title("Chain A × Chain B contact counts")
plt.tight_layout()
plt.savefig(OUTDIR/"heatmap_contact_counts_AxB.png", dpi=300)
plt.close()

# ---- 4. Density summary ----
density = len(df) / (df["residue_1"].nunique() + df["residue_2"].nunique())
print(f"Contact density = {density:.2f} (#pairs / #unique residues)")

# %%
