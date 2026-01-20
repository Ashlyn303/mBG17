#%%
#!/usr/bin/env python3
"""
Peptide Array Candidate Generator
Generates a CSV file of peptide sequence candidates for peptide array experiments
with stratified sampling based on pLDDT tiers.

Design logic (Ashlyn 5000 design version):
- Tier 1: ALL pLDDT >= 90
- Tier 2: ALL 75 <= pLDDT < 90
- Tier 3: Remaining sequences, stratified by pLDDT:
    65-75, 55-65, 45-55, 35-45, <35
- Controls (~200–250) built programmatically (WT, mutants, randoms, etc.).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import sys
import random  # NEW


class PeptideArrayGenerator:
    """Generate peptide array candidates with stratified sampling based on quality metrics."""
    
    # Control sequences
    WT_SEQUENCE = "DDFSKQLQQS"
    WT_NAME = "mBG17_WT_Epitope"
    
    # Some canonical AA list for random/control generation
    AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
    
    def __init__(self, library_size: int):
        """
        Initialize the generator.
        
        Args:
            library_size: Number of unique designs to sample (excluding controls)
        """
        self.library_size = library_size
        self.df_combined = None
        
    def load_csv_files(self, file_dict: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Load and combine multiple CSV files with source tags.
        """
        dfs = []
        for source_tag, file_paths in file_dict.items():
            for path in file_paths:
                try:
                    df = pd.read_csv(path)
                    df['source_tag'] = source_tag  # Add source tag column
                    print(f"✓ Loaded {path}: {len(df)} entries [{source_tag}]")
                    dfs.append(df)
                except Exception as e:
                    print(f"✗ Error loading {path}: {e}")
                    sys.exit(1)
        
        self.df_combined = pd.concat(dfs, ignore_index=True)

        # --- Keep only unique peptide designs (case-insensitive on sequence) ---
        if 'sequence' not in self.df_combined.columns:
            print("✗ Error: 'sequence' column not found for deduplication.")
            sys.exit(1)

        before = len(self.df_combined)
        # normalize sequences to uppercase for consistency
        self.df_combined['sequence'] = self.df_combined['sequence'].astype(str).str.upper()
        self.df_combined = self.df_combined.drop_duplicates(subset=['sequence']).reset_index(drop=True)
        after = len(self.df_combined)
        print(f"\n→ Removed {before - after} duplicate designs, kept {after} unique sequences.")

        print(f"\n→ Total entries loaded: {len(self.df_combined)}")
        print(f"   Source tags: {', '.join(self.df_combined['source_tag'].unique())}")
        return self.df_combined

    
    def validate_data(self) -> None:
        """Validate that required columns exist."""
        required_cols = ['Name', 'sequence', 'pLDDT', 'RMSD']
        missing = [col for col in required_cols if col not in self.df_combined.columns]
        
        if missing:
            print(f"✗ Missing required columns: {missing}")
            print(f"  Available columns: {list(self.df_combined.columns)}")
            sys.exit(1)
        
        # Check for missing values
        missing_vals = self.df_combined[required_cols].isnull().sum()
        if missing_vals.any():
            print("\n⚠ Warning: Missing values detected:")
            print(missing_vals[missing_vals > 0])
    
    # CHANGED: new categorization with explicit Tier 1, Tier 2, and Tier 3 bins
    def categorize_peptides(self, 
                            high_plddt_min: float = 90,
                            high_rmsd_max: float = 7.0,
                            medium_plddt_min: float = 75,
                            medium_plddt_max: float = 90,
                            medium_rmsd_max: float = 7.0,
                            low_rmsd_max: float = 10.0,
                            use_rmsd_filter: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Categorize peptides into:
          - Tier 1: pLDDT >= high_plddt_min
          - Tier 2: medium_plddt_min <= pLDDT < medium_plddt_max
          - Tier 3: lower pLDDT bins:
                low_65_75 : 65 <= pLDDT < 75
                low_55_65 : 55 <= pLDDT < 65
                low_45_55 : 45 <= pLDDT < 55
                low_35_45 : 35 <= pLDDT < 45
                low_lt35  : pLDDT < 35
        Optionally apply RMSD filters.
        """
        df = self.df_combined.copy()
        
        if use_rmsd_filter:
            df = df[df['RMSD'] < low_rmsd_max].copy()
            print(f"\nRMSD filter ON: keeping designs with RMSD < {low_rmsd_max}")
        
        # Tier 1 (High)
        mask_high = df['pLDDT'] >= high_plddt_min
        df_high = df[mask_high].copy()
        
        # Tier 2 (Medium)
        mask_med = (df['pLDDT'] >= medium_plddt_min) & (df['pLDDT'] < medium_plddt_max)
        df_med = df[mask_med].copy()
        
        # Remaining pool for Tier 3
        remaining = df[~(mask_high | mask_med)].copy()
        
        # Tier 3 bins
        bins = {
            'low_65_75': (65, 75),
            'low_55_65': (55, 65),
            'low_45_55': (45, 55),
            'low_35_45': (35, 45),
            'low_lt35':  (None, 35)
        }
        
        categories = {
            'tier1_high': df_high,
            'tier2_medium': df_med
        }
        
        print("\n=== Peptide Categories (Tier scheme) ===")
        print(f"TIER 1 (pLDDT ≥ {high_plddt_min}): {len(df_high)}")
        if len(df_high) > 0:
            print(f"  pLDDT range: {df_high['pLDDT'].min():.1f} - {df_high['pLDDT'].max():.1f}")
        
        print(f"\nTIER 2 ({medium_plddt_min} ≤ pLDDT < {medium_plddt_max}): {len(df_med)}")
        if len(df_med) > 0:
            print(f"  pLDDT range: {df_med['pLDDT'].min():.1f} - {df_med['pLDDT'].max():.1f}")
        
        print("\nTIER 3 bins from remaining designs:")
        for label, (lo, hi) in bins.items():
            if lo is None:
                bin_df = remaining[remaining['pLDDT'] < hi]
                desc = f"pLDDT < {hi}"
            elif hi is None:
                bin_df = remaining[remaining['pLDDT'] >= lo]
                desc = f"pLDDT ≥ {lo}"
            else:
                bin_df = remaining[(remaining['pLDDT'] >= lo) & (remaining['pLDDT'] < hi)]
                desc = f"{lo} ≤ pLDDT < {hi}"
            
            categories[label] = bin_df
            print(f"  {label}: {len(bin_df)} designs ({desc})")
            if len(bin_df) > 0:
                print(f"     pLDDT range: {bin_df['pLDDT'].min():.1f} - {bin_df['pLDDT'].max():.1f}")
        
        return categories

    def build_controls(self,
                       n_wt_reps: int = 3,
                       n_scrambles_reps: int = 1,
                       include_single_mutants: bool = True,
                       n_scrambles: int = 5,
                       n_random_neg: int = 50,
                       existing_sequences=None) -> pd.DataFrame:
        """
        Build the control set:
          - WT epitope replicates
          - Single-point mutants of WT (optional, 19 x 10 = 190)
          - Poly-G, Poly-A, Poly-D, Poly-K
          - Scrambled WT sequences
          - Random negative 10-mers

        Ensures:
          - No duplicate sequences within controls
          - Random negatives and scrambles do NOT overlap with any existing_sequences
            (e.g. your design library) or with each other.
        """
        if existing_sequences is None:
            existing_sequences = set()
        else:
            existing_sequences = set(str(s) for s in existing_sequences)

        controls = []
        used_seqs = set(existing_sequences)  # track everything we must avoid

        def _add_control(name, seq, category, note, plddt=np.nan, rmsd=np.nan, source_tag='control'):
            """Helper to add a control and track its sequence."""
            nonlocal controls, used_seqs
            controls.append({
                'Name': name,
                'sequence': seq,
                'pLDDT': plddt,
                'RMSD': rmsd,
                'category': category,
                'source_tag': source_tag,
                'note': note
            })
            used_seqs.add(seq)

        # WT replicates (these may overlap with designs if WT appears there,
        # but we *want* the WT controls, so we don't filter them out)
        for i in range(n_wt_reps):
            _add_control(
                name=f"{self.WT_NAME}_rep{i+1}",
                seq=self.WT_SEQUENCE,
                category='control_WT_rep',
                note='Wild-type epitope replicate',
                plddt=np.nan,
                rmsd=np.nan
            )

        # Single point mutants of WT (19 x 10 = 190)
        if include_single_mutants:
            print("\nBuilding single-point WT mutants (190 controls)...")
            for pos in range(len(self.WT_SEQUENCE)):
                wt_aa = self.WT_SEQUENCE[pos]
                for aa in self.AA_LIST:
                    if aa == wt_aa:
                        continue
                    mut_seq = (self.WT_SEQUENCE[:pos] + aa +
                               self.WT_SEQUENCE[pos+1:])
                    # If a mutant accidentally matches an existing design, skip it
                    if mut_seq in used_seqs:
                        continue
                    _add_control(
                        name=f"{self.WT_NAME}_pos{pos+1}{wt_aa}->{aa}",
                        seq=mut_seq,
                        category='control_WT_single_mut',
                        note='Single-point WT mutant'
                    )

        # Simple poly-X negatives (we keep them even if they overlap with designs,
        # because they are "named" controls you explicitly want)
        poly_controls = {
            'PolyGly': 'GGGGGGGGGG',
            'PolyAla': 'AAAAAAAAAA',
            'PolyGlu': 'EEEEEEEEEE',
            'PolyAsp': 'DDDDDDDDDD',
            'PolyLys': 'KKKKKKKKKK'
        }
        for name, seq in poly_controls.items():
            for i in range(n_wt_reps):
                _add_control(
                    name=f"{name}_rep{i+1}",
                    seq=seq,
                    category='control_poly',
                    note='Poly-X negative control'
                )

        # Scrambled WT (x n_scrambles), guaranteed unique vs designs + other controls
        seen_scrambles = set()
        wt_chars = list(self.WT_SEQUENCE)
        for i in range(n_scrambles):
            for attempt in range(10000):
                chars = wt_chars.copy()
                random.shuffle(chars)
                scr_seq = ''.join(chars)
                if scr_seq == self.WT_SEQUENCE:
                    continue
                if scr_seq in seen_scrambles:
                    continue
                if scr_seq in used_seqs:
                    continue
                seen_scrambles.add(scr_seq)
                for rep in range(n_scrambles_reps):
                    _add_control(
                        name=f"WT_scramble_{i+1}_rep{rep+1}",
                        seq=scr_seq,
                        category='control_scramble',
                        note='Scrambled WT sequence'
                    )
                break
            else:
                print(f"⚠ Warning: could not find a new unique scramble for WT (index {i+1}).")
                break

        # Random negative 10-mers, guaranteed unique vs designs + all controls
        np.random.seed(0)
        generated = 0
        max_attempts = 100000
        attempts = 0
        while generated < n_random_neg and attempts < max_attempts:
            attempts += 1
            seq = ''.join(np.random.choice(self.AA_LIST, size=10))
            if seq in used_seqs:
                continue
            _add_control(
                name=f"RandomNeg_{generated+1}",
                seq=seq,
                category='control_random_negative',
                note='Random 10-mer negative control'
            )
            generated += 1

        if generated < n_random_neg:
            print(f"⚠ Warning: only generated {generated} / {n_random_neg} unique random negatives "
                  f"before hitting attempt limit.")

        df_controls = pd.DataFrame(controls)
        print(f"\n=== Controls Built ===")
        print(f"Total controls: {len(df_controls)}")
        print(df_controls['category'].value_counts().to_string())
        return df_controls


    def sample_library(self,
                       categories: Dict[str, pd.DataFrame],
                       n_controls: int,
                       tier3_ratios: Dict[str, float] = None) -> pd.DataFrame:
        """
        Sample peptides for the design library given:
          - categories from categorize_peptides
          - exact number of control spots (n_controls)
          - target ratios for Tier 3 bins
        
        Strategy:
          - Include ALL Tier 1 and Tier 2 designs.
          - Compute remaining slots (library_size - n_controls - Tier1 - Tier2).
          - Distribute remaining slots across Tier 3 bins according to ratios.
          - Sample without replacement within each bin.
        """
        # default Tier 3 ratios from your design:
        # 800, 600, 500, 300, 200 (total 2400)
        if tier3_ratios is None:
            tier3_ratios = {
                'low_65_75': 800 / 2400,
                'low_55_65': 600 / 2400,
                'low_45_55': 500 / 2400,
                'low_35_45': 300 / 2400,
                'low_lt35':  200 / 2400
            }
        
        # Helper for sampling
        def _sample(df_cat: pd.DataFrame, n: int, label: str) -> pd.DataFrame:
            if len(df_cat) == 0 or n <= 0:
                return df_cat.iloc[0:0].copy()
            if len(df_cat) <= n:
                out = df_cat.copy()
            else:
                out = df_cat.sample(n=n, random_state=42)
            out = out.copy()
            out['category'] = label
            return out

        # Helper to assign Tier 3 bin label based on pLDDT
        def _tier3_label_from_plddt(plddt: float) -> str:
            if 65 <= plddt < 75:
                return "tier3_low_65_75"
            elif 55 <= plddt < 65:
                return "tier3_low_55_65"
            elif 45 <= plddt < 55:
                return "tier3_low_45_55"
            elif 35 <= plddt < 45:
                return "tier3_low_35_45"
            else:
                return "tier3_low_lt35"
        
        df_high = categories.get('tier1_high', pd.DataFrame()).copy()
        df_med  = categories.get('tier2_medium', pd.DataFrame()).copy()
        
        # Label Tier 1 and Tier 2
        if len(df_high) > 0:
            df_high = df_high.copy()
            df_high['category'] = 'tier1_high'
        if len(df_med) > 0:
            df_med = df_med.copy()
            df_med['category'] = 'tier2_medium'
        
        n_high = len(df_high)
        n_med  = len(df_med)
        
        design_slots = self.library_size
        
        print(f"\n=== Design Slot Accounting ===")
        print(f"Target design spots: {self.library_size}")
        print(f"Control spots:       {n_controls}")
        print(f"Total final library: {self.library_size + n_controls}")
        print(f" Tier 1 (high): {n_high}")
        print(f" Tier 2 (med):  {n_med}")
        
        if n_high + n_med > design_slots:
            print("⚠ Warning: Tier 1 + Tier 2 already exceed available design slots.")
            print("  All Tier 1 and Tier 2 will be kept.")
            tier3_target = 0
        else:
            tier3_target = design_slots - (n_high + n_med)
        
        print(f" Tier 3 target total: {tier3_target}")
        
        # Tier 3 sampling
        samples = [df_high, df_med]
        
        tier3_labels_order = ['low_65_75', 'low_55_65', 'low_45_55', 'low_35_45', 'low_lt35']
        requested_per_bin = {}
        cum = 0
        for i, lbl in enumerate(tier3_labels_order):
            frac = tier3_ratios.get(lbl, 0.0)
            if i < len(tier3_labels_order) - 1:
                n_req = int(round(tier3_target * frac))
                requested_per_bin[lbl] = n_req
                cum += n_req
            else:
                # Last bin gets the remainder so sum == tier3_target
                requested_per_bin[lbl] = max(tier3_target - cum, 0)
        
        print("\nTier 3 requested per bin (before availability check):")
        for lbl in tier3_labels_order:
            print(f"  {lbl}: {requested_per_bin[lbl]}")
        
        # First pass: sample up to requested count in each bin
        taken_per_bin = {}
        for lbl in tier3_labels_order:
            df_bin = categories.get(lbl, pd.DataFrame()).copy()
            n_req = requested_per_bin[lbl]
            taken = _sample(df_bin, n_req, f"tier3_{lbl}")
            samples.append(taken)
            taken_per_bin[lbl] = len(taken)
        
        total_taken = n_high + n_med + sum(taken_per_bin.values())
        print(f"\nTier 3 actually taken in first pass: {sum(taken_per_bin.values())}")
        print(f"Total designs after first pass: {total_taken} (target {design_slots})")
        
        # If we are short (not enough designs in some bins), try to fill from leftover Tier 3 pool
        if total_taken < design_slots:
            remaining_needed = design_slots - total_taken
            print(f"\nFilling shortfall of {remaining_needed} from remaining Tier 3 pool...")
            
            # pool of all Tier 3 designs not yet chosen
            all_t3 = pd.concat(
                [categories.get(lbl, pd.DataFrame()).copy() for lbl in tier3_labels_order],
                ignore_index=True
            )
            # remove already-selected designs by sequence to avoid duplicates
            already_seq = set(
                pd.concat([s for s in samples if len(s) > 0], ignore_index=True)['sequence'].tolist()
            )
            all_t3 = all_t3[~all_t3['sequence'].isin(already_seq)]
            
            if len(all_t3) > 0 and remaining_needed > 0:
                if len(all_t3) <= remaining_needed:
                    fill_pool = all_t3
                else:
                    fill_pool = all_t3.sample(n=remaining_needed, random_state=42)
                
                # Assign each fill design to its appropriate Tier 3 bin by pLDDT
                fill_rows = []
                for _, row in fill_pool.iterrows():
                    cat_label = _tier3_label_from_plddt(row['pLDDT'])
                    r = row.copy()
                    r['category'] = cat_label
                    fill_rows.append(r)
                
                if fill_rows:
                    fill_df = pd.DataFrame(fill_rows)
                    samples.append(fill_df)
                    print(f"  Filled additional {len(fill_df)} Tier 3 designs.")
                else:
                    print("  No additional Tier 3 designs available for fill.")
            else:
                print("  No remaining Tier 3 designs available for fill.")
        
        df_sampled = pd.concat([s for s in samples if len(s) > 0], ignore_index=True)
        
        # Sort for nicer organization
        sort_cols = [c for c in ['category', 'pLDDT', 'RMSD'] if c in df_sampled.columns]
        ascending = [True, False, True][:len(sort_cols)]
        if sort_cols:
            df_sampled = df_sampled.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
        
        print("\n=== Actual Samples Taken (by category) ===")
        print(df_sampled['category'].value_counts().to_string())
        
        return df_sampled


    
    def generate_library(self, 
                         file_dict: Dict[str, List[str]],
                         high_pct: float = 0.50,
                         medium_pct: float = 0.30,
                         low_pct: float = 0.20,
                         output_path: str = 'peptide_array_library.csv',
                         high_plddt_min: float = 90,
                         high_rmsd_max: float = 7.0,
                         medium_plddt_min: float = 75,
                         medium_plddt_max: float = 90,
                         medium_rmsd_max: float = 7.0,
                         low_plddt_max: float = 75,
                         low_rmsd_max: float = 10.0,
                         use_rmsd_filter: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Complete pipeline to generate peptide array library.
        Saves two CSVs: one for experimental designs and one for controls.
        """
        print("=" * 60)
        print("PEPTIDE ARRAY LIBRARY GENERATOR (Separated Output)")
        print("=" * 60)
        
        self.load_csv_files(file_dict)
        self.validate_data()
        
        existing_sequences = set(self.df_combined['sequence'].astype(str).tolist())

        # 1. Build Controls
        controls_df = self.build_controls(
            n_wt_reps=3,
            n_scrambles_reps=1,
            include_single_mutants=True,
            n_scrambles=5,
            n_random_neg=100,
            existing_sequences=existing_sequences
        )
        n_controls = len(controls_df)
        
        # 2. Categorize and Sample Designs
        categories = self.categorize_peptides(
            high_plddt_min=high_plddt_min,
            medium_plddt_min=medium_plddt_min,
            medium_plddt_max=medium_plddt_max,
            low_rmsd_max=low_rmsd_max,
            use_rmsd_filter=use_rmsd_filter
        )
        
        df_designs = self.sample_library(
            categories=categories,
            n_controls=n_controls
        )
        
        self.report_tier_statistics(categories, df_designs)

        # 3. Prepare File Paths
        out_path_obj = Path(output_path)
        design_out = out_path_obj.parent / f"{out_path_obj.stem}_designs.csv"
        control_out = out_path_obj.parent / f"{out_path_obj.stem}_controls.csv"

        # 4. Save Controls CSV
        controls_df.insert(0, 'Library_Position', range(1, len(controls_df) + 1))
        controls_df.to_csv(control_out, index=False)
        
        # 5. Save Designs CSV
        df_designs.insert(0, 'Library_Position', range(1, len(df_designs) + 1))
        df_designs.to_csv(design_out, index=False)

        print(f"\n✓ Controls saved to: {control_out}")
        print(f"✓ Designs saved to: {design_out}")
        
        return df_designs, controls_df
    
    def _compute_variety_stats(self, df: pd.DataFrame, label: str) -> None:
        """
        Print simple variety stats for a set of picked designs:
          - number of unique sequences
          - source_tag diversity
          - mean per-position AA entropy (0 = all same AA, ~4.32 max for 20 AA)
        """
        if df is None or df.empty:
            print(f"  [Variety] {label}: no sequences selected.")
            return

        seqs = df['sequence'].astype(str).tolist()
        if not seqs:
            print(f"  [Variety] {label}: no sequences selected.")
            return

        lengths = {len(s) for s in seqs}
        L = min(lengths)  # in case some sequences are shorter/longer
        trimmed = [s[:L] for s in seqs]

        entropies = []
        for pos in range(L):
            column = [s[pos] for s in trimmed]
            total = len(column)
            counts = {}
            for aa in column:
                counts[aa] = counts.get(aa, 0) + 1
            probs = np.array(list(counts.values()), dtype=float) / total
            H = -np.sum(probs * np.log2(probs))  # Shannon entropy in bits
            entropies.append(H)

        mean_H = float(np.mean(entropies))

        print(f"  [Variety] {label}:")
        print(f"    unique sequences: {df['sequence'].nunique()}")

        if 'source_tag' in df.columns:
            st_counts = df['source_tag'].value_counts()
            st_summary = ", ".join([f"{k}:{v}" for k, v in st_counts.items()])
            print(f"    source_tags: {len(st_counts)} ({st_summary})")

        print(f"    mean per-position AA entropy: {mean_H:.2f} bits "
              f"(max ~4.32 for 20 AA)")

    def report_tier_statistics(self,
                               categories: Dict[str, pd.DataFrame],
                               df_sampled: pd.DataFrame) -> None:
        """
        Print, for each tier/bin:
          - picked count vs total designs in that tier
          - simple variety stats
        """
        print("\n=== Tier Sampling Summary ===")

        # Tier 1 and Tier 2
        for key, pretty in [
            ('tier1_high',   'Tier 1 (pLDDT ≥ 90)'),
            ('tier2_medium', 'Tier 2 (75–90)')
        ]:
            total = len(categories.get(key, pd.DataFrame()))
            picked_df = df_sampled[df_sampled['category'] == key]
            picked = len(picked_df)
            frac = (picked / total * 100) if total > 0 else 0.0
            print(f"{pretty}: picked {picked} / {total} designs ({frac:.1f}%)")
            self._compute_variety_stats(picked_df, pretty)

        # Tier 3 bins
        tier3_bins = ['low_65_75', 'low_55_65', 'low_45_55', 'low_35_45', 'low_lt35']
        for b in tier3_bins:
            total = len(categories.get(b, pd.DataFrame()))
            picked_df = df_sampled[df_sampled['category'] == f"tier3_{b}"]
            picked = len(picked_df)
            frac = (picked / total * 100) if total > 0 else 0.0
            label = f"Tier 3 ({b})"
            print(f"{label}: picked {picked} / {total} designs ({frac:.1f}%)")
            self._compute_variety_stats(picked_df, label)

        # Overall Tier 3
        t3_df = df_sampled[df_sampled['category'].str.startswith('tier3_')]
        print(f"\nTier 3 overall: picked {len(t3_df)} designs")
        self._compute_variety_stats(t3_df, "Tier 3 (overall)")



def main():
    """Main function with editable configuration."""
    
    # ========================================================================
    # EDIT THESE SETTINGS
    # ========================================================================
    
    # Input CSV files organized by source tag
    input_files = {
        'BB10-1': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/all_files/mBG17_BB10-1_combined_data.csv"
        ],
        'BB10-2': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-2/all_files/mBG17_BB10-2_combined_data.csv"
        ],
        'BB10-3': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-3/all_files/mBG17_BB10-3_combined_data.csv"
        ],
        'BB10-4': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-4/all_files/mBG17_BB10-4_combined_data.csv"
        ],
        'BB10-5': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-5/all_files/mBG17_BB10-5_combined_data.csv"
        ],
        'BB10f': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet/all_files/mBG17_BB10_finenet_combined_data.csv"
        ],
        'BB10f2': [
            "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10_FineNet2/all_files/mBG17_BB10_finenet2_combined_data.csv"
        ]
    }
    
    # Library size (number of experimental designs excluding controls)
    library_size = 5000
    
    # Output file name
    output_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Final_peptidearray_candidates/peptide_array_library.csv'
    
    # Whether to apply RMSD-based filtering (True = apply, False = ignore RMSD)
    use_rmsd_filter = False

    # Percentages kept for compatibility but unused in new strategy
    high_quality_pct = 0.03    
    medium_quality_pct = 0.5  
    low_quality_pct = 0.47     
    
    # Quality metric thresholds for Tiers
    high_plddt_min = 90      # Tier 1
    high_rmsd_max = 7.0      # (used only if use_rmsd_filter=True)
    
    medium_plddt_min = 75    # Tier 2 lower bound
    medium_plddt_max = 90    # Tier 2 upper bound
    
    low_plddt_max = 75       # Not used in new tiering; kept for signature compat
    low_rmsd_max = 10.0      # RMSD threshold for Tier 3 if filter is on
    
    # ========================================================================
    # END OF EDITABLE SETTINGS
    # ========================================================================
    
    generator = PeptideArrayGenerator(library_size=library_size)
    generator.generate_library(
        file_dict=input_files,
        high_pct=high_quality_pct,
        medium_pct=medium_quality_pct,
        low_pct=low_quality_pct,
        output_path=output_file,
        high_plddt_min=high_plddt_min,
        high_rmsd_max=high_rmsd_max,
        medium_plddt_min=medium_plddt_min,
        medium_plddt_max=medium_plddt_max,
        medium_rmsd_max=high_rmsd_max,  # same RMSD cut if used
        low_plddt_max=low_plddt_max,
        low_rmsd_max=low_rmsd_max,
        use_rmsd_filter=use_rmsd_filter
    )


if __name__ == '__main__':
    main()
#%%
