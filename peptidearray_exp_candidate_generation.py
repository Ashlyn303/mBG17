#%%
#!/usr/bin/env python3
"""
Peptide Array Candidate Generator
Generates a CSV file of peptide sequence candidates for peptide array experiments
with stratified sampling based on pLDDT and RMSD metrics.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import sys


class PeptideArrayGenerator:
    """Generate peptide array candidates with stratified sampling based on quality metrics."""
    
    # Control sequences
    WT_SEQUENCE = "DDFSKQLQQS"
    NEGATIVE_CONTROL = "AAAAAAAAAA"
    WT_NAME = "mBG17_WT_Epitope"
    NEG_CONTROL_NAME = "Negative_Control"
    
    def __init__(self, library_size: int):
        """
        Initialize the generator.
        
        Args:
            library_size: Total number of peptides in the final library (including controls)
        """
        self.library_size = library_size
        self.df_combined = None
        
    def load_csv_files(self, file_dict: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Load and combine multiple CSV files with source tags.
        
        Args:
            file_dict: Dictionary with source tags as keys and list of file paths as values
                      e.g., {'BB10': ['file1.csv', 'file2.csv'], 'BB10f': ['file3.csv']}
            
        Returns:
            Combined DataFrame with 'source_tag' column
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
    
    def categorize_peptides(self, 
                       high_plddt_min: float = 90,
                       high_rmsd_max: float = 1.0,
                       medium_plddt_min: float = 75,
                       medium_plddt_max: float = 90,
                       medium_rmsd_max: float = 1.0,
                       low_plddt_max: float = 60,
                       low_rmsd_max: float = 1.0,
                       use_rmsd_filter: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Categorize peptides into quality tiers based on pLDDT and RMSD.
        """
        df = self.df_combined.copy()

        if use_rmsd_filter:
            categories = {
                'high': df[(df['pLDDT'] >= high_plddt_min) & (df['RMSD'] < high_rmsd_max)],
                'medium': df[(df['pLDDT'] >= medium_plddt_min) & (df['pLDDT'] < medium_plddt_max) & (df['RMSD'] < medium_rmsd_max)],
                'low': df[(df['pLDDT'] <= low_plddt_max) & (df['RMSD'] < low_rmsd_max)]
            }
            print("\n=== Peptide Categories (RMSD filter ON) ===")
        else:
            categories = {
                'high': df[df['pLDDT'] >= high_plddt_min],
                'medium': df[(df['pLDDT'] >= medium_plddt_min) & (df['pLDDT'] < medium_plddt_max)],
                'low': df[df['pLDDT'] <= low_plddt_max]
            }
            print("\n=== Peptide Categories (RMSD filter OFF) ===")

        for cat, cat_df in categories.items():
            print(f"{cat.upper()}: {len(cat_df)} peptides")
            if len(cat_df) > 0:
                print(f"  pLDDT range: {cat_df['pLDDT'].min():.1f} - {cat_df['pLDDT'].max():.1f}")
                if use_rmsd_filter:
                    print(f"  RMSD range: {cat_df['RMSD'].min():.3f} - {cat_df['RMSD'].max():.3f}")

        return categories

    
    def sample_library(self, 
                    categories: Dict[str, pd.DataFrame],
                    high_pct: float = 0.50,
                    medium_pct: float = 0.30,
                    low_pct: float = 0.20) -> pd.DataFrame:
        """
        Sample peptides from each category based on specified percentages.
        If HIGH and/or MEDIUM can't meet targets, their shortfall is filled by LOW.
        If LOW also can't cover the total, we sample as many as available and warn.
        """
        # Reserve 2 spots for controls (WT + negative)
        available_spots = self.library_size - 2
        if available_spots <= 0:
            print("✗ Error: library_size must be at least 3 (to allow 2 controls + ≥1 design).")
            sys.exit(1)

        # Calculate requested samples per category
        n_high_req = int(round(available_spots * high_pct))
        n_medium_req = int(round(available_spots * medium_pct))
        # ensure total requested equals available_spots
        n_low_req = available_spots - n_high_req - n_medium_req

        print(f"\n=== Sampling Strategy ===")
        print(f"Total library size: {self.library_size}")
        print(f"Available for sampling (excluding 2 controls): {available_spots}")
        print(f"  High quality target:   {n_high_req} ({high_pct*100:.0f}%)")
        print(f"  Medium quality target: {n_medium_req} ({medium_pct*100:.0f}%)")
        print(f"  Low quality base:      {n_low_req} ({low_pct*100:.0f}%)")

        sampled = []

        # Helper to sample up to n from a category without replacement
        def _take(df_cat: pd.DataFrame, n: int, label: str) -> pd.DataFrame:
            if n <= 0 or len(df_cat) == 0:
                return df_cat.iloc[0:0]
            if len(df_cat) <= n:
                out = df_cat.copy()
            else:
                out = df_cat.sample(n=n, random_state=42)
            out = out.copy()
            out['category'] = label
            return out

        df_high = categories.get('high', pd.DataFrame())
        df_medium = categories.get('medium', pd.DataFrame())
        df_low = categories.get('low', pd.DataFrame())

        # First pass: try to meet HIGH and MEDIUM targets, and take LOW base
        n_high_take = min(len(df_high), n_high_req)
        n_med_take = min(len(df_medium), n_medium_req)
        n_low_take = min(len(df_low), n_low_req)

        take_high = _take(df_high, n_high_take, 'high')
        take_med  = _take(df_medium, n_med_take, 'medium')
        take_low  = _take(df_low, n_low_take, 'low')
        sampled.extend([take_high, take_med, take_low])

        # Compute remaining to reach available_spots
        already = len(take_high) + len(take_med) + len(take_low)
        remaining = available_spots - already

        # Shortfall from HIGH/MEDIUM goes to LOW (on top of LOW base)
        if remaining > 0:
            # Remove already taken LOW indices so we don't duplicate from LOW
            if len(take_low) > 0:
                low_remaining_pool = df_low.drop(take_low.index, errors='ignore')
            else:
                low_remaining_pool = df_low

            n_fill_from_low = min(len(low_remaining_pool), remaining)
            take_low_fill = _take(low_remaining_pool, n_fill_from_low, 'low')
            sampled.append(take_low_fill)
            already += len(take_low_fill)
            remaining = available_spots - already

        # If still not enough (LOW can't cover), warn and proceed with smaller library
        if remaining > 0:
            print(f"\n⚠ Warning: Not enough unique designs to reach requested size.")
            print(f"  Short by {remaining} after exhausting HIGH/MEDIUM/LOW pools.")

        # Combine all sampled
        df_sampled = pd.concat([s for s in sampled if len(s) > 0], ignore_index=True)

        # Sort by pLDDT (desc) and RMSD (asc) for organization if columns exist
        sort_cols = [c for c in ['pLDDT', 'RMSD'] if c in df_sampled.columns]
        if sort_cols:
            ascending = [False if c == 'pLDDT' else True for c in sort_cols]
            df_sampled = df_sampled.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)

        # Display category counts
        print("\n=== Actual Samples Taken ===")
        print(df_sampled['category'].value_counts().to_string())

        return df_sampled

    
    def add_controls(self, df_sampled: pd.DataFrame) -> pd.DataFrame:
        """
        Add control sequences (WT and negative control) to the library.
        
        Args:
            df_sampled: Sampled peptides DataFrame
            
        Returns:
            DataFrame with controls added
        """
        controls = pd.DataFrame([
            {
                'Name': self.WT_NAME,
                'sequence': self.WT_SEQUENCE,
                'pLDDT': 100.0,  # Assumed perfect for WT
                'RMSD': 0.0,
                'category': 'control_WT',
                'source_tag': 'control',
                'note': 'Wild-type epitope'
            },
            {
                'Name': self.NEG_CONTROL_NAME,
                'sequence': self.NEGATIVE_CONTROL,
                'pLDDT': np.nan,
                'RMSD': np.nan,
                'category': 'control_negative',
                'source_tag': 'control',
                'note': 'Poly-alanine negative control'
            }
        ])
        
        # Add note column to sampled df if not exists
        if 'note' not in df_sampled.columns:
            df_sampled['note'] = ''
        
        # Combine: controls at the top
        df_final = pd.concat([controls, df_sampled], ignore_index=True)
        
        return df_final
    
    def generate_library(self, 
                        file_dict: Dict[str, List[str]],
                        high_pct: float = 0.50,
                        medium_pct: float = 0.30,
                        low_pct: float = 0.20,
                        output_path: str = 'peptide_array_library.csv',
                        high_plddt_min: float = 90,
                        high_rmsd_max: float = 1.0,
                        medium_plddt_min: float = 75,
                        medium_plddt_max: float = 90,
                        medium_rmsd_max: float = 1.0,
                        low_plddt_max: float = 60,
                        low_rmsd_max: float = 1.0,
                        use_rmsd_filter: bool = True) -> pd.DataFrame:
        """
        Complete pipeline to generate peptide array library.
        
        Args:
            file_dict: Dictionary with source tags as keys and list of file paths as values
            high_pct: Percentage for high quality peptides
            medium_pct: Percentage for medium quality peptides
            low_pct: Percentage for low quality peptides
            output_path: Path for output CSV file
            high_plddt_min: Minimum pLDDT for high quality
            high_rmsd_max: Maximum RMSD for high quality
            medium_plddt_min: Minimum pLDDT for medium quality
            medium_plddt_max: Maximum pLDDT for medium quality
            medium_rmsd_max: Maximum RMSD for medium quality
            low_plddt_max: Maximum pLDDT for low quality
            low_rmsd_max: Maximum RMSD for low quality
            
        Returns:
            Final library DataFrame
        """
        print("=" * 60)
        print("PEPTIDE ARRAY LIBRARY GENERATOR")
        print("=" * 60)
        
        # Load data
        self.load_csv_files(file_dict)
        
        # Validate
        self.validate_data()
        
        # Categorize
        categories = self.categorize_peptides(
            high_plddt_min=high_plddt_min,
            high_rmsd_max=high_rmsd_max,
            medium_plddt_min=medium_plddt_min,
            medium_plddt_max=medium_plddt_max,
            medium_rmsd_max=medium_rmsd_max,
            low_plddt_max=low_plddt_max,
            low_rmsd_max=low_rmsd_max,
            use_rmsd_filter=use_rmsd_filter
        )
        
        # Sample
        df_sampled = self.sample_library(categories, high_pct, medium_pct, low_pct)
        
        # Add controls
        df_final = self.add_controls(df_sampled)
        
        # Add library position index
        df_final.insert(0, 'Library_Position', range(1, len(df_final) + 1))
        
        # Save to CSV
        df_final.to_csv(output_path, index=False)
        print(f"\n✓ Library saved to: {output_path}")
        print(f"  Total peptides: {len(df_final)}")
        
        # Summary statistics
        print("\n=== Final Library Summary ===")
        print(df_final['category'].value_counts().to_string())
        
        # Show source tag distribution
        if 'source_tag' in df_final.columns:
            print("\n=== Source Tag Distribution ===")
            print(df_final['source_tag'].value_counts().to_string())
        
        if len(df_final) > 0:
            non_control = df_final[~df_final['category'].str.contains('control')]
            if len(non_control) > 0:
                print(f"\nQuality metrics (excluding controls):")
                print(f"  pLDDT: {non_control['pLDDT'].mean():.1f} ± {non_control['pLDDT'].std():.1f}")
                print(f"  RMSD: {non_control['RMSD'].mean():.3f} ± {non_control['RMSD'].std():.3f}")
        
        return df_final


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
    
    # Library size (total number of peptides including controls)
    library_size = 5000
    
    # Output file name
    output_file = '/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/Final_peptidearray_candidates/peptide_array_library.csv'
    # Whether to apply RMSD-based filtering (True = apply, False = ignore RMSD)
    use_rmsd_filter = False

    # Percentage distribution (must sum to 1.0)
    high_quality_pct = 0.03    
    medium_quality_pct = 0.5  
    low_quality_pct = 0.47     
    
    # Quality metric thresholds for HIGH quality peptides
    high_plddt_min = 90      # Minimum pLDDT score
    high_rmsd_max = 7.0      # Maximum RMSD value
    
    # Quality metric thresholds for MEDIUM quality peptides
    medium_plddt_min = 75    # Minimum pLDDT score
    medium_plddt_max = 90    # Maximum pLDDT score
    medium_rmsd_max = 7.0    # Maximum RMSD value
    
    # Quality metric thresholds for LOW quality peptides
    low_plddt_max = 75       # Maximum pLDDT score
    low_rmsd_max = 10.0       # Maximum RMSD value
    
    # ========================================================================
    # END OF EDITABLE SETTINGS
    # ========================================================================
    
    # Validate percentages
    total_pct = high_quality_pct + medium_quality_pct + low_quality_pct
    if not (0.99 <= total_pct <= 1.01):  # Allow small floating point error
        print(f"✗ Error: Percentages must sum to 1.0 (got {total_pct})")
        sys.exit(1)
    
    # Generate library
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
        medium_rmsd_max=medium_rmsd_max,
        low_plddt_max=low_plddt_max,
        low_rmsd_max=low_rmsd_max,
        use_rmsd_filter=use_rmsd_filter
    )


if __name__ == '__main__':
    main()
#%%