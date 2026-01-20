#%%
#!/usr/bin/env python3
"""
Complete CDR Analysis for scFv (handles both VH and VL)
"""

import os
import re
from collections import defaultdict

def extract_sequence_from_pdb(pdb_path):
    """Extract protein sequences from PDB file"""
    chains_data = defaultdict(lambda: {'residues': {}})
    
    with open(pdb_path, 'r') as f:
        for line in f:
            if line.startswith('ATOM') or line.startswith('HETATM'):
                try:
                    atom_name = line[12:16].strip()
                    res_name = line[17:20].strip()
                    chain_id = line[21:22].strip()
                    res_num = line[22:26].strip()
                    
                    if atom_name == 'CA':
                        aa_map = {
                            'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
                            'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
                            'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
                            'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
                        }
                        
                        if res_name in aa_map:
                            chains_data[chain_id]['residues'][res_num] = aa_map[res_name]
                except:
                    continue
    
    sequences = {}
    for chain_id, data in chains_data.items():
        if data['residues']:
            sorted_res = sorted(data['residues'].items(), 
                              key=lambda x: int(re.sub(r'[A-Z]', '', x[0])))
            sequences[chain_id] = ''.join([res[1] for res in sorted_res])
    
    return sequences


def analyze_single_domain(domain_seq, chain_type, scheme="kabat"):
    """Analyze a single domain and extract its CDRs"""
    from anarci import anarci
    
    results = anarci([("domain", domain_seq)], scheme=scheme, output=False)
    numbered_seq, alignment_details, hit_tables = results
    
    if numbered_seq[0] is None:
        return {}
    
    numbering = numbered_seq[0][0][0]
    
    # Define CDR ranges
    if scheme == "kabat":
        if chain_type == 'H':
            cdr_ranges = {
                'CDR-H1': (31, 35),
                'CDR-H2': (50, 65),
                'CDR-H3': (95, 102)
            }
        elif chain_type in ['K', 'L']:
            cdr_ranges = {
                'CDR-L1': (24, 34),
                'CDR-L2': (50, 56),
                'CDR-L3': (89, 97)
            }
        else:
            cdr_ranges = {}
    else:
        cdr_ranges = {}
    
    # Extract CDRs
    domain_cdrs = {}
    for cdr_name, (range_start, range_end) in cdr_ranges.items():
        cdr_sequence = []
        cdr_positions = []
        
        for item in numbering:
            if isinstance(item, tuple) and len(item) == 2:
                position_info, aa = item
                
                if isinstance(position_info, tuple) and len(position_info) == 2:
                    num, insertion = position_info
                    
                    if num is not None and range_start <= num <= range_end and aa != '-':
                        cdr_sequence.append(aa)
                        pos_str = f"{num}{insertion.strip()}" if insertion.strip() else str(num)
                        cdr_positions.append(pos_str)
        
        if cdr_sequence:
            domain_cdrs[cdr_name] = {
                'sequence': ''.join(cdr_sequence),
                'positions': cdr_positions,
                'length': len(cdr_sequence)
            }
    
    return domain_cdrs


def analyze_scfv_for_all_cdrs(sequence, scheme="kabat"):
    """Analyze scFv sequence and find ALL CDRs from both VH and VL"""
    from anarci import anarci
    
    # First, identify all domains
    results = anarci([("scfv", sequence)], scheme=scheme, output=False)
    numbered_seq, alignment_details, hit_tables = results
    
    if numbered_seq[0] is None:
        return None
    
    all_cdrs = {}
    
    # Process each domain separately
    for domain_info in alignment_details[0]:
        chain_type = domain_info['chain_type']
        species = domain_info.get('species', 'Unknown')
        domain_start = domain_info['query_start']  # 0-indexed
        domain_end = domain_info['query_end']      # 0-indexed
        
        print(f"\n{'='*80}")
        print(f"Found {chain_type} domain (residues {domain_start+1}-{domain_end+1}, {species})")
        print(f"{'='*80}")
        
        # Extract the domain sequence
        domain_seq = sequence[domain_start:domain_end+1]
        print(f"Domain sequence: {domain_seq[:60]}..." if len(domain_seq) > 60 else f"Domain sequence: {domain_seq}")
        
        # Analyze this domain separately
        domain_cdrs = analyze_single_domain(domain_seq, chain_type, scheme)
        
        # Print CDRs for this domain
        if domain_cdrs:
            print(f"\nCDRs found:")
            for cdr_name, cdr_data in domain_cdrs.items():
                print(f"\n  {cdr_name}:")
                print(f"    Sequence:  {cdr_data['sequence']}")
                print(f"    Positions: {', '.join(cdr_data['positions'])}")
                print(f"    Length:    {cdr_data['length']} residues")
            
            all_cdrs.update(domain_cdrs)
        else:
            print("\n  No CDRs found in this domain")
    
    return all_cdrs


def main():
    """Main analysis"""
    # file_path = "/Users/szu-hsuan/Dropbox/CSU/TagTeam/mBG17/mBG17_BB10/mBG17_BB10-1/mBG17_scFv_A10_AF2_001.pdb"
    file_path = "/Users/szu-hsuan/Dropbox/CSU/Dissertations/Prelim/Chapter_2/anti-HIV_pdbs/9N97.pdb"
    
    print("="*80)
    print("scFv CDR ANALYSIS")
    print(f"File: {file_path}")
    print("="*80)
    
    # Extract sequence
    sequences = extract_sequence_from_pdb(file_path)
    
    for chain_id, seq in sequences.items():
        if len(seq) < 20:  # Skip short chains
            continue
            
        print(f"\n{'='*80}")
        print(f"CHAIN {chain_id}")
        print(f"{'='*80}")
        print(f"Length: {len(seq)} residues")
        print(f"Sequence: {seq[:80]}..." if len(seq) > 80 else f"Sequence: {seq}")
        
        # Analyze for all CDRs
        cdrs = analyze_scfv_for_all_cdrs(seq, scheme="kabat")
        
        if cdrs:
            print(f"\n{'='*80}")
            print(f"SUMMARY - ALL 6 CDRs FOUND:")
            print(f"{'='*80}")
            for cdr_name in ['CDR-H1', 'CDR-H2', 'CDR-H3', 'CDR-L1', 'CDR-L2', 'CDR-L3']:
                if cdr_name in cdrs:
                    print(f"{cdr_name}: {cdrs[cdr_name]['sequence']}")
                else:
                    print(f"{cdr_name}: NOT FOUND")
        else:
            print("\n✗ No CDRs identified")
    
    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()
#%%