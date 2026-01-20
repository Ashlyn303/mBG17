from Bio.PDB import PDBParser
from Bio.PDB.DSSP import DSSP
import re
from colorama import Fore
p = PDBParser(QUIET=True)

colorize = lambda s: re.sub(r'(H+|E+)', lambda m: (Fore.CYAN if m.group() == 'H'*len(m.group()) else Fore.YELLOW) + m.group() + Fore.RESET, s)

count_longest_dash_stretch = lambda s: max(len(stretch) for stretch in s.split('X') if stretch)

def get_seq_ss(pdbpath):
    """"Use the DSSP in Biopython to get the secondary structure string for a pdb file on disk"""
    structure = p.get_structure("tmpname", pdbpath)
    model = structure[0]
    dssp = DSSP(model,pdbpath)
    ss = ''.join([dssp[k][2] for k in dssp.keys()])
    seq = ''.join([dssp[k][1] for k in dssp.keys()])
    return seq, ss
