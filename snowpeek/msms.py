import subprocess
from snowpeek.pdbtools import PDB
import os
from numpy import pi, array
import tempfile
from functools import reduce
from colorama import Fore

## NOTE: you may also need to edit pdb_to_xyzr to provide the absolute pathway to the atmtypenumbers file
## e.g.  change "./atmtypenumbers" to "/Users/csnow/code/msms/atmtypenumbers"
#msms_dir = '/Users/csnow/code/msms_x86_64Darwin_2.6.1'
#msms_dir = '/home/csnow/code/msms'
#msms_dir = '/storage/cbe570/code/msms'
msms_dir = '/Users/szu-hsuan/code/msms_x86_64Darwin_2.6.1'
pdb2xyzr_exe = f'{msms_dir}/pdb_to_xyzr'
assert os.path.isfile(pdb2xyzr_exe), 'Edit msms.py to provide a valid path to the pdb_to_xyzr executable'
msms_exe = f'{msms_dir}/msms.x86_64Darwin.2.6.1'
#msms_exe = f'{msms_dir}/msms.x86_64Linux2.2.6.1'
assert os.path.isfile(msms_exe), 'Edit msms.py to provide a valid path to the MSMS executable'

cmd1 = '%s %s.pdb > %s.xyzr'
cmd2 = '%s -if %s.xyzr -af %s' 
cmd3 = '%s -if %s.xyzr -of %s' 
aalist = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THI', 'THR', 'TRP', 'TYR', 'VAL']

def run_msms_for_PDB(P, tmpname='tmpsasa', verbose=False):
    """A wrapper to run the external MSMS program"""
    P.WritePDB(tmpname+'.pdb')
    command1 = cmd1 % (pdb2xyzr_exe,tmpname,tmpname)
    if verbose: print(command1)
    proc = subprocess.Popen(command1,shell=True,stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    proc.communicate()
    assert os.path.isfile(tmpname + '.xyzr'), Fore.YELLOW + command1 + Fore.RESET + ' seems to have failed'

    command2 = cmd2 % (msms_exe,tmpname,tmpname)
    if verbose: print(command2)
    proc = subprocess.Popen(command2,shell=True,stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    proc.communicate()
    assert os.path.isfile(tmpname + '.area'), Fore.YELLOW + command2 + Fore.RESET + ' seems to have failed'

def cleanup_msms_output(tmpname='tmpsasa'):
    """Remove temporary .pdb, .area, and .xyzr files from the MSMS run"""
    os.remove('%s.pdb'%tmpname)
    os.remove('%s.area'%tmpname)
    os.remove('%s.xyzr'%tmpname)

def ses_volume(P, verbose=False, tmpname='tmpsesV', cleanup=True):
    """Use MSMS to calculate the volume enclosed within the solvent-excluded surface"""
    P.WritePDB(tmpname+'.pdb')
    command1 = cmd1 % (pdb2xyzr_exe,tmpname,tmpname)
    if verbose: print(command1)
    proc = subprocess.Popen(command1,shell=True,stdout=subprocess.PIPE)
    proc.communicate()

    command2 = cmd2 % (msms_exe,tmpname,tmpname)
    proc = subprocess.Popen(command2,shell=True,stdout=subprocess.PIPE)
    results = proc.communicate()
    sesV = None
    for line in results[0].splitlines():
        if not line.startswith('    Total ses_volume:'): continue
        sesV = float(line.split()[-1])

    if cleanup: cleanup_msms_output(tmpname=tmpname)
    return sesV

def sasa_dict_for_PDB(P, verbose=False, tmpname='tmpsasa'):
    """Use MSMS to calculate the solvent accessible surface area (A^2) for each atom, as a python dictionary"""
    if tmpname == 'tmpsasa': tmpname = tempfile.mktemp().split('/')[-1]
    #run_msms_for_PDB(P, tmpname=tmpname, verbose=verbose)
    run_msms_for_PDB(P, tmpname=tmpname)
        
    sasa_dict = {}
    for line in open('%s.area'%tmpname).readlines()[1:]:
        l = line.split()
        sasa_dict[int(l[0])] = float(l[2])
    if verbose:print('Recorded surface area contributions for %d sites' % len(sasa_dict))
    ### MSMS output is funky when given a single sphere, this fix hard codes a 1.5 probe radius
    if len(P.listdict)==1: 
        radius = float(open('%s.xyzr'%tmpname).read().split()[-1])
        area = 4*pi*(radius+1.5)**2
        sasa_dict[0] = area

    cleanup_msms_output(tmpname=tmpname)
    return sasa_dict

def sasa(P,tmpname='tmpsasa'):
    """Use MSMS to calculate the total solvent accessible surface area in square Angstroms"""
    assert isinstance(P, PDB)
    if tmpname == 'tmpsasa': tmpname = tempfile.mktemp().split('/')[-1]
    run_msms_for_PDB(P,tmpname=tmpname)
    sasa = 0
    for line in open('%s.area'%tmpname).readlines()[1:]:
        l = line.split()
        sasa += float(l[2])
    cleanup_msms_output(tmpname=tmpname)
    return sasa

def buried(P, Q):
    """Use MSMS to calculate the change in surface area if two PDBs are taken together AB - A - B"""
    PQ = PDB(str(P) + str(Q))
    return sasa(PQ) - sasa(P) - sasa(Q)

def surface_vertices_for_PDB(P, verbose=False):
    """Use MSMS to calculate surface vertices"""
    tmpname = tempfile.mktemp().split('/')[-1]
    P.WritePDB(tmpname+'.pdb')
    vfile = tmpname+'.vert'
    command1 = cmd1 % (pdb2xyzr_exe,tmpname,tmpname)
    #print command1
    proc = subprocess.Popen(command1,shell=True,stdout=subprocess.PIPE)
    proc.communicate()
    command2 = cmd3 % (msms_exe,tmpname,tmpname)
    #print command2
    proc = subprocess.Popen(command2,shell=True,stdout=subprocess.PIPE)
    proc.communicate()
    xyzlist = []
    for line in open(vfile).readlines()[3:]:
        l = line.split()
        x,y,z = float(l[0]), float(l[1]), float(l[2])
        if verbose: print(x,y,z)
        xyzlist.append( (x,y,z) )
    os.remove('%s.pdb'%tmpname)
    os.remove('%s.vert'%tmpname)
    os.remove('%s.face'%tmpname)
    os.remove('%s.xyzr'%tmpname)
    return array(xyzlist)

def resid_to_atoms_dict(P, verbose=False):
    """Create a dictionary that maps residue index to a list of atom indices"""
    resid_to_atoms = {}
    for i, atom in enumerate(P.listdict):
        if atom['name'] == 'OXT': continue ## OXT is not printed out to the PDB, so we lack sasa for OXT
        resid = (atom['resi'], atom['chain'])
        if resid not in resid_to_atoms: resid_to_atoms[resid] = []
        resid_to_atoms[resid].append(i)
    return resid_to_atoms, P.num_atoms

def calc_sasa_per_residue(P,verbose=False, missing_atoms_allowed=False):
    """Given a PDB object, calculate a dictionary with SASA for each residue ID"""
    sasa_dict = sasa_dict_for_PDB(P, verbose=verbose)
    resid_to_atoms, num_atoms_in_pdb = resid_to_atoms_dict(P, verbose=verbose) 
    assert num_atoms_in_pdb == len(sasa_dict), 'Number of atoms in pdb '+str(num_atoms_in_pdb)+' != len(sasa_dict) '+str(len(sasa_dict))

    atoms_missing_from_sasa_dict = set(reduce(lambda x,y: x+y, list(resid_to_atoms.values()))).difference(sasa_dict)
    if not missing_atoms_allowed:
        assert atoms_missing_from_sasa_dict == set()
    else:
        for iii in atoms_missing_from_sasa_dict:  sasa_dict[iii] = 0

    sasa_per_residue = {}
    for resid in list(resid_to_atoms.keys()):
        sasa_per_residue[resid] = sum(sasa_dict[index] for index in resid_to_atoms[resid]) 
    return sasa_per_residue

def calc_possible_sasa_per_residue(P, missing_atoms_allowed=False):
    """Given a PDB object, calculate a dictionary with the maximum SASA for each isolated residue ID"""
    possiblesasa = {}
    for resid in P.resIDs:
        resi, chain = resid
        resP = P[f'chain {chain} and resi {resi}']
        possiblesasa[resid] = calc_sasa_per_residue(resP, missing_atoms_allowed=missing_atoms_allowed)[resid]
    return possiblesasa

def calc_percent_sasa_per_residue(P, missing_atoms_allowed=False):
    """Given a PDB object, calculate a dictionary with the percentage of maximum possible SASA for each residue ID (compared to isolated residue)"""
    raw_sasa_per_residue = calc_sasa_per_residue(P, missing_atoms_allowed=missing_atoms_allowed)          
    possible_sasa_per_residue = calc_possible_sasa_per_residue(P, missing_atoms_allowed=missing_atoms_allowed)
    assert len(raw_sasa_per_residue) == len(possible_sasa_per_residue)
    percent_sasa = dict((i,raw_sasa_per_residue[i]/possible_sasa_per_residue[i]) for i in P.resIDs)
    return percent_sasa

def identify_buried_resids(P, sasacut=10, verbose=False):
    """Calculate solvent accessible surface area and identify buried residues.

    Arguments: (PDB)P
    Optional: (int/float)sasacut

    Note: sasacut is a maximum solvent accessible surface area in A^2

    """
    sasa_per_residue = calc_sasa_per_residue(P, verbose=verbose)
    buried = [x for x,sasa in list(sasa_per_residue.items()) if sasa < sasacut]
    if verbose: print('Found %d residues with sasa < %.1f: %s' % \
                      (len(buried),sasacut,' '.join(str(x) for x in buried)))
    return buried

def identify_exposed_resids(P, percentcut=0.20, verbose=False, missing_atoms_allowed=False):
    """Calculate solvent accessible surface area and identify exposed residues.

    Arguments: (PDB)P
    Optional: (int/float)percentcut

    Note: percentcut is a minimum fraction exposed: 0.0, 0.1, 0.2... 0.9, 1.0

    """
    if verbose: print('Calculating the solvent exposed surface area per residue')
    percent_sasa = calc_percent_sasa_per_residue(P, missing_atoms_allowed=missing_atoms_allowed)
    exposed = [x for x,percent in list(percent_sasa.items()) if percent >= percentcut]
    return exposed

if __name__ == '__main__':
    pdbpath = '1pgb.pdb'
    P = PDB(pdbpath)
    #run_msms_for_PDB(P, verbose=True)
    #sasa_dict = sasa_dict_for_PDB(P)
    #calc_sasa_per_residue(P)
    buried = identify_buried_resids(P)
    print('Buried:', buried)

