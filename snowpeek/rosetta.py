import os
from colorama import Fore
from multiprocessing import Pool
import tempfile
import shutil
from snowpeek.pdbtools import PDB


rosetta_score_exe = '/storage/cbe570/code/rosetta.binary.linux.release-362/main/source/bin/score.static.linuxgccrelease'
rosetta_repack_exe = '/storage/cbe570/code/rosetta.binary.linux.release-362/main/source/bin/fixbb.static.linuxgccrelease'
rosetta_minimize_exe = '/storage/cbe570/code/rosetta.binary.linux.release-362/main/source/bin/minimize.static.linuxgccrelease'
getseq = '$ROSETTA3/scripts/python/public/pdb2fasta.py 1pgb_AF2_recap_0001.pdb'

def Score(target, verbose=False):
    """A wrapper to call the Rosetta executable score"""
    print(Fore.GREEN + 'Scoring' + Fore.RESET, target.__repr__())
    if isinstance(target, PDB):
        with tempfile.NamedTemporaryFile() as temppdb:
            target.WritePDB(temppdb.name)
            cmd = f'{rosetta_score_exe} -s {temppdb.name} -out:file:scorefile tmpscore.sc > tmpscore.log'
            if verbose: print(cmd)
            os.system(cmd)
            assert os.path.isfile('tmpscore.sc')
            lines = open('tmpscore.sc').readlines()
            reu = float(lines[-1].split()[1])
            os.remove('tmpscore.sc')
            os.remove('tmpscore.log')
            return reu

    cmd = f'{rosetta_score_exe} -s {target} -out:file:scorefile tmpscore.sc > tmpscore.log'
    if verbose: print(cmd)
    os.system(cmd)
    assert os.path.isfile('tmpscore.sc')
    lines = open('tmpscore.sc').readlines()
    reu = float(lines[-1].split()[1])
    os.remove('tmpscore.sc')
    os.remove('tmpscore.log')
    return reu

def Repack(target, outpdb=None, verbose=False):
    """A wrapper to call the Rosetta executable fixbb with repack_only on"""
    print(Fore.GREEN + 'Repacking' + Fore.RESET, target)
    ## Note: to overcome the stochastic simulated annealing approach of Rosetta, we will use the multi_cool_annealer AND do 10 optimizations
    cmd = f'{rosetta_repack_exe} -s {target} -out:path:pdb tmprepack -overwrite -multi_cool_annealer 1 -packing:repack_only -nstruct 10 -out:file:scorefile tmpscore.sc -use_input_sc > tmpscore.log'
    if not os.path.isdir('tmprepack'): os.mkdir('tmprepack')
    if verbose: print(cmd)
    os.system(cmd)
    assert os.path.isfile('tmpscore.sc')
    lines = open('tmpscore.sc').readlines()
    results = {}
    for line in lines:
        if not line.startswith('SCORE:'): continue
        ll = line.split()
        if ll[1] == 'total_score': continue
        results[ll[-1]] = float(ll[1])

    ranked = sorted(results.items(), key=lambda x: x[1])
    bestpdb, lowestE = ranked[0]
    if outpdb is not None:
        print('Saving lowest energy solution as',outpdb)
        os.system(f'cp tmprepack/{bestpdb}.pdb {outpdb}')

    os.remove('tmpscore.sc')
    os.remove('tmpscore.log')
    os.system('rm -r tmprepack')
    return lowestE 


def Minimize(target, outpdb=None, verbose=False):
    """A wrapper to call the Rosetta executable minimize"""
    print(Fore.GREEN + 'Minimizing' + Fore.RESET, target)
    assert os.path.isfile(target), 'Cannot find the target pdb '+target
    cmd = f'{rosetta_minimize_exe} -s {target} -out:path:pdb tmpminimize -overwrite -out:file:scorefile tmpscore.sc > tmpscore.log'
    if not os.path.isdir('tmpminimize'): os.mkdir('tmpminimize')
    if verbose: print(cmd)
    os.system(cmd)
    assert os.path.isfile('tmpscore.sc')
    lines = open('tmpscore.sc').readlines()
    reu = float(lines[-1].split()[1])

    if outpdb is not None:
        print('Saving minimized solution as',outpdb)
        os.system(f'cp tmpminimize/{target[:-4]}_0001.pdb {outpdb}')

    os.remove('tmpscore.sc')
    os.remove('tmpscore.log')
    os.system('rm -r tmpminimize')
    return reu


def RepackMutations(target, mutation_list, outpdb=None, verbose=True):
    """A wrapper to call the Rosetta executable fixbb with a resfile that specifies the requested mutations (all other sites just repacking)"""
    with tempfile.TemporaryDirectory() as tmpdir:
        print(Fore.GREEN + 'Redesigning (fixed bb)' + Fore.RESET, target,'with mutations:',mutation_list)
        cmd = f'{rosetta_repack_exe} -s {target} -out:path:pdb {tmpdir} -overwrite -multi_cool_annealer 1 -resfile {tmpdir}/tmp.resfile -nstruct 10 -out:file:scorefile {tmpdir}/tmpscore.sc -use_input_sc > {tmpdir}/tmpscore.log'
        if verbose: print(cmd)

        resfile = open(f'{tmpdir}/tmp.resfile','w')
        print('NATAA',file=resfile)
        print('start',file=resfile)
        for mutation in mutation_list:
            chain, mut = mutation
            resi = int(mut[1:-1])
            aa = mut[-1]
            print(f'{resi} {chain} PIKAA {aa}', file=resfile)
        resfile.close()

        os.system(cmd)
        assert os.path.isfile(f'{tmpdir}/tmpscore.sc')
        lines = open(f'{tmpdir}/tmpscore.sc').readlines()
        results = {}
        for line in lines:
            if not line.startswith('SCORE:'): continue
            ll = line.split()
            if ll[1] == 'total_score': continue
            results[ll[-1]] = float(ll[1])
        ranked = sorted(results.items(), key=lambda x: x[1])
        bestpdb, lowestE = ranked[0]

        if outpdb is not None:
            print('Saving lowest energy solution as',outpdb)
            os.makedirs(os.path.dirname(outpdb), exist_ok=True)
            shutil.copy(f'{tmpdir}/{bestpdb}.pdb', outpdb)

        return lowestE

