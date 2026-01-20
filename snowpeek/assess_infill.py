from snowpeek.pdbtools import PDB, DummyAtom
from snowpeek.convexhull import construct_convex_hull, WriteMeshCGO, points_inside_hull

def find_stretches_of_G(seq: str, min_length: int = 3):
    stretches = []
    start_idx = None  # Start index of the stretch
    end_idx = None  # End index of the stretch
    
    for i, char in enumerate(seq):
        if char == "G":
            if start_idx is None:  # Start of a new stretch
                start_idx = i
            end_idx = i  # Update end index
        else:
            if start_idx is not None:  # End of a stretch
                if (end_idx - start_idx + 1) >= min_length:  # Check if the stretch meets the minimum length
                    stretches.append((start_idx, end_idx))
                start_idx = None  # Reset for the next stretch
                end_idx = None
    
    # Handle the case where the string ends with a stretch of "G"
    if start_idx is not None and (end_idx - start_idx + 1) >= min_length:
        stretches.append((start_idx, end_idx))
    
    return stretches


def compute_fraction_inside(pdb, outpy=None, outgridpdb=None):
    P = PDB(pdb)
    resids = list(P.chainresi2seg.keys())

    linkers = find_stretches_of_G(P.seq)
    all_linker_resids = set()
    for lo,hi in linkers:
        all_linker_resids.update(resids[lo:hi+1])

    motif_lines = [atom['line'] for atom in P.listdict if (atom['chain'],atom['resi']) not in all_linker_resids]
    M = PDB('\n'.join(motif_lines))
    infill_lines = [atom['line'] for atom in P.listdict if (atom['chain'],atom['resi']) in all_linker_resids]
    L = PDB('\n'.join(infill_lines))

    hull = construct_convex_hull(M['name N or name CA or name CB or name C or name O'].GetCoords())
    if outpy: 
        faces = hull.simplices + 1
        verts = hull.points
        defaultname = 'MESH' + outpy.split('/')[-1][:-3]
        WriteMeshCGO(faces, verts, outpy, meshname=defaultname)

    Lxyz = L.GetCoords()
    inside_L_points = points_inside_hull(hull, Lxyz)

    if outgridpdb:
        with open(outgridpdb, 'w') as pdb_file:
            for idx, point in enumerate(inside_L_points, start=1):
                line = DummyAtom(point[0], point[1], point[2], anum=idx)
                pdb_file.write(line + '\n')

    fraction_inside = len(inside_L_points) / len(Lxyz)
    return fraction_inside

