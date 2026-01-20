import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.distance import cdist

# Function to construct convex hull
def construct_convex_hull(coords):
    hull = ConvexHull(coords)
    return hull

# Function to find points inside convex hull
def points_inside_hull(hull, query_points):
    delaunay = Delaunay(hull.points[hull.vertices])
    inside = delaunay.find_simplex(query_points) >= 0
    inside_points = query_points[inside]
    return inside_points

# Function to convert triplets to mesh CGO
def triplets2meshCGO(triplets, verts, name1, name2):
    outstr = f"{name1} = [BEGIN, LINES, COLOR, 0.5, 0.5, 0.5]\n"
    edgeset = set()
    for face in triplets:
        AB = tuple(sorted(face[:2]))
        BC = tuple(sorted(face[1:]))
        AC = tuple(sorted([face[0], face[2]]))
        if AB not in edgeset:
            edgeset.add(AB)
            coords = tuple(verts[face[0]-1]) + tuple(verts[face[1]-1])
            outstr += f"{name1}.extend([VERTEX, %f, %f, %f, VERTEX, %f, %f, %f])\n" % tuple(coords)
        if AC not in edgeset:
            edgeset.add(AC)
            coords = tuple(verts[face[0]-1]) + tuple(verts[face[2]-1])
            outstr += f"{name1}.extend([VERTEX, %f, %f, %f, VERTEX, %f, %f, %f])\n" % tuple(coords)
        if BC not in edgeset:
            edgeset.add(BC)
            coords = tuple(verts[face[1]-1]) + tuple(verts[face[2]-1])
            outstr += f"{name1}.extend([VERTEX, %f, %f, %f, VERTEX, %f, %f, %f])\n" % tuple(coords)
    outstr += f"{name1}.append(END)\n"
    outstr += f"cmd.load_cgo({name1}, '{name2}')\n"
    return outstr, edgeset

# Function to generate grid and filter points
def generate_grid_and_filter_points(hull, coords, grid_spacing=0.5, cutoff_distance=1.0):
    min_coords = np.min(hull.points, axis=0)
    max_coords = np.max(hull.points, axis=0)
    x_range = np.arange(min_coords[0], max_coords[0] + grid_spacing, grid_spacing)
    y_range = np.arange(min_coords[1], max_coords[1] + grid_spacing, grid_spacing)
    z_range = np.arange(min_coords[2], max_coords[2] + grid_spacing, grid_spacing)
    grid_points = np.array([[x, y, z] for x in x_range for y in y_range for z in z_range])
    inside_grid_points = points_inside_hull(hull, grid_points)
    distances = cdist(inside_grid_points, coords)
    min_distances = np.min(distances, axis=1)
    filtered_grid_points = inside_grid_points[min_distances > cutoff_distance]
    return filtered_grid_points

# Function to write mesh CGO
def WriteMeshCGO(faces, verts, outfile, meshname='MESH'):
    outstr, edgeset = triplets2meshCGO(np.array(faces), verts, 'mesh_cgo', meshname)
    with open(outfile, 'w') as file:
        file.write(outstr)

# Function to do entire hull as CGO
def ConvexHullCGO(coords, outpy):
    hull = construct_convex_hull(coords)
    faces = hull.simplices + 1
    verts = hull.points
    WriteMeshCGO(faces, verts, outpy)

# Function for PDB output formatting
def DummyAtom(x, y, z, aname='D', rname='DUM', rnum=1, anum=1, elem='D', atype='ATOM  ', altloc=' ', chain=' ', occupancy=1.00, temp=0):
    values = (atype, anum, aname, altloc, rname, chain, rnum, x, y, z, occupancy, temp, elem)
    try:
        test = int(aname[0])
        line = '%6s%5d %-4s%1s%3s %1s%4d    %8.3f%8.3f%8.3f %5.2f %5.2f          %2s' % values
    except ValueError:
        line = '%6s%5d  %-3s%1s%3s %1s%4d    %8.3f%8.3f%8.3f %5.2f %5.2f          %2s' % values
    return line

# Test example
if __name__ == "__main__":
    from pdbtools import PDB
    test_coords = PDB('dimer.pdb').GetCoords()
    hull = construct_convex_hull(test_coords)
    faces = hull.simplices + 1
    verts = hull.points
    WriteMeshCGO(faces, verts, "dimer_hull.py")

    filtered_grid_points = generate_grid_and_filter_points(hull, test_coords, grid_spacing=1, cutoff_distance=3)
    with open('filtered_grid_points.pdb', 'w') as pdb_file:
        for idx, point in enumerate(filtered_grid_points, start=1):
            line = DummyAtom(point[0], point[1], point[2], anum=idx)
            pdb_file.write(line + '\n')
