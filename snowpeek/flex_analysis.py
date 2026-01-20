import prody as pd

def lowest_elastic_normal_mode_eigenval(pdbpath):
    """Use prody anisotropic network model to calculate the lowest frequency normal mode
    http://prody.csb.pitt.edu/tutorials/enm_analysis/anm.html
    """
    P = pd.parsePDB(pdbpath)
    # Example of looking at a subset
    #calphas = P.select('name CA and (chain A or chain B and resnum 271to294)')
    calphas = P.select('name CA')
    coords = calphas.getCoords()

    # Create a ProDy Atomic object from alpha carbon coordinates
    structure = pd.AtomGroup('Alpha Carbons')
    structure.setCoords(coords)

    # Perform Normal Mode Analysis
    nma = pd.ANM('Alpha Carbons')
    nma.buildHessian(structure)
    nma.calcModes()

    # Analyze the modes (this is a simple example)
    # Here you might look at the distribution of eigenvalues or other properties
    #low_freq_modes = sum(1 for mode in nma if mode.getFrequency() < threshold)
    return nma.getEigvals()[0]

