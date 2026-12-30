from rdkit import Chem
import glob,numpy as np,sys
sys.path.insert(0,'/workspace')
from core.models.typeset import MAP_ATOM_TYPE_AROMATIC_TO_INDEX as codes
m=Chem.SDMolSupplier(glob.glob('/samples/*.sdf')[0])[0]
xyz=m.GetConformer().GetPositions()
graph=Chem.GetAdjacencyMatrix(m).astype(int)
kinds=[codes[a.GetAtomicNum(),a.GetIsAromatic()] for a in m.GetAtoms()]
pocket=np.array([[float(l[i:i+8]) for i in (30,38,46)] for l in open(glob.glob('/samples/*.pdb')[0]) if l.startswith('ATOM') and l[76:78].strip()!='H'])
pocket=pocket[np.linalg.norm(xyz[:,None]-pocket,axis=-1).min(0)<7]
print(pocket.shape,np.linalg.norm(xyz[:,None]-pocket,axis=-1).min())
np.savez('/private/geometry.npz',xyz=xyz,graph=graph,kinds=kinds,pocket=pocket)
