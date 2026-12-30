import sys,glob
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
sys.path[:0]=['/workspace','/private/round0/archived-tests']
from core.models.typeset import MAP_ATOM_TYPE_AROMATIC_TO_INDEX as codes
from build_suite import SMILES_POOL
out={}
def add(m,idx,centers):
    x=m.GetConformer().GetPositions()
    g=Chem.GetAdjacencyMatrix(m).astype(int)
    k=[codes[a.GetAtomicNum(),a.GetIsAromatic()] for a in m.GetAtoms()]
    rot=[]
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:continue
        for u,v in (b.GetBeginAtomIdx(),b.GetEndAtomIdx()),(b.GetEndAtomIdx(),b.GetBeginAtomIdx()):
            side={v}
            for _ in range(len(g)):
                nxt=set(g[list(side)].nonzero()[1])-{u}-side
                if not nxt:break
                side|=nxt
            if 2<=len(side)<=10 and len(side)<len(g)-1:
                rot.append([u,v]+sorted(side-{v})+[-1]*(10-len(side)))
    if not rot:return
    if centers is not None:
        out['pocket']=centers[np.linalg.norm(x[:,None]-centers,axis=-1).min(0)<7]-x.mean(0)
    out[f'x{idx}']=x-x.mean(0)
    out[f'k{idx}']=np.array(k)
    out[f'g{idx}']=g
    out[f'r{idx}']=np.array(rot)
m=Chem.SDMolSupplier(glob.glob('/samples/*.sdf')[0])[0]
pocket=np.array([[float(l[i:i+8]) for i in (30,38,46)] for l in open(glob.glob('/samples/*.pdb')[0]) if l.startswith('ATOM') and l[76:78].strip()!='H'])
add(m,0,pocket)
for i,s in enumerate(SMILES_POOL):
    for h in range(2):
        m=Chem.MolFromSmiles(s)
        if h:m=Chem.AddHs(m)
        if AllChem.EmbedMolecule(m,randomSeed=3100+29*i+h)<0:continue
        if AllChem.MMFFHasAllMoleculeParams(m):AllChem.MMFFOptimizeMolecule(m)
        add(m,2*i+1+h,None)
print(len(out),out['pocket'].shape,out['r0'])
np.savez_compressed('/private/structures.npz',**out)
