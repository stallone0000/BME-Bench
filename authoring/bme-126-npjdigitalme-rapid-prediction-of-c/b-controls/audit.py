import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,'/tests')
exec(Path('/tests/verify.py').read_text().split('\ntry:\n    execute()')[0])
from integral_transform import project
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
sizes=[]
for i in range(24):
    c,truth=heart(list(REGIMES)[i//2],704610+i,project)
    f,d,z,b,t=truth
    n,e,m,k,l=map(lambda key:len(c[key]),('xyz','edges','contacts','foci','leads'))
    sizes.append([n,e,m,k,l])
    assert 500<=n<=2000 and 4000<=e<=20000 and 80<=m<=240 and 50<=k<=300 and 12<=l<=64
    assert len(np.unique(np.sort(c['edges'],axis=1),axis=0))==e
    assert connected_components(csr_matrix((np.ones(e),c['edges'].T),shape=(n,n)),directed=False)[0]==1
    assert np.allclose(c['fractions'].sum(1),1) and np.min(c['fractions'])>=0
    assert np.allclose(c['moment'].trace(axis1=1,axis2=2),1)
    assert not set(c['leads'])&set(c['foci'])
    lead=c['leads'][t[1:].max(1).argmin()]
    out=dict(focus=np.array(f),lead=lead,d=d,picks=z,maps=t,coeff=b)
    assert not grade(c,truth,out)[0]
    for key,value in [('d',np.full(6,np.nan)),('maps',t.T),('picks',z+.01),('picks',z+5),('coeff',b+2e-7),('maps',t+2e-5),('lead',np.array(-1)),('d',np.full(6,.09999)),('maps',t.astype(complex))]:
        try: errors=grade(c,truth,{**out,key:value})[0]
        except ValueError: continue
        assert errors,key
print(np.min(sizes,0),np.max(sizes,0),'24 clean accepted, 216 faults rejected')
