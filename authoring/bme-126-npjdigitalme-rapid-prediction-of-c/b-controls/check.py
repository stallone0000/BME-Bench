import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from phantom import heart, REGIMES
from integral_transform import project
from predict import ModelInference
sizes=[]
for i in range(24):
    c,(f,d,z,b,t)=heart(list(REGIMES)[i//2],704610+i,project)
    n,e,m,k,l=map(lambda key:len(c[key]),('xyz','edges','contacts','foci','leads'))
    sizes.append([n,e,m,k,l])
    assert 500<=n<=2000 and 4000<=e<=20000 and 80<=m<=240 and 50<=k<=300 and 12<=l<=64
    assert len(np.unique(np.sort(c['edges'],axis=1),axis=0))==e
    assert connected_components(csr_matrix((np.ones(e),c['edges'].T),shape=(n,n)),directed=False)[0]==1
    assert np.allclose(c['fractions'].sum(1),1) and np.min(c['fractions'])>=0
    assert np.allclose(c['moment'].trace(axis1=1,axis2=2),1)
    assert not set(c['leads'])&set(c['foci'])
    if i==10:
        out=ModelInference(c).run()
        print('sizes',sizes[-1],'focus',f,out['focus'],'probes',c['probes'])
        print('true',d,'pred',out['d'])
        print('material',np.linalg.norm(np.log(d/out['d']))*100/np.sqrt(6))
        print('baseline',100*np.abs(t[0]-out['maps'][0]).sum()/t[0].sum())
        print('contact mass',c['fractions'][c['contacts']].sum(0))
print(np.min(sizes,0),np.max(sizes,0))
