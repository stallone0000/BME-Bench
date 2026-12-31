from pathlib import Path
import numpy as np, pickle,json
class Record: pass
class NetworkReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name) in [('syn','pipenet'),('graph_tool','Graph')]: return Record
        if module.startswith('numpy') and name in ['_frombuffer','dtype','scalar']: return super().find_class(module,name)
        raise ValueError(module,name)
out=[]
for i in range(1,16):
    files=sorted(Path(f'/source/networks/Net{i}').glob('*0001.bin'))
    with files[0].open('rb') as f: n=NetworkReader(f).load()
    u,v=np.where(np.triu(n.radmat>0,1))
    print(i,n.nodepos.shape,len(u),n.nodein,n.nodeout,n.qin,np.nanmax(abs(n.velmat)),np.min(n.radmat[u,v]))
    out.append([n.nodepos.tolist(),u.tolist(),v.tolist(),n.radmat[u,v].tolist(),int(n.nodein),int(n.nodeout)])
print(len(out))
Path('/tests/graphs.json').write_text(json.dumps(out,separators=(',',':')))
