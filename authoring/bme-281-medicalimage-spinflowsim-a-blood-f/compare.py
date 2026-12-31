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
    import syn
    rebuilt = syn.pipenet(n.nodepos.copy(),np.where(n.radmat>0,n.radmat,np.nan),n.qin,n.nodein,n.nodeout)
    print('graph',i,'max_abs_flow_error',np.max(abs(rebuilt.flowmat[u,v]-n.flowmat[u,v])),
          'max_abs_velocity_error',np.max(abs(rebuilt.velmat[u,v]-n.velmat[u,v])),
          'max_abs_relative_resistance_error',np.max(abs(rebuilt.resmat[u,v]/n.resmat[u,v]-1)))
