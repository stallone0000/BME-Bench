from pathlib import Path
import numpy as np,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'tests'))
import workload
from textwrap import dedent
codec=(t/'solution/codec').read_text()
exec("def clean(arr):\n    x = None\n"+codec[:codec.index('        x = torch.as_tensor')].replace('x.cpu().numpy()', 'arr').replace('\n        ','\n    ').lstrip().join(['    ','\n    return fit']))
for seed in map(int,sys.argv[1:]):
 data=workload.generate_quality_dataset(seed)
 u=data['u_all']
 x=np.empty_like(u)
 for i in ('q1','q2'): x[data[i+'_idx']]=data[i+'_x']
 z=clean(x)
 err=np.abs(z-u)
 print(seed,len(np.where(err.max(1)>.0001)[0]),err.max(),flush=True)
 for i in np.where(err.max(1)>.0001)[0][:10]:
    ind=np.where(err[i]>.001)[0]
    print(i,len(ind),ind.min(),ind.max(),err[i].max(),np.round((z-u)[i,ind][:8],3))
