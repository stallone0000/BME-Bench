import sys,torch,time
import numpy as np
import att_mil
from streams import release
import streams,populations
from reference import update,evaluate_allocation
from pathlib import Path
torch.set_num_threads(2)
methods=['oracle','baseline',*sys.argv[1:]]
solves={}
for name in methods:
    ns=dict(__file__=att_mil.__file__,torch=torch)
    exec('class Test:\n'+Path('/solution/extension').read_text().replace('panel.so',name+'.so'),ns)
    solves[name]=ns['Test'].allocate
for P in [256,384,512]:
    streams.generate_population_cohort=lambda cls,pop,cid:populations.generate_population_cohort(cls,pop,cid,P=P)
    with torch.inference_mode():
        stats={k:[] for k in methods}
        times={k:0 for k in methods}
        for ri in [0,2,5]:
            C={k:np.zeros((2,4,12)) for k in methods}
            for wave in range(4):
                model,early,full,pairs=release(att_mil.MultiModal_Mixed_Attention_MIL,ri,1,wave)
                e=model.audit(*early)
                f=model.audit(*full)
                for name,fun in solves.items():
                    model.review=(e,early[1],torch.tensor(C[name]))
                    t=time.time()
                    b=fun(model,f,full[1],pairs)
                    times[name]+=time.time()-t
                    args=full[1].numpy(),early[1].numpy(),pairs.numpy()
                    assert evaluate_allocation(b,*args)[0]
                    C[name],cost,_=update(f.numpy(),e.numpy(),*args,b,C[name])
                    stats[name].append(cost)
        for k in methods:
            print(P,k,times[k],np.sqrt(np.mean(stats[k],axis=0)),np.mean(stats[k]))
