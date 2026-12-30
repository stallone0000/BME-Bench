from pathlib import Path
import numpy as np,bench,torch,sys,clips,score
torch.set_num_threads(1)
env={}
exec(Path('/work/timing/orig.py').read_text(),env)
m=bench.instrument()
def trial(inp):
    ns={}
    exec(Path('/work/timing/orig.py').read_text().replace('topk(4,','topk(6,').replace('.34*np.mean(dr**2,1)',inp),ns)
    return ns['refine']
tests=[env['refine'],trial('.49*np.mean(dr**2,1)'),trial('.06*np.mean(abs(dr),1)'),trial('.25*np.mean(dr**2,1)+.035*np.mean(abs(dr),1)')]
env['refine']=lambda m,s:s
for seed in [7157680831054898]:
 for b in range(6):
    f=bench.WeightMapGenerator()
    for e,(args,p,tar,ac) in enumerate(clips.cycle(seed,5,b)):
        f.epoch=e
        f.command,f.hold,f.blur=args[4:]
        z,l=env['measure'](f,*args[:4])
        g=bench.read_map(f,l,args[1])
        s=env['estimate'](m,z,g,args[3])
        def obs(test):
            y,i=bench.read_signal(m,test(m,s))
            return np.round([np.mean(abs(score.bins(y)-score.bins(p)))/10,np.mean(abs(env['local_rates'](y[None])-env['local_rates'](s[None])))],4)
        print(b,e,*[obs(test) for test in tests],flush=True)
