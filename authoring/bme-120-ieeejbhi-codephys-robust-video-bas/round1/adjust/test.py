from pathlib import Path
import sys
import bench,numpy as np,torch,clips,score
torch.set_num_threads(1)
def impl(path):
    env={}
    exec(Path(path).read_text(),env)
    return env
base=impl('/work/adjust/original.py')
m=bench.instrument()
f=bench.WeightMapGenerator()
bank=m.codebook.weight.double().numpy()
for k,b in [(5,5),(3,5),(4,5)]:
 for e,(args,p,target,_) in enumerate(clips.cycle(7458629339127462,k,b)):
    f.epoch=e
    f.command,f.hold,f.blur=args[4:]
    z,l=base['measure'](f,*args[:4])
    g=bench.read_map(f,l,args[1])
    base['refine']=lambda m,s:s
    s=base['estimate'](m,z,g,args[3])
    _,j=bench.read_signal(m,p)
    def obs(x):
        y,i=bench.read_signal(m,x)
        return np.round([score.rms(y-p),score.rms(y-s),score.rms(bank[i]-bank[j])/bank.std(),np.mean(abs(score.bins(y)-score.bins(p)))/10],4)
    print(k,e, obs(s),*[obs(impl(path)['refine'](m,s)) for path in sys.argv[1:]],flush=True)
