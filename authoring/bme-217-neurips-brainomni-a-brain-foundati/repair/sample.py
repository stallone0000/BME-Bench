from run import run, RVQ
import grade, numpy as np, time, sys, torch, textwrap
from pathlib import Path
torch.set_num_threads(2)
data=[]
for i,c in enumerate(grade.REGIMES):
    p,L,J,H=grade.synthesize_recording(c,217000+i*100)
    p['L']=L
    from spatial import BackWardSolution
    z=BackWardSolution(16,2,0.).recover(p)
    data.append((p,z,L,J,H))
for name in sys.argv[1:]:
    src=Path('/trial/'+name+'.inc').read_text()
    exec(textwrap.dedent(src))
    results=[]
    start=time.time()
    for p,z,L,J,H in data:
        words=pack(RVQ(),p,z)
        results.append(list(grade.compute_metrics(z,words,J,L,H).values())[2:])
    print(name, np.mean(results,0), np.max(results,0),time.time()-start,flush=True)
