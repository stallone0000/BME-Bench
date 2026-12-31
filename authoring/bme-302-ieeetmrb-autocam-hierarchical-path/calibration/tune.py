from phantom import scene
from costComputation import TrackingCost
import numpy as np
from pathlib import Path
source=Path('costComputation.py').read_text()
for seed in (30021,3976343190):
 for k in (7,9,11,3):
    clips=[scene(k,j,seed) for j in range(16)]
    for alpha,cut,lr in [(105,4,.18),(60,4,.35),(175,4,.05),(65,5,.02),(40,4,.08),(80,3,.08),(110,5,.08)]:
        exec(source.replace('105*H',str(alpha)+'*H').replace('.18*D',str(lr)+'*D').replace('7,5,4,4,4,4',f'7,5,{cut},{cut},{cut},{cut}'))
        score=[]
        for obs,p,n in clips:
            e=TrackingCost().estimate(obs)[:,:3]-p
            score.append(np.mean(np.linalg.norm(np.cross(n,e),axis=1))*1000)
        print(k,alpha,cut,round(np.mean(score),4),round(max(score),3))
