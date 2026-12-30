import numpy as np, sys, torch, bench, clips, reconstruction as rec
torch.set_num_threads(1)
for seed in map(int,sys.argv[1:]):
 v=[]
 for k,b in np.ndindex(6,6):
    f=bench.WeightMapGenerator()
    row=[]
    trial=list(clips.cycle(seed,k,b))
    for e,(args,p,tar,ac) in enumerate(trial):
        f.epoch=e
        f.command,f.hold,f.blur=args[4:]
        z,l=rec.measure(f,*args[:4])
        mask=~args[1]
        g=bench.read_map(f,l,args[1])
        err=(g-tar)[mask]
        if e==2: err*=(trial[0][2]-trial[1][2])[mask]/12
        row.append(np.mean(err**2)**.5)
    v.append(row)
 v=np.array(v).reshape(6,6,3)
 z=(v.mean(2)+v.max(2))/2
 print(seed,v.mean(), ((z.max(1)+z.mean(1))/2).max(), 'combined', v[-1,:,1],flush=True)
