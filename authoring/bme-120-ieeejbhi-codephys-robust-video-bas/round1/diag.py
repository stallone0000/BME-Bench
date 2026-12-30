import bench,clips,numpy as np,torch,reconstruction as rec,sys
torch.set_num_threads(1)
for seed in map(int,sys.argv[1:]):
 for b in [2,4,5]:
    f=bench.WeightMapGenerator()
    for e,(args,p,tar,ac) in enumerate(clips.cycle(seed,5,b)):
        if e==2:break
        f.epoch=e
        f.command,f.hold,f.blur=args[4:]
        z,l=rec.measure(f,*args[:4])
        mask=~args[1]
        g=bench.read_map(f,l,args[1])
        err=(g-tar)[mask]
        if e==1:
            j=abs(err).argmax()
            print(seed,b, np.round([np.linalg.norm(err)/np.sqrt(48),err.mean(),err.std(),np.max(abs(err)),tar[mask][j],np.corrcoef(tar[mask],err)[0,1]],4))
            if abs(err).max()>.28: print(np.round(g-tar,3))
