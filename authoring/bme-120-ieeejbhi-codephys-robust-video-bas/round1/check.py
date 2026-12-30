import bench,clips,numpy as np,torch,reconstruction as rec
torch.set_num_threads(1)
for k in range(2):
 f=bench.WeightMapGenerator()
 for e,(args,p,tar,ac) in enumerate(clips.cycle(82094513,k,0)):
    f.epoch=e
    f.command,f.hold,f.blur=args[4:]
    z,l=rec.measure(f,*args[:4])
    mask=~args[1]
    g=bench.read_map(f,l,args[1])
    print(k,e, np.round([np.std(rec.zscore(z[:,mask].mean(1))-p),np.mean(g[mask]-tar[mask]),np.std((g-tar)[mask])],4))
    if e==2: print(np.round([g[mask][:9],tar[mask][:9]],3))
