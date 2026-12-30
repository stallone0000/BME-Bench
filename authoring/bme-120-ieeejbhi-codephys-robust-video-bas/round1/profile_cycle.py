import bench,clips,numpy as np,torch,reconstruction as rec,cProfile,pstats,time
torch.set_num_threads(1)
model=bench.instrument()
f=bench.WeightMapGenerator()
def run():
 for e,(args,p,tar,ac) in enumerate(clips.cycle(82094513,2,0)):
    f.epoch=e
    f.command,f.hold,f.blur=args[4:]
    z,l=rec.measure(f,*args[:4])
    g=bench.read_map(f,l,args[1])
    x=rec.estimate(model,z,g,args[3])
run()
prof=cProfile.Profile(timer=time.process_time)
prof.runcall(run)
pstats.Stats(prof).strip_dirs().sort_stats('tottime').print_stats(25)
