import phantom as ph
import column,network,time,sys,numpy as np
t=time.monotonic()
d,z=ph.build(18941,int(sys.argv[1]))
print('build',time.monotonic()-t)
th=column.identify(d)
print('fit',time.monotonic()-t,np.abs((th-z)/d['spread'][:,None]).mean((0,1)))
out=network.replay(d,th)
print('replay',time.monotonic()-t)
print('consistency',np.max(abs(out-ph.sim_replay_exact(d,th))))
print('done',time.monotonic()-t)
