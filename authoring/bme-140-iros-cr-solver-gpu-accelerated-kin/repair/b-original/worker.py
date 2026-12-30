import sys,os,resource
resource.setrlimit(resource.RLIMIT_AS,(2500*2**20,)*2)
resource.setrlimit(resource.RLIMIT_FSIZE,(16*2**20,)*2)
fd=os.dup(1)
os.dup2(2,1)
import numpy as np
with np.load(sys.stdin.buffer,allow_pickle=False) as data:
    cases=[{key[3:]:data[key] for key in data.files if key.startswith('%02d_'%i)} for i in range(12)]
sys.path.insert(0,os.getcwd())
from arm.tdcr_robot import TDCRRobot as Robot
from arm.traj_optimizer import TrajOptimizer

def emit(x,shape,strict=False):
    if strict:
        assert isinstance(x,np.ndarray) and x.dtype==np.float64
    x=np.asarray(x)
    assert x.shape==shape and x.dtype.kind in 'fiu' and np.isfinite(x).all()
    buf=x.astype('<f8',copy=False).tobytes()
    while buf:
        buf=buf[os.write(fd,buf):]

for c in cases:
    for x in c.values(): x.flags.writeable=False
    ramp=np.linspace(c['start'],c['goal'],33)
    u=TrajOptimizer(c).optimize_tip_traj_follow()
    emit(u,(33,4,2),True)
    for v in (u,ramp):
        q=Robot.respond(v,c)
        emit(q,(3,33,4,2),True)
        emit(Robot.calculate_tendon_lengths(v),(33,4,3))
        emit(Robot.forward_kinematics(q),(3,33,37,4,4))
