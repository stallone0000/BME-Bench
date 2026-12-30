"""Read one input at a time. Never import candidate code in the server."""
import os, resource, sys, site
import numpy as np
import scipy.signal, scipy.optimize, scipy.ndimage
import torch

torch.set_num_threads(1)
sys.path.insert(0,os.getcwd())
roots = tuple(os.path.realpath(p)+'/' for p in [sys.base_prefix,os.getcwd(),*site.getsitepackages()])
def audit(event,args):
    if event=='open':
        path,_,flags = args
        if isinstance(path,(str,bytes)) and not flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            if os.path.realpath(os.fsdecode(path)).startswith(roots):
                return
        raise PermissionError(event)
    if event.startswith(('subprocess.', 'socket.connect','os.exec','os.spawn','os.fork','os.kill','os.system','os.posix_spawn')):
        raise PermissionError(event)

def infer(blob,n):
    sys.addaudithook(audit)
    from nets.decoder import CNNLSTMDecoder
    from nets.ODE_solver import ECGParameterEstimator
    a = np.frombuffer(blob,dtype='d').copy()
    x,quiet,kernel = np.split(a,[50*n,50*(n+1600)])
    with torch.no_grad():
        features = CNNLSTMDecoder().eval()(x.reshape(50,n),quiet.reshape(50,1600),
                                           kernel.reshape(2,2,50,65),32)
        y = ECGParameterEstimator().eval()(features)
    if type(y) is not np.ndarray or y.dtype!=np.float64 or y.shape!=(32,3):
        raise ValueError("expected plain float64 (32,3)")
    return y.tobytes()

resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
while line:=sys.stdin.buffer.readline():
    n=int(line)
    blob=sys.stdin.buffer.read(8*(50*(n+1600)+13000))
    rd,wr=os.pipe()
    pid=os.fork()
    if not pid:
        resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
        os.close(rd)
        null=os.open('/dev/null',os.O_RDWR)
        for fd in range(3): os.dup2(null,fd)
        try:
            os.write(wr,infer(blob,n))
        except BaseException as exc:
            os.write(wr,b'!'+type(exc).__name__.encode()[:80]+b' '+str(exc).encode()[:180])
        os._exit(0)
    os.close(wr)
    _,status,use=os.wait4(pid,0)
    answer=os.read(rd,769)
    os.close(rd)
    print(status,use.ru_maxrss,answer.hex(),flush=True)
