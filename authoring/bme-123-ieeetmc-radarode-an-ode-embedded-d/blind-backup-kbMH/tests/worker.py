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

def stream(source, sink):
    sys.addaudithook(audit)
    from nets.decoder import CNNLSTMDecoder
    from nets.ODE_solver import ECGParameterEstimator
    decoder = CNNLSTMDecoder().eval()
    estimator = ECGParameterEstimator().eval()
    with torch.no_grad():
        for _ in range(4):
            n = int(source.readline())
            blob = source.read(8*(50*(n+1600)+13000))
            x,q,k = np.split(np.frombuffer(blob,dtype='d').copy(),[50*n,50*(n+1600)])
            y = estimator(decoder(x.reshape(50,n), q.reshape(50,1600),
                                  k.reshape(2,2,50,65),12))
            if type(y) is not np.ndarray or y.dtype!=np.float64 or y.shape!=(12,3):
                raise ValueError("expected plain float64 (12,3)")
            os.write(sink,b'='+y.tobytes())


def supervise():
    reader,request = os.pipe()
    answer,writer = os.pipe()
    pid = os.fork()
    if not pid:
        resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
        os.close(request)
        os.close(answer)
        null = os.open('/dev/null',os.O_RDWR)
        for fd in range(3):
            os.dup2(null,fd)
        try:
            stream(os.fdopen(reader,'rb'),writer)
        except BaseException as exc:
            os.write(writer,b'!'+type(exc).__name__.encode()[:80]+b' '+str(exc).encode()[:180])
        os._exit(0)
    os.close(reader)
    os.close(writer)
    # Only acknowledge fully copied frames. On inference error consume
    # the current frame and stop the session immediately.
    with os.fdopen(request,'wb',buffering=0) as pipe:
        for epoch in range(4):
            line = sys.stdin.buffer.readline()
            n = int(line)
            blob = sys.stdin.buffer.read(8*(50*(n+1600)+13000))
            try:
                if pipe.write(line+blob)!=len(line)+len(blob):
                    raise BrokenPipeError
            except BrokenPipeError:
                pass
            result = os.read(answer,290)
            if epoch==3 or len(result)!=289 or result[:1]!=b'=':
                break
            print(0,0,result.hex(),flush=True)
    os.close(answer)
    _,status,use = os.wait4(pid,0)
    print(status,use.ru_maxrss,result.hex(),flush=True)


resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
while sys.stdin.buffer.peek(1):
    supervise()
