import os, sys, resource
os.setgroups([])
os.setgid(65534)
os.setuid(65534)
import numpy as np
import torch
import scipy.signal, scipy.optimize, scipy.ndimage, scipy.linalg
torch.set_num_threads(1)
sys.path.insert(0, os.getcwd())
reply = os.dup(1)
os.dup2(2,1)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_DATA,(3<<30,3<<30))

def restrict(event,args):
    if event == 'open':
        path, _, flags = args
        if isinstance(path,int) or flags & (os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC):
            raise PermissionError
        if not os.path.realpath(path).startswith(('/usr/lib/', '/usr/local/lib/', os.getcwd()+'/nets/')):
            raise PermissionError
    if event.startswith(('socket.', 'subprocess.', 'os.exec','os.spawn','os.fork','os.kill','os.system','os.chdir','os.putenv','os.remove','os.rename','os.mkdir')):
        raise PermissionError

def infer(inputs):
    sys.addaudithook(restrict)
    from nets.decoder import CNNLSTMDecoder
    from nets.ODE_solver import ECGParameterEstimator
    with torch.no_grad():
        features = CNNLSTMDecoder().eval()(*inputs,32)
        y = ECGParameterEstimator().eval()(features)
        if type(y) is not np.ndarray or y.dtype != np.float64 or y.shape != (32,3):
            raise ValueError('interface')
        os.write(reply,y.tobytes())

stream = sys.stdin.buffer
while line := stream.readline():
    n = int(line)
    inputs = [np.frombuffer(stream.read(8*np.prod(shape)),dtype=float).reshape(shape).copy()
              for shape in [(50,n),(50,1600),(2,2,50,65)]]
    pid = os.fork()
    if not pid:
        try:
            infer(inputs)
        except BaseException as exc:
            print(type(exc).__name__,file=sys.stderr,flush=True)
            os._exit(1)
        os._exit(0)
    _, status, usage = os.wait4(pid,0)
    if status or usage.ru_maxrss >= 3*1024**2:
        sys.exit(1)
    os.write(reply,b'+')
