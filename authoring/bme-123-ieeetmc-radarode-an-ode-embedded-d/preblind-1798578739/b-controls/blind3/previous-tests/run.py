import ctypes as ct
import os, sys, struct, resource, random
import numpy as np
import torch
import scipy.signal  # Load numeric libraries once before per-record forks.

# Only interpreter/library files and the staged sources are readable.
def isolate():
    libc=ct.CDLL(None)
    sec=ct.CDLL('libseccomp.so.2')
    assert libc.prctl(38,1,0,0,0)==0
    rules=libc.syscall(444,ct.byref(ct.c_uint64(8191)),8,0)
    assert rules>=0
    for path in ('/usr','/lib','/etc',os.getcwd()):
        fd=os.open(path,os.O_PATH)
        assert libc.syscall(445,rules,1,struct.pack('Qi',13,fd),0)==0
        os.close(fd)
    assert libc.syscall(446,rules,0)==0
    os.close(rules)
    sec.seccomp_init.restype=ct.c_void_p
    ctx=ct.c_void_p(sec.seccomp_init(0x7fff0000))
    for name in b'clone clone3 fork vfork execve execveat socket ptrace process_vm_readv process_vm_writev kill tkill tgkill'.split():
        number=sec.seccomp_syscall_resolve_name(name)
        if number>=0:
            assert sec.seccomp_rule_add(ctx,0x50001,number,0)==0
    assert sec.seccomp_load(ctx)==0

def predict(arrays):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    from nets.decoder import CNNLSTMDecoder
    from nets.ODE_solver import ECGParameterEstimator
    with torch.no_grad():
        features=CNNLSTMDecoder().eval()(*arrays,32)
        y=ECGParameterEstimator().eval()(features)
    if type(y) is not np.ndarray or y.shape!=(32,3) or y.dtype!=np.float64:
        raise ValueError('array interface')
    return y.tobytes()

sys.path.insert(0,os.getcwd())
os.setgroups([])
os.setgid(65534)
os.setuid(65534)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
while line:=sys.stdin.buffer.readline():
    arrays=[]
    for shape in ((50,int(line)),(50,1600),(2,2,50,65)):
        arrays.append(np.frombuffer(sys.stdin.buffer.read(8*np.prod(shape)),float).reshape(shape).copy())
    rd,wr=os.pipe()
    pid=os.fork()
    if not pid:
        os.close(rd)
        os.dup2(2,1)
        os.close(0)
        try:
            isolate()
            os.write(wr,predict(arrays))
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    os.close(wr)
    _,status,usage=os.wait4(pid,0)
    data=os.read(rd,769)
    os.close(rd)
    if status or len(data)!=768:
        sys.exit(1)
    sys.stdout.buffer.write(struct.pack('Q',usage.ru_maxrss)+data)
    sys.stdout.buffer.flush()
