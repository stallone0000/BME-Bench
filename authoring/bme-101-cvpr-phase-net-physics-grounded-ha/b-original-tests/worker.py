import types, os, sys, ctypes as C, resource
import numpy as np
import torch

def isolate(uid):
    os.chdir('/')
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    lib = C.CDLL(None)
    assert lib.prctl(38,1,0,0,0)==0
    # Landlock, files and directories under system library roots only.
    rights = C.c_uint64((1<<15)-1)
    fd = lib.syscall(444,C.byref(rights),8,0)
    assert fd>=0
    for path in ['/usr','/lib','/etc/ld.so.cache','/dev/urandom']:
        sub = os.open(path,os.O_PATH)
        rule = (C.c_uint64*2)(12 if os.path.isdir(path) else 4,sub)
        assert lib.syscall(445,fd,1,C.byref(rule),0)==0
        os.close(sub)
    assert lib.syscall(446,fd,0)==0
    os.close(fd)
    sec = C.CDLL('libseccomp.so.2')
    sec.seccomp_init.restype = C.c_void_p
    ctx = C.c_void_p(sec.seccomp_init(0x7fff0000))
    for name in b'fork vfork clone clone3 socket socketpair execve execveat ptrace process_vm_readv process_vm_writev kill tgkill tkill memfd_create io_uring_setup shmget msgget semget'.split():
        nr = sec.seccomp_syscall_resolve_name(name)
        if nr>=0:
            assert sec.seccomp_rule_add(ctx,0x50001,nr,0)==0
    assert sec.seccomp_load(ctx)==0

def main():
    spatial = sys.argv[2]=='spatial'
    src = open('/workspace/'+sys.argv[2]+'.py','rb').read()
    torch.manual_seed(392)
    torch.nn.Conv2d(8,4,3)
    isolate(62101 if spatial else 62102)
    torch.manual_seed(392)
    np.random.seed(392)
    mod = sys.modules[sys.argv[2]] = types.ModuleType(sys.argv[2])
    scope = vars(mod)
    pipe = os.fdopen(os.dup(1),"wb")
    os.dup2(2,1)
    exec(compile(src,sys.argv[2]+'.py','exec'),scope)
    cls = scope['SpatialAttentionHead' if spatial else 'PulseTracker']
    assert issubclass(cls,torch.nn.Module)
    shape,out = ((8,8,8),(8,8)) if spatial else ((4,),(2,))
    with torch.no_grad():
        for _ in range(int(sys.argv[1])):
            model = cls(8 if spatial else 4).eval()
            for i in range(840):
                x = np.frombuffer(sys.stdin.buffer.read(int(np.prod(shape))*8),dtype='d').reshape(shape).copy()
                y = np.asarray(model(x))
                if y.shape!=out or y.dtype.kind not in 'iuf':
                    raise ValueError('invalid output type or dimensions')
                pipe.write(y.astype('d').tobytes())
                pipe.flush()
if __name__=='__main__':
    main()
