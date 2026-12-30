import ctypes as ct
import os
import sys
import struct

# Landlock read policy, no filesystem writes. Run as an unprivileged uid.
def restrict():
    libc = ct.CDLL(None, use_errno=True)
    def check(ret):
        if ret < 0:
            raise OSError(ct.get_errno(), 'worker isolation')
        return ret
    check(libc.prctl(38,1,0,0,0))
    rules = check(libc.syscall(444,ct.byref(ct.c_uint64((1<<15)-1)),8,0))
    for path in (os.getcwd(),'/usr','/etc','/opt','/sys','/dev/urandom','/dev/null'):
        if not os.path.exists(path):
            continue
        fd = os.open(path,os.O_PATH)
        entry = ct.create_string_buffer(struct.pack('Qi',13 if os.path.isdir(path) else 4,fd))
        check(libc.syscall(445,rules,1,entry,0))
        os.close(fd)
    check(libc.syscall(446,rules,0))
    os.close(rules)

restrict()
sys.path.insert(0,os.getcwd())
import numpy as np
out = os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
from processing import registration, spot_decoding
class Pipe:
    read = staticmethod(sys.stdin.buffer.read)
stream = Pipe()
for _ in range(12):
    for fn,types in [(registration.imagestack_compute_registration,'aa'),
                     (spot_decoding.extract_spot_traces,'aaiaaafa')]:
        args = []
        for kind in types:
            a = np.lib.format.read_array(stream,allow_pickle=False)
            if kind=='a':
                a.flags.writeable = False
                args.append(a)
            else:
                args.append(a.item())
        result = fn(*args)
        if not isinstance(result,np.ndarray) or result.dtype.kind!='f':
            raise TypeError('floating array required')
        if types=='aa':
            assert result.shape==(7,2,3)
        else:
            assert result.ndim==2 and 1<=len(result)<=4096 and result.shape[1]==24
        data = np.asarray(result,dtype='<f8').tobytes()
        out.write(struct.pack('<I',len(data))+data)
        out.flush()
