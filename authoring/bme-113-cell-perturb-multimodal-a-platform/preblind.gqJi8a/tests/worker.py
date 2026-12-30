import ctypes as C
import sys, os, struct

# Landlock filesystem allowlist. Worker starts as nobody with no capabilities.
lib = C.CDLL(None,use_errno=True)
def call(*args):
    result = lib.syscall(*args)
    if result<0:
        raise OSError(C.get_errno(),'sandbox')
    return result

root = os.getcwd()
abi = call(444,0,0,1)
assert abi>=3 and os.getuid()==65534
rules = call(444,C.byref(C.c_uint64((1<<15)-1)),8,0)
for path in ['/usr','/lib','/etc/ld.so.cache','/dev/null','/dev/urandom',root]:
    fd = os.open(path,os.O_PATH)
    attr = C.create_string_buffer(struct.pack('=Qi',13 if os.path.isdir(path) else 4,fd))
    call(445,rules,1,attr,0)
    os.close(fd)
assert lib.prctl(38,1,0,0,0)==0
call(446,rules,0)
os.close(rules)
import numpy as np
sys.path.insert(0,root)
from processing import registration, spot_decoding
source = sys.stdin.buffer
sink = os.fdopen(int(sys.argv[1]),'wb',0)

def get():
    from io import BytesIO
    size, = struct.unpack("<I",source.read(4))
    a = np.load(BytesIO(source.read(size)),allow_pickle=False)
    a.flags.writeable=False
    return a

def send(value,stage):
    if not isinstance(value,np.ndarray) or value.dtype.kind!='f':
        raise TypeError('floating array required')
    if stage==1:
        assert value.shape==(7,2,3)
    else:
        assert value.ndim==2 and value.shape[1]==24 and 1<=len(value)<=4096
    data = np.asarray(value,dtype='<f8').tobytes()
    sink.write(struct.pack('<I',len(data))+data)

for _ in range(12):
    send(registration.imagestack_compute_registration(get(),get()),1)
    send(spot_decoding.extract_spot_traces(get(),get(),209,get(),get(),get(),float(get()),get()),2)
