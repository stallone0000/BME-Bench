"""Only the two submitted module entry points execute in this process."""
import os
import io
import sys
import ctypes
import struct


def limit_reads():
    # Linux Landlock. Expose the staged package and the Python runtime.
    c = ctypes.CDLL(None, use_errno=True)
    access = 4 | 8
    rule = ctypes.c_uint64(access)
    fd = c.syscall(444, ctypes.byref(rule), 8, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "read isolation unavailable")
    for path in ('.','/usr','/opt','/etc','/dev','/sys','/proc/self'):
        if not os.path.isdir(path):
            continue
        handle = os.open(path,os.O_PATH)
        arg = ctypes.create_string_buffer(struct.pack('=Qi', access, handle))
        if c.syscall(445,fd,1,arg,0):
            raise OSError(ctypes.get_errno(), "read rule")
        os.close(handle)
    if c.prctl(38,1,0,0,0) or c.syscall(446,fd,0):
        raise OSError(ctypes.get_errno(), "read isolation")
    os.close(fd)


limit_reads()
sys.path.insert(0,os.getcwd())
pipe = os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
import numpy as np
from processing.registration import imagestack_compute_registration
from processing.spot_decoding import extract_spot_traces


def get():
    n, = struct.unpack("<I",sys.stdin.buffer.read(4))
    return np.load(io.BytesIO(sys.stdin.buffer.read(n)),allow_pickle=False)


def send(a, shape):
    if (not isinstance(a,np.ndarray) or a.dtype.kind!='f' or a.ndim!=len(shape)
            or a.shape[1:]!=shape[1:] or not 1 <= len(a) <= shape[0]):
        raise ValueError("invalid returned array")
    pipe.write(struct.pack('<I',len(a)))
    pipe.write(a.astype('<f8',copy=False).tobytes())
    pipe.flush()


while sys.stdin.buffer.read(1)==b'+':
    send(imagestack_compute_registration(get(),get()),(7,2,3))
    send(extract_spot_traces(get(),get(),int(get().item()),get(),get(),get(),
                             float(get().item()),get()),(4096,24))
