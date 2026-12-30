"""One persistent array-only worker per target stage."""
import ctypes
import os
import io
import sys
import random
import struct
import numpy as np
import torch


def isolate(folder):
    # Restrict reads to runtime libraries and the two submitted modules.
    libc = ctypes.CDLL(None, use_errno=True)
    def checked(result):
        if result < 0:
            raise OSError(ctypes.get_errno(), 'file access policy')
        return result
    read = 4 | 8  # LANDLOCK_ACCESS_FS_READ_FILE | READ_DIR
    rules = checked(libc.syscall(444, struct.pack('Q',read), 8, 0))
    for path in ('/usr','/etc','/dev','/proc/cpuinfo','/sys/devices/system/cpu',folder):
        fd = os.open(path,os.O_PATH)
        checked(libc.syscall(445,rules,1,struct.pack('Qi',4 if path=='/proc/cpuinfo' else read,fd),0))
        os.close(fd)
    checked(libc.prctl(38,1,0,0,0))
    checked(libc.syscall(446,rules,0))
    os.close(rules)


if __name__ == '__main__':
    role, folder = sys.argv[1:]
    sink = os.fdopen(os.dup(1),'wb')
    os.dup2(2,1)
    isolate(folder)
    sys.path.insert(0,folder)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    if role == 'cal':
        from dataset import Calibration
    else:
        from model import Target
    stream = sys.stdin.buffer
    while stream.read(1)==b'+':
        args = [np.load(io.BytesIO(stream.read(struct.unpack('Q',stream.read(8))[0])),allow_pickle=False) for _ in range(3 if role=='cal' else 7)]
        if role=='cal':
            output = Calibration(*args).estimate()
            shape = (len(args[0]),60,16)
        else:
            args[3] = int(args[3])
            output = Target(len(args[0]))(*args)
            shape = (len(args[4]),33,len(args[0]))
        if type(output) is not np.ndarray or output.shape != shape or output.dtype != np.float32:
            raise ValueError(f'expected float32 ndarray {shape}')
        sink.write(output.tobytes())
        sink.flush()
