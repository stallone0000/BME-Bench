import sys,pickle,socket
import numpy as np
sock=socket.socket(fileno=int(sys.argv[1]))
sys.path.insert(0,sys.argv[2])
if sys.argv[3]=='cal':
    from engine.factors import calibrate
else:
    from engine.optimization import Optimization
stream=sock.makefile('rb')
while True:
    try: args,shapes=pickle.load(stream)
    except EOFError: break
    if len(args)==5:
        out=calibrate(*args)
        if len(out)!=3: raise ValueError()
    else:
        out=(Optimization(args[0]).plan(*args[1:]),)
    buf=[]
    for val,shape in zip(out,shapes,strict=True):
        arr=np.asarray(val)
        if arr.shape!=shape or arr.dtype.kind not in 'iuf': raise ValueError()
        buf.append(arr.astype('<f8').tobytes())
    sock.sendall(b''.join(buf))
