import os, sys, resource
resource.setrlimit(resource.RLIMIT_AS,(3<<30,)*2)
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
sys.path.insert(0,os.getcwd())
import numpy as np
from wbc.runtime import Frame, Firmware
from wbc.control_node import Controller
from wbc.cosserat import CosseratRobot
from unittest.mock import patch

def array(x,shape):
    a=np.asarray(x)
    if a.shape!=shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError('invalid output')
    return a.astype(float)

shapes=[(9,)]*3+[(3,3),(31,3),(14,3),(14,2,4),(14,9),(14,3,3),(3,),(2,3)]
while True:
    header=sys.stdin.buffer.read(16)
    if not header: break
    k,w=np.frombuffer(header,'d')
    fields=[np.frombuffer(sys.stdin.buffer.read(8*int(np.prod(s))),'d').reshape(s) for s in shapes]
    f=Frame(int(k),*fields[:3],float(w),*fields[3:])
    if k==0:
        robot=CosseratRobot.real()
        ctrl=Controller(robot)
    body=f.prior+array(robot.observe(f),(31,3))
    body.setflags(write=False)
    advance,drive=ctrl.advance,Firmware.drive
    records=[]
    def trace(self,frame,body,samples=None):
        value=drive(self,frame,body,samples)
        records.append((frame,body,value.copy()))
        return value
    called=[]
    def check(frame,body,drive):
        if frame is not f or not np.array_equal(body,expected) or not any(
            x is f and np.array_equal(y,expected) and np.array_equal(z,drive) for x,y,z in records):
            raise ValueError('drive path')
        called.append(array(drive,(9,)))
        result=advance(frame,body,drive)
        called.append(array(result,(9,)))
        return result
    expected=body.copy()
    with patch.object(Firmware,'drive',trace),patch.object(ctrl,'advance',check):
        trim=array(ctrl.forward(f,body),(9,))
    if len(called)!=2 or not np.array_equal(called[1],trim) or not np.array_equal(body,expected):
        raise ValueError('advance count or mutation')
    sys.stdout.buffer.write(np.r_[body.ravel(),called[0],trim].tobytes())
    sys.stdout.buffer.flush()
