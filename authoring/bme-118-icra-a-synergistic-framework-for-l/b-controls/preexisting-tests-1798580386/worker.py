import sys, os, resource, ctypes
resource.setrlimit(resource.RLIMIT_AS, (3<<30,)*2)
cpus = sorted(os.sched_getaffinity(0))
start = cpus.index(ctypes.CDLL(None).sched_getcpu())
os.sched_setaffinity(0,(cpus+cpus)[start:start+2])
sys.path.insert(0, os.getcwd())
import numpy as np
from wbc.cosserat import CosseratRobot
from wbc.control_node import Controller
from wbc.runtime import Frame, Firmware

def output(x, shape):
    a = np.asarray(x)
    assert a.shape == shape and a.dtype.kind in 'iuf'
    a = a.astype(float)
    assert np.isfinite(a).all()
    return a

sizes = [(9,), (9,), (9,), (), (3,3), (31,3), (14,3), (14,2,4), (14,9), (14,3,3), (3,)]
def frames():
    while raw := sys.stdin.buffer.read(8*(1+sum(int(np.prod(s)) for s in sizes))):
        data = np.frombuffer(raw, dtype=float)
        offset = 1
        fields = []
        for shape in sizes:
            end = offset + int(np.prod(shape))
            fields.append(data[offset:end].reshape(shape) if shape else float(data[offset]))
            offset = end
        yield Frame(int(data[0]), *fields)

original_drive = Firmware.drive
def audited_drive(self, frame, body, samples=None):
    result = original_drive(self, frame, body, samples)
    if frame is current and np.array_equal(body, estimate):
        firmware_calls.append(result.copy())
    return result
Firmware.drive = audited_drive
current = estimate = None
for frame in frames():
    if frame.k == 0:
        robot = CosseratRobot.real()
        ctrl = Controller(robot)
        original = ctrl.advance
        def audit(frame, body, drive):
            assert frame is current and np.array_equal(body, estimate)
            drives.append(output(drive, (9,)))
            result = original(frame, body, drive)
            assert np.array_equal(drive, drives[-1])
            trims.append(output(result, (9,)))
            return result
        ctrl.advance = audit
    drives, trims, firmware_calls = [], [], []
    correction = output(robot.observe(frame), (31,3))
    current = frame
    estimate = frame.prior + correction
    body = np.frombuffer(estimate.tobytes(), float).reshape(31,3)
    trim = output(ctrl.forward(frame, body), (9,))
    assert len(drives) == len(trims) == 1 and np.array_equal(trim, trims[0])
    assert any(np.array_equal(x, drives[0]) for x in firmware_calls)
    sys.stdout.buffer.write(estimate.tobytes()+drives[0].tobytes()+trim.tobytes())
    sys.stdout.buffer.flush()
