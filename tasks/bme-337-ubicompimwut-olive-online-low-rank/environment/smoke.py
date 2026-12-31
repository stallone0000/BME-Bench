import struct
import subprocess

frame = struct.pack('iiff', 0, 100, 0., .9)
data = frame + frame + bytes(100 * 204)
raw = subprocess.check_output(['./controller'], input=data)
assert len(raw) == 136
for rank, *g in struct.iter_unpack('i16f', raw):
    assert rank in (4, 8, 12, 16)
    assert sum(x*x for x in g) <= 78.125
    assert not any(g[rank:])
print('Two updates received')
