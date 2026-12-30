from pathlib import Path
import math
import struct

lines = Path('smoke.in').read_text().splitlines()
r, e, cap = map(int, lines[0].split())
buf = Path('smoke.bin').read_bytes()
pos = 0
idx = 1 + r
resident = []
bsize = 769 * 40  # sizeof(Boundary)
asize = 32        # sizeof(Answer)

for _ in range(e):
    h = int(lines[idx])
    idx += 1
    seqs = lines[idx:idx + h]
    idx += h
    cuts = struct.unpack_from(f'<{h}i', buf, pos)
    pos += 4 * h
    assert all(0 < c < len(s) for c, s in zip(cuts, seqs))
    assert struct.unpack_from("<i",buf,pos)[0] in (0,1)
    pos += 4
    res_set = set(resident)
    ml, mr = [], []
    ml_s, mr_s = set(), set()
    for c, s in zip(cuts, seqs):
        L, R = (0, s[:c]), (1, s[c:])
        if L not in res_set and L not in ml_s:
            ml_s.add(L); ml.append(L)
        if R not in res_set and R not in mr_s:
            mr_s.add(R); mr.append(R)
    pos += r * (len(ml) + len(mr)) * bsize
    vals = struct.unpack_from(f'<{4 * r * h}d', buf, pos)
    pos += r * h * asize
    assert all(map(math.isfinite, vals))
    (ret_n,) = struct.unpack_from('<i', buf, pos)
    pos += 4
    assert 0 <= ret_n <= cap
    ops = [struct.unpack_from('<3i', buf, pos + 12 * j) for j in range(ret_n)]
    pos += 12 * ret_n
    nxt = []
    for sk, si, di in ops:
        assert di == len(nxt)
        if sk == 0:
            nxt.append(resident[si])
        elif sk == 1:
            nxt.append(ml[si])
        else:
            assert sk == 2
            nxt.append(mr[si])
    assert len(set(nxt)) == len(nxt)
    resident = nxt

assert pos == len(buf)
print('Interface only. Epochs', e, 'final answers', vals[:4])
