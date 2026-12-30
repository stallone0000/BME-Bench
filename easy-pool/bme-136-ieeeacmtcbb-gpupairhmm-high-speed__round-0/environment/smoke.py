from pathlib import Path
import math
import struct

buf = Path('smoke.bin').read_bytes()
cuts = struct.unpack_from('<2i', buf)
seq = Path('smoke.in').read_text().splitlines()[2:]
assert all(0 < k < len(s) for k,s in zip(cuts,seq))
nf = len({s[:k] for k,s in zip(cuts,seq)}) + len({s[k:] for k,s in zip(cuts,seq)})
assert len(buf) == 8 + nf*385*16 + 32
values = struct.unpack_from('<4d', buf, len(buf)-32)
assert all(map(math.isfinite,values))
print('Interface only. Cuts', cuts, 'answers', values)
