import json
import sys
import struct
import numpy as np
sys.path.insert(0, '/workspace')
from core import fim, modules, utils

seen = set()
def watch(obj, name):
    func = getattr(obj, name)
    def call(*args, **kwargs):
        seen.add(name)
        return func(*args, **kwargs)
    setattr(obj, name, call)

for obj, method in [(utils, 'tokenizer'), (fim.SegmentBatch, 'apply'),
                    (fim.SpanBatch, 'split_sequences'), (modules, 'calibrate'),
                    (modules.PositionBlock, 'forward')]:
    watch(obj, method)

for rows, spans, key in json.load(sys.stdin):
    seen.clear()
    ids, pos = fim.pack(rows, spans)
    for v in ids, pos:
        if type(v) is not np.ndarray or v.dtype != np.int64 or v.ndim != 1 or not v.flags.c_contiguous:
            raise ValueError('packing interface')
    prefix = ids.tobytes() + pos.tobytes()
    blob = modules.compress(ids, pos, key)
    if len(seen) != 5 or type(blob) is not bytes:
        raise ValueError('integration or archive interface')
    sys.stdout.buffer.write(struct.pack('<II', len(ids), len(pos)) + prefix + blob)
