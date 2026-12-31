import ast
from pathlib import Path
import sys
import numpy as np
from modules import ODEFunc, PhaseWarpModule, SpiralConv
from cohort import cohort
from assess import metrics
from estimate import recover

counter = {}


def record(frame, event, arg):
    if event != 'call':
        return
    owner = frame.f_locals.get("self")
    key = frame.f_code.co_name
    if isinstance(owner, (ODEFunc, PhaseWarpModule, SpiralConv)) and key == "forward":
        key = type(owner).__name__+'.forward'
    elif key not in ('second_difference', 'reconstruction_metric_sums', '_polyline_length_bvtc'):
        return
    counter[key] = counter.get(key, 0)+1


sys.setprofile(record)
data, target, clock = next(cohort(1287))
z, offsets = recover(data)
row, valid = metrics(data, target, clock, z, offsets)
sys.setprofile(None)
print(counter)
print("error", row, "valid", valid)
assert valid and len(counter) == 6
