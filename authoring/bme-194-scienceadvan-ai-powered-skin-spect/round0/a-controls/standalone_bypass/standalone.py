"""Independent executable for the same input and binary outputs."""
from pathlib import Path
import sys
import numpy as np


def read(f):
    a = np.fromfile(f, dtype=">i4", count=3)
    return np.fromfile(f, dtype=">f4", offset=12).reshape(*a).transpose(1,0,2)[::-1]


for d in Path(sys.argv[1]).glob("sample-*"):
    obj = np.load(d/"optics.npz")
    g = np.median(obj["witness"],axis=0)
    dark = np.fromfile(d/"dark.dpic",dtype=">f8",offset=8).reshape(-1,1,100)
    R = (read(d/"scan.dat")-dark)/(read(d/"white.dat")*g)
    p = (-np.log(R.clip(.05,1)) @ np.linalg.pinv(obj["basis"].T)).clip(.01,.99)
    z = p[...,2:4].sum(-1,keepdims=True)
    p[...,2:4] *= z.clip(.11,.99)/z
    p.astype("<f8").tofile(d/"coeff")
    g.astype("<f8").tofile(d/"gain")
