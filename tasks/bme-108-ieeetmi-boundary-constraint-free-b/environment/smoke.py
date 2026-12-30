"""Tiny interface check, with no fit or physics grading."""
from subprocess import run
import numpy as np

case = b"""4 4 1 4 2 1 0.45 0.01
0 0 1
0 1 0
0 0 0
30 0 0
0 30 0
0 0 30
0 1 2 3
0 2 1
0 1 3
0 3 2
1 2 3
-1 1 3
7 7 0
8 9 0
10 10 10
1 1 3
0 8 7
8 9 0
10 10 10
"""
if __name__ == '__main__':
    run(['make','-j1'],check=True)
    out=run(['./register'],input=case,stdout=-1,check=True).stdout
    arr=np.asarray(out.split(),float).reshape(2,12,2)
    assert np.isfinite(arr).all()
    print('Interface OK')
