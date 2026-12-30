import sys
sys.path.insert(0,'.')
import numpy as np
import driver

for line in sys.stdin:
    with np.load('input.npz',allow_pickle=False) as data:
        coarse,dense = driver.run(dict(data))
    np.savez('output.npz',coarse=coarse,dense=dense)
    open('done','xb').close()
