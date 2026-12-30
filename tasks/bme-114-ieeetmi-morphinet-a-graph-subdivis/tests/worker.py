import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import driver
for i in range(12):
    with np.load(f'{i}.npz',allow_pickle=False) as archive:
        result = driver.run(dict(archive))
    with open(f'out/{i}', 'xb') as output:
        for array in result:
            np.asarray(array, dtype='<f8', order='C').tofile(output)
