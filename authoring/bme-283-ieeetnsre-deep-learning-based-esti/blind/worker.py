import os
import sys
sys.path.insert(0,os.getcwd())
import numpy as np
import pipeline
with open('inputs','rb') as f:
    for _ in range(int(sys.argv[1])):
        inputs = [np.fromfile(f,'<f8',count=int(np.prod(shape))).reshape(shape) for shape in
                  [(2048,3,6),(2048,3,4),(2048,2),(1536,3,6),(1536,2)]]
        sys.stdout.buffer.write(np.asarray(pipeline.run(*inputs),dtype='<f8').tobytes())
