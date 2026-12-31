import numpy as np
from engine import predict

shape = (10,16,16)
z,y,x = np.indices(shape)
ct = (30+35*(x<7)-20*(y>10)).astype('f')
marks = np.zeros(shape,'B')
marks[4,4,2:5] = 1
marks[5,12,8:12] = 2
marks[3,6,9:11] = 3
p,d = predict(ct, marks, (3.,2.,2.), (100*(z//4)+10*(y//5)+x//5).astype('i'))
assert p.shape == (3,*shape) and d.shape == shape and np.isfinite(d).all()
print('Interface OK')
