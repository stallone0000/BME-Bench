import numpy as np
x=np.loadtxt('/study/qual.log')[:,1:]/[.0256,.00575,.00270,.00378,.00685,.01375]
for j in np.argsort(-x[:,3])[:14]:print(j,x[j].round(2))
print('marker')
for j in np.argsort(-x[:,4])[:10]:print(j,x[j].round(2))
