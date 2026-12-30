import numpy as np,sys
for file in sys.argv[1:]:
 a=np.array([list(map(float,line.split('[')[1].split(']')[0].split())) for line in open(file) if '[' in line])
 print(file,a.mean(0),a.mean(0)*1.225,a.max(0),a.max(0)*1.225,(a/a.mean(0)).mean(1))
