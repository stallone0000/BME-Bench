import re,sys,numpy as np
def load(path):
 return np.array([np.fromstring(line.split('[')[1].split(']')[0],sep=' ') for line in open(path) if line[0].isdigit()]).reshape(-1,3,6).mean(1)
a=load('/devsrc/ref.log')
for path in sys.argv[1:]:
 b=load(path)
 print(path, b.round(4),b.mean(0))
 print('worst failures', (b>a.max(0)*1.21).sum(1), 'cross pooled', (b>a.mean(0)*1.21).sum(1))
