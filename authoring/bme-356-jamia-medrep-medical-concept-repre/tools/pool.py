import sys
from statistics import mean
def calc(r):
    v = [mean(l) for l in zip(*r)]
    v[-1] = v[-1]**.5
    return ' '.join('%7.5f'%x for x in v)
x = [[float(v)**2 for v in line.split()[2:7]] for line in open(sys.argv[1]) if len(line.split())==8]
print('n',len(x))
for i in range(12):
    print(i,calc(x[i::12]))
print('pooled',calc(x))
