from summary import *
from itertools import combinations
names=['dev0','dev1','unseen0','fresh','hold1','hold2']
data=[scores(n) for n in names if (here/n/'results.json').exists()]
for l in range(1,4):
 for ids in combinations(range(1,6),l):
    vals=[[statistics.mean(x) for x in zip(*(d[i] for i in ids))] for d in data]
    print(ids,' '.join('%5.1f'%(100*(max(col)/min(col)-1)) for col in zip(*vals)))
