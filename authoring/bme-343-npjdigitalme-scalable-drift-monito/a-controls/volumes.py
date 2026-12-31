import sys
sys.path.insert(0,'/tests')
from phantom import network
for s in (733109,98162543):
    print(s, [sum(x.shape[1] for x in network(s,i)[3]) for i in range(12)])
