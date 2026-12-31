exec(open('check.py').read().split('for label in')[0])
import sys
for n in sys.argv[1:]:
 d=json.load(open(n+'.json'))
 for scope in locks:
    print(n,scope,[(k,round(100*(1-d[scope][k]/b),3)) for k,b in locks[scope].items()])
