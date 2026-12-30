import glob,json,math
D={}
for file in glob.glob("diag-*.log"):
    for line in open(file):
        i,stat,sec,peak=json.loads(line)
        D[i]=stat
def aggregate(keys):
    v=[math.fsum(D[i][j] for i in keys) for j in range(8)]
    return [(v[j]/v[6+(j>=2)])**([.5,.5,1,1,.5,.5][j]) for j in range(6)]
if __name__=='__main__':
    for group in range(5):
        keys=[i for i in D if group==4 or i//216==group]
        if keys: print(group,len(keys),aggregate(keys))
    for name in ('strong','static','round1'):
        r=json.load(open(name+'-logs/verifier/results.json'))
        print(name,r['counts'],r.get('elapsed'),r['cases'][-6:])
