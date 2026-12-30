import os,json,pathlib,statistics,sys
t=pathlib.Path(os.environ['t'])
def values(name):
    d=json.load(open('motion/'+name+'/results.json'))
    print(name,d['counts'],d['seconds'])
    x=[c['value'] for c in d['cases'] if 'value' in c]
    return x
a,b=map(values,('c5','c6'))
old=list(map(float,open('motion/original-limits').read().split()))
limits=[]
for k,(x,y,u) in enumerate(zip(a,b,old)):
    z=min(u, max(max(x,y)/.831,min(min(x,y)/.73,max(max(x,y)/.818,(x+y)/1.58))))
    limits.append(round(z,6))
    if k%6==0: print('\n',k//6,end=' ')
    print('%5.1f/%5.1f'%(100-100*x/z,100-100*y/z),end=' ')
print()
for k in [54,57,72,75]:print(k,a[k],b[k],old[k])
if 'write' in sys.argv:
    assert len(limits)==78
    rows=[['%.6f'%v for v in limits[i:i+6]] for i in range(0,78,6)]
    (t/'tests/limits').write_text(''.join(' '.join(row)+'\n' for row in rows))
    p=t/'environment/CONTRACT.md'
    s=p.read_text().split('| Pool |')[0]
    p.write_text(s+''.join('| '+str(i or 'Pool')+' | '+' | '.join(row)+' |\n' for i,row in enumerate(rows)))
