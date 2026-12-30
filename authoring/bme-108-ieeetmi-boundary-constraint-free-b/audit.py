from phantoms import *
from grade import score
import subprocess
limits=[]
for i in range(len(CASES)):
    payload,truth=create(i)
    x,ns,t,f,area,K,vol,modes,targets,bary,phases,sig=truth
    n=len(x)
    assert 200<=n<=600 and 100<=ns<=300 and len(f)<=600 and len(t)<=3500 and vol.min()>0
    assert np.array_equal(np.unique(f),np.arange(ns))
    opposite=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
    adj={}
    for nodes in t:
        for j,indices in enumerate(opposite):
            adj.setdefault(tuple(sorted(nodes[indices])),[]).append(nodes[j])
    assert {k for k,v in adj.items() if len(v)==1}=={tuple(sorted(v)) for v in f}
    assert max(map(len,adj.values()))==2
    for face in f:
        a,b,c=x[face]
        assert np.cross(b-a,c-a)@(x[adj[tuple(sorted(face))][0]]-a)<0
    U=modes.reshape(2,-1).T
    force=K@U
    raw=io.StringIO()
    np.savetxt(raw,np.vstack([force,U]))
    m,s=score(raw.getvalue(),truth)
    assert np.max(m)<1e-12 and s[0]>=.64 and s[1]<=1.36 and s[2]>=.58 and s[3]<=1.42
    lines=payload.splitlines()
    k=3+n+len(f)+len(t)
    counts=[]
    while k<len(lines):
        h,sigma,count=lines[k].split()
        count=int(count)
        assert 100<=count<=800 and .15<=float(sigma)<=2
        assert np.abs(np.loadtxt(lines[k+1:k+1+count])).max()<300
        counts.append(count)
        k+=count+1
    assert len(counts)==6 and min(phases)==-1 and max(phases)==1
    print(i,n,ns,len(t),len(f),sum(counts),round(sig,6),round(vol.sum()/1e6,3),np.round(s,5),flush=True)
    raw=subprocess.run(['/controls/standalone_bypass/register'],input=payload,stdout=subprocess.PIPE,check=True).stdout
    m,s=score(raw,truth)
    limits.append(m)
print('Independent bypass actually run separately, pooled',np.mean(limits,axis=0))
