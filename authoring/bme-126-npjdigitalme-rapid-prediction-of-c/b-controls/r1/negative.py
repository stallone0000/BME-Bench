from pathlib import Path
import tempfile,sys
with tempfile.TemporaryDirectory() as scratch:
    sys.argv=['verify.py',scratch]
    exec(Path('/tests/verify.py').read_text().split('try: main()')[0])
    (base/'out').mkdir()
    c,t=generate(0)
    f,d,g,W,a,S,y=t
    p=Tissue(c).set(d,g)
    root,risk,maps=p.plans(f)
    k=risk.argmin(1)
    lead=c['leads'][risk.min(1).argmin()]
    known=dict(focus=f,lead=lead,d=d,recovery=g,offset=a,skew=S,picks=y,coeff=p.A,program=k,
               maps=np.vstack([root]+[maps[j,v] for j,v in enumerate(k)]))
    def run(label,expect,**kw):
        rows.clear()
        np.savez(base/'out/0.npz',**(known|kw))
        try:
            errors=score(0,c,t)
            good=all(x['passed'] for x in rows) and all(errors<pool)
        except (ValueError,KeyError):good=False
        assert good==expect,label
        print(label,'accepted' if good else 'rejected')
    run('exact truth',True)
    run('within edge tolerance',True,coeff=p.A+9e-8)
    run('edge tolerance exceeded',False,coeff=p.A+1.1e-7)
    run('map tolerance exceeded',False,maps=known['maps']+1.1e-5)
    run('bank shift',False,skew=S+2e-8)
    run('fractional rank',False,picks=y+.1)
    run('illegal rank',False,picks=y+4)
    run('infeasible program',False,program=np.full_like(k,4))
    run('all-standard suboptimal',False,program=np.zeros_like(k))
    run('wrong lead',False,lead=c['leads'][risk.min(1).argmax()])
    run('nonfinite',False,offset=a*np.nan)
    run('shape',False,d=d[:,None])
    run('object',False,d=d.astype(object))
    run('complex',False,d=d.astype(complex))
    run('oversize',False,maps=np.zeros(700000))
    run('out of range gain',False,recovery=np.full_like(g,.81))
    run('zero conduction',False,d=np.zeros_like(d))
