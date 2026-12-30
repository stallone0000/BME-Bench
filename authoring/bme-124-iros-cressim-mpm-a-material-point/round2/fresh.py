"""New drive perturbations on the independent acquisition panel, no fit access."""
from pathlib import Path
import random,math,subprocess,json
rng=random.Random(9182307)
for i in range(12):
    d=json.load(open(f'/panel/{i}.json'))
    x=d['replay'].split()
    n,m,T=map(int,x[:3])
    for j in range(2):
        phase=rng.uniform(-math.pi,math.pi)
        cycles=rng.uniform(1,4)
        for k in range(T):
            q=6+6*n+m+44*k+13*j+7
            gain=.96+.04*math.sin(phase+2*math.pi*cycles*k/T)
            for l in range(q,q+6): x[l]=str(float(x[l])*gain)
    def forward(p):
        y=list(map(float,subprocess.check_output(['/ref/bench'],input=(' '.join(x+p)+'\n').encode()).split()))
        assert len(y)==2+84*T+n*12 and .65<=y[0]<=1<=y[1]<=1.45
        return y
    d['replay']=' '.join(x)+'\n'
    d['target']=forward(list(map(str,d['p'])))
    d['nominal']=forward(['2.5']*4+['.41']*2+['1.58']*2+['.1925']*2)
    Path(f'/fresh/{i}.json').write_text(json.dumps(d,allow_nan=False))
