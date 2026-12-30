import json,subprocess,math,hashlib,pathlib
for base in ['dev','fresh']:
    for i in range(12):
        d=json.load(open(f'/panels/{base}/{i}.json'))
        def fit():return subprocess.check_output(['./bench','fit'],input=d['fit'].encode())
        raw=fit()
        if i in [0,11]:assert raw==fit()
        v=list(map(float,raw.split()))
        n=len(d['phase'])
        assert len(v)==10+2*n
        lag=math.sqrt(sum((a-b)**2 for a,b in zip(v[10:10+n],d['phase']))/n)
        errors=sum(a!=b for a,b in zip(v[10+n:],d['bank']))
        print(base,i,lag,errors,hashlib.sha256(raw).hexdigest(),flush=True)
