from pathlib import Path
import subprocess, json, tempfile
a=Path(__file__).resolve().parent
root=a.parents[1]
old=root/'easy-pool'/(a.name+'__round-1')
winner=a/'a-controls/r1_winner'
arch=json.loads(next(root.glob('synth/harbor-jobs/*gpup-r1-a1-1798601409/*__*/verifier/results.json')).read_text())
assert arch['reward']==1
with tempfile.TemporaryDirectory() as d:
    tmp=Path(d)
    subprocess.run(['python3','-B',old/'tests/gen_workloads.py',tmp],check=True)
    s=(a/'r2-probe.cpp').read_text().replace('if(p.resume)','if(false)').replace('31+l[i-i%4]', 'l[i-i%4]')
    s=s[:s.index('     printf')]+'''     for(double x:v) printf("%.0f ",x);
     printf("%.0f\\n",z[0]);
''' + s[s.index('     fill(v.begin()'):]
    (tmp/'check.cpp').write_text(s)
    subprocess.run(['g++','-w','-O3','-std=c++17','-I'+str(old/'environment'),'-DPLAN="'+str(winner/'tuningconfigs.hpp')+'"',tmp/'check.cpp','-o',tmp/'check'],check=True)
    lines=subprocess.check_output([tmp/'check'],stdin=open(tmp/'suite12.in')).decode().splitlines()
    expected=[c['detail']['metrics'] for c in arch['cases'] if 'metrics' in c['detail']]
    vals=[list(map(int,l.split())) for l in lines]
    vals.append(list(map(sum,zip(*vals))))
    assert len(vals)==len(expected)==13
    for j,((N,F,G,V2,S,W,C,U),e) in enumerate(zip(vals,expected)):
        for k,(num,den) in dict(L=(F,N),R=(G,N),M=(U,V2),S=(S,N),W=(W,F+G),C=(C,V2)).items():
            assert (num,den)==(e[k]['num'],e[k]['den']),(j,k,num,den,e[k])
        print(j+1,'match',N,F,G,V2,S,W,C,U)
    print('All 78 archived numerators and denominators reproduced exactly.')
