from pathlib import Path
from textwrap import indent
d=Path(__file__).resolve().parent
a=d.parent
t=a.parents[1]/'tasks'/a.name
base=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'solution/solve.sh').read_text()
s=(d/'resolve').read_text()
def generate(src,code):
    return src.split('        # A row')[0]+indent(code,'        ')+"''')\nPY\n"
(t/'solution/solve.sh').write_text(generate(base,s))
bypass=(d/'previous/a-controls/standalone_bypass/run.sh').read_text()
(a/'a-controls/standalone_bypass/run.sh').write_text(generate(bypass,s))
approx=s.replace("response = b['flow'] * b['step'][:,:,None]", """# Approximate upstream states by a one-way population forecast.
forecast = b['prior'].mean(0)
response = np.empty_like(b['flow'])
for t in range(T):
    for pos,c in enumerate(b['order'][t]):
        u = b['order'][t,pos-1]
        mat = b['step'][t,c]*np.einsum('u,uij->ij',forecast[u],b['flow'][t,c])
        response[t,c] = mat
        forecast[c] = forecast[c] @ (mat/mat.sum(1,keepdims=True))
""")
(a/'a-controls/strong_competent_baseline/run.sh').write_text(generate(base,approx))
for name,src in {
    'independent_routing':s.replace('                if (a>>i)&1 or (h>>j)&1:\n                    continue\n', '').replace('dst = a|(1<<i), h|(1<<j)','dst = a+1,h+1').replace('full = (1<<N)-1','full = N'),
    'no_continuity':s.replace("*b['seal'][i,j]",''),
}.items():
    dest=a/'a-controls'/name
    dest.mkdir(exist_ok=True)
    path=dest/'run.sh'
    path.write_text(generate(base,src))
    path.chmod(0o775)
