from pathlib import Path
import ast,re,sys
root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
names = ['Sentence error','Miss','False support','Direction loss','Support error','Effect error']
limits = [ast.literal_eval(a) for a in re.findall(r'np.array\((\[[.0-9,]+\])\)',(task/'tests/verify.py').read_text())[:2]]
def get(f):
    text=(root/(f+'.log')).read_text().splitlines()
    return {k:list(map(float,v)) for k,*v in (line.split() for line in text if len(line.split())==7)}
def cap(f,k):
    result=limits[int(k!='pooled')].copy()
    if 'context-dense '+k in (root/(f+'.log')).read_text().splitlines():
        result[3]=.0525
    return result
def binding(f,j):
    scores=get(f)
    del scores['pooled']
    k=max(scores,key=lambda k:scores[k][j]/cap(f,k)[j])
    return k,scores[k][j],cap(f,k)[j]
def stats(f):
    r=get(f)
    p=r.pop('pooled')
    return p,[max(col) for col in zip(*r.values())]
def counts(f):
    return {k:[names[j] for j,(x,l) in enumerate(zip(v,cap(f,k))) if x>l] for k,v in get(f).items()}
if __name__=='__main__':
    for f in sys.argv[1:]:
        print(f)
        for m,l in [ (stats(f)[0],limits[0]),tuple(zip(*[binding(f,i)[1:] for i in range(6)])) ]:
            print(m,[round(100*(1-x/y),2) for x,y in zip(m,l)])
        print(counts(f))
