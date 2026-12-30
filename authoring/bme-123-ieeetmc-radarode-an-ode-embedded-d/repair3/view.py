import statistics as s,sys,json
def avg(x):return [s.mean(v) for v in zip(*x)]
def show(x):return ' '.join('%.5f'%(a*b) for a,b in zip(x,[1,1,1,1000,1000]))
for f in sys.argv[1:]:
 x=[c['errors'] for c in json.load(open(f))['cases'] if 'errors' in c] if f.endswith('.json') else [list(map(float,l.split())) for l in open(f)]
 print(f,len(x))
 for j in range(0,len(x),9):print(j//9,show(avg(x[j:j+9])))
 print(show(avg(x)),[round(100*(1-a/b),2) for a,b in zip(avg(x),[.79,1.1,.975,.0116,.00238])])
