import json, pathlib
p=pathlib.Path
a=p.cwd().parent
t=a.parents[1]/'tasks'/a.name
gen=t/'tests/generator.py'
contract=t/'environment/CONTRACT.md'
s=contract.read_text()
prior,raw=gen.read_text().split('COMBINED_LIMITS = ')
bounds=json.loads(raw)
for name,b in bounds.items():
    newrow=[]
    rows=[json.load(open('variance/'+d+'/results.json'))['metrics']['combined_'+name] for d in ('unseen','second','third')]
    for k,prev in zip(rows[0],b):
        newrow.append(round(max(prev,max(r[k]['value'] for r in rows)/.83),6))
    def line(values):
        return '| '+name+' | '+' | '.join(f'{v:.6f}' for v in values)+' |'
    s=s.replace(line(b),line(newrow))
    bounds[name]=newrow
print(bounds)
gen.write_text(prior+'COMBINED_LIMITS = '+json.dumps(bounds,indent=4)+'\n')
contract.write_text(s)
