import json, pathlib, re, statistics
p=pathlib.Path
a=p.cwd().parent
t=a.parents[1]/'tasks'/a.name
x=[json.load(open('pilot/'+r+'/results.json'))['metrics'] for r in ('dev','unseen','second','third')]
gen=t/'tests/generator.py'
contract=t/'environment/CONTRACT.md'
s=contract.read_text()
prior=gen.read_text().split('COMBINED_LIMITS = ')[0]
bounds={}
for key in [r for r in x[0] if r.startswith('combined')]:
    name=key.split('_')[1]
    row=[]
    for m in x[0][key]:
        values=[r[key][m]['value'] for r in x]
        ceiling=max(statistics.mean(values)/(.795 if name=='pooled' else .74),max(values)/.82)
        row.append(round(ceiling,6))
    bounds[name]=row
    label='| '+name+' | '
    s=s.replace(label+' | '.join(f"{x[0][key][m]['limit']:.6f}" for m in x[0][key])+' |',label+' | '.join(f'{v:.6f}' for v in row)+' |')
print(bounds)
gen.write_text(prior+'COMBINED_LIMITS = '+json.dumps(bounds,indent=4)+'\n')
contract.write_text(s)
