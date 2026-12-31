from pathlib import Path
import json, math, statistics
here=Path(__file__).resolve().parent
a=here.parent
t=a.parents[1]/'tasks'/a.name
labels=["Pooled","Low slip","High slip","Strong attenuation","Mild attenuation","High precision"]
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
reps=['fresh','hold1','hold2']
def read(name):
    return json.loads((here/name/'results.json').read_text())
def reward(name):
    return float((here/name/'reward.txt').read_text())
def scores(name):
    m=read(name)['metrics']
    return [[r[k] for k in 'ABCDEF'] for r in (m['pooled'],*m['regimes'].values())]
def average(names):
    return [[statistics.mean(col) for col in zip(*group)] for group in zip(*(scores(n) for n in names))]
limit=[list(map(float,line.strip(' |').split('|')[1:])) for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| ') and line.count('|')==8 and 'µm' not in line]
def margin(rows):
    return [[100*(1-x/y) for x,y in zip(row,cap)] for row,cap in zip(rows,limit)]
def stats(rows):
    vals=sum(margin(rows),[])
    return min(vals),max(vals)
def table(rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [rows[0],['---']*len(rows[0]),*rows[1:]])+'\n\n'
def numtable(rows):
    return table([['Scope',*'ABCDEF']]+[[key,*[f'{x:.7f} ({y:.2f}%)' for x,y in zip(r,m)]] for key,r,m in zip(labels,rows,margin(rows))])
def failures(name):
    return [''.join(c['detail']['violations']) or '–' for c in read(name)['cases'] if c['name'].endswith('_regime_sla')]
def outliers(rows):
    return [f'{l} {k} {x:.2f}%' for l,row in zip(labels,margin(rows)) for k,x in zip('ABCDEF',row) if x<15 or x>24]
if __name__=='__main__':
    for n in ['dev',*reps,*controls]:
        if not (here/n/'results.json').exists(): continue
        print(n,reward(n),read(n)['metrics']['elapsed_sec'],failures(n) if n in controls else outliers(scores(n)))
    held=[n for n in reps if (here/n/'results.json').exists()]
    print('Validation aggregate',stats(average(held)),outliers(average(held)))
