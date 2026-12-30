from pathlib import Path
import json,math,shutil,re
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
rows=json.loads((a/'repair/oracle_cal/results.json').read_text())['cases'][1:]
limits=[]
for i in range(4):
    subset=rows[i:12:3] if i<3 else rows[-1:]
    limits.append([math.ceil(max(r['penalties'][j] for r in subset)*1.205*10000)/10000 for j in range(5)])
print(limits)
p=t/'tests/verify.py'
s=p.read_text()
s=s[:s.index('limits =')]+'limits = np.array(['+',\n                   '.join(map(str,limits))+'])\n'+s[s.index('logs ='):]
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().split('| Scope |')[0]
if '**Cross-time covariance**' not in s:
    s=s.replace('for each bundle.\n\nFor each axis','''for each bundle.
* **Cross-time covariance** — for every ordered bundle pair (b,c), including b = c, use (E[i,b,0] − Σ_d w[d] E[d,b,0]) × (E[i,c,2] − Σ_d w[d] E[d,c,2]). Both centers come from the full corrected ensemble. This measures how early exposure in one bundle varies with late exposure in another across histories.

For each axis''')
assert '**Cross-time covariance**' in s
s+='''| Scope | Lineage exposure | Marker prevalence | Dispersion | Change | Cross-time covariance |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
for label,row in zip(['G = 5','G = 6','G = 7','Pooled'],limits):
    s+='| '+label+' | '+' | '.join(f'{x:.4f}' for x in row)+' |\n'
p.write_text(s+'\nReward is binary. All integration, shape, numerical, probability, panel and quality checks must pass for 1.0. Any failure earns 0.0.\n')
p=t/'instruction.md'
p.write_text(p.read_text().replace('all four','all five').replace('uncertainty and changes over time','uncertainty, changes over time and the association between early and late exposures'))
for name,reps in [('strong_competent_baseline',24),('balanced128',128),('linear24',24)]:
    d=a/'a-controls'/name
    shutil.copytree(a/'a-controls/balanced_original',d,dirs_exist_ok=True)
    p=d/'panel.cpp'
    s=p.read_text()
    s=re.sub(r'double limits.*;', 'double limits[3][5] = '+str(limits[:3]).replace('[','{').replace(']','}')+';',s)
    s=s.replace('x[4]','x[5]').replace('gram(4','gram(5').replace('f<4','f<5').replace('sums(4','sums(5').replace('loss(4','loss(5').replace('next(4','next(5').replace('rep<24','rep<'+str(reps))
    s=s.replace('   x[0].push_back','''   Row cross;
   for(int b=0;b<B;b++)for(int c2=0;c2<B;c2++)
     cross.push_back((e[i][3*b]-mu[3*b])*(e[i][3*c2+2]-mu[3*c2+2]));
   x[4].push_back(cross);
   x[0].push_back''')
    if name=='linear24':s=s.replace('std::inner_product(loss.begin(),loss.end(),loss.begin(),0.)','std::accumulate(loss.begin(),loss.end(),0.)')
    p.write_text(s)
