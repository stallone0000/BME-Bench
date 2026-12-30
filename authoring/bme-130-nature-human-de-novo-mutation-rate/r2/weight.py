from pathlib import Path
p=Path('tests/grade.py')
p.write_text(p.read_text().replace('candidate=r.candidate','candidate=r.candidate,focus=r.focus'))
p=Path('tests/score.py')
s=p.read_text()
s=s[:s.index('limits=')]+'''limits=np.ones((5,6))
'''+s[s.index('axes='):]
s=s.replace('    inh=((joint-np.eye(4)[2*y[:-1]+y[1:]])**2).sum()','''    target=np.maximum(raw.focus[:-1],raw.focus[1:])
    weight=np.where(np.arange(n)==target[:,None],8.,1.)[...,None]
    inh=(weight*((joint-np.eye(4)[2*y[:-1]+y[1:]])**2).sum(-1)).sum()''')
s=s.replace('cross=((d-', 'cross=(weight*(d-').replace('shared,d.size','shared,2*weight.sum()').replace('[0,1,4]','[0,1,4,5]')
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().split('| Tracts |')[0]
s=s.replace('* **Inheritance**','''For the first two losses give an interval weight 8 for a child nominated by `focus` at either endpoint. Give it weight 1 for every other child. Both sides get that weight. A nomination at both ends still gives weight 8. These weights prioritize localization at candidate tracts. Each weighted mean divides the sum of weighted contributions by the sum of weights over intervals, children and sides.

* **Inheritance**''')
s=s.replace('square root of the mean of those sums','square root of the weighted mean of those sums').replace('root mean squared error of interval','root weighted mean squared error of interval').replace('There is no square root.','Take the square root of this ratio.')
p.write_text(s)
