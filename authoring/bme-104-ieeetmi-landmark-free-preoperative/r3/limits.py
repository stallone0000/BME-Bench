from pathlib import Path
lim=[[.68,.110,.085,.0825,.325,.138],[.74,.112,.0865,.0835,.333,.142],[.769,.114,.088,.085,.34,.145]]
p=Path('tests/grade.py')
s=p.read_text()
s=s[:s.index('limits=')]+'limits=np.array('+str(lim).replace('], [','],\n                 [')+')\n'+s[s.index('metrics='):]
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().splitlines()
for i,v in enumerate(zip(*lim)):
 k=next(j for j,x in enumerate(s) if x.startswith('| Initial placement'))+i
 s[k]=s[k].split('|')[0]+'|'+s[k].split('|')[1]+'| '+' | '.join(map(str,v))+' |'
p.write_text('\n'.join(s)+'\n')
