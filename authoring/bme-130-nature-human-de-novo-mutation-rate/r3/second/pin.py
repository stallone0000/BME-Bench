from readlog import read,Path
t=Path('../../../tasks')/Path.cwd().parent.name
p=t/'tests/score.py'
s=p.read_text().split('LIMITS')[0]
rows=[]
for a,b,c in zip(*(read(k)['gates'] for k in ('pilot','calibrate','third'))):
    if a['name']=='Inheritance': rows.append([a['family']])
    v=[x['value'] for x in (a,b,c)]
    rows[-1].append(format(max(sum(v)/2.4,max(v)/.849),'.5f'))
limits='LIMITS = np.array([\n'+''.join('    ['+', '.join(row[1:])+'],\n' for row in rows)+'])\n'
p.write_text(s+limits+'\n\ndef contribution'+p.read_text().split('def contribution')[1])
s=Path('original/CONTRACT.md').read_text().split('| Tracts |')[0]
s=s.replace('## Results and hard constraints',Path('design.md').read_text()+'## Results and hard constraints').replace('There are four hidden cohorts of 216 chromosomes each.', 'There are 640 chromosomes.').replace('Each cohort and the pooled set','Each factor level and the pooled set')
(t/'environment/CONTRACT.md').write_text(s+''.join('| '+' | '.join(row)+' |\n' for row in rows))
