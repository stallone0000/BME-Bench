from prove import *
for folder in sorted(here.glob('*/results.json')):
    if folder.parent.name in ('oracle-cal1','oracle-cal2','oracle-probe'):continue
    d=json.loads(folder.read_text())
    print(folder.parent.name,d['reward'],d['resource_usage'])
    if not 'pooled' in d:continue
    for k,row in matrix(d).items():
        print(k,*['%.2f'%(100*(1-row[m]/d['ceilings'][k][m])) for m in axes])
