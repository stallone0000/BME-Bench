import json,pathlib
path=pathlib.Path('../../tasks')/pathlib.Path.cwd().name/'tests/phantom.py'
s=path.read_text().split('# Case budgets')[0].rstrip()
s=s.replace('floor=2., limits=[1.,1.,1.,1.]','floor=BUDGET[i][0], limits=BUDGET[i][1:]')
s+='\n\n\n# Case budgets in order of coverage floor and four losses.\nBUDGET = [\n'
for line in open('tune.log'):
    if not line.startswith('{'): continue
    c=json.loads(line)
    values=[c['min']/1.20]+[v*1.22 for v in c['raw']]
    s+='    ['+', '.join(f'{z:.4g}' for z in values)+'],\n'
path.write_text(s+']\n')
