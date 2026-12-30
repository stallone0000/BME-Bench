from header import *
for a in sys.argv[1:]:
 if not Path(a+'/results.json').exists():continue
 d=json.loads(Path(a+'/results.json').read_text())
 print(a,d['reward'],round(d['elapsed_sec'],1),d['counts'])
 for c in d['cases']:
    if 'fidelity' in c['family']:
        x=c['detail']
        if x['value'] is not None:print(c['name'],round(x['value'],6),x['limit'],round(x['headroom_pct'],3))
    elif not c['passed']: print(c['name'],str(c['detail'])[:310])
