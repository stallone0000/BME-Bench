import json, sys
for path in sys.argv[1:]:
    print(path)
    d=json.load(open(path))
    print(d['families'])
    rows=[c for c in d['cases'] if c.get('bounds')]
    err=[c for c in d['cases'] if c.get('error')]
    if err:print(len(err),err[0])
    if rows:
        print('worst',max(c['bounds'][0] for c in rows),min(c['bounds'][1] for c in rows),max(c['bounds'][2] for c in rows))
    for f in d['families']:
        vs=[c.get('value') for c in d['cases'] if 'limit' in c and c['family']==f]
        if vs:print(f,*[round(v,7) if v else '-' for v in vs])
