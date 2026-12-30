import json,gzip,pathlib
for name in ['develop','validation']:
    path=pathlib.Path('results/'+name+'.json.gz')
    d=json.load(gzip.open(path))
    for a in sum(d['interface_cohorts'],[])+[x['patient'] for x in d['recurrence_audits']]:
        for row in a['U']:
            row[0]=1-sum(row[1:])
            assert row[0]>=0.
    path.write_bytes(gzip.compress(json.dumps(d,separators=(',',':')).encode(),mtime=0))
