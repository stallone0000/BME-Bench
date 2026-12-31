import json,glob,re
for f in sorted(glob.glob('runs/*.log')):
    lines=open(f).read().splitlines()
    if lines and lines[0].startswith('{'):
        doc=json.loads(lines[0])
        print(f,lines[1],doc['digest'][:8])
        print("mean ",*[round(x,5) for x in doc['pooled']])
        print("worst",*[round(max(col),5) for col in zip(*doc['regimes'])])
