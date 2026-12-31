import json,sys
for path in sys.argv[1:]:
    try:
        o=json.loads(next(s for s in open(path) if s.startswith('{"metrics"')))
    except StopIteration:
        continue
    print(path, o['valid'],o['elapsed'],o['peak'], o['digest'][:10])
    for j,nums in enumerate(o["metrics"]+[o["pooled"]]):
        print('%2d'%j,*['%7.4f'%v for v in nums])
