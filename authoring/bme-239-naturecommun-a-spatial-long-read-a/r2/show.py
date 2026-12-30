import sys,json
for arg in sys.argv[1:]:
    d=json.load(open(arg+'/results.json'))
    print(arg,d['runtime_sec'],d['reward'],d['fatal_error'])
    for k,v in d.get('metrics',{}).items():
        if k=='wash':print('        '+' '.join(f'{x:>9}' for x in v))
        print(f'{k:<8}'+' '.join(f'{x:9.5f}' for x in v.values()))
