import re,sys
for fn in sys.argv[1:]:
    a=[[float(q) for q in s.split()] for s in re.findall(r'\[([^\]]+)\]',open(fn).read())]
    print(fn,len(a))
    g=[[sum(v)/len(v) for v in zip(*a[i::12])] for i in range(12)]
    print('mean',*[f'{sum(v)/len(v):.6g}' for v in zip(*a)])
    print('worst',*[f'{max(v):.6g}' for v in zip(*g)])
