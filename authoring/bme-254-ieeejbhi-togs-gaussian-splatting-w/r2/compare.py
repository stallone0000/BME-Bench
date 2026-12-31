import sys,json
a,b=(json.load(open(f))['metrics'] for f in sys.argv[1:])
for k in a:
    print(k)
    for m in a[k]:
        x,y=a[k][m]['value'],b[k][m]['value']
        if max(x,y)/min(x,y)>.85/.76:
            print(m,round(x,6),round(y,6),round(max(x,y)/min(x,y),3))
