import sys
for f in sys.argv[1:]:
 vals=[list(map(float,l.split('[')[1].split(']')[0].split())) for l in open(f) if '[' in l]
 for op in (lambda v:sum(v)/len(v),max):
    print(f,[round(op(v),6) for v in zip(*vals)])
