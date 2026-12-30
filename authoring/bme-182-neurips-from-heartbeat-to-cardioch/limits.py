"""Print the proposed limits from four calibration runs without modifying the task."""
from stats import *
from statistics import mean
names=sys.argv[1:] or ['tuned1','tuned2','tuned3','release_fresh1']
data=[matrix(result(n))[0] for n in names]
rows=[list(zip(*r)) for r in zip(*data)]
digits=[5,5,3,4,1,6]
limits=[]
for i,row in enumerate(rows):
    def limit(col,scale):
        l,h=min(col),max(col)
        target=mean(col)/.792
        if i==6: target=min(mean(col)/.82,mean(x[scale] for x in limits)*.993)

        return round(max(h/.845,min(l/.761,target)),digits[scale])
    limits.append([limit(c,k) for k,c in enumerate(row)])
for row,lim in zip(rows,limits):
    print(lim,' '.join('%4.1f-%4.1f'%(100*(1-max(c)/x),100*(1-min(c)/x)) for c,x in zip(row,lim)))
print('pooled vs individual', [round(100*(1-v/mean(c)),2) for v,c in zip(limits[-1],zip(*limits[:-1]))])
