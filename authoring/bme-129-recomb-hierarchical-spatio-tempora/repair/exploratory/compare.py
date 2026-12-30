from stats import stats,math
a=stats('fast/dev.log')[0]
b=stats('validation.log')[0]
c=stats('fast/unseen.log')[0]
print([int(y[0]>x[0]) for x,y in zip(a,b)])
for rows in [a,b,[max(x,y) for x,y in zip(a,b)],c]:
 print(' '.join('%.6f'%math.sqrt(sum(x*x for x in v)/len(v)) for v in zip(*rows)))
 print(' '.join('%.6f'%max(v) for v in zip(*rows)))
for i,r in enumerate(b):print(i,' '.join('%.5f'%x for x in r))
