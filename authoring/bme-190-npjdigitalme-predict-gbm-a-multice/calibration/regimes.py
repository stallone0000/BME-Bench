import sys,re,statistics as stat
s=open(sys.argv[1]).read()
data=[(int(i),list(map(float,g.split()))) for i,g in re.findall(r'^(\d+) \[([^\]]+)\]',s,re.M)]
def mean(mat):return [round(stat.mean(t),5) for t in zip(*mat)]
means=[]
for j in range(12):
 m=mean([v for i,v in data if i==j]); means.append(m);print(j,m)
print(mean(means))
print(list(map(max,zip(*means))))
