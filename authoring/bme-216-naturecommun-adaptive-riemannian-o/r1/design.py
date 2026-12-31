from summary import *
groups=[(1,2,3,4,5),(1,2,4),(3,5),(2,5),(1,3,4),(1,2,3)]
labels=['Pooled','Low slip','High slip','Strong attenuation','Mild attenuation','High precision']
def group(rows):
 return [[statistics.mean(rows[i][j] for i in g) for j in range(6)] for g in groups]
devs=['dev0','dev1','unseen0','fresh','hold1','hold2']
data=[group(scores(n)) for n in devs if (here/n/'results.json').exists()]
caps=[]
for i,r in enumerate(zip(*data)):
    line=[]
    for j,c in enumerate(zip(*r)):
        cap=statistics.mean(c)/(.816 if i==0 else .803)
        cap=max(max(c)/.846,min(cap,min(c)/.764))
        line.append(float(f'{cap:.4g}'))
    caps.append(line)
def show(row):
 for i,(vals,limits) in enumerate(zip(row,caps)):
    print(labels[i], *['%.2f'%(100*(1-x/y)) for x,y in zip(vals,limits)])
caps[1][4] = .00142  # tighter low-slip cycle cap after inverse refinement
if __name__=='__main__':
 print(caps)
 for d in data:show(d)
