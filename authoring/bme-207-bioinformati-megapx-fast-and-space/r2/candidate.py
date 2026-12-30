from pathlib import Path
root=Path(__file__).resolve().parent
a=root.parent
t=a.parents[1]/'tasks'/a.name
s=(root/'pilot2.cpp').read_text().replace('unsigned h=3) {','unsigned h=3,double price=68) {').replace('(h==2?210:105)','price').replace('makeLayer(sources[0])','pack(factor(sources[0]),3,158)').replace('pack(move(spill),2)','pack(move(spill),2,230)')
s=s.replace('            {\n                for(double density','            for(double density').replace('                    if(cost<dp[i].cost) dp[i]={cost,e,n,h};\n                }','                    if(cost<dp[i].cost) dp[i]={cost,e,n,h};')
lines=s.splitlines()
for i in range(len(lines)):
    if 'for(double density' in lines[i]:
        for j in range(i+1,i+9):lines[j]=lines[j][4:]
s='\n'.join(lines)+'\n'
(t/'solution'/'hibf_util.cpp').write_text(s)
