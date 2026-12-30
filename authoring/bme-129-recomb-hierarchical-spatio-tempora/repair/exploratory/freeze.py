from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
p=t/'tests/cohort.py'
s=p.read_text().replace('38052 + site * 181','38052 + site * 181 if kind == "stripe" else 843163 + site * 307')
p.write_text(s)
pool=[0.0304,0.00935,0.0354,0.0129,0.01465,0.0108]
local=[0.035,0.01184,0.0414,0.0164,0.0193,0.0149]
p=t/'tests/check.py'
s=p.read_text()
import re
for key,value in [('pool',pool),('local',local)]:
    s=re.sub('^'+key+' = .*',key+' = '+str(value),s,flags=re.M)
s=s.replace("            add(name,all(x<=y for x,y in zip(row,local)),scores=dict(zip(axes,row)))",'''            factor = 6*r['width']/(5*r['length'])
            caps = [v*factor if j in (0,2,3) else v for j,v in enumerate(local)]
            add(name,all(x<=y for x,y in zip(row,caps)),scores=dict(zip(axes,row)),
                limits=dict(zip(axes,caps)))''')
p.write_text(s)
(a/'repair/unseen/check.py').write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('All correlation scores are dimensionless.', '''All correlation scores are dimensionless. The three local limits for short-window quantities scale with the archive span in packets and inversely with the number of samples per packet. Define F = 6W/(5L) separately for each run. Only the individual limits marked × F use this factor. All pooled scores use the unscaled errors.''')
for j,key in enumerate('Short Archive Change System Missing Motion'.split()):
    s=re.sub(r'^(\| '+key+r' \| .*? \|) [0-9.]+ \| [0-9.]+ \|$',r'\1 '+str(pool[j])+' | '+str(local[j])+(' × F' if j in (0,2,3) else '')+' |',s,flags=re.M)
p.write_text(s)
