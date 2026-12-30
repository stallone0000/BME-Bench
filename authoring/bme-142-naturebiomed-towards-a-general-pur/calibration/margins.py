from pathlib import Path
for f in ['improved-dev-1','improved-held-1','blind-1']:
    print(f)
    for s in Path(f+'.log').read_text().splitlines():
        if s.startswith(('pooled','worst')):
            print(s.split()[0],[(round(100*(1-float(x)/y),3)) for x,y in zip(s.split()[1:6], [.152,.190,.127,.073,.177] if s.startswith('pooled') else [.178,.229,.143,.087,.206])])
