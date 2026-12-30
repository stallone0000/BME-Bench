from pathlib import Path
import re
p=Path('environment/CONTRACT.md')
s=p.read_text()
pool=[.108,.422,.765,.0335,.91,.675]
run=[.138,.625,1.18,.045,1.08,.97]
caps=[1.62,90,4.49,115]
tip,dose,gap,work=caps
s=re.sub(r"Sⱼ ≥ [0-9.]+ mm, D'ⱼ ≤ [0-9.]+ and W'ⱼ ≤ [0-9.]+ mm²",f"Sⱼ ≥ {gap} mm, D'ⱼ ≤ {dose} and W'ⱼ ≤ {work} mm²",s)
s=re.sub(r'must also be ≤ [0-9.]+ mm',f'must also be ≤ {tip} mm',s)
lines=s.splitlines()
for i in range(6):
    k=lines.index('|---|---|---:|---:|')+1+i
    lines[k]=lines[k].rsplit('|',3)[0]+f'| {pool[i]} | {run[i]} |'
p.write_text('\n'.join(lines)+'\n')
p=Path('tests/grade.py')
s=p.read_text()
if 'RUN_LIMIT =' not in s:
    s=s.replace('def record(name', 'RUN_LIMIT = []\nPOOL_LIMIT = []\nTIP, DOSE, GAP, WORK = []\n\ndef record(name')
    s=re.sub('                ok=all.*', '''                ok=(np.all(rms <= RUN_LIMIT) and worst <= TIP and peaks[3] <= DOSE
                    and -peaks[4] >= GAP and peaks[5] <= WORK)''',s)
    s=re.sub(r'all\(rms<=\[.*?\]\)','np.all(rms <= POOL_LIMIT)',s)
for key,values in [('RUN_LIMIT',run),('POOL_LIMIT',pool),('TIP, DOSE, GAP, WORK',caps)]:
    s=re.sub('^'+key+' = .*',key+' = '+str(values),s,flags=re.M)
p.write_text(s)
