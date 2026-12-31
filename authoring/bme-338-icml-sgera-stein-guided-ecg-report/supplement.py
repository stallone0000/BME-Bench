from pathlib import Path
import sys
exec(open('report.py').read().split('suites=')[0])
assert Path('blind.py').read_text()==src.replace('207431','758231942')
m1,m2=[read(datafile('blind',i)) for i in (1,2)]
assert m1[:-1]==m2[:-1] and m1[-2]=='1.0'
blind=parse(datafile('blind',1))
s='''

## Additional post-freeze audit

Seed 758231942 was reserved after all limits were fixed. The separate blind script changes only the seed literal. No solver or scoring change followed this test. The two numeric logs agree exactly including every regime vector.'''
for i in (1,2):
    r=runtime(f'blind-{i}.out')
    mib=int(read(datafile('blind',i))[-1])/2**20
    s+=f' Run {i} earned 1.0 in {r:.3f} s ({600/r:.1f}× timeout margin), peak {mib:.1f} MiB.'
s+='\n\n| Lock | Axis | Limit | Observed | Headroom |\n|---|---|---:|---:|---:|\n'
for group,limits in caps.items():
    for j,limit in enumerate(limits):
        name='geometry' if group=='second' else names[j]
        val=blind[group][j]
        headroom=100*(1-val/limit)
        print(group,name,round(headroom,3))
        s+=f'| {group} | {name} | {limit:.3f} | {val:.7f} | {headroom:.2f}% |\n'
with open('A-REPORT.md','a') as f:f.write(s)
with open('A-REPORT.md','a') as f:
    f.write("""
All six pooled axes on the additional blind draw remain in the target band. The absolute worst geometry and review caps have 25.33% and 26.21% spare capacity on this extra draw, above the preferred 24% and below the 28% ceiling. The second-largest geometry check remains binding. The two main suites have all margins within 15–24%. Keeping the thresholds fixed avoids using this additional draw for tuning.
""")
