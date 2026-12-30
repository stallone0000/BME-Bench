from pathlib import Path
import sys,re
t=Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name
p=t/'tests/verify.py'
s=p.read_text()
assert len(sys.argv)==9
for name,values in (('POOLED',sys.argv[1:5]),('REGIME',sys.argv[5:])):
 s=re.sub('^'+name+r'_LIMITS = .*$',name+'_LIMITS = np.array(['+', '.join(values)+'], dtype=np.float64)',s,flags=re.M)
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().split('| Block | Pooled maximum')[0]+'| Block | Pooled maximum | Maximum in every regime |\n|---|---|---|\n'
for i,b in enumerate(['Full-bin error','Length drift','Next-depth change','Support uncertainty']):
 s+=f'| {b} | {sys.argv[1+i]} | {sys.argv[5+i]} |\n'
s+='''
Reward is 1.0 only if the integrated implementation, exactness checks, reproducibility, budget and read representation rules, runtime and memory limits, and all pooled and regime ceilings pass. Otherwise reward is 0.0. This research audit uses nanopore data. The source terms in LICENSE apply to the encoder and decoder, including modifications.
'''
p.write_text(s)
