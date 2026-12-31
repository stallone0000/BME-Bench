from pathlib import Path
import sys,hashlib,re,json
d=Path(sys.argv[1])
p=d/'environment/CONTRACT.md'
q=d/'tests/run_eval.py'
s=p.read_text()
names=['Identity','State','Context','Expression','Contrast']
gates={
'Pooled':[.185,.0815,.0313,.312,.192],
'Drift':[.166,.073,.028,.305,.183],
'Ambient':[.212,.093,.0356,.324,.210],
'Prevalence':[.199,.0875,.0335,.319,.204],
'Dropout':[.176,.078,.030,.314,.190]}
for i,k in enumerate(names):
    s=re.sub(r'^\| '+k+r' \|.*$', '| '+k+' | '+' | '.join(str(v[i]) for v in gates.values())+' |',s,flags=re.M)
s=s.replace('exponential of the sum of block log efficiency,','exponential of the sum of block log efficiency,').replace('A zero adjustment satisfies the memory constraints. These checks use float64. Any contract failure,','A zero adjustment satisfies the memory constraints. These checks use\nfloat64. Any contract failure,')
s=s.replace('μ + μ²/θ for mean μ and gene-dependent θ roughly 40–90, followed by excess\nzeros more common at low signal.', '''μ + μ²/θ for mean μ and gene-dependent θ roughly 40–90, followed by excess
zeros more common at low signal. If the entire well is zero, counts are
resampled from the negative binomial until the sum is positive.''')
s=s.replace('and axis starts at zero','and axis starts at zero').replace('The log capture response\nis a h₁ u₁ + b h₂ u₂ + a b u₁₂','The log capture response\nis a h₁ u₁ + b h₂ u₂ + a b u₁₂')
s=s.replace('The verifier invokes this method by keyword once per cohort.', 'The verifier invokes this method by keyword on each cohort.')
s=s.replace('the tiny shape includes zeros in both controls and both tracer endpoints.', 'the tiny shape includes zeros in both controls and both tracer endpoints.')
p.write_text(s)
src=q.read_text()
src=src[:src.index('= {',src.index('CEILINGS:'))+2]+json.dumps({k:dict(zip(names,v)) for k,v in gates.items()},indent=4)+src[src.index('\n\nWALL_LIMIT_SEC'):]
src=re.sub(r'"CONTRACT.md": ".*?"','"CONTRACT.md": "'+hashlib.sha256(p.read_bytes()).hexdigest()+'"',src)
q.write_text(src)
