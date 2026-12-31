from pathlib import Path
import hashlib,re
p=Path('environment/CONTRACT.md')
s=p.read_text().split('| All traces')[0]
s=s.replace("The simulated source undergoes", "In the quality batch, the simulated source undergoes")
s=s.replace("The middle two four-row calls","The first two four-row calls")
s=s.replace('The pooled limits and every one', 'Each regime pairs two recording conditions and has its own fault statistics. The pooled limits and every one')
names=['All traces','Rhythms (alpha and sensorimotor)','Sleep (spindles and slow waves)','Fast activity (coupling and broadband)','Evoked and spike-wave transients','Stimulus switches and blinks','Muscle and contact artifacts']
limits=[
[.733,1.43,.118,1.925,.115,.114],
[.710,1.43,.120,1.92,.115,.114],
[.660,1.40,.114,1.90,.109,.108],
[.790,1.47,.128,1.97,.120,.121],
[.700,1.43,.113,1.92,.109,.108],
[.772,1.46,.122,1.98,.122,.119],
[.795,1.48,.119,2.01,.123,.124]]
for name,row in zip(names,limits):
 s+='| '+name+' | '+' | '.join(f'{x:.3f}' for x in row)+' |\n'
p.write_text(s)
b=p.read_bytes()
p=Path('tests/grade.py')
s=p.read_text()
s=re.sub('"CONTRACT.md": .*',f'"CONTRACT.md": ({len(b)}, "{hashlib.sha256(b).hexdigest()}"),',s)
keys=['W','H','L','T','R0','R48']
x=[dict(zip(keys,row)) for row in limits]
s=s[:s.index("POOLED_LIMITS =")] + "POOLED_LIMITS = "+repr(x[0])+"\nREGIME_LIMITS = [\n"+''.join('    '+repr(r)+',\n' for r in x[1:])+']\n'+s[s.index('MAX_SLOTS ='):]
s=s.replace('REGIME_LIMITS[k]','REGIME_LIMITS[r_idx][k]').replace('"limits": REGIME_LIMITS,','"limits": REGIME_LIMITS[r_idx],')
s=s.replace('        sq_192 =','        fingerprint = _sha256_bytes(cand_out["q_192"].tobytes())\n        sq_192 =').replace('                "metrics": {k: round(v, 6) for k, v in pooled.items()},','                "packet_sha256": fingerprint,\n                "metrics": {k: round(v, 6) for k, v in pooled.items()},')
s=s.replace('            and cnt["model_fwd_nonpos_or_bad"] == 0','            and cnt["cnn_cuda_calls"] >= 1\n            and cnt["tx_cuda_calls"] >= 1\n            and cnt["model_fwd_nonpos_or_bad"] == 0')
p.write_text(s)
