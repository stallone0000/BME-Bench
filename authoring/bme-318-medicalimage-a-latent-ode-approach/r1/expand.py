from check import *
p=task/'tests/verify_submission.py'
s=p.read_text()
s=s.replace('    aux_start = len(all_cases)', '''    # Increase precision in the combined-stress stratum. Retain the first
    # 60 observations per regime, then draw four more independent blocks.
    spec = REGIME_SPECS[-1]
    extra_bpms = rng.uniform(*spec["bpm_range"], size=4*N_PER_REGIME)
    extra_banks = ref_mod.dynamics(extra_bpms)
    for i, bpm in enumerate(extra_bpms):
        c, tr = generate_regime_case(ref_mod, faces, spec, N_PER_REGIME+i, bpm, extra_banks[i], rng)
        regime_truths[-1][1].append((len(all_cases), tr))
        all_cases.append(c)
    aux_start = len(all_cases)''')
s=s.replace('12 regimes x 60 subjects + 5 auxiliary cases', '11 regimes x 60 + 300 combined + 5 auxiliary cases')
i=s.index('    # --- Families 3')
s=s[:i]+s[i:].replace('720','960')
s=s.replace('SUBPROCESS_TIMEOUT_SEC = 660.0','SUBPROCESS_TIMEOUT_SEC = 900.0')
q=task/'environment/CONTRACT.md'
c=q.read_text().replace('720 seconds','960 seconds').replace('660-second','900-second')
c=c.replace('Each of 12 regimes contains 60 subjects. For every column, both the arithmetic mean of all 720 subject errors and **every** 60-subject regime mean must be at most the corresponding limits.', 'Eleven acquisition regimes contain 60 subjects each. A combined-stress regime contains 300 subjects. For every column, both the arithmetic mean over all 960 subjects (equal weight per subject) and **every** within-regime arithmetic mean must be at most the corresponding limits.')
for name,title,vals in [('POOLED','Pooled',[.041,.1135,.00765,.14,.047,2.04]),('REGIME','Each regime',[.0515,.143,.00934,.175,.0592,2.45])]:
 s=re.sub(name+r'_LIMITS = \{[^}]+\}',name+'_LIMITS = {\n'+''.join(f'    "{k}": {v},\n' for k,v in zip('position normal acceleration volume strain timing'.split(),vals))+'}',s)
 c=re.sub(r'\| '+title+r' \|.*','| '+title+' | '+' | '.join(map(str,vals))+' |',c)
p.write_text(s)
q.write_text(c)
p=task/'task.toml'
p.write_text(p.read_text().replace('720.0','960.0'))
