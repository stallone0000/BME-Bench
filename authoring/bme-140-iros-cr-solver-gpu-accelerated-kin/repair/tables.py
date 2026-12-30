from summary import *
def measure(name):
    directory=root/name
    results=(directory/'results.json').read_bytes()
    n=sum(r['passed'] for r in load(name))
    t,m=map(int,re.search(r'duration_ns (\d+) peak_bytes (\d+)',(directory/'run.log').read_text()).groups())
    reward=(directory/'reward.txt').read_text().strip()
    return f'{n}/{len(load(name))}|{reward}|{t/1e9:.3f}|{m/2**20:.2f}',hashlib.sha256(results).hexdigest()
print('|Run|Pass|Reward|Seconds|Peak MiB|SHA-256 of results.json|')
print('|---|---:|---:|---:|---:|---|')
for name in ['regression','release1','release2','unseen1','unseen2','blind1','blind2','retry','oracle-uncapped']:
    values,digest=measure(name)
    print(f'|{name}|{values}|{digest}|')
for pair in ['release','unseen','blind']:
    assert measure(pair+'1')[1]==measure(pair+'2')[1]
print('''
## Oracle margins

These are threshold-relative percentages computed before rounding. Use 100 × (limit − value) / limit for ceilings and reverse the subtraction for clearance floors. Each scan row takes the worst of eighteen values. The pooled scores use all scalar samples. The mechanical units are rad, mm, degrees and seconds as in the contract. P and R use fourth powers. V, A and J use second powers.
''')
summarize(['release1','unseen1','blind1','retry'])
print('''
All release and unseen runs passed 18/18 scan checks, 54/54 response histories, both fixed files, endpoint and finite-array checks, response, disk, rotation and cable checks on plans and ramps, 90/90 local limits, and 5/5 pooled limits. Binary checks have no percentage margin.

## Controls

The starter and standalone tests leave the package unchanged. The latter runs the numerical planner outside arm with a separate exponential-map model and validates a finite saved trajectory. The decoupled control fits each knot with nonlinear least squares using nominal lag and gain and a continuity residual. The strong control installs Role B's exact response and optimizer, including finite-difference pose derivatives, exact two-tap Jacobians, full-horizon motor operators, swept collision gradients, damping and line search. Its trajectory source SHA-256 is a57da290c59d2deddadaf99a1a825acf3a8089fb890fc56c51f81d3c18b21368. It earned 13/13 on the previous test, reproduced in repair/strong-original. An additional retuned variant updates its five scales and penalty onsets to reflect the revised contract. Both variants fail the same four scans.

|Control|Pass|Reward|Seconds|Peak MiB|Pooled P, R, V, A, J|Failed pooled axes|
|---|---:|---:|---:|---:|---|---|''')
for k in ['nop','standalone_bypass','decoupled_or_static','retuned','strong_competent_baseline']:
    name='check-'+k
    values,_=measure(name)
    rows=load(name)
    assert values.split('|')[1]=='0.0'
    print('|'+k+'|'+values+'|'+', '.join(f'{v:.6f}' for v in rows[-1]['metrics'].values())+'|'+', '.join(rows[-1]['errors'])+'|')
print('''
|Strong scan|Family|P|R|V|A|J|Obstacle gap|Failed checks|
|---|---|---:|---:|---:|---:|---:|---:|---|''')
for r in rows[:-1]:
    if not r['passed']:
        print('|{}|{}|'.format(r['index'],r['family'])+'|'.join(f'{r["metrics"][k]:.6f}' for k in [*'PRVAJ','obstacle'])+'|'+', '.join(r['errors'])+'|')
assert sum(len(r['errors'])>=2 for r in rows[:-1])>=4
