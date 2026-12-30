from pathlib import Path
import json,datetime
b = Path(__file__).resolve().parent
a = b.parent
job = Path('synth/b-verify-jobs')
def read(f):
    return json.loads(f.read_text())
rows = {}
def collect(label,folder):
    data = read(folder/'results.json')
    reward = (folder/'reward.txt').read_text().strip()
    rows[label] = (data,reward)

for control in ['nop','standalone-bypass','static','strong','r0_winner','malformed']:
    collect(control,b/control/'logs/verifier')
times = {}
for agent in ['oracle','nop']:
    path = job/(a.name+'-'+agent)
    trial = next(path.glob('*/result.json'))
    collect('Harbor '+agent,trial.parent/'verifier')
    t = read(trial)['verifier']
    sec = (datetime.datetime.fromisoformat(t['finished_at'])-datetime.datetime.fromisoformat(t['started_at'])).total_seconds()
    times[agent] = (sec,read(path/'result.json')['stats']['n_errored_trials'])
def values(label):
    return {c['name']:c for c in rows[label][0]['cases'] if 'value' in c}
o,s = values('Harbor oracle'),values('strong')
print('''# Role B independent verification, Round 1

**Needs Role A repair.** The frozen oracle fails on in-domain, registered paired sections. Keep the public score fixed during reproduction. The section error alone prevents acceptance.

## Blind design and scope

All 13 public digests matched. The public text, sources and flat float32 weights showed no attribution, local identity, URL or internal path leaks. The authorized arm64 imaging base inherits root. The task explicitly specifies CPU and zero GPUs. The real fan geometry, FlowNet weights, guidance and ICPlan sampler execute in the controller or its adapter. The older tests and controls were moved aside unopened. The independent workload and checker were frozen before reading the solution. A subsequent shell cleanup change restored readability of the Harbor log directory. Final hashes are in `b-controls/freeze.sha256`.

The verifier rebuilds clean inputs, checks immutable digests and runs only the two submissions with the supplied worker and geometry under UID 65534. Each stage sends a fresh image, checks bounds and locks, probes both full unmasked operators and executes the frozen prior. No future epoch is sent before commitment. Truth and estimate carry independent reservoirs, including through locked pulses. The score uses signed differences, concatenated drift grids, both bias estimates and their change, and complete noiseless readouts. A process RSS monitor samples about every 100 ms. A 585 s timeout and prewritten failing result cover hangs. No additional clinical or speed score applies.

Four equal-weight acquisition groups cross three anatomy variants each. The groups alternate extreme fluence and spectrum, mix immediate and long persistence, lose whole views plus bins, or combine clipped drift with saturated channel bias. The variants cover bilateral enhancement, single-section enhancement and washout with 48 or 56 pixels, 40 baseline views and 32 to 36 follow-up views. Each scan includes impulses and Gaussian noise. Construction checks the two ordinary-sample minima and the 700 inverse-bin bound. Every exam has weight 1/12 in each pooled error and its own hard ceiling. There are 96 stage checks, 192 operator checks, 60 examination errors, five pooled checks and three integrity, exit and resource checks.

## Control matrix

| Run | Pass | Fail | Total | Reward | Peak RSS bytes |
|---|---:|---:|---:|---:|---:|''')
for name,(data,reward) in rows.items():
    c=data['counts']
    print(f"| {name} | {c['pass']} | {c['fail']} | {c['total']} | {reward} | {data['cases'][-1].get('peak_bytes')} |")
print('''
The standalone control emits a fixed mask and zero probes. The static control runs normalized iterative reconstruction with encoder drift, omitting spectral and reservoir coupling. The strong control uses bounded joint L-BFGS-B, causal convolution and its transpose, robust residuals, spatial and through-plane TV, temporal and flat-field coupling and prior correction. The archived Round 0 winning modules were copied unchanged from `a-controls/r0_winner`. The extra malformed control sends NaN guidance and ends early. Its counts include only attempted checks.

Independent scalar pulse replay agreed within 3.56e-14. The strong solver passed 288 directional derivative checks across both epochs and all stages with maximum scaled discrepancy 1.04e-6 or less.

## Native Harbor 0.28.0

| Agent | Verifier seconds | Harbor errors | 600 s / time |
|---|---:|---:|---:|''')
for agent,(sec,err) in times.items():
    print(f'| {agent} | {sec:.6f} | {err} | {600/sec:.3f} |')
print('''
## Error comparison

Headroom is 100 × (ceiling − oracle) / ceiling. The worst row for each metric takes the largest individual value separately for each solver.

| Error | Oracle | Strong | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|''')
def row(key,x,y,cap):
    print(f'| {key} | {x} | {y} | {cap} | {100*(1-x/cap):.3f}% |')
for key,c in o.items():
    if '/' in key: continue
    row('mean '+key,c['value'],s[key]['value'],c['limit'])
    keys=[i for i in o if i.endswith('/'+key)]
    row('worst '+key,max(o[i]['value'] for i in keys),max(s[i]['value'] for i in keys),o[keys[0]]['limit'])
print('''
## Counterexample and full breakdown

From the benchmark root run `sha256sum -c authoring/bme-111-ieeetmi-cross-distribution-diffusi/b-controls/freeze.sha256`. Reproduce with the native commands in `b-controls/native.sh` after saving any existing jobs with the same names. For manual replay build the environment with tag `bmebench-b-bme-111-ieeetmi-cross-distribution-diffusi:verify`, then invoke `b-controls/run.sh strong` via its repository-relative path. The first case uses `scans.examination(0,0)`, seed 603710, N 48, B 79, V 40 then 35, spread 0.19. Its adjacent sections differ in outer contour, internal boundary and attenuation. Inspect the final prior residual separately in each slice before differencing. Validate the repair across all groups and preserve discrimination against the strong control. Aim for oracle values at most 85% of each ceiling.

| Exam and error | Oracle | Strong | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|''')
for key,c in o.items():
    if '/' in key: row(key,c['value'],s[key]['value'],c['limit'])
