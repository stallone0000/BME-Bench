from pathlib import Path
import re,ast,json
from io import StringIO
from contextlib import redirect_stdout

root=Path.cwd()
t=Path('../../tasks')/root.name
labels=['State','Response','Occupancy','Readout','State bias','Occupancy bias']
limits,caps=[ast.literal_eval(x) for x in re.findall(r'^(?:LIMIT|WORST) = np.array\((.*)\)',(t/'tests/verify.py').read_text(),re.M)]
def parse(file):
    s=Path(file+'.log').read_text()
    def match(x):
        return re.search(x,s,re.M).group(1)
    def values(k): return list(map(float,match(r'^'+k+r' \[(.*)\]').split()))
    record={'reward':float(match('^reward (.*)')),'peak':int(match('^peak (.*)'))}
    seconds=match(r'^real\s+(.*)s').split('m')
    record['time']=int(seconds[0])*60+float(seconds[1])
    if 'cache digest' in s:
        record.update(digest=match('cache digest (.*)'),mean=values('mean'),worst=values('worst'))
        groups=[[float(i) for i in z.split()] for z in re.findall(r'\[([^\[\]]+)\]',s.split('groups ')[1].split('mean')[0])]
        assert len(groups)==12
        record['failed']=[[i for i,z in enumerate(row) if z>caps[i]] for row in groups]
    return record

def report():
    print(Path('intro.md').read_text())
    print('The additional locked holdout uses seed 240635779, selected after the final limits and source were hashed. All three generators differ only by seed.\n')
    print('## Oracle results\n')
    print('Headroom is 100 × (limit − measurement) / limit. Worst is the maximum of the 12 regime means for the indicated axis. Each row represents a separate ceiling. The group logs retain all individual scores.\n')
    results={}
    for label in ['dev','blind','holdout']:
        a,b=[parse('gate_'+label+str(i)) for i in (1,2)]
        for key in ('digest','mean','worst','reward'):
            assert a[key]==b[key]
        assert a['reward']==1 and max(a['time'],b['time'])<120
        assert max(a['peak'],b['peak'])<3*2**30
        results[label]=(a,b)
    print('| Axis | Ceiling | Development | Margin | Blind | Margin | Locked holdout | Margin |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,bounds in [('mean',limits),('worst',caps)]:
        for i,limit in enumerate(bounds):
            v=[a[k][i] for a,b in results.values()]
            print('|',labels[i],k,'|',limit,'|',*(f'{x:.7g} | {100-100*x/limit:.2f}% |' for x in v))
    print('''
Every scored plan retained exactly 30 distinct ordered positions including class, shared across 24 layer/head/view combinations. Shapes, finiteness, CPU dtypes, token bounds and the ±5 bias box are hard checks. These discrete pass conditions have zero violations and no graded margin.

### Resources and repeatability

Each run used an independently created ARM64 container with no network, two CPUs, 3 GiB memory and swap capped to the same total. run.sh applies all four thread variables. Time covers the complete test.sh invocation. Peak is the memory.peak cgroup counter. No VRAM was used.

| Suite | Rewards | Times in s | Peak MiB | 600 s / slower time |
|---|---|---|---|---|''')
    for k,(a,b) in results.items():
        print(f'| {k} | 1.0, 1.0 | {a["time"]:.3f}, {b["time"]:.3f} | {max(a["peak"],b["peak"])/2**20:.1f} | {600/max(a["time"],b["time"]):.2f}× |')
    print('\nBoth runs for each suite returned the same SHA-256 of the binary plan stream.\n')
    for k,(a,b) in results.items(): print(f'* {k} `{a["digest"]}`')
    print('''
## Mechanical controls

Every control used the same evaluation harness and primary panels. All control installers are in a-controls/. Rows with no panels terminated at the integration check.

| Control | Reward | Time in s | Failed regimes | Reason |
|---|---:|---:|---:|---|''')
    for key,why in [('nop','Starter method untouched'),('standalone_bypass','Separate uniform index compiler leaves the required method untouched'),('decoupled_or_static','First-block incoming attention only, zero offsets'),('strong','Both group-specific conservation errors')]:
        v=parse('gate_'+key)
        assert v['reward']==0
        count=sum(map(bool,v['failed'])) if 'failed' in v else 'N/A'
        print('|',key if key!='strong' else 'strong_competent_baseline','| 0.0 |',v['time'],'|',count,'|',why,'|')
    print('''
The strongest implementation uses a three-start simultaneous pursuit with different column normalizations, regularized solves, end-to-end strong-Wolfe L-BFGS screening and continuation through six increasing conservation penalties up to 1e12. It receives the same dense model and all views. It solves the four local fidelity checks. The stiff bias constraints remain unsatisfied. It has no injected error, random training or timing-based failure.

| Axis | Strong pooled | Strong worst | Regimes over cap |
|---|---:|---:|---:|''')
    for i,k in enumerate(labels):
        print(f'| {k} | {v["mean"][i]:.8g} | {v["worst"][i]:.8g} | {sum(i in row for row in v["failed"])} |')
    n=sum(4 in row and 5 in row for row in v['failed'])
    assert n>=4 and all(x<y for x,y in zip(v['worst'][:4],caps[:4]))
    print('''
## Handoff

Verified the configuration with the installed Harbor 0.28.0 parser and tested via Docker directly. No frontier-agent trial was run. Control discrimination is evidence about these implementations only. Review the source attribution and noncommercial share-alike terms before redistribution. The public hash manifest is in PUBLIC-HANDOFF.md. The files named gate_*.log are final runs. Earlier numerical experiments are retained separately for traceability.''')
    return n
buf=StringIO()
with redirect_stdout(buf): n=report()
Path('A-REPORT.md').write_text(buf.getvalue())
s=json.loads(Path('seed_spec.json').read_text())
Path('A-STATUS.json').write_text(json.dumps(dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['six-base tokenization with ambiguous-base boundaries','shared sparse key/value selection for bidirectional self-attention','two-block residual replay and masked vocabulary readout','interval attention and mask-response conservation'],wrong_controls_failed=4,strong_baseline_failed_regimes=n),indent=2)+'\n')
