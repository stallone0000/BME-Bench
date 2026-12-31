from pathlib import Path
import re, json, ast, subprocess
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
source=(t/'tests/verify.py').read_text()
pool,cap=[ast.literal_eval(re.search(k+r' = np.array\((.*)\)',source)[1]) for k in ['POOL','CAP']]
axes=['Gain','Light','Motion','Noise','Spectrum']
def metrics(key):
    s=(a/'measured'/(key+'.log')).read_text()
    vals=json.loads(re.search('^RESULT (.+)',s,re.M)[1])
    return vals['pool'],vals['guards']
def summary(key):
    x,y=metrics(key)
    return x,list(map(max,zip(*y)))
def headroom(x,c):
    return 100*(1-x/c)
def overview(key):
    (x,y)=summary(key)
    print(key,'pooled', [round(headroom(z,k),2) for z,k in zip(x,pool)],'worst', [round(headroom(z,k),2) for z,k in zip(y,cap)])
def log(name):
    return (a/'measured'/(name+'.log')).read_text().splitlines()
def main():
    names=['dev1','dev2','fresh1','fresh2']
    wrong=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
    for key in names: assert log(key)[-2]=='1.0'
    for key in wrong: assert log(key)[-2]=='0.0'
    assert metrics('dev1')==metrics('dev2') and metrics('fresh1')==metrics('fresh2')
    assert metrics('dev1')!=metrics('fresh1')
    report=(a/'architecture.md').read_text()
    report+='\n## Dual limits and margins\n\nHeadroom is 100 × (limit − loss) / limit. Each worst value is the largest regime score on that axis. The regime gain score includes two nominal standard errors of detector noise. All other scores are means. All comparisons use full precision.\n\n'
    report+='| Lock | Axis | Ceiling | Dev | Margin | Fresh | Margin |\n|---|---|---:|---:|---:|---:|---:|\n'
    for i,limits in enumerate([pool,cap]):
        for j,axis in enumerate(axes):
            x,y=[summary(k)[i][j] for k in ['dev1','fresh1']]
            limit=limits[j]
            h1,h2=headroom(x,limit),headroom(y,limit)
            print(axis,h1,h2)
            report+=f"| {['Pooled','Worst'][i]} | {axis} | {limit} | {x:.7f} | {h1:.2f}% | {y:.7f} | {h2:.2f}% |\n"
    report+='\n## Oracle runs\n\n| Suite | Reward | Nonzero residual updates / 2304 | Peak proposal norm (≤2) | Gain range (0.2–1.8) | Scoring loop s | Cgroup peak MiB |\n|---|---|---:|---:|---|---:|---:|\n'
    for k in names:
        lines=log(k)
        u,gn,tm,r,b=lines[-5:]
        report+=f"| {k} | {r} | {u.split()[2]} | {float(u.split()[-1]):.5f} | {float(gn.split()[-2]):.5f}–{float(gn.split()[-1]):.5f} | {float(tm.split()[1]):.2f} | {int(b)/2**20:.1f} |\n"
    report+='\nIdentical full precision results within each pair of runs, across all 60 regime cells and five pooled values. The scoring timer includes worker startup and excludes interpreter/import startup in the parent. The cgroup peak covers the whole container including the smoke check. All 2304 proposals and all committed heads passed format, finiteness and per-pair checks in each run.\n'
    elapsed = []
    for k in names:
        start,end = map(int,subprocess.check_output(['stat','-c','%W %Y',a/'measured'/(k+'.log')]).split())
        elapsed.append(end-start+1)
    report+=f'\nConservative full run durations in table order are {elapsed} seconds using the creation and last-write times of the new logs with one second for rounding. These include Docker startup, solution installation and smoke. The 600 s timeout is at least {600/max(elapsed):.1f} times the slowest run.\n'
    report+='\n## Controls\n\n| Control | Reward | Pooled gain | Light | Motion | Noise | Spectrum | Regimes over a cap | Regimes over ≥2 caps |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for k in wrong:
        if k in wrong[:2]:
            report+=f'| {k} | 0.0 | No proposal | — | — | — | — | — | — |\n'
            continue
        x,rows=metrics(k)
        misses=[sum(z>l for z,l in zip(row,cap)) for row in rows]
        count=sum(n>=1 for n in misses)
        multi=sum(n>=2 for n in misses)
        report+='| '+k+' | 0.0 | '+' | '.join(f'{z:.7f}' for z in x)+f' | {count} | {multi} |\n'
    assert multi>=4 and sum(z>l for z,l in zip(x,pool))>=2
    report+='\nStrong baseline per-regime scores. Bold values exceed a regime ceiling.\n\n| Regime | Gain | Light | Motion | Noise | Spectrum |\n|---|---:|---:|---:|---:|---:|\n'
    for idx,row in enumerate(rows):
        report+=f'| {idx} | '+' | '.join(f'**{z:.6f}**' if z>l else f'{z:.6f}' for z,l in zip(row,cap))+' |\n'
    report+='\nRun logs under measured/ contain unrounded scores, invariants and resource readings. Rebuild and repeat with ./gate from this private directory. Remove the named development image afterwards.\n'
    (a/'A-REPORT.md').write_text(report)
    print('strong failed',count,'of which',multi,'multiple')
if __name__=='__main__': main()
