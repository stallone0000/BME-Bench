from pathlib import Path
p=Path("report.py")
s=Path('prior/report.py').read_text()
s=s[:s.index('def pair(')]+'''def pair(n1,n2):
    first,second=docker(n1),docker(n2)
    assert first['prediction_sha256']==second['prediction_sha256']
    assert all(metrics(first,r)==metrics(second,r) for r in limits)
    return first,second

def combine(panels):
    summary={}
    for r in limits:
        counts=[p["families"][r]["n_sessions"] for p in panels]
        summary[r]=dict(n_sessions=sum(counts),means={
            x:sum(n*metrics(p,r)[x] for n,p in zip(counts,panels))/sum(counts)
            for x in axes})
    return dict(families=summary)

'''+s[s.index('def cells('):]
s=s[:s.index('dev=pair(')]+'''dev=pair("dev1","dev2")
fingerprint=bytes.fromhex(sha(D/'freeze.sha256'))
seeds=[int.from_bytes(fingerprint[i:i+4],"big") for i in (0,4,8)]
assert seeds==[3578802417,1741240232,1852800986]
parts=[pair(f"h{i}a",f"h{i}b") for i in range(3)]
ind=[combine(group) for group in zip(*parts)]
assert margins(ind[0])==margins(ind[1])
for d in [dev[0],ind[0]]:
    print(min(margins(d).values()),max(margins(d).values()))
    assert min(margins(d).values())>=15 and max(margins(d).values())<=24
'''+s[s.index('oracle,h='):]
s=s[:s.index('rows=[')]+'''rows=[('Development 1',dev[0]),('Development 2',dev[1])]
for i,(a,b) in enumerate(parts):
    rows.extend([(f'H{i} first',a),(f'H{i} repeat',b)])
rows.append(('Harbor oracle',oracle))
'''+s[s.index('slowest=max'):]
s=s.replace("lo=min(min(margins(d).values()) for _,d in rows)","lo=min(min(margins(d).values()) for d in [dev[0],ind[0]])").replace("hi=max(max(margins(d).values()) for _,d in rows)","hi=max(max(margins(d).values()) for d in [dev[0],ind[0]])")
s=s.replace('The reference re-estimates noise and echoes from residuals and revisits ambiguous beats.', 'The reference re-estimates noise and echoes from residuals and revisits ambiguous beats. A final epoch-local timing update detects a narrow alternating interval phase, conditions its pair differences on a uniform interval prior with Gaussian timing uncertainty, and uses disagreement with same-parity morphology to identify a displaced endpoint. The mechanical filter carries the joint packet fit. No family label is exposed.')
s=s[:s.index('The earlier eight')]+'''The initial 13 × 6 grid came from eight calibration panels of 160 sessions each (`calibration_r2_results.json`, excluding exploratory late-only metrics). The first validation runs tightened waveform and morphology targets from 20% to 19.5%, with row targets of 18% for Recovery and 19% for Long dense. The archived first revision passed every accuracy test. However, its subsequent panel 1889963327 had 11.50% reserve on Alternans RR and an isolated 217.94 ms displacement. I treated that as a development failure and added the alternating-pair update to **both** the reference and the strong baseline.

Development now includes master seeds 719483621 (Role B's original seed), 3452364507, 1311096215 and 1889963327. `inspect_estimates.py` and `assess.py` record the original fits and apply the final output correction independently of scoring. The exact final task runs on 719483621. For each axis and regime let m and M be the smallest and largest corrected panel means. `tighten.py` uses the minimum of the earlier ceiling, (m+M)/1.60 and m/0.762, rounded to four significant figures. This centers the observed extremes at 20% reserve and limits excess slack. No ceiling increased.

The independent stress suite comprises three new balanced panels of 160 sessions. I fixed all three seeds from the first three big-endian 32-bit words of SHA-256 of `freeze.sha256` after freezing the task. `holdout.py` reproduces H0, H1 and H2 with seeds {seeds[0]}, {seeds[1]} and {seeds[2]}. Each is a separate complete verifier run. The 480-session stress scores weight the unrounded panel means by their regime counts, as for a single concatenated suite. Every individual panel must also earn reward 1.0 twice. The panel-level ranges below show sampling variation. The 1,120 session seeds are distinct and disjoint from the eight initial calibration panels. The cloned verifier folders differ only by master seed. No holdout enters the reference, calibration or selection of limits.

'''+s[s.index('Runs use the authorized'):]
s=s[:s.index('text+=f"""All 7,680')]+'''text+=f"""The 7,680 rows in each 160-session panel agree byte for byte between repeats. Native Harbor 0.28.0 matched the development digest. Its nop trial passed {nop['counts']['pass']}/96 and earned 0.0. Both trial exception fields are null.

"""
text+=table(['Panel','Prediction SHA-256'],[(k,d['prediction_sha256']) for k,d in [('Dev',dev[0])]+[(f'H{i}',a) for i,(a,b) in enumerate(parts)]])
text+="""
'''+s[s.index('## Error means'):]
s=s.replace("('Development',dev[0]),('Stress',stress[0]),('Independent',ind[0])","('Development, 160 sessions',dev[0]),('Independent, 480 sessions',ind[0])")
s=s[:s.index("extra=[load")]+'''diagnostics=load(D/'estimates/analysis.json')
text+='### Calibration panel checks\\n\\nThe unrefined Alternans RR on 1889963327 was ' + str(round(load(D/'prior/final-blind1/results.json')['families']['Alternans']['means']['RR'],5)) + ' ms. The revised fit on those acquisitions gave ' + str(round(diagnostics['1889963327']['Alternans']['RR'],5)) + ' ms. These data became development data when the low reserve was diagnosed.\\n\\n'
calrows=[]
for sd,panel in diagnostics.items():
    if sd=='719483621':
        assert all(abs(panel[r][x]-metrics(dev[0],r)[x])<1e-10 for r in limits for x in axes)
    hs=[100*(1-panel[r][x]/limits[r][x])for r in limits for x in axes]
    assert min(hs)>=15 and max(hs)<=24
    calrows.append([sd,f'{min(hs):.3f}',f'{max(hs):.3f}'])
text+=table(['Calibration seed','Smallest %','Largest %'],calrows)
'''+s[s.index("text+='## Development controls"):]
s=s.replace("It holds the initial spectral model", "It applies the same final alternating-interval correction as the oracle. It holds the initial spectral model")
s=s.replace("deterministic_replays={'development':2,'stress':2,'independent':2}", "deterministic_replays={'development':2,'independent':2},independent_sessions=480,independent_panel_seeds=seeds")
p.write_text(s)
