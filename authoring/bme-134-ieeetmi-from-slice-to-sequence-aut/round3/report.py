from pathlib import Path
import re,json
def read(key):
    name='locked-'+key
    dir=Path('logs')/name
    data=json.loads((dir/'results.json').read_text())
    assert data['counts']['total']==104 and 'error' not in data, key
    reward=float((dir/'reward.txt').read_text())
    assert reward==float(data['counts']['fail']==0)
    return data
def table(*cols):
    row(*cols)
    row(*(['---']*len(cols)))
def row(*cols):print('|',' | '.join(map(str,cols)),'|')
print("""# Role A repair verification

The previous independent Preferred control passed all 91 checks. Its fresh-row preference resolved serial births without estimating patient motion. The revised benchmark tests the error in consecutive center displacements relative to the scanner edge spread. It retains all five previous losses and both detection vetoes. Each of the 12 regimes contributes two volumes from each of four specified acquisition bands, including low enhancement and broad blur. Both the pooled observations and each regime must pass. There are 104 vetoes, 96 volumes, 576 nodes and 1,728 planes per run.

## Critical path

The protected source gathers proposals, prepends propagated queries and reference points, executes masked PyTorch attention and applies the reference-box transform. Query projections supply adjacent-plane affinity. The single-direction hook commits IDs on each slice and passes the retained queries into the next decoder call. Protected hashes and worker counters cover the fixed loop and operators. A standalone program is never invoked. The worker sees images and proposals without truth labels. The checks guard ordinary interface changes and bypasses. They do not sandbox malicious root code.

The oracle estimates additive detector offsets and fits blurred eccentric sections against local background. It discounts samples where another focus explains the signal. Online phase tests, affinity and one-to-one assignment govern termination, continuation and birth. Finalization fits a shared displacement with confidence weighting, separate oblique trajectories and continuous section sizes using a finer phase grid. The two tubular mimics are useful motion observations even when rejected as target nodes. See PROVENANCE.md for the fixed source mapping and limits of the phantom adaptation.

## Validation design

Development uses seed family 316207. Independent calibration uses 87254163 with mirrored anatomy, reversed motion and different timing and background. Its initial worst diameter and excess margins were below 15%. Neighbor censoring reduced worst diameter from 0.054976 to 0.047216 mm. The final regional excess limit moved from 0.0098 to 0.0100. Regional diameter tightened from 0.0615 to 0.0578 mm. An intermediate draw (blind, 59031299) informed two further adjustments. The pooled excess ceiling moved from 0.0082 to 0.0081 and the regional displacement limit from 0.0515 to 0.04895. The final unseen holdout uses seed family 61472801 with image row reflection, reversed motion, a shifted step interval and changed background. The oracle parameters were frozen before both draws. All share a renderer. These are numerical stress tests without patient validation.

The original independent draw is retained separately as a regression test. It samples only fine pitches and high enhancement and does not follow the revised balanced acquisition contract. Its margins are reported separately from calibration. The four frozen files in round3/original match the independent SHA-256 record. The replay uses the original phantom with the new grader in round3/locked-scaleoriginal.

## Oracle

All six binding pooled limits have 19.87–22.73% margin on development and 18.84–23.73% on the frozen holdout. Across the four balanced suites, the smallest regional margin for each metric is between 15% and 24%. On the holdout alone the additional regional safeguards for excess, center, diameter and boundary change have 24.01–27.83% margin. Their pooled limits bind sooner. The original fine-only regression is outside the balanced distribution and has larger margins.

Margins are 100 × (1 − value / limit). Each regional row uses that metric’s maximum over twelve regimes. Counts show actual integer events against 5% of truth count. Metrics are compared before rounding. Drift denotes center displacement error in edge spread units.
""")
suites=['dev','independent','blind','holdout','scaleoriginal']
for s in suites:
    d=read(s+'1')
    assert d['cases']==read(s+'2')['cases'] and d['counts']['pass']==104
    print('###',s,'\n')
    table('Metric','Pool','Limit','Margin %','Worst regime','Value','Limit','Margin %')
    for x in d['cases'][-8:]:
        y=max([z for z in d['cases'][:-8] if z['metric']==x['metric']],key=lambda z:z['value'])
        def fmt(z):
            v,l=z['value'],z['limit']
            return f'{v:.9g}',l,f'{100*(1-v/l):.2f}'
        row(x['metric'],*fmt(x),y['family'],*fmt(y))
    print()
print('## Docker execution\n')
table('Oracle run','Reward','Checks','Docker wall s','Worker s','Container peak bytes')
for s in suites:
    for i in '12':
        k=s+i
        d=read(k)
        log=Path('locked-'+k+'.log').read_text()
        m=re.search(r'real\s+(\d+)m([\d.]+)s',log)
        sec=int(m[1])*60+float(m[2])
        assert sec<=120 and sec*4<=600
        row(k,'1.0','104/104',sec,round(d['seconds'],3),log.splitlines()[1])
print("""
Each pair returned identical case values and verdicts. Times and cgroup peaks are observational. The CPU path uses two allocated cores and one numerical thread in the ARM64 imaging base with networking disabled and 3 GiB cgroup memory. No GPU, weights or downloads are needed. The blank smoke, all 96 perfect-truth cases and a known one-pixel displacement passed in Docker. The audit also exercised missing and spurious objects, support, duplicate rows, NaNs, overlap and field bounds.

## Controls

Preferred and Line are byte-identical copies of both reviewed modules. The static control links detections by overlap. The archived strong control fits nonlinear section edges and uses assignment and taper decisions. Local centers removes shared motion and trajectory fitting from the repaired oracle while preserving sizes and associations. Nop and standalone leave the installed callbacks untouched. Empty measurement denominators fail. Regime counts exclude the pool.
""")
table('Suite','Control','Reward','Pass','Fail','Failed regimes','Regimes failing ≥2 metrics','Pooled failures')
for s in ['dev','holdout','scaleoriginal']:
    names=['preferred','line']
    if s=='dev':names=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','local_centers']+names
    for name in names:
        d=read(('' if s=='dev' else s)+name)
        failed=[x for x in d['cases'] if not x['passed']]
        by=[sum(x['family']==k for x in failed) for k in list(d['families'])[:-1]]
        assert failed
        if name in ('preferred','line','strong_competent_baseline') and s!='scaleoriginal':assert sum(n>=2 for n in by)>=4
        row(s,name,'0.0',104-len(failed),len(failed),sum(n>0 for n in by),sum(n>=2 for n in by),', '.join(x['metric'] for x in failed if x['family']=='pooled'))
print("""
## Displacement regression

The old draw has one long vessel. The replay of Preferred reproduces the reported pooled boundary change, including the serial-pair recovery. The table below shows how displacement distinguishes it even on that easier distribution.
""")
table('Suite','Candidate','Boundary change mm','Center displacement error','Succession missed area')
for s in ['dev','holdout','scaleoriginal']:
    for c in ['oracle','line','preferred']:
        key=s+'1' if c=='oracle' else ('' if s=='dev' else s)+c
        d=read(key)['families']
        row(s,c,d['pooled']['change'],d['pooled']['drift'],d['succession']['missed'])
print("""
## Reproduction

Build the environment with the prescribed dev tag. In round3 run `./run oracle replay` or replace oracle by any control name in the development table. Supply an absolute third argument pointing to locked-holdout, locked-blind, locked-independent or locked-scaleoriginal to change fixtures. The runner uses disposable Docker containers. Raw logs and complete per-regime values are under round3/logs/locked-*/results.json. The grader and public thresholds are identical across these runs.
""")
