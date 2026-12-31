from margins import *
seeds = (a/'r2/cohort.seed').read_text().split()
labels=['fresh','b','c','d']
def validate():
    for tag,seed in zip(['','_b','_c','_d'],seeds):
        for p in (t/'tests').iterdir():
            assert (a/('r2/validation'+tag)/p.name).read_text()==p.read_text().replace('base_seed: int = 75239881','base_seed: int = '+seed)
def combined(runs):
    parts = [runs[label+'1']['metrics'] for label in labels if label+'1' in runs]
    def average(rows):
        return {m:sum(row[m] for row in rows)/len(rows) for m in metrics}
    return dict(metrics=dict(pooled=average([p['pooled'] for p in parts]),
                             regimes={k:average([p['regimes'][k] for p in parts]) for k in parts[0]['regimes']}))
def individual(d):
    return [margin(v,regime[m]) for r in d['metrics']['regimes'].values() for m,v in r.items()]
def summary(runs):
    out=['','### Variation across held-out seeds','',
         'Every seed is graded separately under the unchanged verifier. The binding summary above uses maxima across the four independent panels. The supplementary means weight panels equally. The table below shows every seed separately, including nonbinding margins. All raw scores are in the named run directories.','','| Seed | Run | Pooled margins (%) | Worst-regime margins (%) | Range across all regime checks (%) |','|---|---|---|---|---|']
    for key,number in zip(labels,seeds):
        if key+'1' not in runs:continue
        d=runs[key+'1']
        values=[f'{x[-1]:.2f}' for x in bindings(d)]
        r=individual(d)
        out.append(f'| {number} | {key}1 | {", ".join(values[:5])} | {", ".join(values[5:])} | {min(r):.2f}–{max(r):.2f} |')
    out+=['','Column order within each list is Source, Volume, Structure, Active and Quiet. The first holdout after the final freeze showed extra slack on Volume and Active. Three additional seeds were drawn together and all retained to measure that variability. No thresholds, oracle or workload were changed. On seed 3123796235 considered alone, the pooled Active margin and worst-regime Volume and Active margins exceed 24%. Four individual checks across the four seeds exceed 28% (peak 31.42%). None of those sets the largest validation error for its limit.']
    return out
if __name__=='__main__':
    validate()
    runs={k+'1':read('final_'+k+'1') for k in labels if (a/'r2-runs'/('final_'+k+'1')/'results.json').exists()}
    print(*summary(runs),sep='\n')
    print(list(bindings(combined(runs))))
    print('max',max(individual(combined(runs))))

def binding_limits(runs):
    # For each gate, take the largest error observed on any independent
    # validation run. An average cannot establish all panels passed.
    panels = [runs[k+'1'] for k in labels]
    return {'metrics':{
        'pooled':{m:max(p['metrics']['pooled'][m] for p in panels) for m in metrics},
        'regimes':{r:{m:max(p['metrics']['regimes'][r][m] for p in panels) for m in metrics}
                   for r in panels[0]['metrics']['regimes']}}}
