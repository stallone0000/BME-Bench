from verify2 import *
from pathlib import Path
def score(name):
    return float((base/name/'reward.txt').read_text())
def vals(name):
    return [100*(1-z['detail']['value']/z['detail']['ceiling']) for z in load(base/name)['cases'][-25:]]
def outside(name):
    return [(i,m) for i,m in enumerate(vals(name)) if not 15<=m<=24]
p=a/'validation2.md'
body=p.read_text().split('### Independent checks')[0].rstrip()
body+='''

### Independent checks

After freezing both source and limits, the matched scanner seed was drawn from OS randomness. Development used 48201765 and validation used '''+(a/'holdout2.seed').read_text().strip()+'''. No holdout scores were used to change the limits. I also ran two extra transfer checks. Each retains the same 24-case size, both aggregations, original 25 ceilings, build and worker. Both extra suites were run twice with identical numerical results. The first changes every panel root. The second changes regional peak displacement and log shape by independent factors in [0.9,1.1] and contrast by factors in [0.94,1.06] at fixed anatomy, with a new scanner draw. The latter preserves calibration error relative to contrast before clipping.

| Additional run | Checks | Reward | Verifier s | Pooled margin range | All 25 margins |
| --- | ---: | ---: | ---: | --- | --- |
'''
for name in ['population','population2','transfer','transfer2']:
    d=load(base/name)
    v=vals(name)
    body+=f"| {name} | {d['counts']['pass']}/86 | {score(name)} | {d['summary']['verifier_sec']:.3f} | {min(v[-5:]):.3f}–{max(v[-5:]):.3f}% | {min(v):.3f}–{max(v):.3f}% |\n"
body+='\nThe fully resampled panel and its repeat used '+str(json.loads((base/'population/roots.json').read_text()))+' (three object roots, scanner). The regional transfer roots were '+str(json.loads((base/'transfer/roots.json').read_text()))+''' (scanner, mechanical and contrast factors). The tighter design band is verified on the two designated scanner suites. The extra checks measure sensitivity beyond them. The fully resampled panel passed, but the design band did not generalize to every protocol statistic. In particular, its leakage tracking margin exceeded 28%. I retained the frozen scores and thresholds. The following lists every additional result outside 15–24%, excluding the identical population repeat.

'''
for name in ['population','transfer']:
    for i,m in outside(name):
        label=['exchange','interleaving','leakage','dropout','pooled'][i//5]
        body+=f'* {name}, {label}, {axes[i%5]} {m:.3f}%\n'
body+='''
## Reproduction and limits

Run `reproduce2.sh` from this directory for the tagged ARM64 build, archived positive replay, five controls, paired oracle suites, supplementary transfer checks, physical audits and source and result comparison. The script uses the saved test copies in the supplementary directories to preserve the original random roots. Check the copy against the task before reuse. The launcher sets two CPU slots, four thread flags, 4096 MiB and no network. It uses disposable containers and explicit cleanup on interruption. Only the requested temporary image tag is removed. The per-run sources, test hashes, cgroup counters, results and rewards are in runs/r2. The public inventory is in PUBLIC-HANDOFF.md. The private inventory is in runs/r2/task.sha256.

Runtimes are wall times on this shared ARM64 host. The operator derivatives hold support indices fixed, and the fit is an approximate inverse under noise and finite truncation. No agent success rate is inferred from these controls. Any replacement generator should independently recheck calibration because a change in the cohort can affect the protocol margins.
'''
p.write_text(body)
