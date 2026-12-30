"""Publish only verified results to the private authoring directory."""
from pathlib import Path
import json,subprocess,sys
r=Path(__file__).resolve().parent
a=r.parent
def check(which):
    result=subprocess.run([sys.executable,str(r/(which+'.py'))],capture_output=True,text=True)
    print(result.stdout)
    if result.returncode: raise RuntimeError(result.stderr)
    return result.stdout
(r/'verification.log').write_text(check('audit')+check('verify'))
meta=json.loads((r/'status.json').read_text())
check_log=(r/'check.log').read_text()
assert str(meta['fresh_seed']) in check_log
assert 'RMS recurrence checked' in check_log
assert 'MemoryError' in (r/'negative.log').read_text()
assert 'changed operator' in (r/'negative.log').read_text()
assert (r/'cleanup.log').exists() and 'Untagged' in (r/'cleanup.log').read_text()
meta.update(real_system_mechanisms=[
    'Flanking sharing contrasts versus short non-crossover donor tracts',
    'Shared parental clone transmission and repeat assignment across siblings',
    'Linked offspring donor tags with second-generation repeat changes',
    'Mutation calls, family recurrence and callable per-haplotype rate by motif band'])
def load(name):return (r/name).read_text().strip()
review=f"""# Round 2 Role A verification

**Ready for B.** Both development and unseen validation passed twice in independent containers. All five negative controls earned 0.0. The slowest full verification was {meta['slowest_wall_seconds']:.3f} s, giving {meta['runtime_headroom_factor']:.2f}× headroom against the stricter internal budget. The maximum reference worker peak was {meta['oracle_peak_kib']} KiB. All 60 development and validation margins fall between {meta['minimum_margin_percent']:.3f}% and {meta['maximum_margin_percent']:.3f}%.

"""+load('intro.md').split('\n',1)[1].strip()+f"""

## Calibration and independent validation

The first two unweighted pilots passed their ceilings but some margins were outside the requested 15–24% interval. They remain in r2/calibration and r2/second. An earlier staging attempt without a calibrated limits file was stopped before any result. The final scoring weights the nominated child's intervals eightfold at either endpoint to emphasize tract localization while retaining all child-sides. The recurrence axis uses the root of the weighted mean squared family error expressed in proportions. These definitions are explicit in the public contract.

{load('basis.md')}

The task and score hashes were frozen before generating validation seed {meta['fresh_seed']}. Development uses seed {meta['dev_seed']}. Fresh replay changes only the seed in a temporary copy of the generator inside Docker. The public files, scorer and thresholds are identical. The two repeats for each seed have identical per-panel totals, metrics and case decisions. This is empirical verification on two fixed suites. Other samples can yield different margins.

The private checker recomputed the 30 values per run from per-panel totals using the published denominators. It also checked the exact ceilings, the source digests, worker limits, reward and cohort failures. Separate reduced-suite controls exercised operator replacement and a resident memory breach. Both produced zero. Full input and small-case checks are in r2/check.log.

## Docker receipts

{load('summary.md')}

The runs used the native ARM64 compbio base, no network, two CPUs and 4 GiB. Only the verifier wall time is shown. Separate image build, solution installation and smoke are excluded. The archive row uses the archived build and scorer. Logs show startup errors for the two structural controls. The other three completed all 864 panels. All Docker runs used automatic removal. The task tag was removed after verification.

## Hidden cohort and pooled losses

Each margin is 100 × (ceiling − measured loss) / ceiling. Display rounding has no role in reward. The strong and R1 columns show development results.

{load('table.md')}

## Reproduction

From the repository root, run the following commands. The Docker replay regenerates logs and removes the task tag on exit. The second command checks stored receipts without Docker. The archived and active files are separate. Role B can start from the nine public digests in PUBLIC-HANDOFF.md. This round was verified directly in Docker. The earlier Harbor report belongs to the archived task.

```bash
r=authoring/{a.name}/r2
bash "$r/reproduce.sh"
python3 "$r/verify.py"
```
"""
(a/'A-REPORT.md').write_text(review)
(a/'A-STATUS.json').write_text(json.dumps(meta,indent=2)+'\n')
