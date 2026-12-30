"""Summarize the unmodified Docker receipts for the handoff."""
from pathlib import Path
import json,sys,tomllib,hashlib,subprocess
c=Path(__file__).resolve().parent
a=c.parent
task=a.parents[1]/'tasks'/a.name
wrong='r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
oracles=['oracle/'+v for v in sys.argv[1:]]
assert len(oracles)>=2
controls=[f'{k}/scored' for k in wrong]
extra=[]
subprocess.run([sys.executable,str(c/'check_receipts.py'),*controls,*extra,*oracles],check=True,stdout=subprocess.DEVNULL)
summary=json.loads((c/'metrics.json').read_text())
limits=json.loads((c/'limits.json').read_text())
timeout=tomllib.loads((task/'task.toml').read_text())['verifier']['timeout_sec']
fresh=int((c/'validation-final-offset').read_text())
panel=int((c/'validation-panel-offset').read_text())
independent=int((c/'independent-offset').read_text())
holdout=int((c/'holdout-offset').read_text())
blind=int((c/'blind-offset').read_text())
confirmation=int((c/'confirmation-offset').read_text())
regrade=json.loads((c/'crosscheck.json').read_text())
assert regrade['shipped_verifier_sha256']==hashlib.sha256((task/'tests/verify_suite.py').read_bytes()).hexdigest()
rows=[(c/'report_intro.md').read_text()]
def para(s):
    rows.append(s.strip()+'\n\n')
def table(columns,data):
    rows.append('| '+' | '.join(columns)+' |\n|'+'---|'*len(columns)+'\n')
    for row in data:rows.append('| '+' | '.join(map(str,row))+' |\n')
    rows.append('\n')
def receipt(run):
    return json.loads((c/run/'results.json').read_text())
def hashes(run):
    return (c/run/'inputs.log').read_text().splitlines()
def checks(run):
    d=receipt(run)
    final=regrade['runs'][run]
    assert final['original_sha256']==summary[run]['sha256']
    assert final['release_reward']==d['reward']
    assert final['release_pass_count']==d['counts']['pass']
    for key,score in summary[run]['scores'].items():
        assert abs(final['pooled'][key]['worst_headroom_pct']-score['worst_margin']) <= .00501
    for line in hashes(run)[2:]:
        digest,name=line.split('  ')
        if name=='install.sh':path=c/run.split('/')[0]/name
        elif '/' in name or name=='task.toml':path=task/name
        else:path=task/'tests'/name
        if name=='phantom_gen.py' and (c/run/'alt-tests').exists():
            orig=path.read_bytes()
            path=c/run/'alt-tests'/name
            suffix=run.split('scored-')[1]
            if suffix in ('validation','blind','holdout'):
                seed={'validation':panel,'blind':blind,'holdout':holdout}[suffix]
                expected=orig.replace(b'rng = np.random.RandomState(spec.seed)\n', f'rng = np.random.RandomState(spec.seed + {seed})\n'.encode())
            else:
                offset=confirmation if suffix=='confirmation' else independent
                expected=orig+f'\nfrom dataclasses import replace\nREGIME_SPECS = [replace(s,seed=s.seed+{offset}) for s in REGIME_SPECS]\n'.encode()
            assert path.read_bytes()==expected
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,(path,run)
for run in summary:
    checks(run)
    assert hashes(run)[1]==(c/'scoring-image.log').read_text().strip()
    assert hashes(run)[2:5]==hashes('oracle/scored-dev')[2:5]
assert all(summary[r]['reward']==0 for r in controls)
assert all(summary[r]['reward']==1 and summary[r]['passed']==18 for r in oracles)
assert summary[controls[0]]['multiple_axis_failures']==12
assert summary[controls[1]]['multiple_axis_failures']>=4
para('## Full Docker runs')
para(f"""The build used only `bmebench-a-{a.name}:r1` on linux/arm64, NVIDIA GB10, with `--rm --network none --cpus=2 --memory=4g --gpus all`. The final scoring image was `{(c/'scoring-image.log').read_text().strip()}`. Every evidence folder contains input hashes, console log, wall seconds, results JSON and reward. All paths here are relative to `a-controls/`. The 18 required checks comprise three integration checks, 12 acquisitions, one pooled check, repeatability and resources. The verifier timeout is 1,800 seconds. I increased it from 900 seconds to cover the measured cost of the live stage, three-view fitting and concurrent GPU workloads. The per-CLI timeout is 180 seconds.""")
para(f"""All 11 runs below used the same final image and verifier. Each run installed the indicated submission. Development uses seeds 101–112. The independent and confirmation populations add offsets {independent} and {confirmation} to all 12 seeds, changing anatomy, respiratory phase, acquisition and evaluation probes. The paired scans `validation`, `blind` and `holdout` use detector offsets {panel}, {blind} and {holdout} in the random seeds only. They change shifts, spectral schedules, gain, lag, noise and defects while keeping the same patients. The holdout was drawn after the last scoring change. The other populations were first run earlier and their measurements informed calibration. The report script verifies each seed diff, input digest and the correspondence of the public tables and scoring code.""")
para("The slowest oracle run took 294 seconds including Docker startup, leaving a 6.12× runtime factor. CPU and CUDA processes ran concurrently on a shared host. All timing factors below divide the timeout by actual end-to-end Docker wall seconds including installation.")
table(['Directory','Reward','Checks passed','Failed scans','Scans over ≥2 numerical limits','Verifier s','Wall s','Timeout / wall'],[[f'`{r}`',summary[r]['reward'],str(summary[r]['passed'])+'/18',summary[r]['failed_scans'],summary[r]['multiple_axis_failures'],summary[r]['seconds'],summary[r]['wall'],f"{timeout/summary[r]['wall']:.2f}×"] for r in summary])
para("""The count in the fifth column excludes any missing metric, API, physical or resource failure. A zero there can therefore also describe a no-op or an otherwise accurate implementation that bypasses the FFD. The original winner produced valid reconstruction scores on every scan. Its numerical failures stand even if the live stage and resource gates are dropped.""")
table(['Control']+list(limits),[[r.split('/')[0]]+[f"{summary[r]['scores'][k]['mean']:.5g}" if k in summary[r]['scores'] else 'unavailable' for k in limits] for r in controls+extra])
aux=regrade["runs"]["calibrated_winner/locked"]
para("## Additional calibration ablation")
para(f"""I also tested the exact recovered fitter with only its input reader replaced by the complete reference panel stage. This supplies the reference live interface and the estimated camera corrections. The control was run separately under the earlier v1 scalar gates. Its original reward was {aux['original_reward']}. The final threshold replay yields **{aux['release_reward']}** with {aux['release_pass_count']}/18 checks. See `calibrated_winner/locked` and `crosscheck.json`. This is a diagnostic of how much the panel stage contributes. It is separate from the five required controls.""")
para("The augmented pipeline passes once the complete reference calibration has been supplied. This confirms that the new measurement stage is consequential. The original fitter remains viable for calibrated data. The evidence does not establish that every derivative of the winning fitter will fail.")
para("## Calibration history and reproducibility")
para("""The first `oracle/confirmation` attempt ended with infrastructure reward 0.0 before the last reconstruction. A ground-truth determinant of 0.446 violated a private generator threshold of 0.45. I aligned that sanity assertion with the published [0.30, 2.50] safety interval. The generator diff is in `lock-v3/generator.diff`. Both `oracle/handoff-confirmation` and `oracle/scored-confirmation` subsequently passed with the same seeds. The generator error is retained outside the completed-run table.""")
para("""The calibration runs showed different sensitivity to motion phase and low-dose attenuation. A 1.936% held-out projection error informed the change from 2.24% to 2.31%. A 2.587 mm tracking error motivated 3.07 mm. The paired acquisition with the largest determinant error informed the 0.0639 ceiling. The low-dose registered preview error varied from 0.01937 to 0.02368. The subject with mean clean integral 1.279 had the largest error, while the smallest error was at mean 1.130. See `panel_variation.py` and its log. The final live limit combines an absolute floor with a 2.22% relative tolerance, and retains the independent absolute pooled gate. It is computed on ground truth, so a submitted image cannot raise its own limit.""")
para("""For repeatability I kept the earlier full runs and their original rewards. The Docker audit `regrade.sh` executes the final comparison loops directly on the unrounded records. The source check permits differences in the limits and the added clean-line mean only. For older runs that lack this reference statistic the script reads the same scan's mean from its final seeded repeat. It verifies matching preview errors where present. `crosscheck.json` records hashes, original scores and replay results. This crosscheck supplements the 11 fresh full runs above.""")
history=[(r,d) for r,d in regrade['runs'].items() if r.startswith('oracle/') and 'scored-' not in r]
assert all(d['release_reward']==d['original_reward']==1 and d['release_pass_count']==18 for r,d in history)
table(["Earlier full run","Original reward","Final checks on saved metrics"],[[r,d['original_reward'],str(d['release_pass_count'])+"/18"] for r,d in history])
para('## Oracle accuracy and margins')
para('All errors are lower-is-better. Headroom is 100 × (1 − measured / limit). Each worst value corresponds to the largest error-to-ceiling ratio across the 12 scans. The raw maximum is also in the receipts. Displaced detectors reduce lateral coverage, so the volume ceiling is 2.10 in half-fan geometry and 1.80 otherwise. The preview ceiling uses the clean integrals as specified in the contract. The two columns of limits are enforced independently. Safety, integration and schema invariants are binary checks.')
for r in oracles:
    para(f"### `{r}`")
    table(['Axis','Mean','Limit','Margin','Worst','Ceiling','Margin','Scan'],[[k,f"{v['mean']:.6f}",limits[k][0],f"{v['mean_margin']:.2f}%",f"{v['worst']:.6f}",f"{v['ceiling']:.6g}",f"{v['worst_margin']:.2f}%",v['worst_id'].split('_')[0]] for k,v in summary[r]['scores'].items()])
para("## Binding margins across runs")
para("For each of the twelve limits the binding margin is the smallest margin measured over the six final scored suites. The table also reports the largest margin on a less demanding population. This distinguishes the worst observed performance from variation among populations. See the individual tables for every score.")
data=[]
for k in limits:
    pair=[]
    for side in ("mean_margin","worst_margin"):
        margins=[summary[r]["scores"][k][side] for r in oracles]
        pair.extend([f"{min(margins):.2f}%",f"{max(margins):.2f}%"])
    data.append([k]+pair)
table(["Axis","Tightest mean","Largest mean","Tightest scan ceiling","Largest scan ceiling"],data)
para('## Safety, resources and physical repeatability')
data=[]
for r in oracles:
    cases=receipt(r)['cases']
    m=[x['metrics'] for x in cases[3:15]]
    mem=cases[-1]['metrics']
    det=cases[-2]['metrics']
    data.append([r,min(x['min_jac_det'] for x in m),max(x['max_jac_det'] for x in m),max(x['folded_frac'] for x in m),max(x['zero_mean_mm'] for x in m),max(x['jac_fd_rel'] for x in m),mem['total_mem_est_gib'],mem['cli_peak_vram_gib'],mem['eval_peak_vram_gib'],det['vol_diff_e3'],det['mean_disp_diff_world'],det['mean_jac_det_diff']])
table(['Run','ROI min det','ROI max det','Fold fraction','Gauge mm','FD error','Total GiB','CLI CUDA GiB','Eval CUDA GiB','Repeat volume ×1000','Repeat displacement','Repeat det'],data)
para('## Reproduction')
para(f"""From the repository root, build the exact tag with `docker build -t bmebench-a-{a.name}:r1 tasks/{a.name}/environment`. Use `bash authoring/{a.name}/a-controls/run.sh CONTROL NEW_LABEL` where CONTROL is one of the control directories above or `oracle`. For full reseeding append the argument `{confirmation}`, `{independent}` or `{fresh}`. Use `bash paired.sh oracle NEW_LABEL {holdout}`, `bash paired.sh oracle NEW_LABEL {blind}` or `bash paired.sh oracle NEW_LABEL {panel}` in the same directory for the paired acquisition. The runner requires a new label and always removes the container. Remove the tag with `docker rmi -f bmebench-a-{a.name}:r1 || true` after the runs. Earlier calibration experiments are retained separately from these receipts.""")
(a/'A-REPORT.md').write_text(''.join(rows))
