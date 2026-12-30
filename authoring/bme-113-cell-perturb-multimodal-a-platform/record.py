from pathlib import Path
import json,hashlib,subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
s=json.loads((a/'seed_spec.json').read_text())
assert subprocess.check_output(['git','-C',a/'upstream-repo','rev-parse','HEAD'],text=True).strip()==s['head_sha']
public=sorted(f for f in t.rglob('*') if f.is_file() and (f.parent==t or t/'environment' in f.parents))
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

This is the complete SHA-256 manifest relative to the task root. The Docker build context contains only the environment entries. It includes one generated smoke tile. The verifier, solution, upstream repository metadata and private reports are excluded.

Reviewed the public text for source identity, author names, venue references, identifiers and links. The complete task tree passed a scan for the specified usernames, host, group, shared paths, mirrors and provenance strings. No provenance or anonymity leaks found. The ordinary word “cell” denotes a biological object. No archives or symlinks are shipped.

```
'''+''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(t)}\n' for f in public)+'''```
''')
keys=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oracle1','oracle2']
from datetime import datetime
import re
r=a/'repair'
def read(path):
    return json.loads(path.read_text())
runs={k:read(r/(k+'.logs')/'results.json') for k in keys}
oracle=runs['oracle1']['cases']
assert oracle==runs['oracle2']['cases'] and all(v['pass'] for v in oracle)
def harbor(agent):
    trial=next((r/'jobs'/agent).glob('*/result.json'))
    result=read(trial)
    assert not result['exception_info']
    assert read(trial.parent/'verifier/results.json')['cases']==runs['oracle1' if agent=='oracle' else agent]['cases']
    times=result['verifier']
    return (datetime.fromisoformat(times['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(times['started_at'].replace('Z','+00:00'))).total_seconds()
duration=harbor('oracle')
nop_time=harbor('nop')
strong=runs['strong_competent_baseline']['cases']
failures=[sum(not v['pass'] for v in strong[i:i+6]) for i in range(0,72,6)]
assert sum(n>=2 for n in failures)>=4 and strong[-1]['pass']
slow=max(int(re.search(r'wall_ns (\d+)',(r/k).read_text())[1])/1e9 for k in keys[-2:])
report=f"""# Role A repair verification

The repaired ARM64 Docker image passed 79/79 checks twice with identical case values, limits and decisions. The slower run took {slow:.3f} s, giving {600/slow:.1f}× headroom under the 600 s verifier timeout. The CPU-only environment uses the authorized base, two CPUs and no network. The Docker gate also caps memory and swap combined at 3 GiB.

## Decoder repair

The fixed export now resolves equal nearest distances by lowest panel row before blank validation. For equal-weight unit codes, the squared distance differs between rows only through the sum of the four selected trace entries. A common binary denominator makes these sums exact for float64 inputs. The normalized distance cutoff, brightness, spatial assignment and scoring limits are unchanged. The verifier pins the revised kernel digest.

The Docker regression in repair/decoder_regression.py used a valid 210-row panel with six equal positive bits. It checked both support orders at active indices 0, 105 and 208 against blank 209, including cell counts and brightness. Increasing one blank-only entry by one float64 step invalidated the whole batch. The public smoke also passed. See repair/decoder.log.

The earlier Harbor 0.28.0 runs under repair/jobs/ predate this decoder change. Their oracle and nop case records agree with the current Docker runs.

## Earlier registration repair and execution

The original sparse failure reproduced at 0/79 with an unsafe warp. The repaired detector estimates local peak width, centre, amplitude and pedestal with shot-noise weighting and a robust contrast test. Reciprocal matches, at least six pairs, a condition bound and full column rank protect the affine fit. Each proposed update must satisfy both the corner displacement bound and constant Jacobian determinant bound. A rejected update preserves the last valid model, initialized to bounded coarse translation. Round zero remains fixed.

Sparse retained 50, 44, 53, 53, 50, 51 and 55 peaks. Maximum component was 3.074027 px and minimum determinant 0.981229. The private regression also passed empty, two-point and collinear sets, excessive initial shifts, narrow dim and broad bright peaks, and unsafe candidate tests. The public smoke passed.

The fixed pipeline calls the upstream phase correlation kernel on seven exposures, combines its translations with the submitted coefficients and applies cubic resampling to every plane and colour. The oracle removes backgrounds, separates colours, fits anisotropic spots and iteratively subtracts and refits overlapping signals. The fixed upstream normalized nearest-code decoder rejects invalid and blank traces. Plane-specific raster membership and the upstream counting loop produce cell profiles. The grader stages only the two submissions alongside digest-checked fixed files. See PROVENANCE.md for the source crosswalk.

## Calibration

The repaired oracle passed the original 79 checks before calibration. Five mean margins exceeded 28%. At that calibration step the only changes to the independent verifier were the two limit vectors, mirrored in the public contract. The original B freeze remains historical. Acquisition, seeds, scoring, safety and worker code are unchanged. Margins are 100 × (1 − error / limit) using unrounded results. Field margins use the largest error among 12 fields.

|Error|Mean|Limit|Margin|Worst field|Error|Limit|Margin|Strong mean|Strong field failures|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
"""
for i,m in enumerate(oracle[72:78]):
    worst=max(oracle[i:72:6],key=lambda v:v['value'])
    def row(v):
        margin=100*(1-v['value']/v['limit'])
        assert 15<=margin<=24
        return f"{v['value']:.8f}|{v['limit']}|{margin:.2f}%"
    report+=f"|{m['axis']}|{row(m)}|{worst['family']}|{row(worst)}|{strong[72+i]['value']:.8f}|{sum(not v['pass'] for v in strong[i:72:6])}/12|\n"
report+="""
All 72 field checks, six means and the binary execution check passed. Execution includes finite arrays, geometry, bounds, valid active labels, positive cell membership, assignment, resource limits and worker completion. Hard validity conditions have no percentage tolerance.

## Docker controls

|Run|Pass|Fail|Execution|Reward|Wall s|Cgroup peak MiB|
|---|---:|---:|---|---:|---:|---:|
"""
for k,d in runs.items():
    log=dict(re.findall(r'^(wall_ns|peak_bytes|reward) (\S+)',(r/k).read_text(),re.M))
    assert float(log['reward'])==int(k.startswith('oracle'))
    assert int(log['peak_bytes'])<=3*2**30 and int(log['wall_ns'])<120e9
    report+=f"|{k}|{d['counts']['pass']}|{d['counts']['fail']}|{d['families']['execution']}|{log['reward']}|{int(log['wall_ns'])/1e9:.3f}|{int(log['peak_bytes'])/2**20:.1f}|\n"
report+="""
The untouched starter and the standalone program leave the required registration entry point unimplemented. The static control uses coarse shifts and spectral matching at intensity maxima. The strong baseline receives the same repaired registration, background calibration and colour unmixing as the oracle. It fits individual 3D peaks, filters by support and suppresses competing labels. Miss, localization and cell profile fail in every regime. False discovery also fails outside sparse. Both quantitative controls complete all fields.

Raw Docker logs and native trials are under repair/ and repair/jobs/. Run gate.sh from the benchmark root after rebuilding the image. The private regression uses the installed solution with /workspace and /tests on the Python path. See repair/final.sha256 for the current task digest list.
"""
(a/'A-REPORT.md').write_text(report)
(r/'final.sha256').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(t)}\n' for f in sorted(t.rglob('*')) if f.is_file()))
status=read(a/'A-STATUS.json')
status.update(status='ready_for_b',strong_baseline_failed_regimes=sum(n>=2 for n in failures),wrong_controls_failed=4)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
