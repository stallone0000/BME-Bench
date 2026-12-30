from inspect_scores import read
import json,re
from pathlib import Path
def log(p):
 return Path(p+'.txt').read_text()
oracle=read('oracle_final1.txt')
for p in ['oracle_dev2','oracle_final2']:
 x=read(p+'.txt')
 assert x['counts']['pass']==50 and x['cases'][1:]==oracle['cases'][1:]
native=json.loads(next(Path('harbor.PMv243').glob('*oracle/*/verifier/results.json')).read_text())
assert native['cases'][1:]==oracle['cases'][1:]
print('''# Role A repair verification

## Scale and posterior observability

The repair preserves the fixed 36 acquisitions, all limits, the reference and all controls. Previous calibration used this same suite. The contract now exposes the preoperative unit material directions and the residual family. Neither estimator uses the extra field. The smoke state now has the graded mode counts. The six pooled, group and frame scores match the earlier run in oracle_dev2.txt exactly.

For the jointly clean samples, normalized descriptor blends identify barycentric weights almost surely, since any six independent continuous source vectors are linearly independent almost surely. Two clean explanations with identical hits in relative camera coordinates must therefore have the same material interpolation. In object coordinates, the difference of their interpolated displacements equals a translation plus a linear transform of the centered camera points. This includes changes of scale and rotation. All these columns together have full rank, even including the sine and cosine components for arbitrary residual phases. Consequently the motion coefficients and the camera linear map agree. Proper rotations and positive scales give the same multiplier. The CT projection bound also directly rules out a response proportional to V. No hidden-only coefficient combination survives. This argument concerns clean measurements. Performance under noise and corruption is measured empirically on the entire fixed suite.

The Docker audit in anchor-audit.log covers all 36 frames. The minimum joint count was 316, the minimum metric anchor was 1.6531045 mm and the minimum normalized singular value was 0.0019829. Maximum absolute mean range bias was 0.0013424 mm or less. Residual dilation stayed below 0.004843%, and residual displacement below 0.0104 mm per vertex. The verifier checks these generation bounds before scoring. Negative tests rejected a 0.003 V response, a 0.6 mm response on 150 unseen vertices, a 0.01 mm range offset and an extra 0.003 V residual. No thresholds were changed.

## Execution and repair

The fixed adapter lifts relative depths, computes bidirectional confidence, and fits a proper rotation and translation from weighted correspondences. The solution initializes by robust similarity sampling. It repeatedly finds front triangles, differentiates the normalized projected descriptor field and jointly estimates scale, pose and 22 motion coefficients. Structure attention adjusts local penalties. Replay invokes the upstream weighted SVD, Euler conversion and hierarchical gated flow on the numeric state. The separate verifier rasterizes both complete surfaces and checks hidden tissue, calibrated geometry and distortion. See PROVENANCE.md for the source mapping.

## ARM64 Docker

The imaging base runs offline on two CPUs without a GPU or checkpoint. build.sh passed the interface smoke. trial.sh starts a new disposable 3 GiB container per row. Times include installing the submitted methods. Peak is cgroup memory.peak.

| Run | Reward | Passed | Failed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|''')
for p in ['oracle_final1','oracle_final2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
 x=read(p+'.txt')
 ms,peak,reward=re.search(r'elapsed_ms=(\d+)\s+peak_bytes=(\d+)\s+reward=([.\d]+)',log(p)).groups()
 assert float(reward)==float(p.startswith('oracle'))
 print('|',p,'|',reward,'|',x['counts']['pass'],'|',x['counts']['fail'],'|',int(ms)/1000,'|',peak,'|')
strong=x
print('''
Nop leaves the methods absent. The standalone similarity solver has no adapter integration and cannot supply a state. Static uses robust alignment and zero tissue motion. The strong control uses Role B’s robust pose, subtriangle descriptor interpolation and reweighted joint 29-parameter fit. Its group mean misses at least four axes in all 12 regimes. The two final runs, original-limit run and native oracle have identical frame and aggregate records.

## Error ceilings

Headroom equals 100 × (1 − error / ceiling). Each group and frame entry takes the largest error for that axis. Scores use full precision.

| Scope | Axis | Oracle | Limit | Headroom | Strong |
|---|---|---:|---:|---:|---:|''')
for i,(scope,sl) in enumerate(zip(['Pool','Worst group','Worst frame'],[slice(-1,None),slice(4,-1,4),slice(1,-1)])):
 def worst(d):
  return list(map(max,zip(*(r['errors'] for r in d['cases'][sl] if i!=2 or '/' in r['name']))))
 for n,v,b,l in zip(['Pose mm','Material mm','Visible mm','Silhouette %','Strain %','Scale %'],worst(oracle),worst(strong),oracle['limits'][i]):
  h=100*(1-v/l)
  assert 15<=h<=24
  print(f'| {scope} | {n} | {v:.10f} | {l} | {h:.2f}% | {b:.10f} |')
print('''
## Hard checks

All 36 numeric states passed integrity, shape, finite-value, transform and coefficient bounds. All 36 meshes passed geometry safety checks. These are binary gates. repair-audit.log records the extrema.

| Check | Observed | Requirement |
|---|---:|---:|
| Minimum axial depth mm | 158.934 | ≥105 |
| Edge ratio range | 0.88213–1.13603 | 0.52–1.64 |
| Minimum normal cosine | 0.98933 | ≥0.59 |
| Minimum rendered pixels | 8463 | ≥1 |
| Minimum distinct support | 199 | ≥12 |
| Maximum covariance condition | 56.294 | ≤100000 |
| Minimum weight sum | 248.79 | ≥1 |
| Maximum absolute mode coefficient | 1.820 | ≤4 |

## Strong control group failures
''')
for row in strong['cases'][4:-1:4]:
 assert len(row['failed'])>=2
 print('-',row['name'],'—',', '.join(row['failed']))
print('''
## Native Harbor

Harbor 0.28.0 job records are in harbor.PMv243. Oracle scored 1.0 with 50/50 checks and no exception. Its verifier took 15.983630 seconds, giving 37.54× timeout coverage at 600 seconds. Nop scored 0.0. The full task digest inventory is repair.sha256. PUBLIC-HANDOFF.md lists the public subset.
''')
