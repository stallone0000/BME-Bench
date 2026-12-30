from inspect_final import *
suites = ['dev-1','dev-2','fresh-1','fresh-2']
controls = ['nop','standalone_bypass','decoupled_or_static','multiscale_dp','strong_competent_baseline']
results={k:read(k) for k in suites+controls}
dev, fresh = results['dev-1'], results['fresh-1']
for k in suites:
    r = results[k]
    assert r['reward']=='1.0' and not r['unsafe'] and r['kkt']<=1e-5
    assert r['time']<120 and r['peak']<3*2**30
for k in ('dev','fresh'):
    for field in ('rows','pooled','kkt'):
        assert results[k+'-1'][field]==results[k+'-2'][field]
for rec in [dev,fresh]:
    for key,lim in [('pooled',pool),('worst',worst)]:
        assert all(15<=margin(v,c)<=24 for v,c in zip(rec[key],lim))
for k in controls:assert results[k]['reward']=='0.0'
strong=results[controls[-1]]
fails={i:m for i,m in enumerate(strong['bad']) if len(m)>=2}
assert len(fails)>=4 and strong['unsafe']==0 and strong['kkt']<=1e-5
fresh_seed=int(re.search(r'^SEED = (\d+)',(here/'fresh/check.py').read_text(),re.M)[1])
image=re.search('writing image sha256:([a-f0-9]{64})',(logs/'build').read_text())[1]
out=[]
p=out.append
p(f'''# Round 0 engineering report

## Scope and ground truth

The strong-fit gate passed. The official client has working Python model and optimization code. The linked article and the implementation trace are in PROVENANCE.md. This task isolates one server broadcast and one site-local recalibration at a warm checkpoint. The real common/distribution prompt similarity, site and annotation context, convolution, spatial and channel attention, per-coefficient interpolation, detached dual predictions and incomplete supervision are on the execution path. The simulator supplies a compact synthetic checkpoint and polar decoder in place of expensive network training. There is no need for the repository's ancillary x86 tree-filter wheel, downloads or private records.

Each of 12 regimes contributes 2 independent five-site federations with 8 eyes per site, 960 eyes per suite. The grader generates continuous eccentric disc and cup surfaces with sector thinning, shadows, vessels, blur, spectral cross-talk, illumination, crescents and correlated sensor artifacts. The fixed feature block and similarity-weighted peer parameters are evaluated before every client call. In the simulator, checkpoint error has a site term in this feature space, with eye-specific calibration offsets, common decentration and elliptic distortion, plus residual noise. The code exposes only the current site's arrays to the candidate worker. The separation simulates site-local calls. It does not protect against hostile code running as root. The scorer keeps truth in its own process, loads the frozen module by verified source hash and recomputes logits, loss gradients and geometry independently using PyTorch and NumPy.

A private first-site intervention (path_audit.py and verified/path_audit) held the original scorer fixed. The unmodified oracle's projected residual was 9.61e−9. Disabling both attention contributions while preserving the two skip paths shifted context features by up to 0.729 and raised the residual to 0.001423. Using the population broadcast for both heads instead raised it to 0.07656. Both exceed 1e−5. This establishes that the upstream blocks affect graded outputs.

The oracle extends the local decoder in place. It fits both bounded heads using the upstream proposal and interpolation helpers, then estimates coupled displacement from spectral edge profiles with local nuisance fits, confidence weighting, site and eye terms, and angular regularization. It projects into the feasible nested annotation intervals. The cumulative effect of scanner shift is shared between contours. Independent edge tracing can invent rim changes. Increasing correction size helps restore overlap but competes with the shift budget. Localized cup defects also compete with outlier suppression.

The first independent edge-fitting reference could not separate the multiscale control. The joint registration model and solver replaced it before grading. Preliminary random scanner draws also yielded unstable worst-case cup errors. The final generator covers each of five blur strata once per federation. Two pilot suites informed the worst-case limits. The final independent seed was drawn after fixing the solver, phantoms and limits. These are synthetic engineering criteria with no clinical validation.

## Mechanical verification

Built `bmebench-a-{here.name}:dev` from the authorized ARM64 image. Final Docker image SHA-256 is `{image}`. The private `run` harness invokes docker run --rm with network disabled, 2 CPUs, 3 GiB memory and no GPU. CPU is sufficient. No compose reservation or extra packages. Each clean container runs its mounted installer followed by the actual /tests/test.sh, then reads /logs/verifier/reward.txt. Dev uses seed roots 770619 and 770620, independent uses {fresh_seed} and {fresh_seed+1}. Only the seed constant differs in the fresh verifier. The identical printed regime arrays and pooled scores in both repeats were checked programmatically. Raw reports under verified/ include all rows. Times below cover the scoring loop including worker startup. The 600 second timeout also allows for interpreter and module imports.

| Trial | Reward | Scoring seconds | Timeout multiple | Cgroup peak MiB | Max projected residual | Unsafe regimes |
|---|---:|---:|---:|---:|---:|---:|''')
for k in suites:
    r=results[k]
    p(f"| {k} | {r['reward']} | {r['time']:.3f} | {600/r['time']:.2f}× | {r['peak']/2**20:.2f} | {r['kkt']:.4g} | {r['unsafe']} |")
p('''
All 120 calls per run passed schema, finiteness, closed gate bounds, residual ≤ 1e−5, interior and exterior support, crop, and two-pixel separation. Each binary check requires 100% compliance. Projected stationarity is a numerical correctness test. It is excluded from the quality trade-off. Geometric tolerance is 1e−8 pixels. Single smoke interface was tested before and after installation.

## Margin audit

Headroom equals 100 × (limit − measured cost) / limit. Worst is the maximum of 12 separate regime means, taken per column. No rounding for comparisons.

| Scope and axis | Ceiling | Dev | Headroom | Independent | Headroom |
|---|---:|---:|---:|---:|---:|''')
for scope,lim in [('pooled',pool),('worst',worst)]:
    for name,c,x,y in zip(names,lim,dev[scope],fresh[scope]):
        p(f'| {scope} {name} | {c:g} | {x:.9f} | {margin(x,c):.2f}% | {y:.9f} | {margin(y,c):.2f}% |')
p('''
## Wrong controls

Each control under a-controls/ has its own executable installer. The two zero-change interface results coincide because a standalone segmentation program receives no calls. The decoupled control solves the calibration and projects smoothed radii without using image edge evidence. The multiscale control unmixes the channels, computes two matched derivatives per boundary, uses the prior and annotation penalties, tracks periodic paths by dynamic programming and refines peaks to subpixel precision. The strongest control additionally fits site and common registration terms by twelve robust reweighting passes on the traces. It shares the reference gate solver, models both heads, respects labels and passes every numerical and geometric constraint.

| Control | Reward | Disc | Cup | Tail | Rim | Move | Max residual | Unsafe regimes | Regimes over ≥2 ceilings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for k in controls:
    r=results[k]
    p(f"| {k} | {r['reward']} | "+' | '.join(f'{v:.9f}' for v in r['pooled'])+f" | {r['kkt']:.4g} | {r['unsafe']} | {sum(len(m)>=2 for m in r['bad'])} |")
p('''
### Per-regime discrimination

Numbers are zero-based. These violations use the per-regime ceilings alone. The strong control also missed four pooled costs.

| Regime | Dominant stress | Strong control over limit |
|---:|---|---|''')
for j,(family,violations) in enumerate(zip(['Vascular fan','Defocus','Small cup and noise','Sector loss','Peripapillary crescent','Focal thinning','Vignetting','Vascular shadow','Checkpoint drift','Notch and halo','Blur and attenuation','Combined acquisition shift'],strong['bad'])):
    p(f"| {j} | {family} | {', '.join(violations) or 'none'} |")
p('''
## Contract audit

Pixel center, polar direction, sector and crop edges, context pooling and zero padding, membership and classification ties, annotation masks, head order, site boundary, physical units, three loss reductions, projected score, nested feasible margins, percentile interpolation and equal eye and regime weighting are explicit. There is no causal history or external dataset. A single interface-only example is public. The public manifest and text scan are in PUBLIC-HANDOFF.md. The evaluation here uses Docker directly. No blind frontier-agent outcome is claimed.
''')
(here/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=here.name,subdomain='T03_MIC',stack='imaging-gpu',gpu_required=False,
    repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['context-conditioned spatial and channel attention','prompt-affinity and sample-weighted decoder broadcast','bounded dual-head personalization with sparse and pseudo supervision','joint polar fundus registration and nested segmentation'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(fails))
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
