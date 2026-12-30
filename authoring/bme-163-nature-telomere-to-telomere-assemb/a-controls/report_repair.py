"""Build the private report from the persisted results. Run after all checks finish."""
from verify_results import HERE, TASK, OUTPUT, limits, load, score, check_control, check_pair, headroom
import hashlib
import tomllib

lines = []
def write(text=""):
    lines.append(text)

def table(names, rows):
    write("| " + " | ".join(names) + " |")
    write("|" + "---|"*len(names))
    for row in rows:
        write("| " + " | ".join(map(str,row)) + " |")
    write()

def seconds(label):
    return int((OUTPUT/label/'seconds').read_text())

def peak(label):
    return float((OUTPUT/label/'memory.peak').read_text())/1048576

cfg = tomllib.loads((TASK/'task.toml').read_text())
timeout = int(cfg['verifier']['timeout_sec'])
suites = {'Dev':'release_dev','Stress':'release_fresh','Holdout':'release_holdout','Independent':'release_blind','New draws':'unseen'}
results = {key:check_pair(label+'1',label+'2') for key,label in suites.items()}
oracle = load('release_blind1')
write(f"""# Role A repair report

The repaired reference passes all 23 Role B checks in an offline Docker container. The scoring thresholds have been tightened since the initial review. The independent generator, all 12 independent regimes, probe inputs and metric definitions are unchanged. The Docker image fixes the Python hash seed because the generator enumerates allele sets. The private generator also sorts alternatives explicitly, counts only unique allele matches for switch pairs and records output hashes. The prior Harbor results remain in B-REPORT.md. This repair uses the task verifier directly in Docker.

## Execution and repairs

1. The offline Rust extractor decodes packed FASTQ records and orients alignments for each core read. One directed set reserves the first tagged overlap in PAF order, before structural filtering. A reversed record for the same core and neighbor maps to the same directed key. If both endpoints are core reads, each direction is reserved independently. The upstream window slicer and feature assembly operate on the normalized CIGAR.
2. CUDA ranks medoids by shared coverage and a saturating local density score, preserving minority groups. It considers whole-read, half-read, individual-window and centered graph similarities. The all-site view protects against correlated sites masking a copy. Each K benefits from the same ranked starts. A fixed-order reduction replaces floating-point atomic accumulation.
3. Each maximal valid run gets an independent read index, ploidy choice, linkage calculation and forward-backward fit. Lower-depth evidence penalties and a check of strand-supported stable copies address short fragments and within-window chimeric breakpoints. Strand disagreement discounts excess gaps at nonvariant positions. Rust consensus reconstructs fragments from these predictions.
4. The independent native ELF and standalone extraction probes, CUDA CLI, consensus replay and batch-versus-single determinism probes all pass. Private regressions additionally test the two possible duplicate orders with both endpoints core, exact equality of all 12 prediction arrays on separated runs, and a four-copy tensor with an extreme singleton. See PROVENANCE.md for the source mapping. The installed statistical inference model uses no external weights.

## Verification

The development seed is 163000. Stress and holdout use 463000 and 563000 with shifted distributions. Identical cached synthetic inputs were reused across separate processes for timing. All 28 FASTA and TSV hashes per private suite were compared across the pair. Independent verification regenerated data on each run. After freezing the reference and all limits, we reran the same 12-regime generator twice on seeds 116301 through 116312. The private unseen.py adapter increments only the simulator seed by 100000. See repair-results/unseen.sha256 for the frozen code hashes. Both independent pairs reproduced per-regime metrics and passed the byte-for-byte R06 replay.

The GPU is NVIDIA GB10. Each container used two CPUs, a 3 GiB memory and swap limit, no network, the prescribed development image and automatic removal. The memory peak includes container file cache. CUDA memory is the maximum allocated tensor memory. Timings exclude the offline solution build.
""")
rows=[]
for name,label in suites.items():
    runs=[label+'1',label+'2']
    times=[seconds(x) for x in runs]
    mem=max(peak(x) for x in runs)
    for x in runs:
        assert peak(x) + load(x).get('runtime',load(x))['peak_vram_mb'] <= 3072
    vram=max(load(x).get('runtime',load(x))['peak_vram_mb'] for x in runs)
    rows.append([name,' / '.join(map(str,times)),f'{mem:.1f}',f'{vram:.2f}',f'{timeout/max(times):.2f}×'])
table(['Suite','Seconds, runs 1 / 2','Peak container MiB','CUDA MiB',f'{timeout} s budget ratio'],rows)
cold = load('cold')
assert seconds('cold') * 4 <= timeout and peak('cold') + cold['runtime']['peak_vram_mb'] <= 3072
assert cold['reward']==1 and cold['counts']['pass']==23
assert cold['pooled_metrics']==oracle['pooled_metrics'] and cold['worst_metrics']==oracle['worst_metrics']
assert all(seconds(x+str(i)) * 4 <= timeout for x in suites.values() for i in [1,2])
write(f"""The table includes concurrent executions on a shared host. The cold run with no other Role A jobs for this task used the GB10 performance cores and the same two-CPU quota. It took {seconds('cold')} s, including simulation, with a {cold['runtime']['batch_elapsed_sec']} s GPU pipeline batch. Peak process RSS was {cold['runtime']['peak_rss_mb']} MiB and peak allocated CUDA memory was {cold['runtime']['peak_vram_mb']} MiB. It returned {cold['counts']['pass']}/23. The 900 s timeout accounts for contention. Both the starter and corrected pipeline passed the tiny smoke check. Concurrent runs exceeded 120 s. See `verify_isolated.sh` and `repair-results/cold`.
""")
write("""## Headroom

For a ceiling, margin is one minus the observed value divided by the ceiling. For F1, use its error budget, one minus F1. Recall and split integrity are discrete gates. Private metrics use raw counts rounded to contract precision. Each suite is shown separately. The binding margin is the smallest measured margin across suites for that metric. The shipped 12-regime data have much lower edit rates than the 14-regime stress inputs. The 15–24% band applies to the binding column across all suites. The shipped suite alone exceeds 28% slack on the continuous measures. Tightening to its scores alone would reject correct runs on the private stress inputs.
""")
rows=[]
for k,(op,t) in limits.items():
    vals = [x[k] for x in results.values()]
    worst = max(vals) if op=='le' else min(vals)
    if not k.endswith(('base_recall', 'split_exact')):
        assert 15 <= float(headroom(k,worst).rstrip('%')) <= 24
    row = [k, ('≤ ' if op=='le' else '≥ ')+str(t)]
    row.extend(f"{v} ({headroom(k,v)})" for v in vals)
    rows.append(row+[headroom(k,worst)])
table(['Metric','Limit',*suites,'Binding'],rows)
write("The independent monomorphic case has " + str(next(iter(oracle['k1_fp_checks'].values()))['fp_per_10kbp']) + " false positives per 10 kbp against a ceiling of 2. All independent probes are binary and passed.\n")
write("## Independent biological regimes\n")
keys = list(limits)[:7]
rows=[]
for case in oracle['cases']:
    if case['id'].startswith('R'):
        m = case['metrics']
        rows.append([case['id']]+[m[k] if m[k] is not None else 'N/A' for k in keys])
table(['Regime','Edits','Indels','Haplotype','Switch','F1','Recall','Split'],rows)
write("""## Mechanical controls

The primary strong control is ctrl_strong_window_diploid_fisher.sh, matching the classical baseline tested by Role B. The first four controls cover the unchanged image, a standalone raw-read bypass, static unphased likelihood voting, and the independent per-window diploid EM baseline with a marginal strand test. The last two are stronger ablations. The local ablation in ctrl_strong_competent_baseline.sh estimates up to four copies per window using density, spectral starts and soft EM. The global model fixes each query's copy across the fragment. Both use the repaired Rust stages and the same CUDA tensor interfaces. The independent-window ablation has no adjacent windows, and the global one has constant assignments, so the final transition check is inactive in both. The initial global ablation passed the old thresholds, which triggered recalibration. All new limits are at least as strict as the original ones. The table shows the original check count and reward for each Docker run. The two failure columns rescore saved metrics against the final limits. Some controls ran before the final calibration. For example, the intermediate F1 floor also rejected R12 in strict_global. The final floor rejects R11 in that run. The per-window diploid control passed all nine integrity and resource probes.
""")
rows=[]
controls=['final_nop','final_standalone_bypass','final_decoupled_static','final_strong_window_diploid_fisher','strict_local','strict_global']
for label in controls:
    bad = check_control(label)
    r=load(label)
    metrics = r['pooled_metrics']
    if label=='final_strong_window_diploid_fisher':
        assert len(bad)>=4 and len(score(metrics))>=2
        assert all(c['pass'] for c in r['cases'] if c['family'][:2] in ('F1','F2'))
    rows.append([label,str(r['counts']['pass'])+'/23',r['reward'],*[metrics[k] for k in keys],len(score(metrics)),', '.join(bad)])
table(['Log','Checks passed','Reward','Edits','Indels','Haplotype','Switch','F1','Recall','Split','Failed pooled axes','Failed regimes'],rows)
write("""## Reproduction

See a-controls/verify_repair.sh for the Docker invocation. From a-controls run `./verify_repair.sh LABEL oracle blind` with an unused label. Run `./verify_isolated.sh LABEL` for the cold run, regressions and smoke test. The private suites accept `dev`, `fresh` or `holdout` in place of `blind`. Use `unseen` for the post-freeze seed offset. The optional CACHE_DIR stores only synthetic inputs and truth. Control names match the filenames between ctrl_ and .sh. Run `python3 verify_results.py release_dev1,release_dev2 release_fresh1,release_fresh2 release_holdout1,release_holdout2 release_blind1,release_blind2 unseen1,unseen2` to repeat the comparisons. Results reside in a-controls/repair-results. Older exploratory results there document the repair sequence.
""")
write("""## Calibration record

The frozen 12-regime benchmark is easier for the oracle than the stress data. We used a common set of limits for all suites, with no regime-dependent exceptions and no modification of the independent data. The original pooled ceilings were 7.50 edits, 7.30 indels, 0.0063 haplotype error and 0.0022 switch error, with a 0.9760 F1 floor. Original per-regime values were 24.50, 24.00, 0.0600, 0.0260 and 0.9100. The revised tables supersede these. The original coverage and split thresholds are unchanged.

The first density-only trial still merged multiple copies on R04. All-site and centered similarities restored the missing separation. The first shifted seed exposed a 23.9536 worst indel rate. Strand-specific gap discounting reduced it to 16.3402. The second shifted seed exposed a 0.01660 switch rate on the chimera regime. Requiring agreement on both strands among stable neighbors reduced it to 0.00166. These seeds were unseen when first run and then used to diagnose the failures. Repeats demonstrate deterministic execution on those fixed inputs.
""")
write('Reference SHA-256 `'+hashlib.sha256((TASK/'solution/solve.sh').read_bytes()).hexdigest()+'`.\n')
(HERE.parent/'A-REPORT.md').write_text('\n'.join(lines))

# Only update the handoff status when all evidence above is verified.
import json
seed = json.loads((HERE.parent/'seed_spec.json').read_text())
status_path = HERE.parent/'A-STATUS.json'
status = json.loads(status_path.read_text())
assert status["commit_sha"] == seed["head_sha"] and status["repo_url"] == seed["repo_url"]
assert status['task_id'] == seed['task_id']
assert seconds('cold') <= 120
assert 'SMOKE OK' in (OUTPUT/'cold'/'run.log').read_text()
assert (OUTPUT/'cold'/'run.log').read_text().count('\nPASS ') >= 3
status.update(
    status='ready_for_b',
    wrong_controls_failed=len(controls),
    primary_wrong_controls_failed=4,
    additional_ablations_failed=2,
    strong_baseline='strong_window_diploid_fisher',
    strong_baseline_failed_regimes=len(check_control('final_strong_window_diploid_fisher')),
    independent_oracle_verified=True,
    docker_oracle_reward=cold['reward'],
    docker_oracle_verify_sec=seconds('cold'),
    docker_max_concurrent_verify_sec=max(seconds(s+str(i)) for s in suites.values() for i in [1,2]),
    total_hidden_cases=cold['counts']['total'],
    passed_hidden_cases=cold['counts']['pass'],
    post_freeze_seed_offset=100000,
    verified_pairs=list(suites),
    reference_sha256=hashlib.sha256((TASK/'solution/solve.sh').read_bytes()).hexdigest(),
)
status_path.write_text(json.dumps(status, indent=2)+'\n')
