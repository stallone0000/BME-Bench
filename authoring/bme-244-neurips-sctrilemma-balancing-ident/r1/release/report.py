from prove import *

draws, records=check_all()
val=(here/'validation-seed').read_text().strip()
dev=re.search(r'^SEED = (\d+)',(t/'tests/run_eval.py').read_text(),re.M)[1]
text=[(here/'intro.md').read_text()]
def write(s=''): text.append(s)
def table(headers,rows):
    write('| '+' | '.join(headers)+' |')
    write('|'+'|'.join(['---']*len(headers))+'|')
    for row in rows: write('| '+' | '.join(str(x) for x in row)+' |')
    write()
def fmt(s):return [f'{s[m]:.6f}' for m in axes]
def fhead(s):return [f'{s[m]:.2f}%' for m in axes]
def wall(name):
    return int(re.search(r'wall_ms (\d+)',(here/name/'run.log').read_text())[1])/1000
write('## Docker results\n')
write(f"""The development runs (main and main2) use the shipped seed {dev}. After recording all 14 task file digests and building the ARM64 image, `freeze.sh` drew {val} from system randomness for validation (blind and blind2). The runner substituted only that integer in a disposable verifier copy. Both draws were evaluated twice in clean containers. The entire per-cohort score record and all nonresource checks are identical within each pair of runs. No threshold or estimator changed after the draw. Reproducibility here refers to these runs on the specified image and architecture. It gives no guarantee over arbitrary future draws.
""")
rows=[]
for tag in ('main','main2','blind','blind2'):
    name='oracle-'+tag
    d=load(here/name)
    r=d['resource_usage']
    rows.append([tag,d['reward'],'15/15',wall(name),f"{560/wall(name):.2f}×",r['peak_rss_mib']])
table(['Oracle','Reward','Checks','Wall seconds','560 s / wall','Peak RSS MiB'],rows)
write('Wall time includes Python startup and scoring via `test.sh`. Each container ran with two CPUs, four thread caps of two, no network and a 4 GiB memory cap. The verifier also enforces a 3072 MiB peak RSS limit. The five pooled and twenty regime gates are all mandatory. Headroom equals 100 × (1 − score / ceiling). Binding entries are the pooled score and the minimum headroom among the four regimes for each axis. All other entries must also remain between 15% and 28%.\n')
binding=[]
all_h=[]
for label,(d,h) in draws.items():
    write('### '+label.title()+'\n')
    table(['Error']+axes, [[k]+fmt(row) for k,row in matrix(d).items()])
    worst={m:min(h[k][m] for k in d['regimes']) for m in axes}
    binding+=list(worst.values())+list(h['pooled'].values())
    all_h+=[x for row in h.values() for x in row.values()]
    table(['Headroom']+axes, [[k]+fhead(row) for k,row in h.items()]+[['Tightest regime']+fhead(worst)])
write('### Controls on the shipped verifier\n')
table(['Method','Reward','Failed regimes','Wall s']+axes,[[k,0.0,4,wall(k+'-release')]+fmt(x[0]['pooled']) if x else [k,0.0,'boundary',wall(k+'-release')]+['—']*5 for k,x in records.items()])
write('The table above shows pooled errors. The following counts give the number of failed axes out of five. All scored controls passed the boundary, immutability, replay and resource checks. Only nop failed before scoring with `NotImplementedError`.\n')
counts={k:{g:sum(y<0 for y in row.values()) for g,row in x[1].items()} for k,x in records.items() if x}
table(['Control','R01','R02','R03','R04','Pooled'],[[k]+list(v.values()) for k,v in counts.items()])
for k,x in records.items():
    if x:
        write('**'+k+'**\n')
        table(['Regime']+axes,[[r]+fmt(y) for r,y in x[0]['regimes'].items()])
write('The standalone estimate reproduces all three representation errors to within 1e-6. It exceeds Expression in every regime and the pool. This isolates the effect of using the decoder.\n')
write('## Reproduction and scope\n')
write("""Run `python3 r1/release/prove.py` from the private authoring directory to check the trajectory reconstruction, archived match, task and submission hashes, contract ceilings, each cohort aggregation, rewards, margins, repeatability and wall budgets. The release folder contains frozen.sha256, build.log, image.txt, validation-seed, the independent metric check and the per-run logs, results and rewards. Earlier pilot data outside this folder are historical. Rebuild from the task environment using the required tag, then use `run-r1.sh oracle <new-suffix> [seed]` or replace oracle with a control name. The runner protects existing evidence. For the independent metric test use `bash r1/release/metrics.sh`. It recomputes all five statistics on one separately drawn cohort per regime and checks six malformed outputs. Maximum absolute scoring difference was below 1.4e-16.

`audit.py` loaded the task through Harbor, scanned files and archive members and refreshed the 11-file public manifest. The solver image contains the model, calibration, weights, contract and shape check only. The development and validation results are direct Docker runs. Independent Role B evaluation is pending.
""")
(a/'A-REPORT.md').write_text('\n'.join(text))
status=json.loads((here/'draft/A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',wrong_controls_failed=5,strong_baseline_failed_regimes=4,
              strong_baseline_multiple_axis_failures=sum(n>1 for k,n in counts['strong_competent_baseline'].items() if k!='pooled'),
              r0_winner_sha256=sha(expected('r0_winner')),r0_archived_reward=1.,r0_winner_reward=0.,
              real_system_mechanisms=['crossed latent assay responses with specimen drift','paired donor and lineage expression recovery','frozen cross-attention posterior and query modulation','conserved pooled representation with bounded token reconstruction'],
              oracle_rewards={k:[1.,1.] for k in draws},control_failures=counts,
              validation_seed=int(val),dev_seed=int(dev),scored_cells=20736,
              binding_headroom_pct=[round(min(binding),4),round(max(binding),4)],
              all_headroom_pct=[round(min(all_h),4),round(max(all_h),4)],
              runtime_headroom_min=round(560/max(row[3] for row in rows),3),
              evidence='r1/release',verifier_sha256=sha((t/'tests/run_eval.py').read_bytes()))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
