from verify_runs import *
import hashlib
task=root.parents[1]/'tasks'/root.name
dev=load('oracle')
fresh=load('fresh/48031637')
data=json.loads((root/'round0/A-STATUS.json').read_text())
def candidate(name):
    d=load(name)
    failures=[c for c in clean_cases(d) if not c['passed']]
    return dict(reward=d['reward'],checks=d['counts'],failed_sessions=len(failures),failed_regimes=sorted({k['family'] for k in failures}))
methods=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
data.update(status="ready_for_b",round=1,
    real_system_mechanisms=[
        "Nonstationary bridge coupling, noisy contact pilots and absolute electrode gain changes",
        "Overlapping cortical and artifact fields with shared reference pickup, motion bursts and band tilt",
        "Calibrated inference of resting profiles and motor responses through the frozen four-layer Gaussian adapter"
    ],
    wrong_controls_failed=len(methods),strong_baseline_failed_regimes=4,
    controls={k:candidate(k) for k in methods},
    archive_winner_reward=load("archive")["reward"],
    oracle=dict(reward=dev['reward'],dev_seed=391853,validation_seed=48031637,
        validation_reward=fresh['reward'],full_runs=4,deterministic=True,
        dev_margin_pct=summary(dev),validation_margin_pct=summary(fresh),
        worst_prepare_sec=max(load(f)['runtime']['total_prepare_sec'] for f in ['oracle','fresh/48031637','repeat/391853','repeat/48031637']),
        worst_wall_sec=max(float((out/f/'wall.txt').read_text()) for f in ['oracle','fresh/48031637','repeat/391853','repeat/48031637'])),
    contract_sha256=hashlib.sha256((task/'environment/CONTRACT.md').read_bytes()).hexdigest(),
    evidence="results/r1",image_tag=f"bmebench-a-{root.name}:r1",platform="linux/arm64")
assert all(c["reward"]==0 and len(c["failed_regimes"])==4 for c in data["controls"].values())
(root/'A-STATUS.json').write_text(json.dumps(data,indent=2)+'\n')
