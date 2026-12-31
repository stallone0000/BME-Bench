"""Independently check the published limits, per-case aggregation and Docker evidence."""
from pathlib import Path
from hashlib import sha256
import ast, json, re, math
from statistics import mean

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
evidence = a / "r1"
runs = ["dev1", "dev2", "holdout1", "holdout2"]
controls = ["r0_winner", "strong_competent_baseline", "decoupled_or_static",
            "standalone_bypass", "nop"]
axes = ["drive", "threshold", "miss", "false", "curve"]
hp = (t / "tests/hidden_phantoms.py").read_text()
lim = ast.literal_eval(re.search(r"LIMITS = (\{.*?\})", hp, re.S)[1])

def read(name):
    return json.loads((evidence / (name + ".json")).read_text())

def peak(name):
    log = (evidence / (name + ".log")).read_text()
    return int(re.search(r"^peak (\d+)$", log, re.M)[1]) / 2**20

def worst_cost(r,k):
    if k == "miss":
        return (2*r["miss"]+r["false"])/3
    if k == "false":
        return (r["miss"]+2*r["false"])/3
    return r[k]

def violations(regime):
    return [k for k in axes if worst_cost(regime,k) > lim[k + "_worst"]]

def audit():
    public = (t / "environment/CONTRACT.md").read_text()
    for k in axes:
        row = next(x for x in public.splitlines() if x.startswith("| " + k.capitalize() + " |"))
        assert list(map(float, re.findall(r"0\.\d+", row))) == [lim[k+"_pooled"],lim[k+"_worst"]]
    for row in (evidence / "frozen.sha256").read_text().splitlines():
        digest, filename = row.split(maxsplit=1)
        assert sha256((a.parents[1]/filename).read_bytes()).hexdigest() == digest
    assert not any(p.is_symlink() for p in t.rglob("*"))
    for name in runs+controls+["r0_serial"]:
        r=read(name)
        m=r['metrics']
        assert r["reward"] == float(name in runs)
        failed=[case for case in r["cases"] if not case["passed"]]
        assert len(failed) == r['counts']['fail']
        assert peak(name)<3072
        if name=="r0_winner" and not m:
            assert any(c["name"]=="pipeline_batch_run" and "timed out" in c["detail"] for c in failed)
            assert not any(c["family"]=="contract_and_anti_bypass" for c in failed)
            print(name, r['counts'], 'batch timed out, checking separate single-BLAS-worker result')
            continue
        if name in ('nop','standalone_bypass'):
            assert not m
            assert any(c["name"]==('probe_execution' if name=='nop' else 'pipeline_py_immutable') for c in failed)
            print(name,r['counts'],failed[0]['name'])
            continue
        assert r["counts"]["total"]==124
        assert m["limits"]==lim and len(m["regimes"])==6
        assert all(c["family"]=="sla_summary" or c["name"]=="regime_sla_limits" for c in failed)
        bad=[]
        for rm in m['regimes']:
            cases=[c for c in r['cases'] if c['family']=='regime_'+rm['name'] and c['name'].startswith('prep_') and 'drive' in c]
            assert len(cases)==16
            for k in axes:
                assert abs(mean(c[k] for c in cases)-rm[k]) < 5.01e-8
            bad.append(len(violations(rm)))
        margins=[]
        for k in axes:
            vals=[row[k] for row in m['regimes']]
            for suffix,fun in [('pooled',mean),('worst',max)]:
                key=k+'_'+suffix
                v=fun(vals) if suffix=="pooled" else max(worst_cost(r,k) for r in m["regimes"])
                assert math.isclose(v, m['aggregate'][key],abs_tol=1e-15)
                margins.append(100*(1-v/lim[key]))
        print(name,r['counts'],r['elapsed_sec'],bad,[round(x,3) for x in margins])
        if name in runs:
            assert min(margins)>=15 and max(margins)<=24
            assert r['elapsed_sec']<=150 and m['pipeline_elapsed_sec']<=120
        else:
            assert sum(count>=2 for count in bad)>=4
    for x,y in [('dev1','dev2'),('holdout1','holdout2')]:
        assert read(x)['metrics']['regimes']==read(y)['metrics']['regimes']
        assert [c for c in read(x)['cases'] if 'drive' in c]==[c for c in read(y)['cases'] if 'drive' in c]
    assert read("dev1")['metrics']['aggregate'] != read("holdout1")['metrics']['aggregate']
    assert "15/15" in (evidence/'replay_check.log').read_text()
    print('Round 1 audit passed')

if __name__ == "__main__":
    audit()
