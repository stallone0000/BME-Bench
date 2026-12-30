"""Check full Docker rewards, control failures, repeatability, headroom and handoff hashes."""
from pathlib import Path
import json
import hashlib
import re
import tomllib
import ast

here = Path(__file__).resolve().parent
task = here.parents[2]/"tasks"/here.parent.name
timeout = tomllib.loads((task/"task.toml").read_text())["verifier"]["timeout_sec"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(run):
    path = here/"results"/run/"verifier"
    data = json.loads((path/"results.json").read_text())
    assert float((path/"reward.txt").read_text()) == data["reward"]
    assert not any(c["id"] in ("fatal_verifier_exception","verifier_crash") for c in data["cases"])
    return data


def by_id(r):
    return {case["id"]:case for case in r["cases"]}


def deployments(r):
    return [c for c in r["cases"] if c["family"]=="F3_deployment"]


def performance(r):
    return {c["id"]:c["details"] for c in r["cases"] if c["family"]=="F4_dual_locks"}


def check_old():
    archived = read("archive")
    trail = json.loads((here.parent/"HARBOR-SOL62M-R0.json").read_text())
    trial = Path(trail["attempts"][2]["trial_dir"])
    original = json.loads((trial/"verifier/results.json").read_text())
    assert sha(trial/"agent/trajectory.json") == "ba924a5698123674a60273275e01eb3a267bdfeec3a33c7493356072601660f9"
    assert sha(here/"r0_winner/apply.sh") == "6e160b56a9277f6deeb2bc1e92618e8f956e96d39eced7a8de26ccd85d2de68d"
    for r in (original,archived):
        assert r["reward"]==1 and r["counts"]["pass"]==28
        for case in r["cases"]:
            case["details"].pop("elapsed_sec",None)
            case["details"].pop("peak_ram_gib",None)
    assert original["cases"] == archived["cases"]


def check_public():
    paths = [task/"instruction.md",task/"task.toml"] + sorted(p for p in (task/"environment").rglob("*") if p.is_file())
    leak = re.compile(r'https?://|github|gitlab|arxiv|biorxiv|medrxiv|jamia|ocae259|Bujotzek|/data/shared|/home/|zhousongtang|10\.1093|real-world federated learning in radiology|bme-157|a-controls|[a-z0-9]+@[a-z]+\.',re.I)
    limits = next(ast.literal_eval(n.value) for n in ast.parse((task/"tests/verify_all.py").read_text()).body
                  if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="LIMITS")
    table = re.findall(r"^\| [^|]+ \| ([\d.]+) \| ([\d.]+) \|$",
                       (task/"environment/CONTRACT.md").read_text(),re.M)
    assert [tuple(map(float,row)) for row in table]==list(limits.values())
    rows = []
    for p in paths:
        text = p.read_text()
        assert not leak.search(text), (p,leak.search(text))
        assert "__pycache__" not in str(p)
        rows.append(f"| `{sha(p)}` | `{p.relative_to(task)}` | {p.stat().st_size} |")
    assert sha(task/"environment/fedrad/runtime/local_backend.py")=="2d389c4e3a41a644d2d931c922a58090fb57ff6b8685a67f89274d6d3832fc6f"
    handoff = f"""# Round 1 public handoff

The complete public surface contains {len(paths)} UTF-8 files. The contract defines six equally weighted deployments, twelve cost checks, the exact interface and hard invariants. The public smoke script creates a temporary geometric calibration insert. No clinical cohort or motion traces ship with it.

The backend is immutable. Its checksum appears in the table. The task runs on the ARM64 neuro-signal base with two CPUs. No GPU or external service is needed. The verifier budget is {timeout:g} seconds.

The public scan found no paper identifiers, source links, private paths, host usernames, mirrors, binary fixtures or Python caches. The platform component names are retained in Python interfaces.

| SHA-256 | Relative file | Bytes |
|---|---|---:|
"""
    (here.parent/"PUBLIC-HANDOFF.md").write_text(handoff+"\n".join(rows)+"\n")


def check_blind():
    r = read("blind")
    valid = read("validation")
    assert r["seed_offset"] == 161803
    assert r["reward"] == 1 and r["counts"]["pass"] == 20
    assert timeout/r["elapsed_sec"] >= 4
    assert len(deployments(r)) == 6
    assert sum(c["details"]["motion"]["sequences"] for c in deployments(r))==244
    assert (here/"results/blind/console.log").read_text().count("VERIFIER DONE:")==1
    assert len(performance(r)) == 6
    result = dict(seed_offset=r["seed_offset"], reward=r["reward"], counts=r["counts"],
                  elapsed=r["elapsed_sec"],runtime_factor=timeout/r["elapsed_sec"], margins={})
    for key,d in performance(r).items():
        prior = performance(valid)[key]
        assert all(d[k] == prior[k] for k in ("pooled_limit","regime_limit"))
        result["margins"][key] = [100*(1-d["pooled"]/d["pooled_limit"]),100*(1-d["maximum"]/d["regime_limit"])]
        assert all(15<=m<=24 for m in result["margins"][key]),(key,result["margins"][key])
    for a,b in zip(deployments(r),deployments(valid)):
        assert a['details']['costs'] != b['details']['costs']
        assert a["details"]["motion"]["field_sha256"] != b["details"]["motion"]["field_sha256"]
    (here/"blind_evidence.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def check_runs():
    assert (here/"results/smoke/console.log").read_text().strip().endswith("SMOKE OK")
    controls=["r0_winner","strong_competent_baseline","decoupled_or_static","standalone_bypass","nop"]
    positives=["dev","repeat","validation"]
    data = {n:read(n) for n in controls+positives}
    limits = next(ast.literal_eval(n.value) for n in ast.parse((task/"tests/verify_all.py").read_text()).body
                  if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="LIMITS")
    assert limits == {k:(v["pooled_limit"],v["regime_limit"]) for k,v in performance(data["dev"]).items()}
    result={}
    for name,r in data.items():
        failed = [c["id"] for c in deployments(r) if not c["passed"]]
        result[name]=dict(reward=r["reward"],counts=r["counts"],elapsed=r["elapsed_sec"],failed=failed,
                          seed_offset=r["seed_offset"])
        assert len(deployments(r))==6
        assert r["counts"]["total"]==20
        assert {k:(v["pooled_limit"],v["regime_limit"]) for k,v in performance(r).items()}=={
            k:(v["pooled_limit"],v["regime_limit"]) for k,v in performance(data["dev"]).items()}
        assert (here/"results"/name/"console.log").read_text().count("VERIFIER DONE:")==1
        if name in controls:
            assert r["reward"]==0
            if name!="nop":
                assert all("costs" in c["details"] for c in deployments(r))
            if name in controls[:3]:
                assert len(failed)>=4
                assert all(c["details"][k] for c in deployments(r)
                           for k in ("checkpoint_link","encrypted","rounds","recovery","fingerprint"))
                assert all(set(c["details"]["violations"]) >= {"epe","strain","hu"} for c in deployments(r))
        else:
            assert r["reward"]==1 and r["counts"]["pass"]==20
            factor=timeout/r["elapsed_sec"]
            assert factor>=4, (name,factor)
            result[name]["runtime_factor"]=factor
            assert len(performance(r))==6
            margins={}
            for key,d in performance(r).items():
                margins[key]=[100*(1-d["pooled"]/d["pooled_limit"]),100*(1-d["maximum"]/d["regime_limit"])]
                assert all(15<=m<=24 for m in margins[key]),(name,key,margins[key])
            result[name]["margins"]=margins
    for name in ("dev","validation"):
        early = json.loads((here/"pilots"/"locked_model"/name/"verifier/results.json").read_text())
        assert early["reward"] == 1.0 and early["counts"]["pass"] == 20
        for a,b in zip(deployments(early),deployments(data[name])):
            for k in ["motion","costs","clinical","s1_ranks","pe"]:
                assert a["details"][k] == b["details"][k],(name,a["id"],k)
    for a,b in zip(deployments(data["dev"]),deployments(data["repeat"])):
        for k in ["motion","costs","clinical","s1_ranks","pe"]:
            assert a["details"][k]==b["details"][k],(a["id"],k)
    assert data["validation"]["seed_offset"]==271828
    assert sum(c["details"]["motion"]["sequences"] for c in deployments(data["validation"]))==244
    assert sum(c["details"]["motion"]["sequences"] for c in deployments(data["dev"]))==122
    assert all(c["details"]["violations"]==["occupancy","epe","strain","hu"] for c in deployments(data["r0_winner"]))
    assert all(not c["details"]["encrypted"] and not c["details"]["rounds"]
               and c["details"]["checkpoint_link"] and not c["details"]["violations"]
               for c in deployments(data["standalone_bypass"]))
    assert performance(data["validation"])!=performance(data["dev"])
    (here/"evidence.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Evidence checks passed")


if __name__=="__main__":
    check_old()
    check_public()
    check_runs()
    if (here/"results/blind/verifier/results.json").exists():
        check_blind()
