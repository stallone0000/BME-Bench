import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-290-iclr-benchmarking-ecg-fms-a-realit")
IMAGE = "bmebench-b-bme-290-iclr-benchmarking-ecg-fms-a-realit:verify"

tmp = Path(tempfile.mkdtemp(prefix="bctrl_opatch_"))
try:
    logs = tmp / "logs"
    logs.mkdir()
    script = tmp / "run.py"
    script.write_text("""
import subprocess
from pathlib import Path

subprocess.run(["bash", "/sol/solve.sh"], check=True)
f = Path("/workspace/clinical_ts/data/time_series_dataset_transforms.py")
s = f.read_text()

old_out = '''        vec = raw[r]-raw[r-9]
        out = np.linalg.norm(vec-np.median(vec,axis=0),axis=1)>.54'''
new_out = '''        r_pre = np.maximum(r-9, 0)
        info_all = np.linalg.eigvalsh(normal)[:,0]
        obs_beat = (info_all[r] > .25) & (info_all[r_pre] > .25) & (r >= 9)
        vec = raw[r]-raw[r_pre]
        ref_vec = np.median(vec[obs_beat], axis=0) if np.any(obs_beat) else np.median(vec, axis=0)
        out = obs_beat & (np.linalg.norm(vec-ref_vec,axis=1)>.54)'''
assert old_out in s
s = s.replace(old_out, new_out)

old_var = '''        var[info<.13] += (.13-info[info<.13])**2*3'''
new_var = '''        var[info<.13] += (.13-info[info<.13])**2*3
        var[valid.sum(1) < 3] += 25.0'''
assert old_var in s
s = s.replace(old_var, new_var)
f.write_text(s)
subprocess.run(["bash", "/tests/test.sh"], check=True)
""")
    subprocess.run(
        [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
            "-v", f"{TASK_DIR / 'solution'}:/sol:ro",
            "-v", f"{logs}:/logs/verifier:rw",
            "-v", f"{script}:/tmp/run.py:ro",
            IMAGE,
            "python3", "/tmp/run.py",
        ],
        check=True,
    )
    print("REWARD:", (logs / "reward.txt").read_text().strip())
    d = json.loads((logs / "results.json").read_text())
    print("COUNTS:", d["counts"])
    m = d["metrics"]
    print("ELAPSED:", m["elapsed_sec"], "RSS:", m["combined_rss_mib"])
    for k in m["limits_pooled"]:
        pv, pl = m["pooled"][k], m["limits_pooled"][k]
        wv, wl = m["worst_regime"][k], m["limits_worst"][k]
        print(f"  {k:15s}: pooled={pv:.4f}/{pl:.4f} ({(1-pv/pl)*100:4.1f}% headroom)  worst={wv:.4f}/{wl:.4f} ({(1-wv/wl)*100:4.1f}% headroom)")
    for rn, rv in m["regimes"].items():
        print(f"  {rn:36s}: disp={rv['displacement']:.4f} qrs={rv['complex']:.4f} rep={rv['repolarization']:.4f} gap={rv['gap']:.4f} drift={rv['drift']:.4f}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
