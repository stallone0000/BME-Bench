from check import *
sys.path.insert(0,'/data/shared/benchmarks/netbench-public-release/scripts')
import verify_anonymity_gate as vag
hits,info=vag.scan_path(task,max_hits=50)
assert not [h for h in hits if not h.startswith('[TOML_AUTHOR]')]
assert 'author_name = "BME-Bench"' in (task/'task.toml').read_text()
print(info, hits, 'BME-Bench schema confirmed')
files=sorted(list((task/'environment').iterdir())+[task/'instruction.md',task/'task.toml'])
hashes='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)) for p in files)
(root/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The workspace contains the calibrated motion decoder, geometry and scoring routines, the submission contract and one clean interface check. The task runs offline on two CPU cores. The public contract defines the paired readouts, packet changes, missing samples, score aggregation, continuous orientation requirement and subprocess limits. The only submission entry point is the posterior in modules.py.

The release scan found no identifying metadata or archives under the benchmark schema. The MIT notice retains the required copyright handle.

SHA-256 digests relative to the task root follow.

```text
'''+hashes+'\n```\n')
