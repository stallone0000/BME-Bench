from pathlib import Path
import json,subprocess,sys,re
a=Path.cwd().parent
def read(name):
    return json.loads(Path(name,'results.json').read_text())['cases']
for p,q in [('hold','dev1'),('freshhold','fresh1')]:
    assert read(p)[1:]==read(q)[1:]
for x in ['dev1','fresh1','dev2','fresh2']:
    log=Path(x,'run.log').read_text()
    assert float(re.search(r'total_seconds (\S+)',log)[1])<=120
    assert int(re.search(r'peak_bytes (\d+)',log)[1]) < 3*1024**3
subprocess.run([sys.executable,'check.py'],check=True)
tables=subprocess.check_output([sys.executable,'tables.py'],text=True)
report=Path('intro.md').read_text()+Path('calibration.md').read_text()
report+='## Docker gate\n\nRun ./run-gate.sh in this authoring directory. Image bmebench-a-'+a.name+':dev ('+Path('image.txt').read_text().strip()+') on linux/arm64, network disabled, 2 CPUs, memory and memory plus swap both capped at 3 GiB. Raw results, reward files, elapsed verifier seconds and whole-container cgroup peaks are under repair/ in directories named for the runs. No native Harbor rerun is claimed. The 600-second timeout exceeds four times every measured final oracle run. Both repeats match the corresponding original-ceiling runs on every case and metric apart from resource measurements.\n\n'+tables+'\n'+Path('controls.md').read_text()
report+='The strong control failed ten individual hearts across eight regimes and all six pooled checks. Six regimes failed multiple axes on at least one heart (dilated, early, late, loss, low twist, slow sector). The soft-assignment solver failed five hearts across four regimes. No claim of measured frontier agent performance is made.\n'
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',wrong_controls_failed=5,strong_baseline_failed_regimes=8,strong_baseline_multi_axis_failed_regimes=6)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
