from pathlib import Path
import subprocess,json
from margins import root,load
labels=dict(dev1='final_dev',standalone_bypass='final_bypass',r0_winner='final_winner')
for old,new in labels.items():
    if (root/new).exists():
        assert (root/new/'ns').is_file() and (root/old/'ns').is_file()
        assert load(old)['cases']==load(new)['cases']
        (root/old).rename(root/'pre-erratum'/old)
        (root/new).rename(root/old)
for name in ('fresh1','strong_competent_baseline'):
    assert load('pre-erratum/'+name)['cases']==load(name)['cases']
subprocess.run(['python3','-B','audit.py'],check=True)
subprocess.run(['python3','-B','report.py'],check=True)
