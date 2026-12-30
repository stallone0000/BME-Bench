from pathlib import Path
import json,shutil
i=json.loads(Path('seed_spec.json').read_text())['task_id']
t=Path('../../tasks')/i
lift=(t/'solution/lift.py').read_text()
for name in ['standalone_bypass','decoupled_or_static','strong_competent_baseline','first_order']:
 p=Path('a-controls')/name
 p.mkdir(exist_ok=True)
 s=lift
 if name!='standalone_bypass':
    shutil.copyfile(t/'solution/migration.py',p/'migration.py')
 if name=='strong_competent_baseline':
    s=s.replace('    truth, _ = chain', '    # Fit both occurrences of a full odd/even cycle.\n    pulses = pulses[:1]\n    truth, _ = chain')
 if name=='first_order':
    s=s.replace('wa[:, mixed] *= 0.8','wa[:, mixed] *= 0.0').replace('wb[:, mixed] *= 1.5','wb[:, mixed] *= 0.0')
 if name=='decoupled_or_static':
    s=s.replace('    truth, _ = chain','    # Static transfer fit.\n    pulses = []\n    truth, _ = chain')
 (p/'lift.py').write_text(s)
