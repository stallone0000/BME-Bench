from pathlib import Path
import json
for file in sorted(Path('logs/repair2').glob('*.json')):
    s=json.loads(file.read_text()).get('summary',{})
    if 'prediction_sha256' in s:
        print(file.stem, [round(100*(1-v),2) for v in s['pooled_ratios'].values()], 'group',round(100*(1-s['max_group_ratio']),2),s['worst_group_check'])
