from pathlib import Path
import json
for name in ['decoupled_or_static','soft_assignment','strong_competent_baseline']:
 c=json.loads(Path(name,'results.json').read_text())['cases']
 print(name,sorted(set(x['family'] for x in c[1:-1] if x['errors'])),sorted(set(x['family'] for x in c[1:-1] if len(x['errors'])>=2)), c[-1]['errors'])
