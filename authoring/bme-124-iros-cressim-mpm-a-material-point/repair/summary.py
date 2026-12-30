from pathlib import Path
import json,math,sys
root=Path(__file__).resolve().parent
for suite in ('dev','stress'):
    for p in sorted((root/(suite+'-results')).glob('*.json')):
        r=json.loads(p.read_text())
        rows=r['cases']
        print(suite,p.stem,r['counts'],round(r['seconds'],1))
        if 'scores' not in rows[-1]:
            print(rows[0].get('error'))
            continue
        for group,cap in [(rows[-1:], [.01405,.00205,.000955,.00121,.00271,.0072]),(rows[:-1],[.0256,.00575,.00270,.00378,.00685,.01375])]:
            print([round(100*(1-max(c['scores'][a] for c in group)/lim),2) for a,lim in zip(rows[0]['scores'],cap)])
        print([c['id'] for c in rows[:-1] if len(c['failed'])>=2])
