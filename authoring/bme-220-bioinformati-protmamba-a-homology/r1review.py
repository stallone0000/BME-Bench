from pathlib import Path
import sys,json
root=Path(__file__).parent/'r1'
for suite in sys.argv[1:]:
 p=root/suite
 if not (p/'results.json').exists(): print(suite,'pending');continue
 d=json.loads((p/'results.json').read_text())
 print(suite,d['counts'],d.get('resources'))
 m=d.get('suite_metrics',{})
 if not m.get('means'): print(d['cases'][-1]);continue
 for label,vec,limits in [('avg',m['means'],m['ceilings']),('max',{k:max(s[k] for s in m['per_family'].values()) for k in m['means']},m['family_ceilings'])]+[(label[7:13],vec,m['family_ceilings']) for label,vec in m['worst_by_regime'].items()]:
  print(label,*(f'{100*(1-vec[k]/c):.2f}' for k,c in limits.items()))
 print('peak',100*(1-m['max_abs_E_overall']/m['excursion_ceiling']))
