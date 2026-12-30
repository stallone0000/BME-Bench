from pathlib import Path
import json,sys
def read(name):
 data=json.loads((Path('r1')/name/'results.json').read_text())
 return [[c['metrics']['mean'] for c in data['cases'] if c['family']==k] for k in ['pooled_registration_and_transport_slas','regime_motion','regime_distortion','regime_resection','regime_compound']]
for k,row in zip(['pooled','motion','distortion','resection','compound'],zip(*(read(n) for n in sys.argv[1:]))):
 print(k)
 for v in zip(*row):
  print([round(x,6) for x in v], 'cap range',round(max(v)/.85,6),round(min(v)/.76,6),'mid',round((max(v)+min(v))/1.61,6))
