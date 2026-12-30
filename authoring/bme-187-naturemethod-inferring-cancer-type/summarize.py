import json,sys
for label in sys.argv[1:]:
 d=json.load(open('results/'+label+'.json'))
 print(label,d['reward'])
 for c in d['cases']:
    v=c['detail']
    if c['name']=='regime_ceiling':
        print(c['family'][:2],*['%.5f'%x for x in v['errors']],round(v['risk'],4))
    if not c['passed'] and c['name']!='regime_ceiling' and 'errors_5' not in v: print(c['name'],v)
 cohorts=[c['detail'] for c in d['cases'] if 'errors_5' in c['detail']]
 if cohorts:print('mass fails',sum(v['mass_failures'] for v in cohorts),'rows',sum(v['rows'] for v in cohorts), 'theta',max(v['theta_err'] for v in cohorts),'patterns',sum(v['patterns'] for v in cohorts))
