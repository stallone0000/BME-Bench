import glob,json,sys
for pattern in sys.argv[1:]:
 for path in glob.glob(pattern):
    d=json.load(open(path))
    print(path,d['counts'],d.get('worker_sec'))
    for k in ['initial','material','visible','silhouette','strain','scale']:
        print(k,*[c['value'] for c in d['cases'] if c['name']=='pooled/'+k],*[max(((c['metrics'][k],c['name']) for c in d['cases'] if c.get('metrics') and c['name'].endswith('mean')==group),default=None) for group in [True,False]])
