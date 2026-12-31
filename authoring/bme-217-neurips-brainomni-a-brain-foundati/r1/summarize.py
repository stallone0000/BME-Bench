import json,sys
for f in sys.argv[1:]:
 try: d=json.load(open(f))
 except: continue
 print(f,d.get("elapsed_sec"), d['reward'])
 details=d['summary']
 for n,r in list(details['regimes'].items())+[('pooled',details['pooled'])]:
    print(n[:12].ljust(12), ' '.join(f'{x:.6f}' for x in r.values()) if r else 'failed')
 print('worst'.ljust(12), ' '.join(f'{max(row[k] for row in details["regimes"].values()):.6f}' for k in details["pooled"]))
