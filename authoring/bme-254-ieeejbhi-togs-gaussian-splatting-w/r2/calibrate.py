import json
x=json.load(open('calibration.json'))['metrics']
y=json.load(open('logs/unseen.json'))['metrics']
for k in x:
    for m in x[k]:
        u,v=x[k][m]['value'],y[k][m]['value']
        x[k][m]['value']=(u+v)/2
json.dump({'metrics':x},open('combined.json','w'),indent=2)
