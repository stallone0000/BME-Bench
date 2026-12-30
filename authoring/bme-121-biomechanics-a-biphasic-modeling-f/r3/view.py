import json,sys,os
for f,tag in zip(sys.argv[1::2],sys.argv[2::2]):
    z=json.load(open('r3/'+f+'/results.json'))
    scales=json.load(open('r3/'+tag+'.scale')) if os.path.exists('r3/'+tag+'.scale') else [1]*16
    print(f,z['counts'])
    vals=[]
    for i,row in enumerate(z['cases'][:16]):
        if 'scores' not in row:
            print(i,row)
            continue
        score=[v/(1 if j==4 else scales[i]) for j,v in enumerate(row['scores'])]
        print(i,*['%.4f'%v for v in score])
        vals.append(score)
    if len(vals)==16:
        for i in range(-4,16,4):
            print('stats',*['%.4f'%(max(v) if i>=0 else sum(v)/16) for v in zip(*(vals[i:i+4] if i>=0 else vals))])
