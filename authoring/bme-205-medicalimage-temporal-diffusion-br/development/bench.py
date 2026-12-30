from check import *
result=[]
for j in range(12):
    res=[]
    start=time.monotonic()
    for rep in range(int(sys.argv[2])):
        c,truth=case(int(sys.argv[3]),j,rep)
        pred=solver.predict_sequence(c)
        score=errors(pred,truth,c)
        res.append(score)
        if max(score)>.4:
            print('OUTLIER',j,rep,np.round(score,4),flush=True)
    result.append(np.mean(res,axis=0))
    print(j,np.round(result[-1],5),round(time.monotonic()-start,3),flush=True)
print('MEAN',np.mean(result,axis=0),'MAX',np.max(result,axis=0))
