from scipy.optimize import linear_sum_assignment

def associate(old,rows,affinity,spacing):
    out=np.full(len(rows),-2)
    ctr=(rows[:,:2]+rows[:,2:4])/2
    valid=[]
    for i in np.argsort(-rows[:,4]):
        x,y,X,Y,s=rows[i]
        if s<.25 or not (0<=x<X<=144 and 0<=y<Y<=120): continue
        if all(np.linalg.norm(ctr[i]-ctr[k])>3.2 for k in valid):
            valid.append(i)
    cost=np.full((len(old),len(valid)+len(old)),6.)
    for j,path in enumerate(old):
        last=path[-1,1:5]
        center=(last[:2]+last[2:])/2
        for m,i in enumerate(valid):
            if i<len(old) and i!=j: continue
            size=rows[i,2:4]-rows[i,:2]
            cost[j,m]=np.linalg.norm(ctr[i]-center)+.14*np.linalg.norm(size-last[2:]+last[:2])+.2*(1-affinity[j,i])
    for j,m in zip(*linear_sum_assignment(cost)):
        if m<len(valid) and cost[j,m]<6:
            out[valid[m]]=j
    for i in valid:
        if i>=len(old) and out[i]==-2: out[i]=-1
    return out

def finish(history,spacing,series):
    if 3<=len(history)<=9:
        return history[:,1:5]
