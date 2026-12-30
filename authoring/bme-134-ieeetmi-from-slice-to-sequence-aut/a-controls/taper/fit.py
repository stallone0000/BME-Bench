from scipy.special import ndtr

def refine(hu,anchors,context,spacing,blur):
    result=np.column_stack([anchors,np.zeros(len(anchors))])
    for i,(x,y,w,h) in enumerate(anchors.astype(float)):
        if min(w,h)<1 or max(w,h)>26: continue
        l,r=max(0,int(x)-12),min(144,int(x)+13)
        t,b=max(0,int(y)-12),min(120,int(y)+13)
        data=hu[t:b,l:r].astype(float)
        yy,xx=np.mgrid[t:b,l:r]+.5
        floor=np.percentile(data,25)
        if context[i,1:].max()<floor+11: continue
        q=np.array([x,y,w/2,h/2,0.,floor,50.,0.,0.])
        for step in range(11):
            cx,cy,A,B,c,bg,peak,gx,gy=q
            X,Y=(xx-cx)/A,(yy-cy)/B
            D=1-c*c
            R=np.sqrt((X*X+Y*Y-2*c*X*Y)/D+1e-10)
            S=np.sqrt(A*B)/blur
            z=S*(1-R)
            f=ndtr(z)
            err=data-bg-peak*f-gx*(xx-x)-gy*(yy-y)
            fac=S*peak*.39894228*np.exp(-.5*z*z)
            dx=fac*(X-c*Y)/(D*R)
            dy=fac*(Y-c*X)/(D*R)
            J=np.stack([dx/A,dy/B,(dx*X+fac*(1-R)*.5)/A,(dy*Y+fac*(1-R)*.5)/B,
                        fac*(X*Y-c*R*R)/(D*R),np.ones_like(f),f,xx-x,yy-y]).reshape(9,-1)
            W=J/np.sqrt(1+(err.ravel()/(15 if step<3 else 5))**2)
            delta=np.linalg.solve(W@J.T+np.diag([2,2,2,2,30,.2,.45,2,2]),W@err.ravel())
            q+=np.clip(delta,[-2,-2,-2,-2,-.25,-8,-18,-1,-1],[2,2,2,2,.25,8,18,1,1])
            q[2:5]=np.clip(q[2:5],[1,1,-.55],[11,11,.55])
            q[6]=np.clip(q[6],5,100)
            if np.max(abs(delta))<.002: break
        cx,cy,A,B,c,bg,peak,gx,gy=q
        if min(A,B)>1.05 and max(A,B)<10 and peak>21 and np.hypot(cx-x,cy-y)<6:
            result[i]=[cx,cy,2*A,2*B,min(1,peak/85)]
    return result
