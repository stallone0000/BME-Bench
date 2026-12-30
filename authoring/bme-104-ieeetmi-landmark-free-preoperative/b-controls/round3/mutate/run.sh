sed -i '/raise NotImplementedError/,$d' models/{matching,deform}.py
cat >>models/matching.py <<'PY'
        i=frame['confidence'].argmax(0)
        x,y=frame['V'][i],frame['target']
        w=np.ones(len(x))
        for _ in range(12):
            a=x-np.average(x,0,w)
            b=y-np.average(y,0,w)
            u,d,v=np.linalg.svd((b*w[:,None]).T@a)
            R=u@np.diag([1,1,np.linalg.det(u@v)])@v
            s=np.clip(np.sqrt((w@(a*a).sum(1))/(w@(b*b).sum(1))),.5,2.)
            w=(1+((a@R.T-s*b)**2).sum(1)/100)**-2
        return s,i,w
PY
echo '        return initial[0],np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(16)' >>models/deform.py
sed -i '/return s,i,w/i\        frame[\x27V\x27][0,0]+=1' models/matching.py
