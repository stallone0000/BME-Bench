from pathlib import Path
from shutil import copy
from textwrap import dedent
r=Path(__file__).parent
c=r.parent/'a-controls'
st=c/'strong_competent_baseline'
st.mkdir(exist_ok=True)
for f in ['spatial.inc','solve.sh']: copy('solution/'+f,st)
s=(r/'previous/a-controls/strong_competent_baseline/codec.inc').read_text()
s=s.replace('        # Minimize a field-domain','''        def prefix(q):
            return 1.6*(np.floor(q/1.6)+.5)
        # Minimize a field-domain''')
s=s.replace('                for source in order:', '''                coarse = bipolar@(prefix(q[:,t])-z[:,t])
                for source in order:''')
s=s.replace('                    q[source,t] = quantize(target_i,step[source,t])','''                    # Exact single-coordinate search over all legal levels,
                    # including the change in the fallback receiver's error.
                    h = step[source,t]
                    choices = -3.2+(np.arange(16)[:,None]+.5)*h
                    dc = prefix(choices)-prefix(q[source,t])
                    v = bipolar[:,source]
                    loss = gram[source,source]*(choices-target_i)**2
                    loss += 10*dc*(dc*(v@v)+2*(v@coarse))
                    index = np.where(choices<3.2,loss,np.inf).argmin(axis=0)
                    q[source,t] = choices[index,np.arange(len(t))]
                    coarse += v[:,None]*dc[index,np.arange(len(t))]''')
s=s.replace('                depth = allocate(energy[:,:,None]*cost)','''                cost *= energy[:,:,None]
                d = prefix(candidates)-prefix(current)[:,:,None,:]
                residual = bipolar@(prefix(q)-z)
                cross_base = (bipolar.T@residual).reshape(S,-1,1,8)
                cost += 10*(d*(d*(bipolar**2).sum(0)[:,None,None,None]+2*cross_base)).sum(-1)
                depth = allocate(cost)''')
(st/'codec.inc').write_text(s)
(c/'standalone_bypass/standalone.py').write_text('import torch\n'+''.join(dedent(Path('solution/'+f+'.inc').read_text()) for f in ['spatial','codec']))
# Ablate the second receiver only, retaining the new inverse.
one=c/'full_stream_only'
one.mkdir(exist_ok=True)
for f in ['spatial.inc','solve.sh']: copy('solution/'+f,one)
copy(r/'previous/solution/codec.inc',one)
