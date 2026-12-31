from pathlib import Path
p=Path('solution/estimator.py')
s=Path('../../easy-pool/bme-180-naturemachin-cardiac-health-assess__round-1/solution/estimator.py').read_text()
i=s.index('@njit\ndef fit')
s=s[:i]+'''@njit
def shapes(v):
    left = np.tanh((v-91.)/5.)
    right = np.tanh((v-128.)/8.)
    flat = .25*(1+left)*(1-right)
    rate = .25*((1-left*left)*(1-right)/5.-(1+left)*(1-right*right)/8.)
    tail = np.exp(-.5*((v-146.)/14.)**2)
    return flat,rate,tail,-tail*(v-146.)/196.


@njit
def pulse(v,offset):
    value = np.exp(-.005*(v-offset)**2)
    return value,-.01*(v-offset)*value


'''+s[i:]
s=s.replace('age,switched):','age,switched,axes,scale):').replace('np.empty(21)','np.empty(25)').replace('zeros((21,600))','zeros((25,600))').replace('range(21)','range(25)').replace('np.zeros(21)','np.zeros(25)')
s=s.replace('    if missing:\n        precision', '''    # Two possible ventricular fields, background and vascular drift.
    precision[21:] = (.047/scale)**2
    if missing:
        precision''')
s=s.replace('                at += ae*ev','''                flat,df,tail,dt = shapes(v)
                basis = (flat-.75*tail,flat+.75*tail,flat+.4*tail)
                deriv = (df-.75*dt,df+.75*dt,df+.4*dt)
                for k in range(3):
                    a += axes[0,k]*x[21+k]*basis[k]
                    b += axes[1,k]*x[21+k]*basis[k]
                    at += axes[0,k]*x[21+k]*deriv[k]
                    bt += axes[1,k]*x[21+k]*deriv[k]
                at += ae*ev''')
s=s.replace('                design[20,m] = 0.', '''                for k in range(20,25):
                    design[k,m] = 0.''')
s=s.replace('                    gain = x[6]+x[20]','''                    gain = x[6]+x[20]
                    for k in (21,22,24):
                        value,rate = pulse(u-x[4],137. if k==21 else (155. if k==22 else 146.))
                        pred += x[k]*value
                        slope += x[k]*rate
                        design[k,m] = gain*value''')
s=s.replace('                    base = ca*a+cb*b','''                    for k in range(3):
                        design[21+k,m] = g*(ca*axes[0,k]+cb*axes[1,k])*basis[k]
                    base = ca*a+cb*b''')
s=s.replace('        x[20] = max','''        for k in range(21,25):
            x[k] = min(.22,max(-.22,x[k]))
        x[20] = max''')
s=s.replace('def synth(bank,x,h,first,amp):','def synth(bank,x,h,first,amp,axes):')
s=s.replace('        for k in range(12):\n            out[0,k,j] = amp*point(bank,k,v,e)[0]','''        flat,_,tail,_ = shapes(v)
        for k in range(12):
            out[0,k,j] = (amp*point(bank,k,v,e)[0]
                + axes[k,0]*x[21]*(flat-.75*tail)
                + axes[k,1]*x[22]*(flat+.75*tail)
                + axes[k,2]*x[23]*(flat+.4*tail))''')
s=s.replace('    trials = ', '''    if first:
        axes = ref[0,4,:12][:,[70,144,76]].copy()
        head.axes = axes/np.sqrt(np.mean(axes**2,axis=0))
    axes = head.axes[ids[:2]]
    scale = np.array([.098,.098,.035,.073])
    if not first:
        prior[23:] = .82*prev[23:]
        scale[2:] = .025,.057
    trials = ''').replace('mode>=0 and p!=mode)','mode>=0 and p!=mode,axes,scale)').replace('return synth(ref[p],x,h,first,amp)','return synth(ref[p],x,h,first,amp,head.axes)')
Path('../../authoring/bme-180-naturemachin-cardiac-health-assess/a-controls/strong_competent_baseline/estimator.py').write_text(s)
s=s.replace('    trials = ','''    if not first:
        prior[21:23] = .88*prev[21:23]
        scale[:2] = .075 if not missing else .045
    trials = ''')
s=s.replace('    amp = 1.', '''    # A run usually persists. Compare onset evidence with a continuation
    # and suppress leakage of residual wander into the other field.
    strength = abs(x[21:23])
    k = 21 + int(np.argmax(strength + .28*abs(prior[21:23])))
    prevload = prior[k]
    gate = .043 if abs(prevload)>.055 else .068
    if missing:
        gate = .052 if abs(prevload)>.055 else .073
    if abs(x[k]) < gate:
        x[21:23] = 0.
    else:
        x[43-k] = 0.
        if x[k]*prevload>0 and abs(prevload)>.055:
            x[k] = .60*x[k] + .40*prevload/.88
        x[k] = np.sign(x[k])*(.82*abs(x[k])+.18*.13)
    amp = 1.''')
p.write_text(s)
