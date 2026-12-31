from pathlib import Path
import sys
s=Path('v4.sh').read_text().replace('    dx = xb[:,2:]', '    dx = xb[:,2:]')
s=s.replace('        A = np.column_stack((A,direction))','''        # Correct attenuation of the least noisy spatial projection.
        direction += .075*(direction-u)
        A = np.column_stack((A,direction))''')
s=s.replace('    for _ in range(4):','''    # Penalize fitting a pulse outside transient runs. Infer quality from
    # sustained residuals as well as from individual observations.
    penalty = np.tile(np.diag([.023,.023,.033,.05][:A.shape[1]]),(len(x),250,1,1))
    for step in range(5):''').replace('np.diag([.035,.035,.035,.04][:A.shape[1]])','penalty')
s=s.replace('        w = q/(1+(err/19)**2)','''        rms = np.sqrt(uniform_filter1d(err**2,11,axis=1).clip(0))
        w = q/(1+(err/20)**2+(rms/21)**3)
        if step == 0 and A.shape[1]==4:
            excursion = abs(v[:,:,3]-uniform_filter1d(v[:,:,3],11,axis=1))
            penalty[:,:,3,3] = .025+.85/(1+(maximum_filter1d(excursion,7,axis=1)/20)**6)''')
s=s.replace('6.4**2','6.2**2').replace('mag*1.02','mag*1.019').replace('(trace[t]-18.)/13','(trace[t]-20.)/12').replace('(.08+resid**2)','(.08+resid**2)').replace('err/20','err/21')
Path(sys.argv[1]).write_text(s)
