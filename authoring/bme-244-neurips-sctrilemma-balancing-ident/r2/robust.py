from pathlib import Path
import sys
t=Path(sys.argv[1])
d=Path(__file__).parent
def fix(s):
    s=s.replace('            bias[:] += .38*center((err-78*(bias[first_row]-beta))/(wt+78))[block]', '''            inc = (err-78*(bias[first_row]-beta))/(wt+78)
            bias[:] += .38*center(inc.clip(-.5,.5))[block]''')
    s=s.replace('            exposure += .65*((score@ax)[:,None]-10*(exposure-meter))/((info@(ax*ax))[:,None]+10)', '''            move = ((score@ax)[:,None]-10*(exposure-meter))/((info@(ax*ax))[:,None]+10)
            exposure += .65*move.clip(-.4,.4)''')
    s=s.replace('            score -= info*', '''            # Limit leverage of high-count probes during initial calibration.
            bound = 4.5*np.sqrt(info+1)
            score = np.clip(score,-bound,bound)
            score -= info*''')
    s=s.replace('np.exp(offset()[:,None,:])','np.exp(offset()[:,None,:].clip(-25,25))').replace('np.exp(off[ids,None])','np.exp(off[ids,None].clip(-25,25))')
    s=s.replace('            amp[:] =','            exposure[:] = np.clip(exposure,meter-1.3,meter+1.3)\n            amp[:] =')
    return s
(t/'solution/solve.sh').write_text(fix((d/'flow.sh').read_text()))
(d/'local.sh').write_text(fix((d/'fast.sh').read_text()))
