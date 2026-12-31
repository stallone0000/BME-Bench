from pathlib import Path
s=Path('../a-controls/refined/estimator.py').read_text()
s=s.replace('sigma = .045 if missing else .032','sigma = np.array([.048,.061]) if missing else np.array([.029,.035])').replace('err = (choices*.91-estimates)/sigma','''# The broad delayed component trades off against wander and
    # optical drift, especially in the absence of both electrical axes.
    response = np.array([.72,.48]) if missing else np.array([.90,.78])
    err = (choices*response-estimates)/sigma''')
s=s.replace('estimates[k]*np.sign(target[k])','estimates[k]*np.sign(target[k])/response[k]').replace('mix = .18 if missing else .55','mix = .07 if missing else .37').replace('scale[:2] = np.where(abs(x[21:23])>.05,.021,.002)','scale[:2] = np.where(abs(x[21:23])>.05,.008 if missing else .015,.002)').replace('np.clip(.78*x[23]','np.clip(.70*x[23]')
Path('../../../tasks/bme-180-naturemachin-cardiac-health-assess/solution/estimator.py').write_text(s)
