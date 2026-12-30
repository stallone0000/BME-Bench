set -eu
bash /solution/solve.sh
cat >> /workspace/telemetry.py <<'PY'

class Stream(Stream):
    """Exact current belief and two-beat forecast. Extrapolate its
    conditional loss rate across equal time intervals."""
    def update(self,y,symbols):
        mass,risk=super().update(y,symbols)
        hazard=risk[:,0:1]
        safe=(1-hazard)**np.arange(6)
        return mass,np.concatenate((safe[:,:5]*hazard,safe[:,5:]),axis=1)
PY
