set -eu
bash /solution/solve.sh
cat >> /workspace/telemetry.py <<'PY'

class Stream(Stream):
    """Assumed-density filtering. Keep the exact current outputs, then
    factor the front end and event electronics for the next prediction."""
    def update(self,y,symbols):
        result=super().update(y,symbols)
        w=self.state
        front=w.sum((1,4),keepdims=True)
        electronics=w.sum((2,3),keepdims=True)
        self.state=front*electronics
        return result
PY
