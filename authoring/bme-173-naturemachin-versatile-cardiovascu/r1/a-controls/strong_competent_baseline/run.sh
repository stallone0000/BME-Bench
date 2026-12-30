set -eu
bash /solution/solve.sh
cat >> /workspace/telemetry.py <<'PY'

class Stream(Stream):
    """Assumed-density filter. Keep both marginals after each joint update."""
    def update(self,y,symbols):
        output = super().update(y,symbols)
        front = self.state.sum(-1,keepdims=True)
        encoder = self.state.sum((1,2,3,4),keepdims=True)
        self.state = front*encoder
        return output
PY
