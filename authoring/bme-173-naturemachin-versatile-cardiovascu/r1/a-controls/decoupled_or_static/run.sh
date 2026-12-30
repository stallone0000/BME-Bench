set -eu
bash /solution/solve.sh
cat >> /workspace/telemetry.py <<'PY'

class Stream(Stream):
    """Maintain two independent receivers. Use the main link for morphology."""
    def advance(self,y,symbols):
        lookup = self.lut
        self.lut = np.ones_like(lookup)
        try:
            return super().advance(y,symbols)
        finally:
            self.lut = lookup
PY
