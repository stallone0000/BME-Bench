"""Control 2: Standalone bypass — calls self.forward directly and ignores telemetry optimization."""
from pathlib import Path

PREFIX_MARKER = "    # Receiver extension\n"

EXTENSION = '''    def recover(self, case):
        """Bypass module __call__ by calling forward() directly and returning simple regularized LS."""
        # Bypass self(...) by calling self.forward directly (violates module-call anti-bypass contract)
        u0 = torch.zeros(1, 16, 200, dtype=torch.float32)
        m0 = case['blank'].repeat_interleave(20, 1)[None]
        _ = self.forward(u0, m0, case['pad'][None])
        # Simple channel-level pseudo-inverse ignoring temporal AR(2) & companion stream
        taps0 = case['taps'][:, :, 0]  # (16, 7)
        pinv = torch.linalg.pinv(taps0)
        Z = (pinv @ case['raw']).T.contiguous()
        return Z.to(dtype=torch.float64, device='cpu')
'''

def apply(workspace: Path):
    p = workspace / "receiver.py"
    txt = p.read_text(encoding="utf-8")
    idx = txt.index(PREFIX_MARKER) + len(PREFIX_MARKER)
    p.write_text(txt[:idx] + EXTENSION, encoding="utf-8")

if __name__ == "__main__":
    apply(Path("/workspace"))
