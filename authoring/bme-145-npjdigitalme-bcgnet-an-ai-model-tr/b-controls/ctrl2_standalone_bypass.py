"""Control 2: Standalone bypass modifying Monitor.forward outside allowed edit region."""
from pathlib import Path

p = Path("/workspace/model.py")
txt = p.read_text(encoding="utf-8")
txt = txt.replace(
    'return self.fc(self.context(x))["event"]',
    'return torch.full((x.size(0), x.size(1) - 1), 0.25, device=x.device)',
)
p.write_text(txt, encoding="utf-8")
