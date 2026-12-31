from pathlib import Path
import sys
here=Path(__file__).parent
s=Path(sys.argv[1]).read_text()
s=s[:s.index('        # A physical')] + (here/'gaussian').read_text()+s[s.index('        # Candidate'):]
(here/'strong_competent_baseline').write_text(s)
