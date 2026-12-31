from pathlib import Path
import sys
t=Path(sys.argv[1])
d=Path(__file__).parent
s=(d/'v1/run_eval.py').read_text()
s=s.replace('12 cohorts','18 cohorts').replace('12 Cohorts = 48','18 Cohorts = 72').replace('Call 49','Call 73').replace('call_49_repeat','call_73_repeat').replace('len(REGIMES) * 12','len(REGIMES) * 18').replace('c_idx in range(12)','c_idx in range(18)')
(t/'tests/run_eval.py').write_text(s)
s=(d/'v1/CONTRACT.md').read_text().replace('50 calls','74 calls').replace('twice across twelve cohorts','three times across eighteen cohorts').replace('mean of twelve separately','mean of eighteen separately')
(t/'environment/CONTRACT.md').write_text(s)
