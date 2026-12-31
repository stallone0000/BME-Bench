from pathlib import Path
import json,sys
for f in sys.argv[1:]:
 x=json.loads(Path(f).read_text())
 print(f,x["resources"],x["all_passed"])
 for k,cap in x['pooled_limits'].items():
    val=x['pooled_metrics'][k]
    worst,reg=max((row[k],reg) for reg,row in x['regime_metrics'].items())
    print(f'{k:<18} {val:.7f} {100-100*val/cap:.2f}% {worst:.7f} {100-100*worst/x["regime_limits"][k]:.2f}% {reg}')
