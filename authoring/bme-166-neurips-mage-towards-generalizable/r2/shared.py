from pathlib import Path
import re
r=Path(__file__).resolve().parent
task=r.parents[2]/'tasks'/r.parent.name
p=task/'tests/workload.py'
s=p.read_text()
s=s.replace('REGIMES: Tuple','''# The same hard limit applies to all acquisition settings.
RECORDING_CEILINGS_PPM = {
    "voltage": 141.0,
    "slope": 62.5,
    "rhythm": 53.5,
    "local_peak": 405.0,
    "representation": 41.0,
}

REGIMES: Tuple''')
s,n=re.subn(r'ceilings_ppm=\{\n.*?\n        \},','ceilings_ppm=RECORDING_CEILINGS_PPM,',s,flags=re.S)
assert n==4
p.write_text(s)
p=r/'b-replay/workload.py'
it=iter([141.,62.5,53.5,405.,41.]*4+[132.,58.5,50.5,380.,38.6])
s,n=re.subn(r'("(?:voltage|slope|rhythm|local_peak|representation)": )\d+\.\d+',lambda m:m[1]+str(next(it)),p.read_text())
assert n==25
p.write_text(s)
p=task/'tests/run_verifier.py'
s=p.read_text().replace('1.16','1.13')
s=s.replace('        # One worst period per metric. Normalizing by the recording\n        # ceiling prevents a stronger radio from masking a local failure.', '''        # The four individual comparisons above enforce each column maximum.
        if len(regime_means) == len(REGIMES):
            summary["worst_recording_ppm"] = {
                k: max(row[k] for row in regime_means.values()) * 1e6 for k in METRIC_KEYS
            }

        # Apply the period bound across all twelve contact periods.''')
p.write_text(s)
p=task/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('Each regime error is')] + '''For each metric separately take the arithmetic mean over the 12 epochs of each recording. The **worst recording** is the maximum of those four means. The **pooled** error is their arithmetic mean. The table lists ceilings in **millionths** of the defined units. Divide each entry by 1,000,000 before comparing. All four width settings have the same recording ceilings. There is no noise adjustment.

| Scope | Voltage | Slope | Rhythm | Local peak | Representation |
|---|---:|---:|---:|---:|---:|
| Worst recording | 141 | 62.5 | 53.5 | 405 | 41 |
| Pooled | 132 | 58.5 | 50.5 | 380 | 38.6 |

Each of the 12 four-epoch periods also has a ceiling for each metric. Within each recording average the epoch errors separately over epochs 0–3, 4–7 and 8–11 inclusive. Divide each period mean in millionths by the corresponding worst-recording ceiling in the table. For each metric the maximum of these 12 ratios must be at most **1.13**. Ties give the same maximum.

The verifier checks all four recording means against each worst-recording ceiling, which is equivalent to checking their maximum. All comparisons use unrounded values. Meeting every ceiling and all receiver, integrity and resource requirements earns 1.0. Any failure earns 0.0.
'''
p.write_text(s)
