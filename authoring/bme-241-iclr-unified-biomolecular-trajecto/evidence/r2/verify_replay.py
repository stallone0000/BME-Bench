from pathlib import Path
import json
e = Path(__file__).resolve().parent
j = e.parents[3]/'synth/harbor-jobs/bme-sol-bme-241-iclr-unified-bio-r1-a1-1798696170/bme-241-iclr-unified-biomolecula__cuWT7ac/verifier'
prev = json.loads((j/'results.json').read_text())
replay = json.loads((e/'r1_winner-previous/results.json').read_text())
for key in ('pooled', 'cases', 'regimes','determinism','counts','reward'):
    assert replay[key]==prev[key], key
print('Round 1 replay matched original verdict, counts, all cases, regime scores, pooled scores and repeat.')
