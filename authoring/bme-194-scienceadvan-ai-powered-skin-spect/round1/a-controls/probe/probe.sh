set -eu
python3 smoke.py
python3 smoke.py --solve
PYTHONPATH=/workspace:/tests python3 -P /solution/check.py
