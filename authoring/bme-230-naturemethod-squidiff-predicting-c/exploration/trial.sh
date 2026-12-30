set -e
cd /workspace
python3 /private/patch.py
PYTHONPATH=/workspace:/tests python3 /private/test.py "$1"
