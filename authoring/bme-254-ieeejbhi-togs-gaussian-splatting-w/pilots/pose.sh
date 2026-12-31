set -e
cd /workspace
bash /solution/solve.sh
PYTHONPATH=/workspace:/tests python3 /p/inspect_pose.py
