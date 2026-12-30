set -eu
bash /solution/solve.sh
# Isolate the effect of assuming normal service for future beats.
sed -i 's/bonus = int(v and z==Z-1 and u==0)/bonus = 0/' /workspace/telemetry.py
