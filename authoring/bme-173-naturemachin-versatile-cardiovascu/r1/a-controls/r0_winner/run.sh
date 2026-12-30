set -eu
cd /workspace
cp /controls/r0_winner/engine.py legacy.py
cp /controls/r0_winner/telemetry.py .
cp /solution/telemetry.py joint.py
cp /controls/r0_winner/adapter.py engine.py
sha256sum legacy.py telemetry.py
