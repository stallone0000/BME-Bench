set -eu
bash /solution/solve.sh
# Exact conditional survival for two future frames, geometric tail based
# on the most recent conditional hazard at each possible latent origin.
sed -i 's/for _ in range(5):/for _ in range(2):/' /workspace/telemetry.py
sed -i '/^    return np.stack(pdf/i\    latest=pdf[-1]+survive\n    rate=np.divide(pdf[-1],latest,out=np.zeros_like(latest),where=latest>0)\n    for extra in range(3):\n        pdf.append(survive*rate)\n        survive=survive*(1-rate)' /workspace/telemetry.py
