# Round 1 reproduction

The task directory contains the public workspace, reference installer and scoring pipeline. The checkout with private attribution lives here. See PROVENANCE.md. B-REPORT.md and C-REPORT.md are prior-round documents. The previous Role A tools are in calibration/r0-authoring.

Run from this directory on the shared ARM64 host. The runner builds the exact local image and caps CPU, threads, memory and networking for each isolated run. It removes each container on exit. The fresh seed is substituted in the container copy of the verifier. The test harness receives a burst at a time, with no seeds or regime labels in candidate inputs.

```bash
python3 audit.py
bash run-r1.sh build
bash run-r1.sh smoke
bash run-r1.sh physics
bash run-r1.sh witness
bash check-recovery.sh
bash run-r1.sh oracle
bash run-r1.sh oracle "$(cat runs/r1/final.seed)"
for control in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop uniform_exposure; do
    bash run-r1.sh "$control"
done
docker rmi -f bmebench-a-bme-272-icra-advancing-dense-endoscopic-re:r1 || true
```

Raw records for the final build live under runs/r1/verified. verify-r1.py reads those records, checks score arithmetic, margins, replay equality and negative controls, and writes status and report tables. paired-audit.py uses NumPy to verify distinct burst seeds. constant-speed.sh regenerates the full constant-velocity comparator. The run scripts use the original callbacks for the recovered solution. No adaptation to the scan interface is needed.
