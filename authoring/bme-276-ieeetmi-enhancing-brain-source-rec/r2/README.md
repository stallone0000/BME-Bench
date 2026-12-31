# Private Round 2 reproduction

Run from this directory. Use the folder named by A-STATUS.json under evidence. The commands below read it automatically. The run wrapper creates a new directory and refuses to reuse a receipt directory. The image build context is only the task environment. No private fixtures or solutions enter the image.

```bash
set -eu
f=$(python3 -c 'import json; print(json.load(open("../A-STATUS.json"))["evidence"].split("/")[1])')
python3 replay.py
python3 evidence.py "$f"
./run build
./trace
./unit
./run smoke smoke-new
./run oracle dev-new
./run oracle validation-new "$PWD/$f/validation-tests"
for c in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
    ./run "$c" "new-$c"
done
./margins dev-new validation-new new-r1_winner new-strong_competent_baseline
docker rmi -f bmebench-a-bme-276-ieeetmi-enhancing-brain-source-rec:r2 || true
```

The runtime wrapper enforces two CPUs, all four two-thread caps, a 4 GiB memory limit, no networking and automatic removal, with a named-container cleanup trap. The launcher invokes the task's actual test.sh after installing a control or applying solution/solve.sh. Each receipt has the two submission digests, results and reward. The smoke command checks only the public tensor interface.

The bare numbered scripts record the original solver edit commands, including references to its disposable scratch area. Use replay.py to check provenance against the archived rollout and reconstruct only the source edits in an empty temporary directory. The partial positive replay uses the previous verifier restricted to the first recording. Compare session values, since missing regimes prevent a suite score.

The development helpers outside the final receipt directory record successive experiments. Do not apply edit, generation or calibration helpers to the frozen package. The previous directory contains the earlier role reports and controls. Files outside the task never ship in the public image.
