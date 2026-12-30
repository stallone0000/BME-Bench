
## Decision and reproducible counterexample

**Needs Role A repair.** Preferred passes 91/91 with reward 1.0, no misses and no false positives. Even Line fails only one axis in one regime. Its repeat reproduces all 91 values. This fails the requirement that a competent classical solution lose on at least two axes or regimes. This finding applies to this frozen independent draw. Role A's development suite has a different workload distribution.

The sole change from Line to Preferred is ranking candidates by score minus 0.15 for propagated rows during spatial suppression. In succession (regime 11, volume seeds 0 through 7), the first node spans planes 2–8 and its neighbor spans 9–15. The two missed objects disappear. Missed area drops from 0.04636365389709894 to 0.005617765822686281 against 0.0263. Oracle scores 0.006073039886973983. Both controls pass all pooled limits. The local corrections and online assignment solve this draw without recovering common patient motion.

Role A should test Preferred on fresh draws and specify representative acquisition ranges by regime, especially for low enhancement, pixel spacing, noise and blur. Include cases where motion correction and temporal consistency matter independently of resolving the serial pair. Revalidate the oracle margin and the two-axis discrimination requirement on independent seeds. The current easy draw alone cannot establish that tighter limits would be fair across the public range.

From the repository root, the following commands reproduce the results. Native replay replaces the two named Harbor job directories. Each manual script uses the prescribed image tag and removes it on exit.

```bash
id=bme-134-ieeetmi-from-slice-to-sequence-aut
b=authoring/$id/b-controls/independent
(cd tasks/$id/tests && sha256sum -c ../../../$b/freeze.sha256)
bash "$b/native.sh"
bash "$b/replay.sh"
bash "$b/extra.sh"
bash "$b/line.sh"
bash "$b/preferred.sh"
python3 "$b/summarize.py"
```

For a direct replay of the winning submission use the saved preferred/code directory as /workspace with the public image and mount the frozen task tests under /tests. The raw measurements are in preferred/logs/verifier/results.json and the native copies are oracle-results.json and nop-results.json in the same independent control directory.
