# Repair evidence

Use the current A-REPORT and A-STATUS for the release. The top-level logs named final-* predate Role B's independent verifier.

- The archived reviewer files in `b-original` allow a repeat of the original result with `bash replay-original.sh oracle original`. The shell entry point is unchanged.
- `frozen` and `calibration` record the first study-initialized fit. The second exposed a pose error. `unadjusted/original` and `pose` record the result after adding alternative poses.
- `prelock` and `unadjusted` contain preliminary calibration runs. The latter uses the files at `lock.sha256` before the covariance adjustment. The trial, gated and huber-score files document estimation experiments. Historical snippets in exploration assume earlier working paths.
- `six` contains the final oracle on the preliminary six-preparation design and the extra six replicate studies for every exploratory batch. The records are retained even for the failed miss-priority check on one exploratory batch. Run `python3 -B paired.py` to recompute the combined regime statistics.
- `release.sha256` is the final release lock. `dev1`, `dev2`, `holdout1`, `holdout2` and the four controls are the final Docker runs on twelve preparations per regime. The verifier JSON files include per-study scores. Each associated log ends with the cgroup peak in bytes.
