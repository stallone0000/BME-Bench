# Round 4 reproduction

Work in this directory. Use the shared GPU compose template already in the task and build only the authorized dev image. All manual launches below go through the capped wrappers. Each run needs a new result label.

```bash
id=$(basename "$(realpath ../..)")
task=$(realpath "../../../../tasks/$id")
docker build -t "bmebench-a-$id:dev" "$task/environment"
./run.sh oracle repeat-development
./run.sh oracle repeat-independent "$PWD/unseen"
./run.sh strong_competent_baseline repeat-irls
./run.sh ctrl6 repeat-archive-upgraded
docker rmi -f "bmebench-a-$id:dev" || true
```

The long ctrl6 replay can take almost the entire 1,200 s verifier allowance. Its preserved original run used the older limits. The pilot verifier and installer associated with those input hashes are in `pilot/` and `r3.sh`. The archived control never invokes the installer. `cross.sh` compares all original simulation arrays with the final generation. `compare.py` checks the exact four independent source hashes and regrades the previous B results. `rescore.sh` uses the released verifier's actual limit function inside Docker on both full measurement sets. `evidence.py` checks the correspondence, including unchanged eligibility at the irreversible live gate. No prior raw receipts were overwritten.

`freeze.sh` was used before drawing the final cohort. The seed generator refuses to replace an existing cohort. Use the recorded `unseen/` directly for reproduction. `initial/`, `second/`, and `third/` preserve the previous draws used for calibration. The frozen manifest, original caps, tests, public contract and full first verifier run are stored with each. `history/` contains superseded authoring experiments, including prototype scripts referring to earlier directory layouts. Their results do not count as release runs. The exploratory runs `test1` and `fit2` were stopped after correcting the geometry. `train` and `tune` are calibration runs with the final solver and tag instrument.

`python3 verify.py unseen1 unseen2 dev1 dev2 smoke nop bypass static archive strong` audits the release hashes, eligibility of each receipt, CPU/GPU settings, public limit table and margins. `python3 evidence.py` checks the historical evidence. `python3 report.py` prepares the numerical part of the report and status. These audits run locally on existing evidence without a GPU.
