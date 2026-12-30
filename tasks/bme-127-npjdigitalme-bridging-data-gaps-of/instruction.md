A rare-condition ICU model uses replay from related conditions during adaptation. Storage is released after the initial training snapshot. The service may keep only four admissions per source. As the source mix changes, an error in the first update can still affect the model at the end of the run.

Complete the two extensions in `/workspace/models/replay.py` and `/workspace/dataset/replay.py`. Recover the network responses for each admission and produce a deterministic four-epoch replay plan. The same retained stays must preserve each source's event fraction in every epoch. Both the pooled and individual limits apply to all four update histories.

Read `/workspace/CONTRACT.md` for the training schedule, interfaces and scoring. Run `python3 smoke.py` from `/workspace` to check the interface. Work offline on CPU. Records are synthetic and the exercise evaluates a training system only.
