Repair the live EEG reconstruction path in `/workspace/spatial.py`. A wearable recorder sends partial 100 ms packets. Its reference connections switch during recording. Cable motion appears immediately in the electronics and later at the electrodes. A DC compensation loop continues running on every channel, including those whose packets were lost.

Implement `SpatialLearner.adjoint` and `SpatialLearner.recover`. Each call commits both the ongoing and protocol-specific activity on the source clock. The consumer needs the original scalp fields, with slow activity preserved and without spurious events at packet boundaries or during electrode rebound.

Read `/workspace/CONTRACT.md` for the current frame metadata, acquisition model, edit rules and acceptance criteria. Run `python3 /workspace/smoke.py` for a short interface check. Work offline on CPU. These synthetic recordings are for engineering evaluation only.
