# Calibrate a single-frame prostate segmenter under causal streaming

A transrectal ultrasound scanner acquires an online calibration sweep at 25 Hz but has no temporal context during single-frame deployment. Its frozen 2D image model flickers under non-rigid probe deformation, shifts abruptly across acoustic-coupling changes, loses accuracy inside deep shadows and near exterior double-echoes, and can produce disconnected or perforated segmentation masks.

Work in `/workspace`. Implement the strictly causal consecutive-frame tissue displacement estimator in `src/utils/ultrasound_flow.py` and the strictly causal soft supervision repair in `src/train.py`. Both modules must change. The supplied adaptation code in `src/engine.py` consumes both results to fit a single-frame acoustic-gated 2D output head. The adapted head must generalize to an unseen deployment sweep with no access to earlier frames, flipped views, or optical flow.

Read `CONTRACT.md` for array conventions, strict causality requirements, multi-physics phantom characteristics, topological and diffeomorphic safety barriers, integration requirements, and all grading limits. Preserve the public signatures and fixed code. Keep the solution deterministic and offline. Run `python3 smoke.py` to check the interface. The smoke check gives no indication of reconstruction quality or causality compliance.
