# Calibrate a single-frame prostate segmenter

A transrectal ultrasound scanner has an offline calibration window but no temporal context during deployment. Its frozen image model flickers under probe motion and can follow the wrong interface when the capsule echo weakens.

Work in `/workspace`. Implement the consecutive-frame tissue displacement estimator in `src/utils/ultrasound_flow.py` and the soft supervision repair in `src/train.py`. Both modules must change. The supplied training code consumes both results to adapt the scanner's 2D output head. The adapted head must work on a separate sweep with no access to earlier frames.

Read `CONTRACT.md` for array conventions, phantom characteristics, integration requirements and all grading limits. Preserve the public signatures and fixed code. Keep the solution deterministic and offline. Run `python3 smoke.py` to check the interface. The smoke check gives no indication of reconstruction quality.
