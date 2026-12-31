Reconstruct epicardial electrograms for repeat ventricular pacing in a torso tank. A prior sock recording is available, but the new beat can have different conduction, attenuation and morphology. The only contemporaneous measurement is a noisy torso array. A visually plausible voltage map can still miss the activation front or fail to explain the sensors.

Work in `/workspace`. Implement the recording correction in `model_utils.py` and the epicardial estimate in `models.py`, below their extension boundaries. Keep the existing physics pipeline and interfaces. Your submission is the edited workspace. The verifier imports the modules directly and supplies all inputs. No external data or training service is available.

Read `CONTRACT.md` for the acquisition conventions, allowed edits and acceptance criteria. Run `python3 smoke.py` for an interface check. It does not estimate reconstruction quality.
