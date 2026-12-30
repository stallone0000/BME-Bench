A wearable headset has two inward-facing infrared cameras and an accelerometer. Its pulse monitor must recover a signed blood-volume waveform and follow heart-rate changes even when head motion falls in the cardiac band. A plausible average rate alone can hide serious signal loss.

Complete the optical reconstruction in `/workspace/model.py` and the local rate readout in `/workspace/post_process.py`. These are the two submitted modules. The existing acquisition and waveform integration code in `sensor.py` is fixed. Work offline on CPU. No training data, external services or downloaded weights are available.

Read `/workspace/CONTRACT.md` for the sensor calibration, time convention, physical constraints and all acceptance limits. You can use the whole one-minute capture. The rate readout receives only the reconstructed waveform and its sample rate. Each capture is independent.

Run `python3 smoke.py` in `/workspace` for an interface check. It provides no accuracy feedback. The evaluation uses simulated instruments and synthetic physiology. Results are for engineering research only.
