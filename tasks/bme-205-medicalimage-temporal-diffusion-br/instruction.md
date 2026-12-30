# Recover moving coronary contrast

A calibrated arterial roadmap and a pre-injection radiograph accompany each short fluoroscopy sequence. Contrast moves through the tree while the chest and coronary projection move independently. The scanner also sees drifting scatter and interventional hardware. Recover the underlying contrast-free anatomy, the continuous vessel signal and the time courses at distal branches. A plausible binary silhouette alone loses the information needed for this test.

Extend the transport and sequence modules in `/workspace`. Implement the inverse fit in `bolus_simulation.py` and integrate it with image and motion estimation in `inference.py`. Leave the protected forward operators intact. The evaluator will call the existing sequence API in a fresh Python process and render your recovered state again.

Read `/workspace/CONTRACT.md` for the calibration conventions, allowed outputs, physical limits and quantitative acceptance criteria. Use `python3 smoke.py` for a tiny interface check. Work offline on CPU. This is a phantom reconstruction benchmark, with no use for patient care.
