# Isolate evoked currents during intermittent background activity

An EEG research system records trains of evoked responses. A second neural generator bursts through some trials in each train. It shares the same volume conductor as the evoked response. Partway through recording the cable is reconnected, changing amplifier gains and pickup. The reconnection time and burst annotations are missing.

Recover the signed three-component **evoked current alone** at every candidate site for each event, in the original head frame and row order. Both suppression during bursts and preservation of quiet trials matter. The complete session is available for offline CPU inference.

Extend the two stages of the volumetric engine in `/workspace/EEG_forward_model.py` and `/workspace/unet.py` below their edit markers. Read `/workspace/CONTRACT.md` for the measurement model, interface, validity rules and score limits. Run `python3 smoke.py` for an interface check on arbitrary tensors. Leave the implementation in the two modules.
