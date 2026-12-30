# Recover a synchronized optical vital-sign record

A camera bench records subtle blood-volume changes across 25 facial regions. The frozen camera front end has been calibrated, but its output still contains uneven illumination, tissue motion and intermittent tracking errors. Your job is to reconstruct the pulsatile optical signal and report beat timing, heart rate, respiratory rate and oxygen saturation over time. The same implementation must work across camera and physiology changes without subject labels.

Work in `/workspace`. Complete `MLoraLinear.recover` in `MoE/Lora.py` and `measure` in `utils.py`. The supplied `camera.run` is the entry point. Leave the calibrated parts intact. Read `CONTRACT.md` for the sensor model, units, interface, scoring and limits.

Run `python3 smoke.py` to check the interface. The fixture has no accuracy test. Verification is offline on CPU and requires both pooled and worst-case accuracy. This is an engineering phantom exercise and provides no clinical validation.
