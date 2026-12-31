# Distinguish pacing failure from optical shadow

A cardiac sheet phantom receives four shots from the same contact array. One shot has a partial electrical failure. A different shot has a local optical shadow, possibly at the same site. Motion and changes in exposure timing can also make the measured signal look weaker. The replay needs the electrical dose delivered to the tissue for each shot.

In `/workspace`, complete the grouped transfer in `poly_utils.h` and implement `recover` in `estimate.py`. Use the supplied initial tissue states and three optical frames per shot. Your transfer and inferred impulses drive a seven-step insulated tissue replay. Accuracy is checked on high- and low-dose cells, on shot differences with and without each event, and on the later voltage field.

Read `CONTRACT.md` for the interfaces, experiment and scoring rules. Run `python3 smoke.py` for a blank interface check. Submit only those two edited files in place. The system runs offline on CPU.
