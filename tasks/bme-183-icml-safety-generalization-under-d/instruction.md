# Commission a glucose controller under patient shift

A population policy proposes bolus insulin and supplemental food for an adult type 1 diabetes phantom. Its proposals can be unsafe when absorption, sensitivity and sensor behavior change. You have one recorded day for each patient and twelve hours of live feedback. The commissioning team also needs an auditable two-hour forecast for every dose pair, even those the controller rejects.

Complete the forecast and joint intervention methods in the existing Python package in `/workspace`. Keep the causal history and action path intact. Submit the working files there, including any compiled helpers you need. The offline CPU verifier runs the controller directly.

Read `/workspace/CONTRACT.md` for the interface, physiology, safety rules and scoring. Run `python3 smoke.py` for a shape check. Its success says nothing about accuracy or safety. Both the full population and each individual regime must meet all six limits.

This is a synthetic research exercise. Do not use its parameters, forecasts or actions for patient care.
