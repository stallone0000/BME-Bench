A retrospective lung oncology study releases matched patient pairs to two reader arms, one with model explanations and one without. Each release contains two historical data cuts for the same patients. Some scans, pathology, molecular tests and survival outcomes were unavailable at the earlier cut. The study needs comparable arms both for the completed records and for the changes readers see as records mature.

Extend the frozen model in `/workspace/att_mil.py`. Audit each cut, assign one patient from each pair to each arm and preserve the exact joint history of test availability. Once released, a patient's assignment is final. Keep the accumulating audit differences under control as new cases arrive. All inputs are synthetic and the study is for research review only.

Read `/workspace/CONTRACT.md` for the complete interface, allowed changes and grading rules. Leave a working CPU implementation in the workspace. `python3 smoke.py` checks only the interface.
