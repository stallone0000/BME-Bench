## Discrimination

The archived winner and the upgraded baseline each passed source integrity and all 160 session checks. Each failed every one of the 24 regime limits and all six pooled limits. Both completed without a transport or shape failure. The winner had pooled R error 8.423 ms against 1.30 ms. Its continuous ECG RMSE was 0.10115 mV against 0.0182 mV. The strong control brought those values to 1.434 ms and 0.02104 mV. Its worst regime was reposition for both measurements. The scorer's separate peak limit measures the risk of a single poorly reconstructed cycle within a session.

The decoupled control also returned valid estimates throughout. Its pooled R error was 7.656 ms and its interval error was 9.431 ms. All 30 accuracy checks failed despite retaining the full receiver calibration. The standalone and nop runs failed all 160 calls to the first head and produced no scores for aggregation.

The previous task used absolute per-beat R and peak-ratio gates. The current design retains the refractory separation floor and uses six continuous axes with distinct regime and pooled ceilings. The old R and peak-ratio numbers do not apply to this switched, stateful phantom. The public contract specifies every current acceptance test.
