# Phase 4 results so far (26 December 2026)

Pilot half only; the vault is untouched. AUC on unseen patients.

## Any-ECG localiser (all pilot patients, complete)
| Question | Quantum circuit | Best classical | Difference (95% interval) |
|---|---|---|---|
| MI vs healthy | 0.940 | 0.968 | -0.028 (-0.032 to -0.024) |
| Anterior (AMI) | 0.905 | 0.963 | -0.058 (-0.069 to -0.048) |
| Inferior (IMI) | 0.864 | 0.955 | -0.091 (-0.105 to -0.076) |
| Lateral | 0.884 | 0.917 | -0.033 (-0.046 to -0.021) |
| Posterior, exploratory, 39 patients | 0.902 | 0.832 | not a finding: logistic regression alone scores 0.893 |

## Few patients (first round: 5 of 20 groups per size, NOT complete)
- **No quantum gain over the best classical model** in any of the 16 question-size cells. The circuit is 0.009 to 0.120 behind.
- **Entanglement helps this circuit.** It is ahead of its no-CNOT version by about 0.02 on average.
- **The heart's layout does not clearly matter.** Shuffling the leads changes little.
- **The best classical models usually win by using all 249 measurements.** Our 32 inputs leave out leads III and aVF, which show the bottom wall. That is likely why inferior has the largest gap.

A final decision needs all 20 groups: `python -m pilot.run --study small --workers 4`.
