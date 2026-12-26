# Phase 4 plan: ECG localiser and limited-data test

Written 26 December 2026, before any result of these two studies was seen (only a one-group code check at 50 patients).

## Goal
Give the model any ECG. It answers: healthy, or a heart attack (MI) and the wall: anterior (AMI), inferior (IMI), lateral, posterior.
Research question: with few patients, does a quantum model do this better than the best classical model, and does entanglement between ECG leads cause it?

## What earlier work taught us, and what we do about it
| Lesson | Source | Used here |
|---|---|---|
| Scale pi/6 works, pi collapses | FINDINGS.md | pi/6 kept |
| The poster circuit is 98.6% a quadratic formula | FINDINGS.md | degree-2 logistic regression (`lr2`) is a required rival |
| Brick-wall encodings and medically paired links gave no benefit for MI vs healthy | QB.md | they are tested on the harder wall questions, with no-CNOT and shuffled-lead controls |
| A pair readout added 0.002 on all data and is sensitive to measurement noise | FINDINGS.md | kept, because it can show entanglement; must be re-checked with noise before hardware |
| The best classical model with few patients was a Gaussian process or random forest | SMALLDATA.md | both are included |
| A gain for inferior MI appeared, then failed its confirmation | QB.md | half the patients are locked in a vault for one final test |
| Gains under 0.005 AUC mean little | QB.md | 0.005 is the smallest gain that counts |

## Study 1: localiser (all pilot patients)
Five yes/no heads: MI vs healthy, then each wall among MI patients. Five patient folds. Reported on unseen patients: AUC, how many are found, false alarms.
Quantum = `vqc_lead`. Classical = for each head and fold, the model with the best cross-validation score.
**Posterior is exploratory:** the pilot half has only 39 such patients. It is reported with its interval and never as a finding.

## Study 2: few patients
| Item | Fixed choice |
|---|---|
| Questions | MI vs healthy; anterior, inferior and lateral vs other MI |
| Training patients | 50, 100, 200, 300 |
| Repeats | 20 patient groups per size: 5 folds x 4 separate groups |
| Quantum | `vqc_lead`, `qk_lead` |
| Controls | both without CNOTs; both with shuffled leads |
| Classical | lr, lr_pairs, lr2, svm_rbf, gp, rf, xgb on the same 32 inputs; lr, rf, xgb on all 249 |

MI vs healthy is included to show the size of the gap between classical and quantum. We do not expect a gain there.

**Rule for GO.** For one question, at two neighbouring sizes, with all 20 groups finished, the quantum model's average is
(1) at least 0.005 above the best classical model, (2) above its no-CNOT version, (3) above its shuffled-lead version.

**No GO:** we stop this design and report it. We do not change the questions or the rule to find a win.

**GO:** write question, sizes, model and rival in `CONFIRM.json`, then run the vault once (`--half vault`). A benefit is claimed only if the 95% interval against the best classical model is above zero after Holm correction, the gain is at least 0.005, and both controls are beaten. Then repeat it on the PTB hospital data.

## Limits
- PTB-XL patients were used in earlier experiments. The vault is new to this design, not to the project.
- The rule checks averages, so a GO can still be luck. That is why the vault test exists.
- Everything is simulated without noise. This is about learning from few patients, not computing speed.
- The 32 inputs are chosen by medical knowledge instead of the poster's selectors. This needs Meghana's agreement.
- TabPFN, a strong classical model for small tables, needs a licence login and is not included. Add it before any claim.
- Training is shorter than the poster's (learning rate 0.03; at most 200 steps for small groups, 800 for all patients).
- Not a medical device.

## Changes after the plan
- 26 Dec, localiser scoring fixed. The first version pooled the scores of all five folds into one AUC. The classical side can use a different model in each fold, so its scores were on different scales, and posterior looked 0.127 better for quantum. AUC is now computed inside each fold and averaged, and each model is calibrated on its own scores. No model was retrained.
- 27 Dec, after the first round (5 of 20 groups) was seen: added `quad`, a size-matched classical model (66 numbers against 88), trained like the circuit. It joins the classical pool, so it can only make a GO harder. The rule is unchanged.
