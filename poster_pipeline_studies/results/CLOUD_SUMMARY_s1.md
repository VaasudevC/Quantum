# Cloud summary: extra worker 1 of 3 (tag s1)

All three stages finished. Failed units: none.

```
== 2026-12-25 08:13:36 UTC ==
layers           201 done /   201
entanglement      22 done /    22
selectors        332 done /   332
smalln_replication    73 done /    73
smalln_mechanism   166 done /   166
controls           8 done /     8
layers_extra_seeds   106 done /   106
entanglement_extra_seeds    17 done /    17
-- results/run.log
preparing 10 feature selections (cached for later runs)
[19:13:17] selections ready
-- results/run_s1.log
[08:13:16] 240/248 done, 0 failed, ~1 min left
[08:13:17] 248/248 done, 0 failed, ~0 min left
failed units: 0
runner: NOT running
```

## Notes

- Reproduction test before the run: `REPRODUCED: matches the campaign to 1e-6`.
- "done" counts units finished by any session. The main (untagged) session ran the same 320-unit `selectors` share at the same time,
  so many of those units come from its files, not from `rows_s1*`. The `selectors` runner was restarted twice (05:53 and 07:42 UTC)
  to skip units already finished elsewhere. No results were lost.
- 20 units had been run both here and by another session when compared at 07:42 UTC: test AUCs were identical (difference 0.0).
  Analysis drops duplicate units automatically.
- Shuffled-label control, VQC, one seed, all three shares combined: test AUC 0.531, 0.699, 0.378, 0.342, 0.676 for folds 0-4
  (mean 0.525). Single folds scatter widely around 0.5; judge this control on the average, not on one fold.
- The run continued past the planned 06:30 UTC stop at the user's request.
