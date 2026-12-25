# Cloud summary: extra worker s2 (shard 2/3)

All three stages finished at 05:01 UTC on 2026-12-25, before the 06:30 cutoff. 686 units run, 0 failed, 0 missing from this
shard's six assigned experiments. Every row was checked: unique unit ids, no corrupt lines.

`layers` and `entanglement` below belong to the main session. Their counts are what this machine had seen (including one fetch of
other sessions' results at about 01:07 UTC), not the main session's current progress.

## Status

```
== 2026-12-25 05:03:39 UTC ==
layers            82 done /   178
entanglement      31 done /    39
selectors        291 done /   291
smalln_replication    54 done /    54
smalln_mechanism   143 done /   143
controls           6 done /     6
layers_extra_seeds   107 done /   107
entanglement_extra_seeds    22 done /    22
-- results/run.log
preparing 10 feature selections (cached for later runs)
[19:13:17] selections ready
-- results/run_s2.log
[05:01:35] 354/354 done, 0 failed, ~0 min left
ALL STAGES FINISHED
failed units: 0
runner: NOT running
```

## Failures

None.

## Worth a look: shuffled-label controls (6 units in this shard)

Test AUCs scatter widely around 0.5 rather than sitting close to it (mean 0.48), in both directions:

| model | test AUC |
|---|---|
| vqc (fold 0, seed 0) | 0.531 |
| pm_quad (fold 1, seed 0) | 0.614 |
| lr (fold 3, seed 0) | 0.413 |
| xgb (fold 1, seed 0) | 0.593 |
| vqc (fold 3, seed 0) | 0.342 |
| vqc (fold 2, seed 0) | 0.378 |

Six units are too few to judge; combine them with the other shards' controls before drawing a conclusion about leakage.

## How this run differed from the written steps

* Results were committed from a separate git worktree, so that `git pull --rebase` never rewrote result files while workers were
  appending to them.
* For the same reason, the `git pull` before the selectors stage was replaced by a fetch that copied in only the other sessions'
  result files.
* No code, experiment settings or angle scale were changed.
