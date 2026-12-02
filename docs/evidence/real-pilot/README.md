# Recorded real-data development pilot

The public command is `pixi run lar-real-pilot`; see
[the complete tutorial](../../lar-real-pilot.md).

English translation of the actual user instruction: “Assign an agent to test
performance on the real data”. The agent checked access,
reconstructed the application's original development/test split from metadata,
selected the fixed cohort, downloaded only those raw files, and invoked the real
native prepare/train/predict/score pipeline. It independently recounted raw photons
and recomputed count scores, then repeated training and scoring in fresh outputs.
No final test operation or hyperparameter search occurred.

`acceptance.json` records the tested executable revision, dependencies, input-list
identity, original split/subset seeds, sizes, metrics and actual stage times.
`verification.json` records independent arithmetic. `replay-verification.json`
records exact equality of all saved prediction and predictive arrays from a fresh
same-environment run. `real-data-pilot.png` shows actual saved validation outputs.
Raw files and complete paths/command logs remain local; this summary excludes
private source paths and event-level arrays.

The MLP/BLL pilot does not beat the LF-trained constant baseline and has little
spatial agreement. It is neither Ann's completed benchmark nor a qualified detector
map. The application source contains a newer cosine-scheduler configuration that
the pinned framework cannot consume; the tutorial declares all pilot differences.
Ann's recommended reference run and its saved artifacts are still needed.

Independent Claude Opus 5.5 review is limited to user-authorized sanitized
configuration/metric summaries and the derived plot. It does not inspect raw
arrays or certify local recount implementation. The original broader call was
rejected before execution; the narrower call was made only after explicit user
authorization. Review conclusions will be recorded when that session returns.
