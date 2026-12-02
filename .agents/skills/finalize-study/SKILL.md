---
name: finalize-study
description: Perform an explicitly requested final held-out evaluation of an already frozen study model under its declared application protocol; not exploration, comparison, training or selection alone.
---

# Finalize a study

Require an explicit finalization request for the frozen candidate, reusing
existing session authorization when it covers this action. Read the application's
finalization protocol before executing. Do not choose a different model, tune
settings, widen the test cohort, or route test results back into exploration.

For bundled LAr read `docs/study-finalization.md` and use
`pixi run lar-finalize RUN`. The command validates the selection, records one
attempt before test preparation, and uses the pinned provider/scorer/benchmark.
Only the frozen three 512-photon HF rate_test cohort is scored in this fixture;
three 128-photon sparse-region voxels are excluded and evt_test stays reserved.
Do not manually inspect reserved files; the finalization command owns access.

An interrupted/failed attempt is terminal and noncomplete. Never retry scoring,
delete its journal, use recovery to bypass it, or choose a new output path.
A repeated complete call only validates and returns existing artifacts.
Verify `attempt.json` status and actual report/map paths. Explain the conditional
uncertainty, draw sensitivity, excluded region and synthetic support-model scope.
No final metric may guide this study's next trial. Test-informed research needs
a documented new study and independent confirmation data.

Other applications need an explicit supported final-test protocol. S1's existing
analytical-grid and coverage demonstration is not this LAr finalization operation.
