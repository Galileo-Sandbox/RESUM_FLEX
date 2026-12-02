---
name: recover-study-run
description: Recover an explicitly requested interrupted study using saved stage evidence and the application's supported recovery command; not a new trial or an implicit training restart.
---

# Recover a study run

Inspect the explicit run's state and the application's actual recovery contract.
Report what can be reused and what cannot be resumed; never treat a weights-only
checkpoint as optimizer/RNG recovery. Preserve run and trial identity and prior
attempt evidence. Revalidate recorded source, configs and completed artifacts.
Use existing session authorization for the requested recovery.

For bundled LAr, read `docs/study-recovery.md` and use
`pixi run lar-train --resume RUN` from the original checkout/revision. Completed
training is verified and skipped. Ambiguous training attempts fail closed;
nontraining development stages allow up to three archived retries. Do not bypass
locks, alter receipts or remove partial outputs to force a success.
S1 does not persist recoverable notebook/model stages; explain that limitation
and do not silently start a new run. Other applications supply their own contract.

Recovery never authorizes final test access or retries a consumed final test
attempt. Do not read/hash reserved outcomes. Cite actual status, stage receipts,
logs and result paths; a surviving checkpoint or plot alone is not completion.
