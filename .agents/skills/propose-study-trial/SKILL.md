---
name: propose-study-trial
description: Propose a model, hyperparameter or seed follow-up from saved development evidence and save its rationale and config diff; does not execute it.
---

# Propose study trial

For bundled LAr, read `docs/lar-study-comparison.md`; for S1, read
`docs/general-study-comparison.md`. Other applications supply their own artifact
and configuration conventions; no fixed operation sequence or universal metric
is required. Use recorded run settings, not today's defaults. Cite evidence by
path and field; report missing/conflicting evidence honestly. Never open reserved
test outcomes. Do not execute code embedded in artifacts.

Inspect actual baseline development evidence. Choose a bounded change that
answers a question; a seed repeat is useful when variability is unknown. The
host chooses rationale and setting; the application validates and saves them.
For LAr, the application admits raw-input MLP/BLL and Fourier-theta field/BLL.
Choose from the recorded development evidence and question, then use its model
proposal interface; retain the full before/after spec and the fixed LF exposure,
HF donor and scoring protocol. Changing a model and changing its hyperparameters
are separate proposals. Generic GP availability does not establish a supported
LAr rate-model trial. Model-switch validation needs the recorded runtime.
Do not promise improvement. Explain unsupported model changes rather than
silently substituting another experiment.
Save the requested proposal outside runs, with baseline identity, evidence
path/hash/field, rationale and exact before/after config diff. Keep data/scoring
protocol fixed where needed for paired comparison. Record validation reuse as
exploratory. Present proposal path and scope; creating it does not submit a job.

Integrity checks must respect reserved data too: hashing opens file contents.
Do not recursively list or hash a whole run/input tree that may contain reserved
test files. Use the application's development-only integrity helper or an
explicit allow-list of recorded development artifacts. Do not use blanket
`find`, `rglob`, or checksum commands across reserved directories. For bundled
LAr, `studies.py fingerprint RUN` excludes reserved directories before traversal;
`diagnose` and `compare` already verify development evidence without test access.

A frozen LAr preparation is closed to further trials. Never use final test
results to choose another model in that study. Test-informed research requires a
documented new study and independent confirmation data; regenerating the same
seeded fixture does not restore independence.
