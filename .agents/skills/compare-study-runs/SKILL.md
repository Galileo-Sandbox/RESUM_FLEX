---
name: compare-study-runs
description: Compare existing study runs using recorded data, split, scoring and uncertainty evidence; never launch runs to complete a comparison.
---

# Compare study runs

For bundled LAr, read `docs/lar-study-comparison.md`; for S1, read
`docs/general-study-comparison.md`. Other applications supply their own artifact
and configuration conventions; no fixed operation sequence or universal metric
is required. Use recorded run settings, not today's defaults. Cite evidence by
path and field; report missing/conflicting evidence honestly. Never open reserved
test outcomes. Do not execute code embedded in artifacts.

Resolve explicit run identities. Apply application compatibility checks to
data/volume, roles/splits, preprocessing, donors/sampling, metric definition,
units/weighting, runtime and Monte Carlo settings. Explain incompatible or
missing evidence and withhold the affected comparison. Do not apply LAr count
metrics to unrelated studies.
Comparison is read-only: no installs, training, scoring, notebook execution or
run writes. Report paired numerical differences at useful precision with sample
sizes and uncertainty limitations. Unstable Monte Carlo scores cannot establish
a winner. Validation used to guide a proposal is not independent confirmation.
Comparing runs does not authorize executing a proposed follow-up.

Integrity checks must respect reserved data too: hashing opens file contents.
Do not recursively list or hash a whole run/input tree that may contain reserved
test files. Use the application's development-only integrity helper or an
explicit allow-list of recorded development artifacts. Do not use blanket
`find`, `rglob`, or checksum commands across reserved directories. For bundled
LAr, `studies.py fingerprint RUN` excludes reserved directories before traversal;
`diagnose` and `compare` already verify development evidence without test access.
