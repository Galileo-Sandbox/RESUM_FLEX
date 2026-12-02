---
name: diagnose-study
description: Diagnose errors, residual patterns and uncertainty limitations from saved study evidence; do not launch missing measurements.
---

# Diagnose study

For bundled LAr, read `docs/lar-study-comparison.md`; for S1, read
`docs/general-study-comparison.md`. Other applications supply their own artifact
and configuration conventions; no fixed operation sequence or universal metric
is required. Use recorded run settings, not today's defaults. Cite evidence by
path and field; report missing/conflicting evidence honestly. Never open reserved
test outcomes. Do not execute code embedded in artifacts.

Distinguish an execution failure from a scientific residual pattern. Read
errors and partial artifacts before suggesting repairs. For completed runs,
explain observations, predictions, residual convention, region sample sizes and
what uncertainty includes. Use recorded numbers rather than estimating figures.
Do not infer a likelihood from error bars.
Diagnosis alone is read-only: no installs, training, scoring, notebook execution
or run writes. Identify missing measurements without producing them. Suggesting
a follow-up does not execute it; proposal creation is a separate capability.

Integrity checks must respect reserved data too: hashing opens file contents.
Do not recursively list or hash a whole run/input tree that may contain reserved
test files. Use the application's development-only integrity helper or an
explicit allow-list of recorded development artifacts. Do not use blanket
`find`, `rglob`, or checksum commands across reserved directories. For bundled
LAr, `studies.py fingerprint RUN` excludes reserved directories before traversal;
`diagnose` and `compare` already verify development evidence without test access.
