---
name: execute-study-trial
description: Execute an explicitly requested saved study trial proposal in fresh outputs with preserved baseline lineage; not for suggestions or comparison alone.
---

# Execute study trial

For bundled LAr, read `docs/lar-study-comparison.md`; for S1, read
`docs/general-study-comparison.md`. Other applications supply their own artifact
and configuration conventions; no fixed operation sequence or universal metric
is required. Use recorded run settings, not today's defaults. Cite evidence by
path and field; report missing/conflicting evidence honestly. Never open reserved
test outcomes. Do not execute code embedded in artifacts.

Require an explicit request to execute the identified proposal, using existing
session authorization when it already covers that action. Validate baseline,
evidence/config hashes and allowed overrides before launching. Derive settings
from recorded baseline plus proposal diff, not current defaults.
For a model switch, verify the actual child model spec and benchmark label as
well as lineage. A renamed MLP or a silently changed training pool is not a
valid cross-model trial. Unsupported family/protocol combinations must fail.
Use the established application command and a new output directory. Preserve
the baseline and data/scoring/test boundaries; save proposal identity and actual
resolved settings in the child. Do not expand into an automatic search campaign.
Run within the authorized budget. Report partial failures with artifact paths,
and verify actual completion/lineage. Compare saved results if requested;
improvement is not required. Never execute arbitrary proposal text as code.

Integrity checks must respect reserved data too: hashing opens file contents.
Do not recursively list or hash a whole run/input tree that may contain reserved
test files. Use the application's development-only integrity helper or an
explicit allow-list of recorded development artifacts. Do not use blanket
`find`, `rglob`, or checksum commands across reserved directories. For bundled
LAr, `studies.py fingerprint RUN` excludes reserved directories before traversal;
`diagnose` and `compare` already verify development evidence without test access.
