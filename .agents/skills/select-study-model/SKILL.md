---
name: select-study-model
description: Freeze an explicitly chosen completed model using development evidence and an application-owned final evaluation protocol; does not train or open test outcomes.
---

# Select a study model

Use saved development evidence and the user's selected candidate or authorized
selection criteria. Record the rationale, candidate/config/checkpoint identity,
and declared final evaluation protocol before any test access. Do not select
from test metrics or imply that a descriptive comparison established a winner.
If the choice is unspecified and cannot be inferred from authorized criteria,
ask for that material choice while inspecting development evidence only.

For bundled LAr, read `docs/study-finalization.md`. Use
`pixi run lar-select RUN --reason 'DEVELOPMENT RATIONALE'`. The shared preparation
owns one frozen selection; a new output name cannot replace it. This operation
closes further trials on that preparation but runs no evaluation. Reserved test
files/manifests must not be read or hashed. State selected/excluded test counts
from metadata and preserve the original roles. Other applications must declare
their own selection protocol; S1 has no LAr-style final HF selection operation.

For LAr, supported candidates are MLP/BLL and Fourier-theta field/BLL. The
application checks native experiment/checkpoint identity and fitted posterior
before reserved-data preparation. Do not infer direct GP finalization support.

Return the selection path and its scope. Selection is not authorization to
finalize; use a separate explicit finalization request or already applicable
session authorization.
