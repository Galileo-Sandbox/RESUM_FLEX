# Verify the synthetic study release

This page distinguishes executed evidence from release checks still being completed.
The general S1 example and LAr adapter retain their own scientific protocols.
Neither is real-detector qualification. No GPU, NERSC job or separately billed API
was used. The LAr runtime remains pinned; upstream integration is a later audit.

## Real development evidence

[Recorded evidence](evidence/phase03b/) includes baseline/trial reports, proposals,
source fingerprints and actual figure provenance. The
[development HTML delivery](evidence/phase03b/development-delivery/report.html)
opens independently, with [map CSV](evidence/phase03b/development-delivery/map.csv)
and [full final record](evidence/phase03b/development-delivery/final-report.json).
These development artifacts retain their original dirty-source hashes and paths;
they are not relabeled as final clean-checkout results.

- S1: actual baseline, saved sampling-seed1 proposal, explicit trial, compatible
  analytical-grid comparison and export. Its environment contains no LAr package.
- LAr: baseline30 steps, validation-grounded proposal300 steps, explicit trial,
  comparison of24 identical HF validation voxels, frozen best checkpoint270,
  explicit finalization and saved-evidence export. Validation guided selection;
  it is not independent confirmation or a guaranteed improvement.
- Final test:3 negative-x voxels×512 photons, hits102/149/123, nonself donors;
  MAE0.03331566 and RMSE0.03477432 independently agree with native scores.
  Three128-photon positive-x voxels are excluded; evt_test stays unused.
  The map has8 unlabeled positions. All exported artifact hashes were verified.
- Hard crash: prediction child stopped, launcher killed, concurrent recovery
  rejected while descendants retained locks; after the owned processes exited,
  recovery archived incomplete prediction and reused exactly one completed
  training receipt. Partial optimizer resume is unsupported.

The development delivery used approximately95% interval column names; the
release corrects those to `lower_2sigma`/`upper_2sigma`, nominal95.45%, without
changing the scientific quantiles. Historical evidence is preserved verbatim.

## Reproduce using public commands

Follow [general S1](general-minimal-example.md) and
[complete LAr](lar-complete-example.md). Every operation prints its output path.
Recovery, model selection, explicit final test and export are independent calls.
See [failure semantics](study-finalization.md): at most one final attempt per
preparation directory; new seeded data are not independent confirmation.

## Release acceptance ledger

Executable milestone `bc8b2ae` contains the reviewed lifecycle/finalization code.
Independent exact Claude Opus5.5 reviewed design, recovery and finalization using
the existing subscription; modelUsage canonical identities and full transcripts
are preserved in the canonical plan evidence. The video is being authored by a
separate exact Opus agent. Clean checkout, final video and exact PR-head CI results
will be recorded here when measured; they are not yet claimed complete.

The remaining phase04a is the upstream merge audit. Phase04b covers external
permissions and a real reference baseline; this release grants no Ann remote
write authority or real-data qualification.
