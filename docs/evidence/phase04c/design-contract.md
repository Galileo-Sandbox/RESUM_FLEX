# Conditional04c — native LAr support-model choice
Status: implementation, real Gates, media and independent final review accepted; publication active. Parent canonical overall.md
original requirement mapping appended before this source design. Base d71a70b;
/tmp/resum-flex-04c branch feat/lar-model-family-trials. Primary live ledger here,
to synchronize canonical conditional-04c-models.md with preserved original audit.

## Audited scope and contract
User explicitly authorizes implementation/validation/commits/push/PR/accepted merge,
canonical/main sync, then STOP04c. No new algorithms, API harness, Ann remote writes,
GPU/NERSC/paid API. Preserve Pixi/no-flag historical runtime and old records without
new mandatory metadata. Full StructuredCoding routing/working/test rules read;
current user endpoint authority supersedes generic repeat freeze/merge questions.
Implementation conditional on independent exact Opus5.5 design review.

Audited source: schemas/surrogates.py ModelSpec, MLPModel, FieldModel, ScoreRunConfig;
core/surrogates/models.py build_surrogate/output_layer; core/bernoulli_field.py
FourierFeatures/BernoulliField; inference.py open_for_prediction/predict_design_points;
score_stage.py run_score; external pinned31ee07f OpticalDataset load/transfer_events;
benchmark.py event_model native scores; bundled training/trials/studies/finalization.
MLP uses raw theta+phi. Native field can encode theta with actual Fourier features
and keep all phi inputs; both context-free, same LF data, same last-layer method,
same donor transfer and count scorer. Proposed bounded field: Fourier theta,
4 frequencies, max_frequency2, no direction transform, same hidden widths/dropout/BLL.
This is an existing distinct input representation, not relabeling an unencoded MLP.
No claim of physical optimality. Keeping theta and all phi avoids changing information
exposure; feature encoding changes inductive bias. No HF labels used in training.

Direct binomial/MFGP have benchmark adapters but different fit/evaluation artifacts,
no last-layer checkpoint for run_score, and may use HF training. They remain unsupported
by this bounded support-model trial/finalization contract. Context CNP cannot perform
current unlabeled/donor inference; BDT lacks required BLL; transformer is technically
context-free but not included without its own bounded budget and acceptance.
Preexisting146 application optimizer-config failures remain unrelated and unresolved.

## A — bounded proposal/execution/compare/finalization (independent code commit)
Goal: agent chooses mlp or field through public proposal command without editing YAML.
Scope: new application-local model contract helper; trials.py, studies.py, training.py,
finalization.py/final_evaluation.py as needed; targeted tests and capability docs.
- [x] Implement --model mlp|field yielding explicit full model before/after diff,
  preserving architecture/BLL. Reject unknown/inert fields and altered BLL/dropout;
  preserve existing HP-only proposals. Validate model change atomically with HP diff.
- [x] Execute existing train/predict/score/benchmark with copied baseline settings;
  update benchmark label to actual family. Native schema validates before training.
- [x] Comparison removes only audited model-choice differences; preserve LF exposure,
  normalization, BLL/draw/donor/count/source/runtime invariants and actual proposal check.
  Expose compared model specs; do not require new metadata in historical artifacts.
- [x] Selected family preflight validates supported native config/checkpoint identity
  before final worker opens reserved labels. Do not finalize acceptance study without
  explicit frozen selection; this request does not require opening test outcomes.
- [x] Tests: exact config transformation, unsupported/changed-BLL rejection, HF exposure
  mismatch, historical HP/default compatibility, actual field representation oracle,
  unsupported-final-family failure before unblinding. Ruff and focused adapter/core tests.
- [x] Independent exact Opus source/UX review and disposition.
Acceptance: substantive distinct native models flow through same scientific commands;
unsupported protocol fails closed; no source/scorer/core algorithm changes.
Edges: reverse switch strips field-only settings; conflicting model+HP overrides;
unknown families, field encodings outside bounded preset, missing old metadata.
Verification: targeted pytest paths recorded after implementation; no full core suite
needed for adapter-only change. Inspect exact staged diff before semantic commit.

## B — clean real artifacts and host acceptance (evidence commit)
- [x] Clean committed integrated baseline30steps; cross-family trial same24 HF voxels,
  fresh outputs and exact lineage; commands <=600s each, planned <120s each.
- [x] Independently recount every selected raw voxel and recompute saved-draw scores;
  real native field class/encoding/checkpoint verified; reserved inputs unopened.
- [x] Compare and inspect read-only: before/after development fingerprints equal.
- [x] Actual subscription host request chooses/saves model and HP rationale, explicitly
  executes proposal, and independent inspect request; no mocked host evidence.
- [x] Exact Opus artifact/scientific/UX review; no winner/adequacy claim.
Unit owns deterministic transformations/guards/oracles; Gate1 owns host decisions;
Gate2 owns real provider/train/predict/score/lineage. No fake lifecycle tests.

## C — coherent release/video/publication (docs/media commit)
- [x] Update detailed tutorials, shared independent skills, examples and limitations.
- [x] Exact independent Opus5.5 AUTHOR revises original video narration/storyboard/source/
  captions/transcript from actual04c artifacts; preserve historical assets/style.
- [x] Render180–300s; ffprobe/decode/frame/layout and actual Firefox start/mid/end/captions.
- [x] release-verification.md maps every changed claim to command/artifact.
- [x] Independent exact final source/artifact/plain-English/video review; resolve findings.
- [ ] Push PR; verify exact head and real CI (absence not green), protections, merge
  under explicit standing authority only when accepted; synchronize main/canonical.
04b remains blocked by unreadable NERSC CSV/CFS paths and missing Ann baseline identity.
