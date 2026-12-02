# Verify the synthetic study release

This page records executed evidence and the limits of the software acceptance checks.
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

- S1: actual baseline, saved sampling-seed 1 proposal, explicit trial, compatible
  analytical-grid comparison and export. Its environment contains no LAr package.
- LAr: baseline 30 steps, validation-grounded proposal 300 steps, explicit trial,
  comparison of 24 identical HF validation voxels, frozen best checkpoint 270,
  explicit finalization and saved-evidence export. Validation guided selection;
  it is not independent confirmation or a guaranteed improvement.
- Final test: 3 negative-x voxels × 512 photons, hits 102/149/123, nonself donors;
  MAE 0.03331566 and RMSE 0.03477432 independently agree with native scores.
  Three 128-photon positive-x voxels are excluded; evt_test stays unused.
  The map has 8 unlabeled positions. All exported artifact hashes were verified.
- Hard crash: prediction child stopped, launcher killed, concurrent recovery
  rejected while descendants retained locks; after the owned processes exited,
  recovery archived incomplete prediction and reused exactly one completed
  training receipt. Partial optimizer resume is unsupported.

The development delivery used approximately 95% interval column names; the
release corrects those to `lower_2sigma`/`upper_2sigma`, nominal 95.45%, without
changing the scientific quantiles. Historical evidence is preserved verbatim.

## Reproduce using public commands

Follow [general S1](general-minimal-example.md) and
[complete LAr](lar-complete-example.md). Every operation prints its output path.
Recovery, model selection, explicit final test and export are independent calls.
See [failure semantics](study-finalization.md): at most one final attempt per
preparation directory; new seeded data are not independent confirmation.

## Release acceptance ledger

Clean checkout `b7a88c4cee26cef7b457a48a0c4bf067c9bc7fb2` includes executable
milestone `bc8b2ae`. Codex executed S1 baseline→proposal→trial→compare→export in
one fresh checkout and discovered LAr routing. Exact Claude Opus 5.5 discovered
both tutorials/shared skills, then executed the full LAr loop in another fresh
checkout, including stop/recovery and a duplicate-finalize check. Both remained
clean. The Claude gate took 389.793 s including host reasoning; actual public
commands took about 46 s. Codex's S1 runtime contains no optical package.

[Codex record](evidence/phase03b/codex-clean-acceptance.json) ·
[Claude record](evidence/phase03b/claude-clean/acceptance-evidence.json) ·
[Clean final report](evidence/phase03b/clean-delivery/report.html) ·
[Map CSV](evidence/phase03b/clean-delivery/map.csv)

Repeated synthetic outcomes validate software, not independent scientific
confirmation. The duplicate finalization preserved all score/log hashes and
mtimes. Comparison after finalization was byte-identical and validation-only.
The current final export carries 25 checked artifacts plus its completion journal.

Targeted checks: 62 LAr tests and 10 S1/preset tests; new skill schemas validated.
The full core NumPy matrix was not rerun because core/scientific algorithms were
unchanged. Independent exact Opus design/recovery/finalization reviews found
issues that were fixed or explicitly dispositioned in the canonical ledger.
All use the existing subscription; returned modelUsage identities are preserved.

Video: 277.04 s, 1920×1080 H.264 yuv420p/AAC 48 kHz. Full-file decoding succeeded.
Actual Firefox playback over HTTP byte ranges verified advancing playback at
3, 138 and 272 s with all 69 English cues loaded and one active cue at each point.
[Playback evidence](evidence/phase03b/video-browser.json). Initial test attempts
with Snap-inaccessible profiles, an in-progress render and a server without byte
ranges were rejected; none counted as acceptance. Report HTML also opened in
Chromium and Firefox with its embedded image and no horizontal overflow.
Independent final frame and source/tutorial reviews found no blockers. Their
coverage and dispositions are linked below. Exact published-head CI and merge
identities are recorded in the PR and canonical phase03b execution ledger;
absence of CI is never represented as a passing workflow.

The remaining phase 04a is the upstream merge audit. Phase 04b covers external
permissions and a real reference baseline; this release grants no Ann remote
write authority or real-data qualification.

## Scene / claim → command → actual evidence checklist

The [independently authored storyboard](media/framework-overview-storyboard.md)
contains scene times, visuals and original paths. Shortened on-screen paths are
examples, not renamed historical evidence. All rows below were checked against
saved artifacts and current public commands; no missing measurement was invented.

| Scene / claim | Documented command or source | Produced evidence checked |
|---|---|---|
| 01 Framework CNP→MFGP→IVR | `pixi run demo` | S1 `study-result.json`, executed notebook |
| 02 Core/application separation | `study-presets.toml`, `docs/study-plugins.md` | Separate S1 and pinned LAr runtimes; no LAr package in clean S1 |
| 03 Independent operations | Shared `.agents/skills`, `.claude/skills` link | Both clean hosts discovered skills; inspection/compare read saved evidence |
| 04 General minimal plots/GP | `pixi run demo` | [S1 baseline](evidence/phase03b/s1-baseline.json), actual GP/IVR PNGs |
| 05 General seed-repeat trial | `demo --proposal …` after `s1_studies.py propose --seed 1` | [Proposal](evidence/phase03b/s1-proposal.json), [trial](evidence/phase03b/s1-trial.json), grid MAE 0.0105→0.0138 |
| 06 LAr sampling/preparation | `pixi run lar-demo` | Existing actual role/sampling plots; development-only provider views |
| 07 LAr baseline/validation | `pixi run lar-research` | [Baseline](evidence/phase03b/lar-baseline.json), 8 unlabeled and 24 HF validation points |
| 08 Real research follow-up | `trials.py --change training.n_steps=300`; `lar-train --proposal …`; `studies.py compare …` | [Proposal](evidence/phase03b/lar-proposal.json), [trial](evidence/phase03b/lar-trial.json); same IDs/donors; no declared winner |
| 09 Recovery | `lar-research --stop-after train`, `lar-train --resume …` | Clean receipt identity plus [hard-crash gate](evidence/phase03b/crash-gate.json); one completed training |
| 10 Freeze/finalize once | `pixi run lar-select … --reason …`; `pixi run lar-finalize …` | [Clean final record](evidence/phase03b/clean-delivery/final-report.json), 3 × 512 selected / 3 × 128 excluded, best 270; duplicate preserves score mtimes |
| 11 Map/report/limits | `pixi run study-export lar … --output-dir …` | [HTML](evidence/phase03b/clean-delivery/report.html), [CSV](evidence/phase03b/clean-delivery/map.csv), 8 sampled positions, configurations/revisions/paths |
| 12 Reproducible independent calls | Both English tutorials | Clean host records above; no real-data qualification claim |

The video rounds two-sigma nominal 95.45% intervals to 95%; current CSV names are
precise. NLL remains draw-sensitive. The 3-voxel final cohort provides no sparse
region claim. Test results cannot guide this study's subsequent exploration.

[Verified Opus model identities](evidence/phase03b/opus-identities.json) record
existing-subscription first-party usage. Canonical evidence preserves every prompt
and full transcript, including the bounded 580 s author attempt and same-session
39.756 s handoff. The author wrote the narrative/storyboard/rendering source;
primary edits afterward were formatting, proposal-path metadata and applying the
author's balanced caption function to its measured timeline. No new narration or
manufactured plots were supplied by the primary agent.

## Final review and bounded corrections

[Rendered-frame review](evidence/phase03b/final-review.md) and
[source/tutorial follow-up](evidence/phase03b/final-source-review.md) used exact
Claude Opus 5.5 in an independent session (64.663 s and 56.699 s). The reviewer
checked actual frames/playback evidence and matched the final counts and metrics.
The two reports state their coverage limits; together with earlier source reviews
and deterministic checks they support acceptance, not an exhaustive code proof.

Corrections: missing spaces fixed; closing captions shortened and positioned
above the footnote, then checked in actual Firefox playback. The source renderer
emits the same caption settings. The unchanged MP4 still matches its storyboard
hash. Scene 09's later unsupported-features panel is visible and legible; its
initial empty space is an intentional progressive reveal.

[Final static record](evidence/phase03b/final-static.json) records source parity,
receipt checks and formatting. Audio decoding/level checks found nonzero speech
(mean −22.2 dB, peak −1.6 dB); no independent subjective listening assessment is
claimed. The final caption track has 69 cues. The review did not trigger new
training or a repeat final test.
