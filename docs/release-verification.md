# Verify the synthetic study release

This page records executed evidence and the limits of the software acceptance checks.
The general S1 example and LAr adapter retain their own scientific protocols.
Neither is real-detector qualification. No GPU, NERSC job or separately billed API
was used. The external LAr application remains pinned; framework source can now be
selected explicitly with `--framework-source integrated`. Existing no-flag commands
retain the historical pinned route. See [integration contracts](framework-integration.md).

## Phase 04c model-choice evidence

The original model-and-hyperparameter requirement is now exercised by two native
support-model choices: MLP/BLL and Fourier-theta field/BLL. Algorithms, Pixi defaults,
LF exposure, LF checkpoint selection, HF donor scoring and reserved-test boundaries
are unchanged. Direct GP rate models remain outside this application protocol;
[the family boundary](framework-integration.md#supported-study-choices) explains why.
The 146 preexisting optimizer-config failures and 04b real-data blockers remain open.

Clean executable commit `4d8eef3ea8cc5c482cb8d4facd005b3d7bae4392` produced both
actual runs through the integrated framework and pinned application `31ee07f`:

| Claim | Executed command / operation | Actual evidence |
|---|---|---|
| Clean MLP baseline | `pixi run lar-research --framework-source integrated --output-dir outputs/lar-training/phase04c-baseline` | [Baseline](evidence/phase04c/baseline.json), clean source, 30 steps, 24 HF validation voxels, 8 unlabeled predictions |
| Host chooses a model from evidence | `trials.py BASELINE --model field --field diagnostics.residual_y_correlation --rationale … --output outputs/proposals/phase04c-model.json` | [Proposal](evidence/phase04c/proposal.json), [actual host commands/reasoning](evidence/phase04c/host-result.md) |
| Fresh native execution | `pixi run lar-train --proposal outputs/proposals/phase04c-model.json --output-dir outputs/lar-training/phase04c-field` | [Field report](evidence/phase04c/field.json), full canonical diff exactly equals resolved model; actual BernoulliField checkpoint |
| Paired validation and independent arithmetic | Same 24 IDs, 512 photons each, identical donors; independent raw event recount and scalar log-binomial sum | [Oracle](evidence/phase04c/independent-oracle.json), [verification source](evidence/phase04c/recompute.py), saved native arrays under both evidence directories |
| Read-only comparison/inspection | `studies.py compare BASELINE TRIAL` and `studies.py diagnose RUN` | [Comparison](evidence/phase04c/comparison.json), [independent inspection](evidence/phase04c/inspect.md); before/after development fingerprints identical |
| Family dispatch before unblinding | Actual report/experiment/checkpoint/BLL preflight on both candidates; negative worker sentinel | [Preflight](evidence/phase04c/final-preflight.json); neither 04c candidate selected or finalized |

Both runs use 30 steps, learning rate 0.001, hidden widths [16,16], seed 0 and 1024 BLL draws. MAE is
0.31112361 (MLP) and 0.29000060 (field). Both overpredict every voxel, cover 0/24,
and flag 24/24 mixed-NLL estimates. These are descriptive software checks, not a
quality winner, convergence evidence or detector qualification. The field adds
sinusoidal features of voxel position theta; it retains raw theta and all photon
inputs. Research training theta ranges are 3.63, 3.24, 3.58 normalized units; no
physical-resolution claim follows from the configured frequency.

[Exact Opus design](evidence/phase04c/opus-design-network.md) and
[source/UX review](evidence/phase04c/opus-usable.md) guided the fixes. The actual
host proposed/executed the trial in 149.425 s, then a separate 47.218 s inspection used
saved artifacts only. Native schema validation uses the recorded installed runtime;
missing caches fail before fetching, package changes fail, and model/HP changes
are separate proposals. Historical records need no new metadata: inspection still
works; execution/finalization still require their original source identity.

Targeted validation: 84 adapter cases (7.70 s in the final run), 13 native field/scorer
cases, required generic CLI smoke 10.1 s, Ruff and three shared skill validators.
No full core matrix was repeated because native algorithms were unchanged.
The phase 04c video was independently Opus-authored and is now archived; the current
walkthrough and historical scene mappings follow below. Exact publication checks are recorded in the PR
and canonical execution ledger, not inferred from these local tests.

## Four-episode video series (current)

[media/series/README.md](media/series/README.md) lists the current four titled MP4s,
lengths, hashes, chapters and download instructions. Each starts on the complete
first slide. The current revision uses pitch-preserving **1.1× playback** and
speech-aligned captions.

The 27 existing recordings contain 2,778 normalized spoken words in 178 caption
cards. Word locations were measured in the original recordings and checked again
in the actual processed 1.1× waveforms. The encoded-video check combines
every-frame replay of the capture plan with one decoded MP4 frame for each card;
it does not claim OCR of every video frame. Four formerly omitted cards are
explicit regression cases.

The [alignment evidence](evidence/video-series/caption-alignment/README.md) records
the acoustic method, limited independent-recognition coverage, final media checks
and preserved failed intermediate diagnostics. No new TTS call or scientific run
was needed. The original request manifest remains frozen, and the TTS reservation
remains $19.00.

Current `episode-N.{render,audio}.json` receipts bind final files, source recordings,
processed audio, subtitle alignment and tempo. Older identical-AAC statements and
1.0× durations apply only to the archived cover correction. Earlier audio or
browser checks do not establish current caption timing by themselves.

## Phase 04a integration evidence

The ancestry-preserving integration commit `f1f93cb743325acecb3448a0208074e98eb5cf69`
combines upstream `6e34efe` and Ann `b185b97`, retaining both public API families.
[Saved evidence](evidence/phase04a/) records the actual installed integrated checkout,
external application `31ee07f`, and exact environment/module paths. The same interpreter
completed the original S1 CNP→MFGP→IVR notebook and synthetic LAr research lifecycle.

- [S1 result](evidence/phase04a/s1-result.json): original 500-step tutorial and actual IVR.
- [LAr training](evidence/phase04a/lar-training.json): 30-step MLP/BLL, best step 30,
  24 HF validation voxels and eight unlabeled predictions. Validation MAE 0.3111
  is poor; completion establishes software operation, not a useful trained detector model.
- [Final delivery](evidence/phase04a/delivery/report.html): explicit frozen selection,
  three selected 512-photon HF voxels, independently checked MAE 0.24584 and
  RMSE 0.24777, with excluded sparse voxels and unused event-test outcomes. No
  post-test selection or model changes were made.
- Original and integrated paper notebook outputs agree at rtol 1e-7 / atol 1e-9
  for predictions, coverage and all seven fitted GP parameter vectors. Both used
  the existing one-restart CPU setting; this is original-algorithm parity, not a
  claim to reproduce a published optimization optimum. Frozen premerge tests also
  check loss tails/gradients, epsilon behavior, both 20-step CNP states and GP/IVR.

The full pinned application suite has 146 failing node IDs also present against Ann;
none is unique to integration. The observed causes are unsupported `lr_schedule`
/ `weight_decay` fields. [Failure-set evidence](evidence/phase04a/application-comparison.json)
preserves both runs. The bundled supported lifecycle and its 67 adapter tests
pass in the installed integrated runtime. Broad application configuration support
and GP-family model selection remain explicit followups. At04a the trial knobs
were seed, steps, learning rate and MLP hidden widths;04c adds the bounded model pair.

Independent [design](evidence/phase04a/opus-design-network.md) and
[usable](evidence/phase04a/opus-usable.md) reviews used exact Opus 5.5 through the
existing subscription. The usable review caught a pinned-interpreter overwrite
in finalization; the fix verifies recorded interpreter, import roots and source
snapshot before reserved-data scoring and after execution. Its other compatibility
findings were fixed and tested. The [acceptance record](evidence/phase04a/acceptance.json)
reports complete composite coverage: NumPy 2 has 689 passing cases; NumPy 1 has
687 passing cases and two notebook-dependency skips. Each full suite ran once;
initial failures and affected-case reruns are preserved. Two NumPy 2 notebook tests
needed local socket access. Four sum-roundoff tests and one NumPy 1 near-zero
covariance test reproduced against Ann and received precision-aware test corrections,
with no model changes. No remote CI success is inferred from local tests. The independent
[closeout review](evidence/phase04a/opus-closeout.md) passed after inspecting these
corrections and evidence; its coverage limits remain explicit.

## Phase 03b historical development evidence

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

## Phase 03b historical release acceptance ledger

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

The historical phase 03b evidence above predates the phase 04a integration recorded
at the top of this page. Phase 04b covers external
permissions and a real reference baseline; this release grants no Ann remote
write authority or real-data qualification.

## Historical complete-pipeline walkthrough (superseded by the four-episode series)

The earlier [overview](media/framework-overview.md) starts with a cover and visual contents,
then walks through the complete analytical S1 example before the real LAr pilot and agent
operations. Thirteen measured speech clips run **741.628 seconds** (12:22), with 94 progressive beats and 213 caption cues. English captions are
**burned into the MP4 pixels**; downloaded copies need no subtitle-track support. The optional
VTT track is off by default. The earlier 8:22 movie below passed its technical review but the
user requested the complete minimal example, navigation and downloaded-video subtitles.

| Scenes | Content | Existing scientific evidence |
| --- | --- | --- |
| 1 | Cover and three-part agenda | Current supported general/LAr/agent workflows |
| 2–3 | Binary events, event probability versus marginal rate, CNP context/target inference, actual reconstruction and grid error 0.0105 | Minimal notebook, core implementation, saved S1 results; analytical truth used for evaluation only |
| 4 | Three MFGP levels: 80 network means, 8 richer network means, raw fractions at the same 8 settings; predictive band including fitted noise | Notebook GP preparation and actual initial-GP figure |
| 5 | IVR → simulate → append two higher levels → refit, three actual picks, 23.9% lower integrated predictive variance | Saved S1 result; acquisition uses expected latent reduction, CNP stays fixed, no accuracy-improvement claim |
| 6–11 | Photon labels, network inputs, real cohorts, donor inputs, negative baseline comparison and uncertainty components | Unchanged real-pilot evidence and eight exact reused LAr/agent narration clips |
| 12–13 | Repeat-run evidence, separate synthetic follow-up, supported agent operations and commands | Real replay, synthetic comparison, current tutorials and skills |

[Current evidence and review](evidence/video-readable/README.md),
[scientific review](evidence/video-readable/science-review-final.md),
[visual review](evidence/video-readable/visual-review-final.md),
[audio integrity](evidence/video-readable/audio-validation.json),
[direct MP4 caption-pixel checks](evidence/video-readable/caption-pixel-check.json) and
[delivery verification](evidence/video-readable/verification.json) record this revision.
No scientific model was retrained. CNP docstrings were corrected to match executable behavior;
the executable AST matches 99776f1. The general tutorial now explains the same complete pipeline.

Audio samples and natural pauses remain unchanged. Within-scene visual/caption times are
character-based estimates, not word alignment. Actual encoded-frame checks and browser playback
with the VTT track disabled establish that subtitles are present in the downloaded movie.
Neither still review nor muted browser checks constitute subjective listening assessment.

## Superseded LAr-focused walkthrough (ab14026)

The [archived LAr-focused overview](media/archive/domain-draft/framework-overview.md) is **501.852 seconds** (8:22), with
nine scenes, nine uninterrupted cached speech clips, 63 progressive visual beats and
144 caption cues. It replaces the generic natural-voice draft below, whose scientific
content the user did not accept despite passing technical checks.

| Scenes | Scientific content | Existing evidence |
| --- | --- | --- |
| 1–2 | One photon → binary detection → event probability → averaged voxel rate; actual centre, offset and momentum inputs | Pinned optical provider; effective real configuration in `evidence/video-natural/domain-input-facts.json` |
| 3 | Separate analytical S1 reconstruction and GP/IVR example | General tutorial and preserved S1 plots; no GP stage claimed for the LAr pilot |
| 4–5 | Actual request, four data cohorts, best checkpoint at step 1000, development score, reserved test and declared donor-input protocol | Real-pilot acceptance; runtime best-checkpoint metadata; 64/16/8 LF voxels at 1,500 photons and 32 HF voxels at 5,000 photons |
| 6 | Observed fractions, model predictive means/intervals, training-only constant and negative result | Same saved real-pilot counts and predictions; 191/160,000 validation detections; model error 0.70 vs constant 0.51 per 1,000 |
| 7 | Conditional last-layer uncertainty plus binomial count noise, with missing uncertainty stated | Core Laplace/last-layer and scorer implementation; coverage 27/32 at nominal 95.45%; illustrative distributions labeled |
| 8–9 | Arithmetic/replay checks, separate synthetic model follow-up, supported commands | Real replay; 04c synthetic 24-voxel comparison with no winner; current tutorial and skill entries |

[Authorship](evidence/video-natural/domain-authorship.json),
[scientific storyboard review](evidence/video-natural/domain-review-final.md),
[implemented visual/transcript review](evidence/video-natural/domain-visual-final.md),
[final player review](evidence/video-natural/domain-release-review.md),
[audio integrity](evidence/video-natural/domain-audio-validation.json) and
[final media verification](evidence/video-natural/domain-verification.json) record this version.
No additional scientific run or Ann-reference reproduction was performed.

Scene durations are measured from the cached sage audio. Within-scene visual and caption
boundaries are estimated from narration text length, not forced word alignment. Rejoining
the scheduled PCM slices reproduces each original decoded scene clip byte for byte: no
words, samples or natural pauses are removed, and no speed adjustment is applied.
Browser checks establish actual video/caption playback and diagram clearance. They do not
constitute a subjective listening or word-alignment assessment.

## Superseded generic natural-voice draft (99f7742)

The [superseded generic draft](media/archive/generic-natural-draft/README.md) is 306.592 seconds, with seven
scenes, 43 cached narration clips and 81 caption cues. Claude Opus 5.5 authored the
plain-language narration and flow diagrams; integration incorporated user feedback
and independent review. The AI-generated voice is OpenAI `sage`, requested through
`gpt-4o-mini-tts-2025-03-20`. Audio controls the timing without a duration cap, trimming
or speed adjustment. The checked-in cache supports an offline rebuild.

| Scene | User action / result shown | Existing evidence |
| --- | --- | --- |
| 1 Overview | Ask Codex or Claude Code to run study steps and save results | Shared skills and toolkit documentation |
| 2 Small example | Run the demo, read its plots, inspect without a new run | Saved S1 plots; general minimal tutorial; preserved 03b/04a measurements |
| 3 Synthetic detector | Train and inspect the baseline's mistakes | `evidence/phase04c/baseline.json` and copied diagnostic plot |
| 4 Another model | Read a suggestion, run it, compare on the same data | 04c proposal, field run and comparison; average probability errors 0.311 and 0.290; no winner |
| 5 Real-data check | Actual translated request, fixed development cohort, repeat the run | `evidence/real-pilot/`: 64 training positions, 8 predictions, 32 validation positions; model error 0.70 versus training average 0.51 per 1,000 |
| 6 Next decision | Synthetic-only recovery, selection, one test and export | Existing synthetic lifecycle evidence and guides; real pilot remains a fixed check |
| 7 Start | Open the project and use the general, synthetic or access-controlled real example | Current documented commands and shared skills |

The real plot is redrawn from the same saved prediction arrays in per-1,000 units;
the tutorial's percentage plot is preserved. [Conversion provenance](media/framework-assets/lar-real-pilot.provenance.json).
No new scientific experiment or Ann-reference comparison is claimed by the video.

[Authorship](evidence/video-natural/authorship.json),
[independent pre-render review](evidence/video-natural/review-pre-render.md),
[final media checks](evidence/video-natural/verification.json) and
[browser playback](evidence/video-natural/browser.json) record the delivery checks.
The renderer generates the MP4, captions, transcript and storyboard from the same
scene text and measured clips. Caption boundaries inside a spoken beat are approximate.
A playback check found a collision with the real-result footnote; the note was moved
into the plot's unused right-hand space and checked again in the player.

## Archived phase 04c video scene → claim → executed evidence

The [archived phase 04c overview](media/archive/phase04c/framework-overview.html) runs
290.091 s, generated from the independent exact
[Opus author's source and handoff](evidence/phase04c/video-author.md). The primary
agent rendered that source; it supplied no replacement narration. The original
[277-second overview](media/archive/phase03b/framework-overview.html) and its
editorial artifacts remain preserved, as do all original plot assets.

| Scene | Claim / command | Executed or preserved actual evidence |
|---|---|---|
| 01 Framework overview | General pipeline and independent operations | S1 evidence 03b/04a; current 04c host model-choice execution |
| 02 Architecture | Core/application separation | No core/schema/Pixi/bootstrap changes in 04c; pinned external provider/module paths in both runtime records |
| 03 Independent capabilities | Shared propose, execute, inspect, compare, select, finalize, export | Current host/inspect transcripts; historical 03b lifecycle records |
| 04 General S1 | `pixi run demo` | Historical 03b S1 plots, plus 04a same-framework S1 result; unchanged command |
| 05 S1 seed trial | Saved proposal, explicit trial and comparison | Preserved 03b S1 proposal/trial/grid evidence; no new measurement claimed |
| 06 LAr sampling | `pixi run lar-demo` preparation concepts | Preserved actual sampling/preparation plots; 04c baseline also executed actual preparation |
| 07 Current MLP/BLL | `lar-research --framework-source integrated --output-dir outputs/lar-training/phase04c-baseline` | Current baseline report/diagnostic plot; 24 HF validation voxels, 8 unlabeled predictions, clean 4d8eef3 |
| 08 Current model choice | `trials.py BASELINE --model field …`; `lar-train --proposal …`; `studies.py compare …` | Actual host proposal, field trial, paired comparison and independent per-voxel oracle; model-only change, no winner |
| 09 Recovery | `lar-train --resume RUN` | Historical 03b receipt/crash/recovery gates; current deterministic lifecycle regression; no new crash test claimed |
| 10 Freeze/finalize | `lar-select …`, explicit `lar-finalize …` | Explicitly labeled historical 03b final result; 04c preflight only, neither candidate selected/finalized, tests reserved |
| 11 Export | `study-export lar …` | Explicitly labeled historical 03b HTML/map/final evidence; no 04c final score or detector qualification implied |
| 12 Recap | Current guides and independent operations | Docs, current exact host evidence, preserved historical lifecycle evidence |

The renderer generates MP4, VTT, transcript and storyboard from the same measured
segments. Full-file decode, actual extracted frames and actual Firefox start/mid/end
playback are verified separately; see [media verification](evidence/phase04c/video/verification.json),
[Firefox playback](evidence/phase04c/video/firefox.json) and
[actual frames](evidence/phase04c/video/contact-sheet.png). All 82 cues loaded;
playback advanced at 3, 35, 140, 145, 193, 218, 245, 269 and 285 s.
The same exact author corrected caption overlaps found during playback;
[authorship handoff](evidence/phase04c/video-author-caption2.md). Caption
"95%" retains the documented rounding of two-sigma nominal 95.45%. NLL remains
draw-sensitive; repeated synthetic evidence is not independent scientific confirmation.

## Historical phase03b scene / claim → command → evidence checklist

The [independently authored storyboard](media/archive/phase03b/framework-overview-storyboard.md)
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

In the archived phase03b overview, scenes06–11 retain the no-flag pinned route and historical phase03b
artifacts deliberately. New runs should use the explicit integrated-source option
in [the current guide](framework-integration.md); that additional route does not
relabel those historical results. The archived 04c overview keeps its own scene mapping.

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
