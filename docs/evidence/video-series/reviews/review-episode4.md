<!-- Rendered review: local paths normalized; original receipt retained locally. -->
# Independent review: Episode 4 (agent use) preview

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`.
I am not the author (author session `96f…`).

**Scope:**
- Episode 4 entries in `docs/media/series/narration-manifest.json`.
- Stills `e4-e4-{ask,inspect,propose,authorize,capabilities-mid,capabilities,roles}.png`.
- Facts compared against:
  - `docs/evidence/video-series/demo/narration-input.json`;
  - `session.json`, only the per-turn skill invocations;
  - `docs/contracts/study-capabilities.json`, as checked in my earlier capability reviews.

**Not covered:**
- The `cover` and `start` stills.
- Audio, voice and final playback. All new clips are `missing`; timings are estimated.
- I edited, rendered and called nothing, and used no credentials.
- Earlier Episode 1–3 reviews are not reopened.

## Verdict: PASS

## Checked and correct
- **Recorded session, labelling:**
  - Every turn still is marked "edited replay of a recorded session", and the prompts are marked "edited excerpt".
  - The host details are correct: Claude Code CLI, `claude-opus-5-5`, source `b1a38e3`.
  - The narration says the prompts were written for the demonstration.
- **Turn 1 (`ask`):**
  - Request → `run-study` → S1 default preset → `pixi run demo` → completed.
  - The saved outputs are the executed notebook and `study-result.json`, with grid MAE 0.0105, and the actual saved panels are shown.
  - The prompt's limits (no source changes, no additional runs) are shown.
  - In `session.json`, turn 01 invokes `run-study`.
- **Turn 2 (`inspect`):**
  - `diagnose-study` → read-only `s1_studies.py diagnose`, marked "nothing launched".
  - The stated limits are no training, no new points and no installs.
  - The slide uses "saved integrated predictive variance" (0.0029 → 0.0022) and says this "does not establish better accuracy".
  - The recorder's turn 02b (no skill call) is omitted. That is consistent with the earlier decision not to show it.
- **Turn 3 (`propose`):**
  - `propose-study-trial` → `s1_studies.py propose`.
  - The proposal file shows baseline fingerprint `55acafd586e8…`, `training.seed 0 → 1` and the residual rationale, marked "not executed".
  - No new run.
- **Turn 4 (`authorize`):**
  - One request covers both the run and the comparison, with no per-stage approval.
  - The only skill is `execute-study-trial`, followed by `pixi run demo --proposal`, then the `s1_studies.py compare` command, explicitly labelled "no separate skill".
  - That matches `session.json`: turn 04 has a single skill call, `execute-study-trial`.
  - The result is grid error 0.0105 → 0.0138, `compatible: true`, `winner: null`, with "no claim either setting is reliably better".
- **Capability map** (`capabilities`, `capabilities-mid`):
  - All 13 skills appear, and the support dots match `integrations[].skills`, as before.
  - The focus is progressive. The read-results group is highlighted first; then `propose-study-trial` is ringed while the rest of the map dims behind a three-line "what each application supports" card, so no tiny text wall is required reading.
  - The card says:
    - S1: follow-ups change only the training sampling seed;
    - synthetic LAr: the documented MLP or a field model with sine/cosine coordinate features, plus bounded settings;
    - real LAr: runs its fixed pilot or reads saved results.
  - "S1: one run command holds the whole CNP → GP → IVR example" is correct; these are not separate skills.
  - The narration says "documented inputs and outputs; each command performs its own checks", and the slide says "full field lists: docs/contracts". Nothing claims a universal typed plugin runtime.
- **Roles** (`roles`):
  - You decide the physics question and target, the split and exposure, the resources and scope, and the evaluation criterion.
  - The agent finds the supported command, runs it within your scope, checks evidence, reports gaps and proposes one change with a reason.
  - "Whether a change is scientifically worth it is still your call. A command that succeeds is not proof that the model is right."
  - There is no forced per-step approval and no claim of automatic scientific validity.
- **Layout:**
  - Captions are at most 2 lines and sit in the band from about y 932 to 1055.
  - All text sits above the band and is readable at 1080p.
  - The preview badge is on every new scene.

## Non-blocking observation
On the capability stills, the pill "independent: start at any one whose inputs exist" sits on top of the bundle of connector curves from the host agent. It is fully readable and the curves end at the group boxes, so no change is required. The same sentence also appears in the subtitle.
