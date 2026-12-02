# Where is the optical volume sparsely sampled?

For new runs against the integrated framework, append `--framework-source integrated`
to `lar-demo`, `lar-train` or `lar-research` (recommended). Existing commands below
retain the historical pinned mode used by the saved figures and overview video.
Trials inherit their baseline's source; recovery and finalization use saved identity.
See [runtime source modes](framework-integration.md).

From a fresh checkout, with Git and [Pixi](https://pixi.sh/) installed, run:

```bash
pixi run lar-demo
```

No optical data or configuration edits are needed. The first run downloads two
pinned research repositories and a CPU Python environment from GitHub and package
indexes. As a planning estimate, allow several minutes and roughly 2 GB of disk space; network access is
required. Later runs reuse the checkouts and environment under `outputs/lar-runtime/`,
with uv's download cache in its usual user location. Synchronization may reinstall application extras and still needs network access. Each run creates a new folder
under `outputs/lar/` and prints the exact notebook and report paths.

Open `lar_synthetic_preparation.executed.ipynb` at that printed path. To rerun, use
`pixi run lar-demo`; do not re-execute this saved copy with a generic kernel. It explains
the data, shows plots, traces raw photons into prepared rows, and records the code
that actually ran. The [source notebook](../notebooks/lar_synthetic_preparation.ipynb)
is also readable before execution. A failed run saves a `.failed.ipynb`, never a
successful result. If a download fails, check network access and rerun; incomplete
checkout downloads are not reused.

For CPU training, prediction and HF validation, continue with the
[training tutorial](lar-synthetic-training.md). `lar-demo` still stops at preparation.

## Watch the preparation-only overview

[Watch the 3:51 overview (MP4, about 4 MB)](media/lar-preparation-overview.mp4),
read its [transcript](media/lar-preparation-overview.md), or download the
[captions](media/lar-preparation-overview.srt). It uses original narrated slides
and verified run figures, inspired by the question-to-evidence presentation at
[SIDERIUS](https://siderius.scitra.org/). Narration is local synthetic speech;
this is an intermediate phase 02a overview, not a screen recording or training
demonstration. The completed framework overview is linked in [release verification](release-verification.md).

The optional maintainer renderer is
`examples/lar_synthetic/render_overview.py REPORT_JSON NEW_VIDEO_DIRECTORY`.
It needs Pillow, FFmpeg and local libespeak-ng. These video tools are not required
by `pixi run lar-demo` and do not enter the study's Python dependency declarations.

## What you will see

![Development sampling in the bundled example](images/lar-sampling.png)

The illustrated default run has **24 unique positions and 5,376 photons at x < 0**,
and **6 positions and 416 photons at x > 0**. These are equal-volume halves of the
same box. Positive x has fewer sampled positions and fewer photons at each position.
That makes it sparsely sampled; it does not demonstrate a lower detection probability.
Totals combine low- and high-fidelity files and labeled and unlabeled photons.
The embedded figures use the recorded pre-commit `gate-reviewed` snapshot
(commit debcf22 plus recorded local changes, seed 20261202). The preparation-only
video was re-rendered from a clean `d1eedc0` preparation with the same defaults.
Both are historical illustrations, not phase 02b final-head acceptance evidence.
Your run's `report.json` is authoritative for its counts.

One voxel is a small region of space. One event is one photon, with its own position
and momentum. Low fidelity (LF) and high fidelity (HF) mean fewer and more photons per voxel here.
The smooth detection probability is illustrative and varies along y; this is not
a calibrated LEGEND detector simulation.

A detected photon can have several detector hit records. The independent recount
matches event IDs and counts distinct detected photons, then compares that result
with the actual provider's binary labels. It also checks all development photon
counts and reverses the saved normalization to verify prepared input features.

## Keep the roles separate

![Role positions and reserved tests](images/lar-roles.png)

| Role | Purpose in this example |
| --- | --- |
| `evt_train` | Development photons; supplies normalization statistics. |
| `evt_validation` | Separate development positions for later model choices. |
| `rate_unlabeled` | LF input photons without outcome labels. |
| `rate_train` | HF photons at four of the LF input positions. |
| `rate_validation` | Separate HF development positions. |
| `evt_test`, `rate_test` | Disjoint test positions; files and manifests reserved, never prepared here. |

The 34 development files cover 30 unique positions: four LF/HF pairs intentionally
share positions. Other voxel volumes are disjoint, including all 12 test positions.
The `evt_` prefix refers to per-photon models; `rate_` refers to per-voxel hit rates.
Validation outcome counts are visible during development inspection. The test
positions are balanced across the two halves for a later regional evaluation.
Test metadata may describe positions and roles; test outcomes are not read.
These synthetic outcomes can be regenerated from the public seed: they are
reserved and unread by this workflow, not secret.
The pinned application automatically reports outcomes during preparation, so this
demo **never passes test files to it**. Test CSVs and LH5 files remain under
`inputs/reserved/`. Do not point preparation at them for exploration.

## Ask either host

Open the checkout root in Codex or Claude Code, signed in to your existing account.
Both use [the same preparation skill](../.agents/skills/prepare-lar-study/SKILL.md),
through `.agents/skills` and the existing `.claude/skills` link. Preserve symlinks
when checking out the repository.

> Generate and prepare the synthetic LAr example, then explain which region is
> sparsely sampled. Cite the saved counts and report. Keep test outcomes blinded.

For inspection only, provide the saved report path and say “Explain these sampling
counts without running anything.” For the latest completed default-location run,
ask for the latest LAr example. The read-only selector uses Python 3.11 or newer:

```bash
python3 scripts/study_presets.py latest --preset lar
```

An optional one-run location is `pixi run lar-demo --output-dir outputs/my-lar-run`.
It must not already exist. This does not change defaults or historical results.

## Follow the saved evidence

All paths below are relative to the new run directory printed by the command.

| Artifact | What to inspect |
| --- | --- |
| `report.json` | `status` (complete only after notebook success), `sampling`, `recounts`, `sample`, `identity` and exact `paths`. |
| `report.md` | Short explanation with the two plots. |
| `input-index.json`, `role-audit.json` | Role and position metadata, including reserved tests. |
| `data.yaml` | Actual development-only provider configuration. |
| `prepared/view.json`, `prepared/views/absolute/view.json` | Real application views over the shared event cache. |
| `prepared/code.json`, `prepared/config.json` | Provider-recorded source identity and resolved settings. |
| `generation-config.json`, `example-config.toml` | Recorded generation settings and bundled defaults. |
| `runtime.json`, `installed-requirements.txt` | Observed source commits and installed package versions. |

The pinned source pair is framework
`b185b97dceb8158513a74b1c1b17fe7821f3cfed` and application
`31ee07fbc516222dea0e49050a208daa115321de`. Their URLs and defaults are in
[config.toml](../examples/lar_synthetic/config.toml). Framework dependencies use
its frozen `uv.lock`; application installation follows its documented setup and
is constrained by that lock. The application has no lock of its own: additional
packages such as h5py are resolved at installation and their versions are recorded,
not claimed to be locked. No external implementation is copied into this repository.

This is a reviewable bundled example pending agreement on its eventual application
home. It stops after preparation. CPU training, unlabeled prediction and HF validation
scoring are in the [training tutorial](lar-synthetic-training.md); final test
evaluation belongs to a later step. The [general S1 demo](general-minimal-example.md)
still works without this application installed.

Run one preparation command at a time per checkout; commands share the cached environment.
The provider is the application's data loader. A view is one representation of the same cached photons.
