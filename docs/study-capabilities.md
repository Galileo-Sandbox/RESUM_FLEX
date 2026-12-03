# What the agent can do

Use Codex or Claude Code in this checkout. Ask for a study operation in ordinary
language, name the example or saved run, and say whether you want an explanation,
a saved proposal, or execution. Both hosts read the same skills:
[`.agents/skills`](../.agents/skills), shared through `.claude/skills`.

You supply the scientific question, priorities and scope of authorized work.
The host interprets the request, reads evidence, chooses supported skills and
explains what happened. Python commands perform the actual preparation, fitting,
scoring and integrity checks. The host can choose a follow-up from development
evidence; it cannot make an unsupported model family valid by suggesting it.

The operations are independent entry points, not a mandatory sequence.
You can inspect an old run without training, propose a follow-up without running
it, or export an existing completed result. Existing session authorization still
applies: separate capabilities do not imply a confirmation prompt for every step.
A proposal request by itself does not authorize its execution or final test access.
Here, **host** means Codex or Claude Code, **proposal** means a saved suggested
change, and **frozen selection** means the recorded candidate that can no longer
be replaced in that study. **BLL** means Bayesian last layer: uncertainty over
the trained model's final linear layer while its earlier layers remain fixed.

![What you can ask the agent to do: independent skills, application support and one S1 proposal example](figures/study-capability-map.svg)

The overview shows the shared skills as independent entry points, which of the three applications
supports each one, and one real S1 example. It is a map of the existing skills and application
integrations, not a plugin SDK; exact fields are in the tables below and in the contract reference.

## What each application adds

Here, an application integration is the current form of a **plugin**: preset
routing, scientific configuration, application commands, artifact readers and
specialized skill instructions. There is no installable universal plugin API or
typed workflow engine. Presets are entries in
[`study-presets.toml`](../study-presets.toml), not separate copies of the skills.
See [application integration](study-plugins.md) for adding another example.

| Operation / skill | General S1 | Synthetic LAr | Real LAr pilot |
|---|---|---|---|
| `run-study` | `s1` → `pixi run demo` | Delegates to preparation or training skill | Delegates to real-pilot skill |
| `inspect-study-run` | Explicit artifacts or latest notebook | Explicit artifacts or latest preparation/training notebook | Explicit run path only |
| `diagnose-study` | Saved grid residuals and IVR evidence | Saved validation/draw diagnostics | Not bound; use `run-lar-real-pilot` for saved-pilot interpretation |
| `compare-study-runs` | Compatible analytical-grid runs | Compatible validation runs, at least 16 voxels | No implemented cross-run comparison protocol |
| `propose-study-trial` | CNP training sampling seed only | Research baseline: bounded hyperparameters or native model switch | Unsupported |
| `execute-study-trial` | Execute saved seed proposal | Execute saved research proposal | Unsupported |
| `recover-study-run` | Unsupported | Verify and reuse completed stages; limited development-stage recovery | Unsupported |
| `select-study-model` | Unsupported | Freeze a research candidate using development evidence | Unsupported |
| `finalize-study` | Unsupported | One final evaluation attempt for the frozen candidate | Unsupported |
| `export-study` | Saved notebook, figures and JSON report | Completed selected finalization only | No dedicated export command |
| `prepare-lar-study` | — | Generate fixture and prepare development inputs | — |
| `train-lar-study` | — | Train, predict unlabeled inputs, score HF validation | — |
| `run-lar-real-pilot` | — | — | Fixed pilot, verification and replay; or read saved evidence |

S1 is a complete CNP → multi-fidelity GP → IVR example. Those are scientific
steps **inside its run command**, not three separately exposed agent skills.
Synthetic LAr uses native support models with Bayesian last layers. Its baseline
is an MLP; its supported model-switch proposal also admits the Fourier-theta
field model. This does not expose a generic GP or arbitrary architecture search.
The real LAr pilot is a separate fixed experiment, not the synthetic lifecycle
applied to a different input directory.

| Preset | Public command | Defaults and completion |
|---|---|---|
| `s1` | `pixi run demo` | Notebook/config; `minimal_example.executed.ipynb` plus `study-result.json` |
| `lar` | `pixi run lar-demo` | `examples/lar_synthetic/config.toml`; preparation notebook and `report.json` |
| `lar-training` | `pixi run lar-train` | `training.yaml`; training notebook and `training-report.json`; two scored demo voxels |
| `lar-research` | `pixi run lar-research` | `research.toml`; same training artifacts with `profile: research`; 24 validation voxels |
| `lar-real` | `pixi run lar-real-pilot` | `examples/lar_real/config.toml` connection settings; fresh output directory with JSON records and plot |

The real-pilot output path is optional; its default is a timestamped directory
under `outputs/lar-real/`. Its `selection.json` lists selected **input files**,
not a frozen model.

The preset table is a navigation aid, not a claim that a surviving file proves
completion. Each skill checks its stage and evidence. Notebook latest lookup
checks execution/error state and configured completion fields; the host still
checks scientific coherence. Final LAr completion is owned by
`PREPARATION/finalization/attempt.json`, not latest training lookup.
`PREPARATION` means the path recorded in `training-report.json → prepared_source`.
For a fresh `lar-research` baseline this is `BASELINE_RUN/preparation/`; trials
reuse that same directory. Selection lives at `PREPARATION/selection.json`.

## Inputs, outputs and who checks them

There are three different contracts to keep visible:

| Contract | Example | Enforcement |
|---|---|---|
| Host request and answer | “Diagnose this run”; answer cites a metric and its artifact | Skill instructions and host reasoning; no fixed serialized request/response type |
| Command arguments and configuration | Baseline path, new output path, allowed seed change | CLI parsing and application checks; native scientific configs have their own validation |
| Saved evidence | Proposal with baseline hash, evidence field and before/after diff | Specific Python checks at creation/execution; not a universal artifact JSON Schema |

The [complete per-skill contract reference](contracts/study-capabilities.md)
lists inputs, output paths/fields, public commands, code owners and limitations
for every skill. The corresponding
[documentation metadata](contracts/study-capabilities.json) is machine readable
but is **not consumed by study execution**. It describes existing contracts;
it neither registers a plugin nor enforces a new schema.

### Worked example: propose one S1 seed repeat

> In the S1 baseline at `outputs/s1/baseline`, inspect the saved grid error.
> Propose a repeat with CNP training sampling seed 1 and save the proposal.
> Do not run it yet.

The host uses `inspect-study-run` / `diagnose-study` as needed, then
`propose-study-trial`. It gives the proposal writer the baseline path, chosen
seed, development rationale and a new output file. No model runs at this point.

This is the output shape, with **illustrative placeholders**, not a runnable
proposal. The real command resolves absolute paths and calculates actual hashes
and metric values; `evidence.value` is a number, not the placeholder string:

```json
{
  "application": "s1",
  "baseline": "/absolute/path/to/outputs/s1/baseline",
  "baseline_sha256": "<SHA-256 of study-result.json>",
  "evidence": {
    "path": "/absolute/path/to/outputs/s1/baseline/study-result.json",
    "sha256": "<same baseline SHA-256>",
    "field": "grid_mae",
    "value": "<recorded grid_mae number>"
  },
  "rationale": "Check whether the saved analytical-grid error changes with CNP training sampling.",
  "config_diff": {
    "training.seed": {"before": 0, "after": 1}
  },
  "interpretation": "CNP training sampling seed only; initialization and evaluation seeds fixed. Analytical grid used to guide this trial."
}
```

| Field | Required meaning and existing check |
|---|---|
| `application` | Exactly `s1`; `lar-synthetic` uses its own proposal validator |
| `baseline` | Existing baseline directory, not a trial; no trial chains |
| `baseline_sha256` | Matches the saved baseline result JSON |
| `evidence.path`, `.sha256` | Point to that baseline result and match its digest |
| `evidence.field`, `.value` | Exactly `grid_mae` and its actual recorded value |
| `rationale` | Nonempty string explaining the development question |
| `config_diff` | Exactly one key, `training.seed`; `before` matches baseline, `after` is a different integer in 0..2147483647 |
| `interpretation` | Explanatory text emitted by the writer; not an independently validated scientific assertion |

[`scripts/s1_studies.py`](../scripts/s1_studies.py), especially
`propose`, `load` and `validate_proposal`, owns these checks. Execution also
checks the recorded source fingerprints. Editing Python files in `core/`,
`schemas/` or `data/`, or changing `pyproject.toml` or `uv.lock`, after the baseline
can therefore block execution; use its recorded checkout rather than changing
its evidence hashes. This is Python invariant validation,
not a complete strict object schema: unknown fields are not generally rejected.
Do not hand-edit a proposal to bypass the writer or its lineage checks.

If you then request execution and comparison, the host calls
`execute-study-trial` into a fresh directory and `compare-study-runs` on the
saved pair. The child contains `proposal.json`, the actual `config.yaml`, and
`study-result.json` with proposal identity. Comparison returns a numerical
difference and `winner: null`. Changing this seed is not an IVR acquisition and
one seed pair does not establish robustness. See the
[complete S1 command example](general-study-comparison.md).

### What differs in a synthetic LAr proposal?

The proposal retains baseline identity, evidence, rationale and `config_diff`.
`application` is `lar-synthetic`; evidence points to `training-report.json`, with
an existing `diagnostics.*` or `verification.*` field. The baseline must have
`profile: research`, must not itself be a trial, and its preparation must not
already be frozen. It also needs saved `diagnostics.version: 1` and must pass
the application's full compatibility checks; an older research run may lack
that evidence. Model switches and execution require the recorded runtime
packages to remain unchanged. The allowed changes are deliberately bounded:

| Key | Valid `after` value |
|---|---|
| `training.seed` | Integer 0..2147483647 |
| `training.n_steps` | Integer 10..300, divisible by recorded `training.eval_every` |
| `training.learning_rate` | Number 0.0001..0.01 |
| `model.architecture.hidden_dims` | One or two integer widths, each 1..64 |
| `model` | A validated native MLP/BLL or Fourier-theta field/BLL specification; no simultaneous hyperparameter diff |

Every entry has exactly `before` and `after`; `before` must match the baseline
and `after` must differ. Model changes pass the native model checks with the
recorded runtime. The writer also emits `validation_use` and `execution` text.
[`trials.py`](../examples/lar_synthetic/trials.py) and
[`model_options.py`](../examples/lar_synthetic/model_options.py) own validation.
The data exposure, donor and scoring protocol remain fixed for paired comparison.
These bounds do not apply to, or enable tuning of, the real pilot.

### A synthetic LAr request and result

> Compare the saved research baseline and trial at these two paths. Tell me
> whether their HF validation results are comparable, which errors changed,
> and whether the count NLL is stable. Do not run anything new.

The host uses `compare-study-runs`. The application checks the two runs' data,
donor assignments, scoring settings and recorded software, then returns
`validation_voxels`, `difference_right_minus_left` for `mae`, `rmse` and three
distinct NLL definitions, `unstable_nll_voxels`, regional summaries and
`winner: null`. The host explains those saved quantities with report references.
The predictive NLL averages binomial count probability over model draws; the
trained-weight plug-in and benchmark count NLL are separate quantities. If
evidence is missing or incompatible, it explains that gap instead of creating
new measurements. See [the LAr comparison tutorial](lar-study-comparison.md).

## How the pieces compose

A useful interaction can be: run an example → inspect its evidence → save a
proposal → execute that proposal when requested → compare the saved results.
You can start at any operation whose inputs exist. S1 export reads the saved
notebook directly; it does not require LAr selection or finalization. Comparison does not select a
winner automatically. If authorized criteria identify a completed synthetic LAr
research candidate, selection freezes that choice; finalization needs explicit
final-test authorization, including any authorization already in the session.
Final scores never feed back into the same study's proposal loop.

Recovery keeps run identity and verifies successful stages. It can complete
unfinished supported development stages, but cannot restart training after an
attempt with no durable success receipt. It cannot retry a failed final test.
S1 and the real pilot have no corresponding recovery operation.

The current integration is intentionally narrower than SIDERIUS's typed node
catalog. We reuse its useful distinction between caller, capability and explicit
handoff evidence. Here the host chooses the composition; ordinary artifacts and
application checks connect operations. No fixed graph, universal model-selection
objective or automatically budget-exhausting research loop is implied.

## Keep the contracts consistent

The documentation manifest records the existing skills, preset bindings and
Python validation owners. Regenerate its detailed reference with:

```bash
python3 scripts/build_study_capability_reference.py
python3 scripts/build_study_capability_reference.py --check
```

Building and checking need Python 3.11+ only. The check
compares all skills, both-host sharing, exact preset metadata, Pixi task names,
named source symbols and generated text. File-only owners such as the real
pilot scripts are checked for existence. The hand-written overview tables are
reviewed separately; `--check` does not validate them.
These checks catch binding drift, not scientific behavior, and do not replace
integration tests.

Add a new application only after its own command, evidence reader and
scientific constraints exist, then document its supported combinations.
