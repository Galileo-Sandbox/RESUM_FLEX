# Framework integration and runtime source modes

One installed RESUM_FLEX supports the historical CNP/MFGP/IVR Python workflow and
the generic event-model, Bayesian-last-layer, binomial-GP and configurable MFGP
interfaces. Application code remains external, selected by its provider import path.

For a new synthetic LAr study, use the integrated checkout:

```bash
pixi run lar-research --framework-source integrated --output-dir outputs/lar-training/integrated
```

`lar-demo` and `lar-train` accept the same flag. The application remains pinned to
`31ee07fbc516222dea0e49050a208daa115321de`. Integrated mode installs this checkout
into `outputs/lar-runtime/environment-integrated`; it does not install the separate
Ann framework. The framework's own lock governs its dependencies. Use a committed
checkout for reproducible delivery. Untracked scientific Python files are rejected;
tracked modifications are explicitly fingerprinted and reported as dirty.

Without the flag, existing commands retain the historical framework pin
`b185b97dceb8158513a74b1c1b17fe7821f3cfed` and `environment` directory. This keeps the
published overview commands and historical reproduction route intact. Pins in
`examples/lar_synthetic/config.toml` and saved measurements are not rewritten.

A trial or reused preparation inherits its recorded framework mode. A conflicting
flag is an error. Source revision, source hashes, lock, package list, module import
roots and environment prefix distinguish executions. Recovery/finalization verify
the recorded source and interpreter; a changed runtime fails before scientific work.
Inspection and export continue to read saved evidence without installing a new source
or claiming that historical measurements came from the integrated framework.

## Supported study choices

The bundled LAr study trains an MLP with a Bayesian last layer on `evt_train/lf`.
Its supported follow-ups change training seed, steps, learning rate or hidden widths.
Selection freezes one completed candidate using development evidence; explicit final
evaluation retains the declared equal-count HF cohort and nonself donor protocol.

The generic toolkit additionally provides CNP, legacy CNP, field, transformer and BDT
event models, MFGP and binomial count GP. Those are library/CLI capabilities, **not
additional selectable models in this LAr study**. Its current scorer requires a
last-layer event checkpoint. A follow-up must define model-specific selection,
training-pool comparability, scoring, uncertainty and finalization before exposing
other families. No all-model autonomous selection or real-detector qualification is
claimed by integration.

## Compatibility contracts

- Historical `theory_truth_loss` keeps its probability clamp and caller's `eps`.
  Generic training explicitly uses stable logits. Practice-truth retains the original
  Normal-density objective; these losses must not be compared as one metric.
- `MFGPConfig(n_fidelities=3)` and the historical dataset/fit helpers remain supported.
  General GP levels use their own list/config interface.
- Both coverage call forms remain available with their original defaults: historical
  CNP/batch calls split half the events; general batch calls use all events unless an
  explicit context size is supplied.
- Active learning accepts historical data dictionaries and keyword-only general
  level lists. Old observation names and step fields remain available. Log-space and
  fixed-point-noise GP refits are rejected rather than silently changed.
- FULL, EVENT_ONLY and DESIGN_ONLY retain explicit null semantics. Ragged batches are
  supported by the generic toolkit; historical rectangular-only aggregations reject
  padding rather than count it as scientific evidence.

The frozen small numerical fixtures in `tests/fixtures/integration04a` were captured
from the two premerge sources before conflict resolution. They pin losses, gradients,
seeded training states, modality predictions and identity-space GP/IVR outputs.
Acceptance evidence, including any limitations, belongs in the release verification
ledger; fixture existence alone is not proof that a full lifecycle passed.

Integrated execution records this checkout's exact revision and source hash. The
shared `environment-integrated` is verified before recovery or finalization; changing
the checkout makes an older run fail closed. To continue that run, restore its
recorded revision and environment at the recorded paths (preserving current work in
a separate worktree first). Inspection and export of saved results do not require
replacing the historical source. Never edit a receipt to accept today's revision.

`HighFidelityObservation` accepts both field vocabularies, including old provider
objects; dataclass introspection (`fields`, `asdict`, `replace`) uses the new
`model_mean` / `observed_fraction` names.

The pinned application's full test suite has pre-existing configuration gaps:
`lr_schedule` and `weight_decay` are absent from the pinned framework schema. All
146 failing application node IDs against the pre-commit integration also fail
against Ann b185b97 (relevant schema/model source unchanged in f1f93cb). The observed
causes are unsupported scheduler/weight-decay fields. The bundled MLP/BLL lifecycle uses neither option. Supporting the broader
application configurations requires a separate scheduler/optimizer contract audit;
this integration does not claim universal application compatibility.
